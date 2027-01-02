#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef __fp16 half2_v __attribute__((ext_vector_type(2)));
typedef __fp16 half8_v __attribute__((ext_vector_type(8)));
typedef __fp16 half16_v __attribute__((ext_vector_type(16)));
typedef float float8_v __attribute__((ext_vector_type(8)));

__device__ __forceinline__ __fp16 ue4m3_to_f16(uint8_t raw) {
    uint32_t u = (uint32_t)(raw & 0x7Fu);
    uint32_t sub = __builtin_amdgcn_perm(0x23222120u, 0x1E1C1800u, u << 8) & 0xFF00u;
    uint32_t norm = (u == 0x7Fu) ? 0u : ((u + 64u) << 7);
    uint16_t bits = (uint16_t)((u < 8u) ? sub : norm);
    __fp16 h;
    memcpy(&h, &bits, 2);
    return h;
}

__device__ __forceinline__ float ue4m3_to_f32(uint8_t raw) {
    return (float)ue4m3_to_f16(raw);
}

__device__ __forceinline__ void store_f4_as_h4_base(__fp16 *dst, float4 v) {
    half2_v h0 = {(__fp16)v.x, (__fp16)v.y};
    half2_v h1 = {(__fp16)v.z, (__fp16)v.w};
    uint2 p;
    memcpy(&p.x, &h0, 4);
    memcpy(&p.y, &h1, 4);
    *(uint2 *)dst = p;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __uint_as_float(((uint32_t)bits) << 16);
}

__device__ __forceinline__ float f16_bytes_to_f32(const uint8_t *p) {
    uint16_t bits;
    memcpy(&bits, p, sizeof(bits));
    __half h;
    memcpy(&h, &bits, sizeof(h));
    return __half2float(h);
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float halfwarp_reduce_sum(float v) {
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ uint32_t attn_num_splits(uint32_t n_attend, uint32_t max_splits) {
    uint32_t ns = 1u;
    if (n_attend >= 8192u) {
        ns = 8u;
    } else if (n_attend >= 1024u) {
        ns = 4u;
    } else if (n_attend >= 256u) {
        ns = 2u;
    }
    return (ns < max_splits) ? ns : max_splits;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

__device__ __forceinline__ float sub8_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

__device__ __forceinline__ uint64_t q8_0_q_plane_bytes(uint32_t cap, uint32_t kv_dim) {
    uint64_t raw = (uint64_t)cap * (uint64_t)kv_dim;
    return (raw + 255ull) & ~255ull;
}

__device__ __forceinline__ int8_t quant_q8_elem(float x, float inv_d) {
    int32_t q = (int32_t)rintf(x * inv_d);
    if (q < -127) {
        q = -127;
    } else if (q > 127) {
        q = 127;
    }
    return (int8_t)q;
}

__device__ __forceinline__ void q8_0_store_head_128(
    uint8_t *cache,
    uint32_t cap,
    uint32_t slot,
    uint32_t bid,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t tid,
    float x
) {
    uint32_t kv_dim = n_head_kv * head_dim;
    uint64_t q_plane = q8_0_q_plane_bytes(cap, kv_dim);
    uint64_t hs_idx = (uint64_t)bid * cap + (uint64_t)slot;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    float amax = warp_reduce_max(fabsf(x));
    __half dh = __float2half(amax * (1.0f / 127.0f));
    float df = __half2float(dh);
    float inv_d = (df > 0.0f) ? (1.0f / df) : 0.0f;
    if (tid < head_dim) {
        ((int8_t *)(cache + hs_idx * head_dim))[tid] = quant_q8_elem(x, inv_d);
        if (lane == 0u) {
            ((__half *)(cache + q_plane + hs_idx * (head_dim >> 4)))[wid] = dh;
        }
    }
}

__device__ __forceinline__ void q8_0_store_head4_lane(
    uint8_t *cache,
    uint32_t cap,
    uint32_t slot,
    uint32_t bid,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t lane,
    float4 v
) {
    uint32_t kv_dim = n_head_kv * head_dim;
    uint64_t q_plane = q8_0_q_plane_bytes(cap, kv_dim);
    uint64_t hs_idx = (uint64_t)bid * cap + (uint64_t)slot;
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = sub8_reduce_max(amax);
    __half dh = __float2half(amax * (1.0f / 127.0f));
    float df = __half2float(dh);
    float inv_d = (df > 0.0f) ? (1.0f / df) : 0.0f;
    uint8_t q0 = (uint8_t)quant_q8_elem(v.x, inv_d);
    uint8_t q1 = (uint8_t)quant_q8_elem(v.y, inv_d);
    uint8_t q2 = (uint8_t)quant_q8_elem(v.z, inv_d);
    uint8_t q3 = (uint8_t)quant_q8_elem(v.w, inv_d);
    uint32_t packed = (uint32_t)q0 | ((uint32_t)q1 << 8) | ((uint32_t)q2 << 16) | ((uint32_t)q3 << 24);
    ((uint32_t *)(cache + hs_idx * head_dim))[lane] = packed;
    if ((lane & 7u) == 0u) {
        ((__half *)(cache + q_plane + hs_idx * (head_dim >> 4)))[lane >> 3] = dh;
    }
}

__device__ __forceinline__ float load_q8_scale(const uint8_t *d_ptr, uint32_t blk) {
    uint2 pack = *(const uint2 *)d_ptr;
    uint32_t w = (blk >= 2u) ? pack.y : pack.x;
    uint16_t bits = (uint16_t)((blk & 1u) ? (w >> 16) : (w & 0xFFFFu));
    __half h;
    memcpy(&h, &bits, 2);
    return __half2float(h);
}

__device__ __forceinline__ float block_reduce_sum_256(float v, float *smem) {
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0u) {
        smem[wid] = v;
    }
    __syncthreads();
    float sum = 0.0f;
    if (wid == 0u) {
        sum = (lane < 8u) ? smem[lane] : 0.0f;
        sum += __shfl_xor(sum, 4, 32);
        sum += __shfl_xor(sum, 2, 32);
        sum += __shfl_xor(sum, 1, 32);
        if (lane == 0u) {
            smem[0] = sum;
        }
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float block_reduce_sum_128(float v, float *smem) {
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0u) {
        smem[wid] = v;
    }
    __syncthreads();
    float sum = 0.0f;
    if (wid == 0u) {
        sum = (lane < 4u) ? smem[lane] : 0.0f;
        sum += __shfl_xor(sum, 2, 32);
        sum += __shfl_xor(sum, 1, 32);
        if (lane == 0u) {
            smem[0] = sum;
        }
    }
    __syncthreads();
    return smem[0];
}

extern "C" __global__ void copy_f32(const float *src, float *dst, uint32_t n) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = src[idx];
    }
}

extern "C" __global__ void set_step_params(
    uint32_t *params,
    uint32_t *key_pos,
    uint32_t token_id,
    uint32_t pos,
    uint32_t full_idx,
    float full_tau,
    uint32_t tap_slot
) {
    if (threadIdx.x == 0u) {
        params[0] = token_id;
        params[1] = pos;
        params[2] = __float_as_uint(full_tau);
        params[3] = tap_slot;
        params[4] = full_idx;
        if (key_pos != nullptr) {
            key_pos[full_idx] = pos;
        }
    }
}

extern "C" __global__ void set_verify_params(
    uint32_t *verify_params,
    uint32_t *token_ids_dst,
    uint32_t *key_pos,
    uint32_t pos0,
    uint32_t full_pos0,
    uint32_t m_tokens,
    uint32_t t0,
    uint32_t t1,
    uint32_t t2,
    uint32_t t3,
    uint32_t t4,
    uint32_t t5
) {
    if (threadIdx.x == 0u) {
        verify_params[0] = pos0;
        verify_params[1] = full_pos0;
        uint32_t ids[6] = { t0, t1, t2, t3, t4, t5 };
        for (uint32_t i = 0u; i < m_tokens && i < 6u; i++) {
            token_ids_dst[i] = ids[i];
            if (key_pos != nullptr) {
                key_pos[full_pos0 + i] = pos0 + i;
            }
        }
    }
}

extern "C" __global__ void set_draft_params(
    uint32_t *draft_params,
    uint32_t *prev_tok_dev,
    float *markov_state,
    uint32_t rank,
    uint32_t anchor_id,
    uint32_t pos0,
    uint32_t full_pos0,
    uint32_t f_rnn_slot,
    uint32_t inv_temp_bits,
    uint32_t u0,
    uint32_t u1,
    uint32_t u2,
    uint32_t u3,
    uint32_t u4
) {
    uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        draft_params[0] = anchor_id;
        draft_params[1] = pos0;
        draft_params[2] = full_pos0;
        draft_params[3] = f_rnn_slot;
        draft_params[4] = inv_temp_bits;
        draft_params[5] = u0;
        draft_params[6] = u1;
        draft_params[7] = u2;
        draft_params[8] = u3;
        draft_params[9] = u4;
        *prev_tok_dev = anchor_id;
    }
    for (uint32_t i = tid; i < rank; i += 256u) {
        markov_state[i] = 0.0f;
    }
}

extern "C" __global__ void set_key_pos_batch(
    uint32_t *key_pos,
    uint32_t full_pos0,
    uint32_t logical_pos0,
    uint32_t m_tokens
) {
    uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < m_tokens) {
        key_pos[full_pos0 + t] = logical_pos0 + t;
    }
}

extern "C" __global__ void compact_full_kv_drop(
    uint8_t *full_kv_base,
    uint64_t one_full_cache_bytes,
    uint32_t n_full_bufs,
    uint32_t *key_pos,
    uint32_t start_idx,
    uint32_t end_idx,
    uint32_t tail_len,
    uint32_t row_u4
) {
    uint32_t b = blockIdx.y;
    if (b == n_full_bufs) {
        if (blockIdx.x == 0u && threadIdx.x == 0u && key_pos != nullptr) {
            for (uint32_t i = 0u; i < tail_len; i++) {
                key_pos[start_idx + i] = key_pos[end_idx + i];
            }
        }
        return;
    }
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= row_u4) {
        return;
    }
    uint4 *buf = (uint4 *)(full_kv_base + (uint64_t)b * one_full_cache_bytes);
    uint32_t drop_len = end_idx - start_idx;
    uint32_t i = 0u;
    if (drop_len >= 4u) {
        for (; i + 4u <= tail_len; i += 4u) {
            uint4 r0 = buf[(uint64_t)(end_idx + i) * row_u4 + col];
            uint4 r1 = buf[(uint64_t)(end_idx + i + 1u) * row_u4 + col];
            uint4 r2 = buf[(uint64_t)(end_idx + i + 2u) * row_u4 + col];
            uint4 r3 = buf[(uint64_t)(end_idx + i + 3u) * row_u4 + col];
            buf[(uint64_t)(start_idx + i) * row_u4 + col] = r0;
            buf[(uint64_t)(start_idx + i + 1u) * row_u4 + col] = r1;
            buf[(uint64_t)(start_idx + i + 2u) * row_u4 + col] = r2;
            buf[(uint64_t)(start_idx + i + 3u) * row_u4 + col] = r3;
        }
    }
    for (; i < tail_len; i++) {
        buf[(uint64_t)(start_idx + i) * row_u4 + col] = buf[(uint64_t)(end_idx + i) * row_u4 + col];
    }
}

extern "C" __global__ void compact_full_kv_drop_q8_0(
    uint8_t *full_kv_base,
    uint64_t one_full_cache_bytes,
    uint32_t n_full_bufs,
    uint32_t *key_pos,
    uint32_t start_idx,
    uint32_t end_idx,
    uint32_t tail_len,
    uint32_t cap,
    uint32_t n_head_kv,
    uint32_t head_dim
) {
    uint32_t total_heads = n_full_bufs * n_head_kv;
    uint32_t bh = blockIdx.y;
    if (bh == total_heads) {
        if (blockIdx.x == 0u && threadIdx.x == 0u && key_pos != nullptr) {
            for (uint32_t i = 0u; i < tail_len; i++) {
                key_pos[start_idx + i] = key_pos[end_idx + i];
            }
        }
        return;
    }
    uint32_t b = bh / n_head_kv;
    uint32_t kv_h = bh - b * n_head_kv;
    uint8_t *cache = full_kv_base + (uint64_t)b * one_full_cache_bytes;
    uint32_t kv_dim = n_head_kv * head_dim;
    uint64_t q_plane = q8_0_q_plane_bytes(cap, kv_dim);
    uint32_t head_u4 = head_dim >> 4;
    uint32_t drop_len = end_idx - start_idx;
    uint32_t tid = threadIdx.x;

    if (tid < head_u4) {
        uint4 *qbuf = (uint4 *)(cache + (uint64_t)kv_h * cap * head_dim);
        uint32_t i = 0u;
        if (drop_len >= 4u) {
            for (; i + 4u <= tail_len; i += 4u) {
                uint4 r0 = qbuf[(uint64_t)(end_idx + i) * head_u4 + tid];
                uint4 r1 = qbuf[(uint64_t)(end_idx + i + 1u) * head_u4 + tid];
                uint4 r2 = qbuf[(uint64_t)(end_idx + i + 2u) * head_u4 + tid];
                uint4 r3 = qbuf[(uint64_t)(end_idx + i + 3u) * head_u4 + tid];
                qbuf[(uint64_t)(start_idx + i) * head_u4 + tid] = r0;
                qbuf[(uint64_t)(start_idx + i + 1u) * head_u4 + tid] = r1;
                qbuf[(uint64_t)(start_idx + i + 2u) * head_u4 + tid] = r2;
                qbuf[(uint64_t)(start_idx + i + 3u) * head_u4 + tid] = r3;
            }
        }
        for (; i < tail_len; i++) {
            qbuf[(uint64_t)(start_idx + i) * head_u4 + tid] = qbuf[(uint64_t)(end_idx + i) * head_u4 + tid];
        }
    } else if (tid == head_u4) {
        uint32_t d_stride = head_dim >> 4;
        uint8_t *dbuf = cache + q_plane + (uint64_t)kv_h * cap * d_stride;
        if (d_stride == 8u) {
            uint2 *d2 = (uint2 *)dbuf;
            uint32_t i = 0u;
            if (drop_len >= 4u) {
                for (; i + 4u <= tail_len; i += 4u) {
                    uint2 s0 = d2[end_idx + i];
                    uint2 s1 = d2[end_idx + i + 1u];
                    uint2 s2 = d2[end_idx + i + 2u];
                    uint2 s3 = d2[end_idx + i + 3u];
                    d2[start_idx + i] = s0;
                    d2[start_idx + i + 1u] = s1;
                    d2[start_idx + i + 2u] = s2;
                    d2[start_idx + i + 3u] = s3;
                }
            }
            for (; i < tail_len; i++) {
                d2[start_idx + i] = d2[end_idx + i];
            }
        } else {
            for (uint32_t i = 0u; i < tail_len; i++) {
                for (uint32_t j = 0u; j < d_stride; j++) {
                    dbuf[(uint64_t)(start_idx + i) * d_stride + j] = dbuf[(uint64_t)(end_idx + i) * d_stride + j];
                }
            }
        }
    }
}

extern "C" __global__ void store_tap_single(
    const float *src,
    float *tap_ring,
    const uint32_t *step_params,
    uint32_t tap_idx,
    uint32_t ring_cap,
    uint32_t d_model
) {
    uint32_t slot = step_params[3] % ring_cap;
    uint32_t n4 = d_model >> 2;
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n4) {
        const float4 *s4 = (const float4 *)src;
        float4 *d4 = (float4 *)(tap_ring + ((uint64_t)tap_idx * ring_cap + slot) * d_model);
        d4[idx] = s4[idx];
    }
}

extern "C" __global__ void embed_norm_q8_0(
    const uint8_t *embd_weight,
    const float *norm_weight,
    const uint32_t *step_params,
    uint32_t d_model,
    float eps,
    float *out
) {
    __shared__ float smem[8];
    uint32_t tid = threadIdx.x;
    uint32_t token_id = step_params[0];
    uint32_t nb = d_model >> 5;
    uint64_t row_bytes = (uint64_t)nb * 34ull;
    const uint8_t *row = embd_weight + (uint64_t)token_id * row_bytes;

    float sum_sq = 0.0f;
    for (uint32_t i = tid; i < d_model; i += 256u) {
        uint32_t b = i >> 5;
        uint32_t j = i & 31u;
        const uint8_t *bp = row + (uint64_t)b * 34ull;
        float d = f16_bytes_to_f32(bp);
        int8_t q = (int8_t)bp[2u + j];
        float v = (float)q * d;
        out[i] = v;
        sum_sq = fmaf(v, v, sum_sq);
    }
    float total_sq = block_reduce_sum_256(sum_sq, smem);
    float inv = rsqrtf(total_sq / (float)d_model + eps);
    for (uint32_t i = tid; i < d_model; i += 256u) {
        out[i] = (out[i] * inv) * norm_weight[i];
    }
}

extern "C" __global__ void rmsnorm_weighted_f32(
    const float *x,
    const float *weight,
    uint32_t n,
    float eps,
    float *out
) {
    __shared__ float smem[8];
    uint32_t tid = threadIdx.x;
    uint32_t n4 = n >> 2;
    const float4 *x4 = (const float4 *)x;
    const float4 *w4 = (const float4 *)weight;
    float4 *o4 = (float4 *)out;
    float sum_sq = 0.0f;
    for (uint32_t i = tid; i < n4; i += 256u) {
        float4 v = x4[i];
        sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
    }
    float total_sq = block_reduce_sum_256(sum_sq, smem);
    float inv = rsqrtf(total_sq / (float)n + eps);
    for (uint32_t i = tid; i < n4; i += 256u) {
        float4 v = x4[i];
        float4 wv = w4[i];
        o4[i] = make_float4((v.x * inv) * wv.x, (v.y * inv) * wv.y, (v.z * inv) * wv.z, (v.w * inv) * wv.w);
    }
}

extern "C" __global__ void rmsnorm_weighted_3_f32(
    const float *x0,
    const float *x1,
    const float *x2,
    const float *w0,
    const float *w1,
    const float *w2,
    uint32_t n,
    float eps,
    float *out0,
    float *out1,
    float *out2
) {
    __shared__ float smem[8];
    uint32_t tid = threadIdx.x;
    uint32_t n4 = n >> 2;
    const float4 *x4 = (const float4 *)((blockIdx.x == 0u) ? x0 : ((blockIdx.x == 1u) ? x1 : x2));
    const float4 *w4 = (const float4 *)((blockIdx.x == 0u) ? w0 : ((blockIdx.x == 1u) ? w1 : w2));
    float4 *o4 = (float4 *)((blockIdx.x == 0u) ? out0 : ((blockIdx.x == 1u) ? out1 : out2));
    float sum_sq = 0.0f;
    for (uint32_t i = tid; i < n4; i += 256u) {
        float4 v = x4[i];
        sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
    }
    float total_sq = block_reduce_sum_256(sum_sq, smem);
    float inv = rsqrtf(total_sq / (float)n + eps);
    for (uint32_t i = tid; i < n4; i += 256u) {
        float4 v = x4[i];
        float4 wv = w4[i];
        o4[i] = make_float4((v.x * inv) * wv.x, (v.y * inv) * wv.y, (v.z * inv) * wv.z, (v.w * inv) * wv.w);
    }
}

__device__ __forceinline__ void attn_res_mix_core(
    const float *blocks,
    uint32_t m,
    const float *cur,
    const float *queries,
    uint32_t n_queries,
    uint32_t d_model,
    float eps,
    float *out0,
    float *out1,
    float *out2,
    float *copy_cur_dst,
    const float *post_norm_w0,
    const float *post_norm_w1,
    const float *post_norm_w2,
    uint32_t replicate_3,
    float *inv_rms_out
) {
    __shared__ float smem[16][5][8];
    __shared__ float inv_rms[16];
    __shared__ float scores[4][16];
    __shared__ float w_eff[4][16];

    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t n4 = d_model >> 2;
    const float4 *cur4 = (const float4 *)cur;
    if (copy_cur_dst != nullptr) {
        float4 *dst4 = (float4 *)copy_cur_dst;
        for (uint32_t i = tid; i < n4; i += 256u) {
            dst4[i] = cur4[i];
        }
    }

    uint32_t n_states = m + 1u;
    float inv_sqrt_d = rsqrtf((float)d_model);
    const float4 *q0 = (const float4 *)queries;
    const float4 *q1 = (n_queries > 1u) ? (const float4 *)(queries + (uint64_t)d_model) : q0;
    const float4 *q2 = (n_queries > 2u) ? (const float4 *)(queries + (uint64_t)2u * d_model) : q0;
    const float4 *q3 = (n_queries > 3u) ? (const float4 *)(queries + (uint64_t)3u * d_model) : q0;

    for (uint32_t s = 0u; s < n_states; s++) {
        const float4 *src4 = (const float4 *)((s < m) ? (blocks + (uint64_t)(m - 1u - s) * d_model) : cur);
        float sum_sq = 0.0f;
        float d0 = 0.0f;
        float d1 = 0.0f;
        float d2 = 0.0f;
        float d3 = 0.0f;

        for (uint32_t i = tid; i < n4; i += 256u) {
            float4 v = src4[i];
            sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
            float4 qv0 = q0[i];
            d0 = fmaf(qv0.x, v.x, fmaf(qv0.y, v.y, fmaf(qv0.z, v.z, fmaf(qv0.w, v.w, d0))));
            if (n_queries > 1u) {
                float4 qv1 = q1[i];
                d1 = fmaf(qv1.x, v.x, fmaf(qv1.y, v.y, fmaf(qv1.z, v.z, fmaf(qv1.w, v.w, d1))));
            }
            if (n_queries > 2u) {
                float4 qv2 = q2[i];
                d2 = fmaf(qv2.x, v.x, fmaf(qv2.y, v.y, fmaf(qv2.z, v.z, fmaf(qv2.w, v.w, d2))));
            }
            if (n_queries > 3u) {
                float4 qv3 = q3[i];
                d3 = fmaf(qv3.x, v.x, fmaf(qv3.y, v.y, fmaf(qv3.z, v.z, fmaf(qv3.w, v.w, d3))));
            }
        }
        sum_sq = warp_reduce_sum(sum_sq);
        d0 = warp_reduce_sum(d0);
        if (n_queries > 1u) { d1 = warp_reduce_sum(d1); }
        if (n_queries > 2u) { d2 = warp_reduce_sum(d2); }
        if (n_queries > 3u) { d3 = warp_reduce_sum(d3); }
        if (lane == 0u) {
            smem[s][0][wid] = sum_sq;
            smem[s][1][wid] = d0;
            if (n_queries > 1u) { smem[s][2][wid] = d1; }
            if (n_queries > 2u) { smem[s][3][wid] = d2; }
            if (n_queries > 3u) { smem[s][4][wid] = d3; }
        }
    }
    __syncthreads();

    if (wid == 0u) {
        for (uint32_t s = 0u; s < n_states; s++) {
            float tsq = (lane < 8u) ? smem[s][0][lane] : 0.0f;
            tsq += __shfl_xor(tsq, 4, 32);
            tsq += __shfl_xor(tsq, 2, 32);
            tsq += __shfl_xor(tsq, 1, 32);
            float inv = rsqrtf(tsq / (float)d_model + eps);

            float td0 = (lane < 8u) ? smem[s][1][lane] : 0.0f;
            td0 += __shfl_xor(td0, 4, 32);
            td0 += __shfl_xor(td0, 2, 32);
            td0 += __shfl_xor(td0, 1, 32);
            if (lane == 0u) {
                inv_rms[s] = inv;
                scores[0][s] = (td0 * inv) * inv_sqrt_d;
            }
            if (n_queries > 1u) {
                float td1 = (lane < 8u) ? smem[s][2][lane] : 0.0f;
                td1 += __shfl_xor(td1, 4, 32);
                td1 += __shfl_xor(td1, 2, 32);
                td1 += __shfl_xor(td1, 1, 32);
                if (lane == 0u) { scores[1][s] = (td1 * inv) * inv_sqrt_d; }
            }
            if (n_queries > 2u) {
                float td2 = (lane < 8u) ? smem[s][3][lane] : 0.0f;
                td2 += __shfl_xor(td2, 4, 32);
                td2 += __shfl_xor(td2, 2, 32);
                td2 += __shfl_xor(td2, 1, 32);
                if (lane == 0u) { scores[2][s] = (td2 * inv) * inv_sqrt_d; }
            }
            if (n_queries > 3u) {
                float td3 = (lane < 8u) ? smem[s][4][lane] : 0.0f;
                td3 += __shfl_xor(td3, 4, 32);
                td3 += __shfl_xor(td3, 2, 32);
                td3 += __shfl_xor(td3, 1, 32);
                if (lane == 0u) { scores[3][s] = (td3 * inv) * inv_sqrt_d; }
            }
        }
        if (lane == 0u) {
            for (uint32_t q = 0u; q < n_queries; q++) {
                float max_s = scores[q][0];
                for (uint32_t s = 1u; s < n_states; s++) {
                    if (scores[q][s] > max_s) {
                        max_s = scores[q][s];
                    }
                }
                float denom = 0.0f;
                for (uint32_t s = 0u; s < n_states; s++) {
                    float ex = expf(scores[q][s] - max_s);
                    w_eff[q][s] = ex;
                    denom += ex;
                }
                float inv_denom = 1.0f / denom;
                for (uint32_t s = 0u; s < n_states; s++) {
                    w_eff[q][s] = (w_eff[q][s] * inv_denom) * inv_rms[s];
                }
            }
        }
    }
    __syncthreads();

    if (n_queries == 1u) {
        float4 *dst4 = (float4 *)out0;
        float out_sum_sq = 0.0f;
        bool need_sq = (post_norm_w0 != nullptr) || (inv_rms_out != nullptr);
        for (uint32_t i = tid; i < n4; i += 256u) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint32_t s = 0u; s < n_states; s++) {
                const float4 *src4 = (const float4 *)((s < m) ? (blocks + (uint64_t)(m - 1u - s) * d_model) : cur);
                float4 v = src4[i];
                float w = w_eff[0][s];
                acc.x = fmaf(w, v.x, acc.x);
                acc.y = fmaf(w, v.y, acc.y);
                acc.z = fmaf(w, v.z, acc.z);
                acc.w = fmaf(w, v.w, acc.w);
            }
            dst4[i] = acc;
            if (replicate_3 != 0u) {
                dst4[i + n4] = acc;
                dst4[i + 2u * n4] = acc;
            }
            if (need_sq) {
                out_sum_sq = fmaf(acc.x, acc.x, fmaf(acc.y, acc.y, fmaf(acc.z, acc.z, fmaf(acc.w, acc.w, out_sum_sq))));
            }
        }
        if (need_sq) {
            float total_out_sq = block_reduce_sum_256(out_sum_sq, smem[0][0]);
            float out_inv = rsqrtf(total_out_sq / (float)d_model + eps);
            if (inv_rms_out != nullptr && tid == 0u) {
                inv_rms_out[0] = out_inv;
                if (replicate_3 != 0u) {
                    inv_rms_out[1] = out_inv;
                    inv_rms_out[2] = out_inv;
                }
            }
            if (post_norm_w0 != nullptr) {
                const float4 *nw4 = (const float4 *)post_norm_w0;
                for (uint32_t i = tid; i < n4; i += 256u) {
                    float4 v = dst4[i];
                    float4 nw = nw4[i];
                    dst4[i] = make_float4(
                        (v.x * out_inv) * nw.x,
                        (v.y * out_inv) * nw.y,
                        (v.z * out_inv) * nw.z,
                        (v.w * out_inv) * nw.w
                    );
                }
            }
        }
        return;
    }

    bool need_norm3 = (n_queries == 3u && post_norm_w0 != nullptr);
    bool need_sq = need_norm3 || (inv_rms_out != nullptr);
    float4 *dst0 = (float4 *)out0;
    float4 *dst1 = (out1 != nullptr) ? (float4 *)out1 : (dst0 + n4);
    float4 *dst2 = (out2 != nullptr) ? (float4 *)out2 : (dst0 + 2u * n4);
    float4 *dst3 = dst0 + 3u * n4;
    float sq0 = 0.0f;
    float sq1 = 0.0f;
    float sq2 = 0.0f;
    float sq3 = 0.0f;
    for (uint32_t i = tid; i < n4; i += 256u) {
        float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 a2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 a3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t s = 0u; s < n_states; s++) {
            const float4 *src4 = (const float4 *)((s < m) ? (blocks + (uint64_t)(m - 1u - s) * d_model) : cur);
            float4 v = src4[i];
            float w0 = w_eff[0][s];
            a0.x = fmaf(w0, v.x, a0.x); a0.y = fmaf(w0, v.y, a0.y); a0.z = fmaf(w0, v.z, a0.z); a0.w = fmaf(w0, v.w, a0.w);
            float w1 = w_eff[1][s];
            a1.x = fmaf(w1, v.x, a1.x); a1.y = fmaf(w1, v.y, a1.y); a1.z = fmaf(w1, v.z, a1.z); a1.w = fmaf(w1, v.w, a1.w);
            if (n_queries > 2u) {
                float w2 = w_eff[2][s];
                a2.x = fmaf(w2, v.x, a2.x); a2.y = fmaf(w2, v.y, a2.y); a2.z = fmaf(w2, v.z, a2.z); a2.w = fmaf(w2, v.w, a2.w);
            }
            if (n_queries > 3u) {
                float w3 = w_eff[3][s];
                a3.x = fmaf(w3, v.x, a3.x); a3.y = fmaf(w3, v.y, a3.y); a3.z = fmaf(w3, v.z, a3.z); a3.w = fmaf(w3, v.w, a3.w);
            }
        }
        dst0[i] = a0;
        dst1[i] = a1;
        if (n_queries > 2u) { dst2[i] = a2; }
        if (n_queries > 3u) { dst3[i] = a3; }
        if (need_sq) {
            sq0 = fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a0.z, a0.z, fmaf(a0.w, a0.w, sq0))));
            sq1 = fmaf(a1.x, a1.x, fmaf(a1.y, a1.y, fmaf(a1.z, a1.z, fmaf(a1.w, a1.w, sq1))));
            if (n_queries > 2u) {
                sq2 = fmaf(a2.x, a2.x, fmaf(a2.y, a2.y, fmaf(a2.z, a2.z, fmaf(a2.w, a2.w, sq2))));
            }
            if (n_queries > 3u) {
                sq3 = fmaf(a3.x, a3.x, fmaf(a3.y, a3.y, fmaf(a3.z, a3.z, fmaf(a3.w, a3.w, sq3))));
            }
        }
    }
    if (need_sq) {
        float i0 = rsqrtf(block_reduce_sum_256(sq0, smem[0][0]) / (float)d_model + eps);
        float i1 = rsqrtf(block_reduce_sum_256(sq1, smem[0][0]) / (float)d_model + eps);
        float i2 = (n_queries > 2u) ? rsqrtf(block_reduce_sum_256(sq2, smem[0][0]) / (float)d_model + eps) : 0.0f;
        float i3 = (n_queries > 3u) ? rsqrtf(block_reduce_sum_256(sq3, smem[0][0]) / (float)d_model + eps) : 0.0f;
        if (inv_rms_out != nullptr && tid == 0u) {
            inv_rms_out[0] = i0;
            inv_rms_out[1] = i1;
            if (n_queries > 2u) { inv_rms_out[2] = i2; }
            if (n_queries > 3u) { inv_rms_out[3] = i3; }
        }
        if (need_norm3) {
            const float4 *nw0 = (const float4 *)post_norm_w0;
            const float4 *nw1 = (const float4 *)post_norm_w1;
            const float4 *nw2 = (const float4 *)post_norm_w2;
            for (uint32_t i = tid; i < n4; i += 256u) {
                float4 v0 = dst0[i], w0 = nw0[i];
                dst0[i] = make_float4((v0.x * i0) * w0.x, (v0.y * i0) * w0.y, (v0.z * i0) * w0.z, (v0.w * i0) * w0.w);
                float4 v1 = dst1[i], w1 = nw1[i];
                dst1[i] = make_float4((v1.x * i1) * w1.x, (v1.y * i1) * w1.y, (v1.z * i1) * w1.z, (v1.w * i1) * w1.w);
                float4 v2 = dst2[i], w2 = nw2[i];
                dst2[i] = make_float4((v2.x * i2) * w2.x, (v2.y * i2) * w2.y, (v2.z * i2) * w2.z, (v2.w * i2) * w2.w);
            }
        }
    }
}

extern "C" __global__ void attn_res_mix_f32(
    const float *blocks,
    uint32_t m,
    const float *cur,
    const float *queries,
    uint32_t n_queries,
    uint32_t d_model,
    float eps,
    float *out0,
    float *out1,
    float *out2,
    float *copy_cur_dst,
    const float *post_norm_w0,
    const float *post_norm_w1,
    const float *post_norm_w2,
    uint32_t replicate_3,
    float *inv_rms_out
) {
    attn_res_mix_core(
        blocks, m, cur, queries, n_queries, d_model, eps,
        out0, out1, out2, copy_cur_dst, post_norm_w0, post_norm_w1, post_norm_w2, replicate_3, inv_rms_out
    );
}

extern "C" __global__ void attn_res_mix_pair_f32(
    const float *blocks0,
    uint32_t m0,
    const float *cur0,
    const float *queries0,
    uint32_t n_queries0,
    float *out0,
    float *inv_rms_out0,
    const float *blocks1,
    uint32_t m1,
    const float *cur1,
    const float *queries1,
    uint32_t n_queries1,
    float *out1,
    float *inv_rms_out1,
    float *copy_cur_dst1,
    uint32_t replicate_3_1,
    uint32_t d_model,
    float eps
) {
    if (blockIdx.x == 0u) {
        attn_res_mix_core(
            blocks0, m0, cur0, queries0, n_queries0, d_model, eps,
            out0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0u, inv_rms_out0
        );
    } else {
        attn_res_mix_core(
            blocks1, m1, cur1, queries1, n_queries1, d_model, eps,
            out1, nullptr, nullptr, copy_cur_dst1, nullptr, nullptr, nullptr, replicate_3_1, inv_rms_out1
        );
    }
}

struct AttnResMix128Smem {
    float smem[16][5][4];
    float inv_rms[16];
    float scores[4][16];
    float w_eff[4][16];
};

__device__ __forceinline__ void attn_res_mix_128_core(
    AttnResMix128Smem &st,
    const float *blocks,
    uint32_t m,
    const float *cur,
    const float *queries,
    uint32_t n_queries,
    uint32_t d_model,
    float eps,
    float *out0,
    float *out1,
    float *out2,
    float *copy_cur_dst,
    const float *post_norm_w0,
    const float *post_norm_w1,
    const float *post_norm_w2,
    uint32_t replicate_3,
    float *inv_rms_out
) {
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t n4 = d_model >> 2;
    const float4 *cur4 = (const float4 *)cur;
    if (copy_cur_dst != nullptr) {
        float4 *dst4 = (float4 *)copy_cur_dst;
        for (uint32_t i = tid; i < n4; i += 128u) {
            dst4[i] = cur4[i];
        }
    }

    uint32_t n_states = m + 1u;
    float inv_sqrt_d = rsqrtf((float)d_model);
    const float4 *q0 = (const float4 *)queries;
    const float4 *q1 = (n_queries > 1u) ? (const float4 *)(queries + (uint64_t)d_model) : q0;
    const float4 *q2 = (n_queries > 2u) ? (const float4 *)(queries + (uint64_t)2u * d_model) : q0;
    const float4 *q3 = (n_queries > 3u) ? (const float4 *)(queries + (uint64_t)3u * d_model) : q0;

    for (uint32_t s = 0u; s < n_states; s++) {
        const float4 *src4 = (const float4 *)((s < m) ? (blocks + (uint64_t)(m - 1u - s) * d_model) : cur);
        float sum_sq = 0.0f;
        float d0 = 0.0f;
        float d1 = 0.0f;
        float d2 = 0.0f;
        float d3 = 0.0f;
        for (uint32_t i = tid; i < n4; i += 128u) {
            float4 v = src4[i];
            sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
            float4 qv0 = q0[i];
            d0 = fmaf(qv0.x, v.x, fmaf(qv0.y, v.y, fmaf(qv0.z, v.z, fmaf(qv0.w, v.w, d0))));
            if (n_queries > 1u) {
                float4 qv1 = q1[i];
                d1 = fmaf(qv1.x, v.x, fmaf(qv1.y, v.y, fmaf(qv1.z, v.z, fmaf(qv1.w, v.w, d1))));
            }
            if (n_queries > 2u) {
                float4 qv2 = q2[i];
                d2 = fmaf(qv2.x, v.x, fmaf(qv2.y, v.y, fmaf(qv2.z, v.z, fmaf(qv2.w, v.w, d2))));
            }
            if (n_queries > 3u) {
                float4 qv3 = q3[i];
                d3 = fmaf(qv3.x, v.x, fmaf(qv3.y, v.y, fmaf(qv3.z, v.z, fmaf(qv3.w, v.w, d3))));
            }
        }
        sum_sq = warp_reduce_sum(sum_sq);
        d0 = warp_reduce_sum(d0);
        if (n_queries > 1u) { d1 = warp_reduce_sum(d1); }
        if (n_queries > 2u) { d2 = warp_reduce_sum(d2); }
        if (n_queries > 3u) { d3 = warp_reduce_sum(d3); }
        if (lane == 0u) {
            st.smem[s][0][wid] = sum_sq;
            st.smem[s][1][wid] = d0;
            if (n_queries > 1u) { st.smem[s][2][wid] = d1; }
            if (n_queries > 2u) { st.smem[s][3][wid] = d2; }
            if (n_queries > 3u) { st.smem[s][4][wid] = d3; }
        }
    }
    __syncthreads();

    if (wid == 0u) {
        for (uint32_t s = 0u; s < n_states; s++) {
            float tsq = (lane < 4u) ? st.smem[s][0][lane] : 0.0f;
            tsq += __shfl_xor(tsq, 2, 32);
            tsq += __shfl_xor(tsq, 1, 32);
            float inv = rsqrtf(tsq / (float)d_model + eps);
            float td0 = (lane < 4u) ? st.smem[s][1][lane] : 0.0f;
            td0 += __shfl_xor(td0, 2, 32);
            td0 += __shfl_xor(td0, 1, 32);
            if (lane == 0u) {
                st.inv_rms[s] = inv;
                st.scores[0][s] = (td0 * inv) * inv_sqrt_d;
            }
            if (n_queries > 1u) {
                float td1 = (lane < 4u) ? st.smem[s][2][lane] : 0.0f;
                td1 += __shfl_xor(td1, 2, 32);
                td1 += __shfl_xor(td1, 1, 32);
                if (lane == 0u) { st.scores[1][s] = (td1 * inv) * inv_sqrt_d; }
            }
            if (n_queries > 2u) {
                float td2 = (lane < 4u) ? st.smem[s][3][lane] : 0.0f;
                td2 += __shfl_xor(td2, 2, 32);
                td2 += __shfl_xor(td2, 1, 32);
                if (lane == 0u) { st.scores[2][s] = (td2 * inv) * inv_sqrt_d; }
            }
            if (n_queries > 3u) {
                float td3 = (lane < 4u) ? st.smem[s][4][lane] : 0.0f;
                td3 += __shfl_xor(td3, 2, 32);
                td3 += __shfl_xor(td3, 1, 32);
                if (lane == 0u) { st.scores[3][s] = (td3 * inv) * inv_sqrt_d; }
            }
        }
        if (lane == 0u) {
            for (uint32_t q = 0u; q < n_queries; q++) {
                float max_s = st.scores[q][0];
                for (uint32_t s = 1u; s < n_states; s++) {
                    if (st.scores[q][s] > max_s) {
                        max_s = st.scores[q][s];
                    }
                }
                float denom = 0.0f;
                for (uint32_t s = 0u; s < n_states; s++) {
                    float ex = expf(st.scores[q][s] - max_s);
                    st.w_eff[q][s] = ex;
                    denom += ex;
                }
                float inv_denom = 1.0f / denom;
                for (uint32_t s = 0u; s < n_states; s++) {
                    st.w_eff[q][s] = (st.w_eff[q][s] * inv_denom) * st.inv_rms[s];
                }
            }
        }
    }
    __syncthreads();

    if (n_queries == 1u) {
        float4 *dst4 = (float4 *)out0;
        float out_sum_sq = 0.0f;
        bool need_sq = (post_norm_w0 != nullptr) || (inv_rms_out != nullptr);
        for (uint32_t i = tid; i < n4; i += 128u) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint32_t s = 0u; s < n_states; s++) {
                const float4 *src4 = (const float4 *)((s < m) ? (blocks + (uint64_t)(m - 1u - s) * d_model) : cur);
                float4 v = src4[i];
                float w = st.w_eff[0][s];
                acc.x = fmaf(w, v.x, acc.x);
                acc.y = fmaf(w, v.y, acc.y);
                acc.z = fmaf(w, v.z, acc.z);
                acc.w = fmaf(w, v.w, acc.w);
            }
            dst4[i] = acc;
            if (replicate_3 != 0u) {
                dst4[i + n4] = acc;
                dst4[i + 2u * n4] = acc;
            }
            if (need_sq) {
                out_sum_sq = fmaf(acc.x, acc.x, fmaf(acc.y, acc.y, fmaf(acc.z, acc.z, fmaf(acc.w, acc.w, out_sum_sq))));
            }
        }
        if (need_sq) {
            float total_out_sq = block_reduce_sum_128(out_sum_sq, st.smem[0][0]);
            float out_inv = rsqrtf(total_out_sq / (float)d_model + eps);
            if (inv_rms_out != nullptr && tid == 0u) {
                inv_rms_out[0] = out_inv;
                if (replicate_3 != 0u) {
                    inv_rms_out[1] = out_inv;
                    inv_rms_out[2] = out_inv;
                }
            }
            if (post_norm_w0 != nullptr) {
                const float4 *nw4 = (const float4 *)post_norm_w0;
                for (uint32_t i = tid; i < n4; i += 128u) {
                    float4 v = dst4[i];
                    float4 nw = nw4[i];
                    dst4[i] = make_float4(
                        (v.x * out_inv) * nw.x,
                        (v.y * out_inv) * nw.y,
                        (v.z * out_inv) * nw.z,
                        (v.w * out_inv) * nw.w
                    );
                }
            }
        }
        return;
    }

    bool need_norm3 = (n_queries == 3u && post_norm_w0 != nullptr);
    bool need_sq = need_norm3 || (inv_rms_out != nullptr);
    #pragma unroll 1
    for (uint32_t q = 0u; q < n_queries; q++) {
        float4 *dst_q = (q == 0u) ? (float4 *)out0
            : ((q == 1u) ? ((out1 != nullptr) ? (float4 *)out1 : ((float4 *)out0 + n4))
            : ((q == 2u) ? ((out2 != nullptr) ? (float4 *)out2 : ((float4 *)out0 + 2u * n4))
            : ((float4 *)out0 + 3u * n4)));
        float sq_q = 0.0f;
        for (uint32_t i = tid; i < n4; i += 128u) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint32_t s = 0u; s < n_states; s++) {
                const float4 *src4 = (const float4 *)((s < m) ? (blocks + (uint64_t)(m - 1u - s) * d_model) : cur);
                float4 v = src4[i];
                float w = st.w_eff[q][s];
                acc.x = fmaf(w, v.x, acc.x);
                acc.y = fmaf(w, v.y, acc.y);
                acc.z = fmaf(w, v.z, acc.z);
                acc.w = fmaf(w, v.w, acc.w);
            }
            dst_q[i] = acc;
            if (need_sq) {
                sq_q = fmaf(acc.x, acc.x, fmaf(acc.y, acc.y, fmaf(acc.z, acc.z, fmaf(acc.w, acc.w, sq_q))));
            }
        }
        if (need_sq) {
            float tsq = block_reduce_sum_128(sq_q, st.smem[0][0]);
            float inv = rsqrtf(tsq / (float)d_model + eps);
            if (inv_rms_out != nullptr && tid == 0u) {
                inv_rms_out[q] = inv;
            }
            if (need_norm3) {
                const float4 *nw_q = (const float4 *)((q == 0u) ? post_norm_w0 : ((q == 1u) ? post_norm_w1 : post_norm_w2));
                for (uint32_t i = tid; i < n4; i += 128u) {
                    float4 v = dst_q[i];
                    float4 nw = nw_q[i];
                    dst_q[i] = make_float4((v.x * inv) * nw.x, (v.y * inv) * nw.y, (v.z * inv) * nw.z, (v.w * inv) * nw.w);
                }
            }
        }
    }
}

struct AttnResMix128Q1Smem {
    float smem[16][2][4];
    float inv_rms[16];
    float scores[16];
    float w_eff[16];
};

__device__ __forceinline__ void attn_res_mix_128_q1_core(
    AttnResMix128Q1Smem &st,
    const float *blocks,
    uint32_t m,
    const float *cur,
    const float *query,
    uint32_t d_model,
    float eps,
    float *out,
    float *copy_cur_dst,
    const float *post_norm_w,
    float *inv_rms_out
) {
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t n4 = d_model >> 2;
    const float4 *cur4 = (const float4 *)cur;
    if (copy_cur_dst != nullptr) {
        float4 *dst4 = (float4 *)copy_cur_dst;
        for (uint32_t i = tid; i < n4; i += 128u) {
            dst4[i] = cur4[i];
        }
    }

    uint32_t n_states = m + 1u;
    float inv_sqrt_d = rsqrtf((float)d_model);
    const float4 *q0 = (const float4 *)query;

    for (uint32_t s = 0u; s < n_states; s++) {
        const float4 *src4 = (const float4 *)((s < m) ? (blocks + (uint64_t)(m - 1u - s) * d_model) : cur);
        float sum_sq = 0.0f;
        float d0 = 0.0f;
        for (uint32_t i = tid; i < n4; i += 128u) {
            float4 v = src4[i];
            float4 qv = q0[i];
            sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
            d0 = fmaf(qv.x, v.x, fmaf(qv.y, v.y, fmaf(qv.z, v.z, fmaf(qv.w, v.w, d0))));
        }
        sum_sq = warp_reduce_sum(sum_sq);
        d0 = warp_reduce_sum(d0);
        if (lane == 0u) {
            st.smem[s][0][wid] = sum_sq;
            st.smem[s][1][wid] = d0;
        }
    }
    __syncthreads();

    if (wid == 0u) {
        for (uint32_t s = 0u; s < n_states; s++) {
            float tsq = (lane < 4u) ? st.smem[s][0][lane] : 0.0f;
            tsq += __shfl_xor(tsq, 2, 32);
            tsq += __shfl_xor(tsq, 1, 32);
            float inv = rsqrtf(tsq / (float)d_model + eps);
            float td0 = (lane < 4u) ? st.smem[s][1][lane] : 0.0f;
            td0 += __shfl_xor(td0, 2, 32);
            td0 += __shfl_xor(td0, 1, 32);
            if (lane == 0u) {
                st.inv_rms[s] = inv;
                st.scores[s] = (td0 * inv) * inv_sqrt_d;
            }
        }
        if (lane == 0u) {
            float max_s = st.scores[0];
            for (uint32_t s = 1u; s < n_states; s++) {
                if (st.scores[s] > max_s) {
                    max_s = st.scores[s];
                }
            }
            float denom = 0.0f;
            for (uint32_t s = 0u; s < n_states; s++) {
                float ex = expf(st.scores[s] - max_s);
                st.w_eff[s] = ex;
                denom += ex;
            }
            float inv_denom = 1.0f / denom;
            for (uint32_t s = 0u; s < n_states; s++) {
                st.w_eff[s] = (st.w_eff[s] * inv_denom) * st.inv_rms[s];
            }
        }
    }
    __syncthreads();

    float4 *dst4 = (float4 *)out;
    float out_sum_sq = 0.0f;
    bool need_sq = (post_norm_w != nullptr) || (inv_rms_out != nullptr);
    for (uint32_t i = tid; i < n4; i += 128u) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t s = 0u; s < n_states; s++) {
            const float4 *src4 = (const float4 *)((s < m) ? (blocks + (uint64_t)(m - 1u - s) * d_model) : cur);
            float4 v = src4[i];
            float w = st.w_eff[s];
            acc.x = fmaf(w, v.x, acc.x);
            acc.y = fmaf(w, v.y, acc.y);
            acc.z = fmaf(w, v.z, acc.z);
            acc.w = fmaf(w, v.w, acc.w);
        }
        dst4[i] = acc;
        if (need_sq) {
            out_sum_sq = fmaf(acc.x, acc.x, fmaf(acc.y, acc.y, fmaf(acc.z, acc.z, fmaf(acc.w, acc.w, out_sum_sq))));
        }
    }
    if (need_sq) {
        float total_out_sq = block_reduce_sum_128(out_sum_sq, st.smem[0][0]);
        float out_inv = rsqrtf(total_out_sq / (float)d_model + eps);
        if (inv_rms_out != nullptr && tid == 0u) {
            inv_rms_out[0] = out_inv;
        }
        if (post_norm_w != nullptr) {
            const float4 *nw4 = (const float4 *)post_norm_w;
            for (uint32_t i = tid; i < n4; i += 128u) {
                float4 v = dst4[i];
                float4 nw = nw4[i];
                dst4[i] = make_float4(
                    (v.x * out_inv) * nw.x,
                    (v.y * out_inv) * nw.y,
                    (v.z * out_inv) * nw.z,
                    (v.w * out_inv) * nw.w
                );
            }
        }
    }
}

template<bool BF16_W>
__device__ __forceinline__ float4 load_w4(const void *base, uint64_t off4) {
    if (BF16_W) {
        uint2 p = ((const uint2 *)base)[off4];
        return make_float4(
            bf16_to_f32((uint16_t)(p.x & 0xFFFFu)),
            bf16_to_f32((uint16_t)(p.x >> 16)),
            bf16_to_f32((uint16_t)(p.y & 0xFFFFu)),
            bf16_to_f32((uint16_t)(p.y >> 16))
        );
    }
    return ((const float4 *)base)[off4];
}

template<bool BF16_W>
__device__ __forceinline__ void loop_ctrl_down_fused_3_impl(
    const float *cur3,
    const float *msg3,
    const float *inv_cur,
    const float *inv_msg,
    const void *w0,
    const void *w1,
    const void *w2,
    uint32_t d_model,
    uint32_t gate_rank,
    float *h3
) {
    uint32_t c = blockIdx.y;
    uint32_t row = blockIdx.x * 2u + (threadIdx.x >> 5);
    uint32_t lane = threadIdx.x & 31u;
    if (row >= gate_rank) {
        return;
    }
    uint32_t n4 = d_model >> 2;
    const float4 *c4 = (const float4 *)(cur3 + (uint64_t)c * d_model);
    const float4 *m4 = (const float4 *)(msg3 + (uint64_t)c * d_model);
    const void *w = (c == 0u) ? w0 : ((c == 1u) ? w1 : w2);
    uint64_t row_off4 = (uint64_t)row * (2u * n4);

    float ac0 = 0.0f;
    float ac1 = 0.0f;
    if (BF16_W) {
        const uint4 *wc8 = ((const uint4 *)w) + (row_off4 >> 1);
        const uint4 *wm8 = wc8 + (n4 >> 1);
        uint32_t n8 = n4 >> 1;
        for (uint32_t i = lane; i < n8; i += 32u) {
            uint4 wcp = wc8[i];
            uint4 wmp = wm8[i];
            float4 c0 = c4[i * 2u];
            float4 c1 = c4[i * 2u + 1u];
            float4 m0 = m4[i * 2u];
            float4 m1 = m4[i * 2u + 1u];
            ac0 = fmaf(bf16_to_f32((uint16_t)(wcp.x & 0xFFFFu)), c0.x, ac0);
            ac0 = fmaf(bf16_to_f32((uint16_t)(wcp.x >> 16)), c0.y, ac0);
            ac0 = fmaf(bf16_to_f32((uint16_t)(wcp.y & 0xFFFFu)), c0.z, ac0);
            ac0 = fmaf(bf16_to_f32((uint16_t)(wcp.y >> 16)), c0.w, ac0);
            ac0 = fmaf(bf16_to_f32((uint16_t)(wcp.z & 0xFFFFu)), c1.x, ac0);
            ac0 = fmaf(bf16_to_f32((uint16_t)(wcp.z >> 16)), c1.y, ac0);
            ac0 = fmaf(bf16_to_f32((uint16_t)(wcp.w & 0xFFFFu)), c1.z, ac0);
            ac0 = fmaf(bf16_to_f32((uint16_t)(wcp.w >> 16)), c1.w, ac0);
            ac1 = fmaf(bf16_to_f32((uint16_t)(wmp.x & 0xFFFFu)), m0.x, ac1);
            ac1 = fmaf(bf16_to_f32((uint16_t)(wmp.x >> 16)), m0.y, ac1);
            ac1 = fmaf(bf16_to_f32((uint16_t)(wmp.y & 0xFFFFu)), m0.z, ac1);
            ac1 = fmaf(bf16_to_f32((uint16_t)(wmp.y >> 16)), m0.w, ac1);
            ac1 = fmaf(bf16_to_f32((uint16_t)(wmp.z & 0xFFFFu)), m1.x, ac1);
            ac1 = fmaf(bf16_to_f32((uint16_t)(wmp.z >> 16)), m1.y, ac1);
            ac1 = fmaf(bf16_to_f32((uint16_t)(wmp.w & 0xFFFFu)), m1.z, ac1);
            ac1 = fmaf(bf16_to_f32((uint16_t)(wmp.w >> 16)), m1.w, ac1);
        }
    } else {
        const float4 *wc4 = ((const float4 *)w) + row_off4;
        const float4 *wm4 = wc4 + n4;
        for (uint32_t i = lane; i < n4; i += 32u) {
            float4 cv = c4[i];
            float4 mv = m4[i];
            float4 wcv = wc4[i];
            float4 wmv = wm4[i];
            ac0 = fmaf(wcv.x, cv.x, fmaf(wcv.y, cv.y, fmaf(wcv.z, cv.z, fmaf(wcv.w, cv.w, ac0))));
            ac1 = fmaf(wmv.x, mv.x, fmaf(wmv.y, mv.y, fmaf(wmv.z, mv.z, fmaf(wmv.w, mv.w, ac1))));
        }
    }
    ac0 = warp_reduce_sum(ac0);
    ac1 = warp_reduce_sum(ac1);
    if (lane == 0u) {
        h3[(uint64_t)c * gate_rank + row] = ac0 * inv_cur[c] + ac1 * inv_msg[c];
    }
}

extern "C" __global__ void loop_ctrl_down_fused_3_f32(
    const float *cur3, const float *msg3, const float *inv_cur, const float *inv_msg,
    const float *w0, const float *w1, const float *w2,
    uint32_t d_model, uint32_t gate_rank, float eps, float *h3
) {
    (void)eps;
    loop_ctrl_down_fused_3_impl<false>(cur3, msg3, inv_cur, inv_msg, w0, w1, w2, d_model, gate_rank, h3);
}

extern "C" __global__ void loop_ctrl_down_fused_3_bf16(
    const float *cur3, const float *msg3, const float *inv_cur, const float *inv_msg,
    const uint16_t *w0, const uint16_t *w1, const uint16_t *w2,
    uint32_t d_model, uint32_t gate_rank, float eps, float *h3
) {
    (void)eps;
    loop_ctrl_down_fused_3_impl<true>(cur3, msg3, inv_cur, inv_msg, w0, w1, w2, d_model, gate_rank, h3);
}

template<bool BF16_W>
__device__ __forceinline__ void loop_ctrl_down_fused_1_impl(
    const float *cur,
    const float *msg,
    const float *inv_cur,
    const float *inv_msg,
    const void *w,
    uint32_t d_model,
    uint32_t gate_rank,
    float *h
) {
    __shared__ float s_p[2][2][2];
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t sub_r = wid >> 1;
    uint32_t sub_w = wid & 1u;
    uint32_t row = blockIdx.x * 2u + sub_r;
    if (row >= gate_rank) {
        return;
    }
    uint32_t n4 = d_model >> 2;
    const float4 *c4 = (const float4 *)cur;
    const float4 *m4 = (const float4 *)msg;
    uint64_t row_off4 = (uint64_t)row * (2u * n4);

    float ac0 = 0.0f;
    float ac1 = 0.0f;
    if (BF16_W) {
        const uint4 *wc8 = ((const uint4 *)w) + (row_off4 >> 1);
        const uint4 *wm8 = wc8 + (n4 >> 1);
        uint32_t n8 = n4 >> 1;
        for (uint32_t i = sub_w * 32u + lane; i < n8; i += 64u) {
            uint4 wcp = wc8[i];
            uint4 wmp = wm8[i];
            float4 c0 = c4[i * 2u];
            float4 c1 = c4[i * 2u + 1u];
            float4 m0 = m4[i * 2u];
            float4 m1 = m4[i * 2u + 1u];
            ac0 = fmaf(bf16_to_f32((uint16_t)(wcp.x & 0xFFFFu)), c0.x, ac0);
            ac0 = fmaf(bf16_to_f32((uint16_t)(wcp.x >> 16)), c0.y, ac0);
            ac0 = fmaf(bf16_to_f32((uint16_t)(wcp.y & 0xFFFFu)), c0.z, ac0);
            ac0 = fmaf(bf16_to_f32((uint16_t)(wcp.y >> 16)), c0.w, ac0);
            ac0 = fmaf(bf16_to_f32((uint16_t)(wcp.z & 0xFFFFu)), c1.x, ac0);
            ac0 = fmaf(bf16_to_f32((uint16_t)(wcp.z >> 16)), c1.y, ac0);
            ac0 = fmaf(bf16_to_f32((uint16_t)(wcp.w & 0xFFFFu)), c1.z, ac0);
            ac0 = fmaf(bf16_to_f32((uint16_t)(wcp.w >> 16)), c1.w, ac0);
            ac1 = fmaf(bf16_to_f32((uint16_t)(wmp.x & 0xFFFFu)), m0.x, ac1);
            ac1 = fmaf(bf16_to_f32((uint16_t)(wmp.x >> 16)), m0.y, ac1);
            ac1 = fmaf(bf16_to_f32((uint16_t)(wmp.y & 0xFFFFu)), m0.z, ac1);
            ac1 = fmaf(bf16_to_f32((uint16_t)(wmp.y >> 16)), m0.w, ac1);
            ac1 = fmaf(bf16_to_f32((uint16_t)(wmp.z & 0xFFFFu)), m1.x, ac1);
            ac1 = fmaf(bf16_to_f32((uint16_t)(wmp.z >> 16)), m1.y, ac1);
            ac1 = fmaf(bf16_to_f32((uint16_t)(wmp.w & 0xFFFFu)), m1.z, ac1);
            ac1 = fmaf(bf16_to_f32((uint16_t)(wmp.w >> 16)), m1.w, ac1);
        }
    } else {
        const float4 *wc4 = ((const float4 *)w) + row_off4;
        const float4 *wm4 = wc4 + n4;
        for (uint32_t i = sub_w * 32u + lane; i < n4; i += 64u) {
            float4 cv = c4[i];
            float4 mv = m4[i];
            float4 wcv = wc4[i];
            float4 wmv = wm4[i];
            ac0 = fmaf(wcv.x, cv.x, fmaf(wcv.y, cv.y, fmaf(wcv.z, cv.z, fmaf(wcv.w, cv.w, ac0))));
            ac1 = fmaf(wmv.x, mv.x, fmaf(wmv.y, mv.y, fmaf(wmv.z, mv.z, fmaf(wmv.w, mv.w, ac1))));
        }
    }
    ac0 = warp_reduce_sum(ac0);
    ac1 = warp_reduce_sum(ac1);
    if (lane == 0u) {
        s_p[sub_r][0][sub_w] = ac0;
        s_p[sub_r][1][sub_w] = ac1;
    }
    __syncthreads();
    if (sub_w == 0u && lane == 0u) {
        float t0 = s_p[sub_r][0][0] + s_p[sub_r][0][1];
        float t1 = s_p[sub_r][1][0] + s_p[sub_r][1][1];
        h[row] = t0 * inv_cur[0] + t1 * inv_msg[0];
    }
}

extern "C" __global__ void loop_ctrl_down_fused_1_f32(
    const float *cur, const float *msg, const float *inv_cur, const float *inv_msg,
    const float *w, uint32_t d_model, uint32_t gate_rank, float eps, float *h
) {
    (void)eps;
    loop_ctrl_down_fused_1_impl<false>(cur, msg, inv_cur, inv_msg, w, d_model, gate_rank, h);
}

extern "C" __global__ void loop_ctrl_down_fused_1_bf16(
    const float *cur, const float *msg, const float *inv_cur, const float *inv_msg,
    const uint16_t *w, uint32_t d_model, uint32_t gate_rank, float eps, float *h
) {
    (void)eps;
    loop_ctrl_down_fused_1_impl<true>(cur, msg, inv_cur, inv_msg, w, d_model, gate_rank, h);
}

template<bool BF16_W>
__device__ __forceinline__ void loop_ctrl_apply_3_impl(
    float *cur3,
    const float *msg3,
    const void *wg0,
    const void *wg1,
    const void *wg2,
    const void *wf0,
    const void *wf1,
    const void *wf2,
    const float *h3,
    const float *nw0,
    const float *nw1,
    const float *nw2,
    float *out0,
    float *out1,
    float *out2,
    uint32_t *norm_sync,
    uint32_t gate_rank,
    uint32_t d_model,
    float eps
) {
    __shared__ float s_sq[8];
    __shared__ uint32_t s_last;
    __shared__ float s_inv;

    uint32_t c = blockIdx.y;
    uint32_t tid = threadIdx.x;
    uint32_t hw = tid >> 4;
    uint32_t lane16 = tid & 15u;
    const void *w_gain = (c == 0u) ? wg0 : ((c == 1u) ? wg1 : wg2);
    const void *w_forget = (c == 0u) ? wf0 : ((c == 1u) ? wf1 : wf2);
    float *cur = cur3 + (uint64_t)c * d_model;
    const float *msg = msg3 + (uint64_t)c * d_model;
    const float4 *h4 = (const float4 *)(h3 + (uint64_t)c * gate_rank);
    uint32_t n4 = gate_rank >> 2;
    uint32_t step = gridDim.x * 8u;
    float my_sq = 0.0f;

    if (n4 == 16u) {
        float4 hv = h4[lane16];
        for (uint32_t row = blockIdx.x * 8u + hw; row < d_model; row += step) {
            uint64_t off4 = (uint64_t)row * 16ull + lane16;
            float4 gv = load_w4<BF16_W>(w_gain, off4);
            float4 fv = load_w4<BF16_W>(w_forget, off4);
            float g = fmaf(gv.x, hv.x, fmaf(gv.y, hv.y, fmaf(gv.z, hv.z, gv.w * hv.w)));
            float f = fmaf(fv.x, hv.x, fmaf(fv.y, hv.y, fmaf(fv.z, hv.z, fv.w * hv.w)));
            g = halfwarp_reduce_sum(g);
            f = halfwarp_reduce_sum(f);
            if (lane16 == 0u) {
                float cv = cur[row];
                float nv = (cv - tanhf(f) * cv) + tanhf(g) * msg[row];
                cur[row] = nv;
                my_sq = fmaf(nv, nv, my_sq);
            }
        }
    } else {
        for (uint32_t row = blockIdx.x * 8u + hw; row < d_model; row += step) {
            uint64_t roff4 = (uint64_t)row * n4;
            float g = 0.0f;
            float f = 0.0f;
            for (uint32_t i = lane16; i < n4; i += 16u) {
                float4 hv = h4[i];
                float4 gv = load_w4<BF16_W>(w_gain, roff4 + i);
                float4 fv = load_w4<BF16_W>(w_forget, roff4 + i);
                g = fmaf(gv.x, hv.x, fmaf(gv.y, hv.y, fmaf(gv.z, hv.z, fmaf(gv.w, hv.w, g))));
                f = fmaf(fv.x, hv.x, fmaf(fv.y, hv.y, fmaf(fv.z, hv.z, fmaf(fv.w, hv.w, f))));
            }
            g = halfwarp_reduce_sum(g);
            f = halfwarp_reduce_sum(f);
            if (lane16 == 0u) {
                float cv = cur[row];
                float nv = (cv - tanhf(f) * cv) + tanhf(g) * msg[row];
                cur[row] = nv;
                my_sq = fmaf(nv, nv, my_sq);
            }
        }
    }
    if (lane16 == 0u) {
        s_sq[hw] = my_sq;
    }
    __threadfence();
    __syncthreads();

    float *partial_sq = (float *)(norm_sync + 4u);
    if (tid == 0u) {
        float bsq = s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3] + s_sq[4] + s_sq[5] + s_sq[6] + s_sq[7];
        __hip_atomic_store(&partial_sq[c * 64u + blockIdx.x], bsq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        uint32_t done = __hip_atomic_fetch_add(&norm_sync[c], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_last = (done + 1u == gridDim.x) ? 1u : 0u;
    }
    __syncthreads();

    if (s_last == 0u) {
        return;
    }
    __threadfence();
    if (tid < 32u) {
        float v = (tid < gridDim.x) ? __hip_atomic_load(&partial_sq[c * 64u + tid], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) : 0.0f;
        if (tid + 32u < gridDim.x) {
            v += __hip_atomic_load(&partial_sq[c * 64u + tid + 32u], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        v = warp_reduce_sum(v);
        if (tid == 0u) {
            s_inv = rsqrtf(v / (float)d_model + eps);
            __hip_atomic_store(&norm_sync[c], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __syncthreads();

    float inv = s_inv;
    const float4 *cur4 = (const float4 *)cur;
    const float4 *nw4 = (const float4 *)((c == 0u) ? nw0 : ((c == 1u) ? nw1 : nw2));
    float4 *o4 = (float4 *)((c == 0u) ? out0 : ((c == 1u) ? out1 : out2));
    uint32_t dn4 = d_model >> 2;
    for (uint32_t i = tid; i < dn4; i += 128u) {
        float4 v = cur4[i];
        float4 w = nw4[i];
        o4[i] = make_float4((v.x * inv) * w.x, (v.y * inv) * w.y, (v.z * inv) * w.z, (v.w * inv) * w.w);
    }
}

extern "C" __global__ void loop_ctrl_apply_3_f32(
    float *cur3, const float *msg3,
    const float *wg0, const float *wg1, const float *wg2,
    const float *wf0, const float *wf1, const float *wf2,
    const float *h3, const float *nw0, const float *nw1, const float *nw2,
    float *out0, float *out1, float *out2, uint32_t *norm_sync,
    uint32_t gate_rank, uint32_t d_model, float eps
) {
    loop_ctrl_apply_3_impl<false>(cur3, msg3, wg0, wg1, wg2, wf0, wf1, wf2, h3, nw0, nw1, nw2, out0, out1, out2, norm_sync, gate_rank, d_model, eps);
}

extern "C" __global__ void loop_ctrl_apply_3_bf16(
    float *cur3, const float *msg3,
    const uint16_t *wg0, const uint16_t *wg1, const uint16_t *wg2,
    const uint16_t *wf0, const uint16_t *wf1, const uint16_t *wf2,
    const float *h3, const float *nw0, const float *nw1, const float *nw2,
    float *out0, float *out1, float *out2, uint32_t *norm_sync,
    uint32_t gate_rank, uint32_t d_model, float eps
) {
    loop_ctrl_apply_3_impl<true>(cur3, msg3, wg0, wg1, wg2, wf0, wf1, wf2, h3, nw0, nw1, nw2, out0, out1, out2, norm_sync, gate_rank, d_model, eps);
}

template<bool BF16_W>
__device__ __forceinline__ void loop_ctrl_apply_1_impl(
    float *cur,
    const float *msg,
    const void *w_gain,
    const void *w_forget,
    const float *h,
    const float *norm_w,
    float *norm_out,
    uint32_t *norm_sync,
    uint32_t gate_rank,
    uint32_t d_model,
    float eps
) {
    __shared__ float s_sq[8];
    __shared__ uint32_t s_last;
    __shared__ float s_inv;

    uint32_t tid = threadIdx.x;
    uint32_t hw = tid >> 4;
    uint32_t lane16 = tid & 15u;
    const float4 *h4 = (const float4 *)h;
    uint32_t n4 = gate_rank >> 2;
    uint32_t step = gridDim.x * 8u;
    float my_sq = 0.0f;

    if (n4 == 16u) {
        float4 hv = h4[lane16];
        for (uint32_t row = blockIdx.x * 8u + hw; row < d_model; row += step) {
            uint64_t off4 = (uint64_t)row * 16ull + lane16;
            float4 gv = load_w4<BF16_W>(w_gain, off4);
            float4 fv = load_w4<BF16_W>(w_forget, off4);
            float g = fmaf(gv.x, hv.x, fmaf(gv.y, hv.y, fmaf(gv.z, hv.z, gv.w * hv.w)));
            float f = fmaf(fv.x, hv.x, fmaf(fv.y, hv.y, fmaf(fv.z, hv.z, fv.w * hv.w)));
            g = halfwarp_reduce_sum(g);
            f = halfwarp_reduce_sum(f);
            if (lane16 == 0u) {
                float cv = cur[row];
                float nv = (cv - tanhf(f) * cv) + tanhf(g) * msg[row];
                cur[row] = nv;
                my_sq = fmaf(nv, nv, my_sq);
            }
        }
    } else {
        for (uint32_t row = blockIdx.x * 8u + hw; row < d_model; row += step) {
            uint64_t roff4 = (uint64_t)row * n4;
            float g = 0.0f;
            float f = 0.0f;
            for (uint32_t i = lane16; i < n4; i += 16u) {
                float4 hv = h4[i];
                float4 gv = load_w4<BF16_W>(w_gain, roff4 + i);
                float4 fv = load_w4<BF16_W>(w_forget, roff4 + i);
                g = fmaf(gv.x, hv.x, fmaf(gv.y, hv.y, fmaf(gv.z, hv.z, fmaf(gv.w, hv.w, g))));
                f = fmaf(fv.x, hv.x, fmaf(fv.y, hv.y, fmaf(fv.z, hv.z, fmaf(fv.w, hv.w, f))));
            }
            g = halfwarp_reduce_sum(g);
            f = halfwarp_reduce_sum(f);
            if (lane16 == 0u) {
                float cv = cur[row];
                float nv = (cv - tanhf(f) * cv) + tanhf(g) * msg[row];
                cur[row] = nv;
                my_sq = fmaf(nv, nv, my_sq);
            }
        }
    }
    if (lane16 == 0u) {
        s_sq[hw] = my_sq;
    }
    __threadfence();
    __syncthreads();

    float *partial_sq = (float *)(norm_sync + 4u);
    if (tid == 0u) {
        float bsq = s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3] + s_sq[4] + s_sq[5] + s_sq[6] + s_sq[7];
        __hip_atomic_store(&partial_sq[blockIdx.x], bsq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        uint32_t done = __hip_atomic_fetch_add(&norm_sync[0], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_last = (done + 1u == gridDim.x) ? 1u : 0u;
    }
    __syncthreads();

    if (s_last == 0u) {
        return;
    }
    __threadfence();
    if (tid < 32u) {
        float v = (tid < gridDim.x) ? __hip_atomic_load(&partial_sq[tid], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) : 0.0f;
        if (tid + 32u < gridDim.x) {
            v += __hip_atomic_load(&partial_sq[tid + 32u], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        v = warp_reduce_sum(v);
        if (tid == 0u) {
            s_inv = rsqrtf(v / (float)d_model + eps);
            __hip_atomic_store(&norm_sync[0], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __syncthreads();

    float inv = s_inv;
    const float4 *cur4 = (const float4 *)cur;
    const float4 *nw4 = (const float4 *)norm_w;
    float4 *o4 = (float4 *)norm_out;
    uint32_t dn4 = d_model >> 2;
    for (uint32_t i = tid; i < dn4; i += 128u) {
        float4 v = cur4[i];
        float4 w = nw4[i];
        o4[i] = make_float4((v.x * inv) * w.x, (v.y * inv) * w.y, (v.z * inv) * w.z, (v.w * inv) * w.w);
    }
}

extern "C" __global__ void loop_ctrl_apply_f32(
    float *cur, const float *msg, const float *w_gain, const float *w_forget,
    const float *h, const float *norm_w, float *norm_out, uint32_t *norm_sync,
    uint32_t gate_rank, uint32_t d_model, float eps
) {
    loop_ctrl_apply_1_impl<false>(cur, msg, w_gain, w_forget, h, norm_w, norm_out, norm_sync, gate_rank, d_model, eps);
}

extern "C" __global__ void loop_ctrl_apply_bf16(
    float *cur, const float *msg, const uint16_t *w_gain, const uint16_t *w_forget,
    const float *h, const float *norm_w, float *norm_out, uint32_t *norm_sync,
    uint32_t gate_rank, uint32_t d_model, float eps
) {
    loop_ctrl_apply_1_impl<true>(cur, msg, w_gain, w_forget, h, norm_w, norm_out, norm_sync, gate_rank, d_model, eps);
}

extern "C" __global__ void gemv_f32(
    const float *w,
    const float *x,
    uint32_t n_in,
    uint32_t n_out,
    float *out
) {
    __shared__ float smem[4];
    uint32_t row = blockIdx.x;
    if (row >= n_out) {
        return;
    }
    const float4 *wr4 = (const float4 *)(w + (uint64_t)row * n_in);
    const float4 *x4 = (const float4 *)x;
    uint32_t n4 = n_in >> 2;
    float acc = 0.0f;
    for (uint32_t i = threadIdx.x; i < n4; i += 128u) {
        float4 wv = wr4[i];
        float4 xv = x4[i];
        acc = fmaf(wv.x, xv.x, acc);
        acc = fmaf(wv.y, xv.y, acc);
        acc = fmaf(wv.z, xv.z, acc);
        acc = fmaf(wv.w, xv.w, acc);
    }
    float total = block_reduce_sum_128(acc, smem);
    if (threadIdx.x == 0u) {
        out[row] = total;
    }
}

extern "C" __global__ void gemv_bf16(
    const uint16_t *w,
    const float *x,
    uint32_t n_in,
    uint32_t n_out,
    float *out
) {
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + wid;
    if (row >= n_out) {
        return;
    }
    const uint16_t *wr = w + (uint64_t)row * n_in;
    float acc = 0.0f;
    uint32_t n8 = n_in >> 3;
    const uint4 *wr8 = (const uint4 *)wr;
    const float4 *x4 = (const float4 *)x;
    for (uint32_t i = lane; i < n8; i += 32u) {
        uint4 wpack = wr8[i];
        float4 x0 = x4[i * 2u];
        float4 x1 = x4[i * 2u + 1u];
        acc = fmaf(bf16_to_f32((uint16_t)(wpack.x & 0xFFFFu)), x0.x, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wpack.x >> 16)), x0.y, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wpack.y & 0xFFFFu)), x0.z, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wpack.y >> 16)), x0.w, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wpack.z & 0xFFFFu)), x1.x, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wpack.z >> 16)), x1.y, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wpack.w & 0xFFFFu)), x1.z, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wpack.w >> 16)), x1.w, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0u) {
        out[row] = acc;
    }
}

__device__ __forceinline__ float q8_0_block_quarter(
    const uint8_t *bp,
    uint32_t t,
    float4 x0,
    float4 x1
) {
    float d = f16_bytes_to_f32(bp);
    uint32_t q0, q1;
    memcpy(&q0, bp + 2u + t * 8u, 4);
    memcpy(&q1, bp + 6u + t * 8u, 4);
    float s = (float)(int8_t)(q0 & 0xFFu) * x0.x;
    s = fmaf((float)(int8_t)((q0 >> 8) & 0xFFu), x0.y, s);
    s = fmaf((float)(int8_t)((q0 >> 16) & 0xFFu), x0.z, s);
    s = fmaf((float)(int8_t)((q0 >> 24) & 0xFFu), x0.w, s);
    s = fmaf((float)(int8_t)(q1 & 0xFFu), x1.x, s);
    s = fmaf((float)(int8_t)((q1 >> 8) & 0xFFu), x1.y, s);
    s = fmaf((float)(int8_t)((q1 >> 16) & 0xFFu), x1.z, s);
    s = fmaf((float)(int8_t)((q1 >> 24) & 0xFFu), x1.w, s);
    return d * s;
}

extern "C" __global__ void gemv_q8_0(
    const uint8_t *w,
    const float *x,
    uint32_t n_in,
    uint32_t n_out,
    float *out
) {
    __shared__ float sx[3072];
    const float4 *x4g = (const float4 *)x;
    float4 *sx4 = (float4 *)sx;
    uint32_t n4 = n_in >> 2;
    for (uint32_t i = threadIdx.x; i < n4; i += 128u) {
        sx4[i] = x4g[i];
    }
    __syncthreads();

    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t r0 = (blockIdx.x * 4u + wid) * 2u;
    if (r0 >= n_out) {
        return;
    }
    uint32_t r1 = r0 + 1u;
    bool has_r1 = r1 < n_out;

    uint32_t nb = n_in >> 5;
    uint64_t row_bytes = (uint64_t)nb * 34ull;
    const uint8_t *w0 = w + (uint64_t)r0 * row_bytes;
    const uint8_t *w1 = has_r1 ? (w0 + row_bytes) : w0;

    uint32_t g = lane >> 2;
    uint32_t t = lane & 3u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint32_t b = g; b < nb; b += 8u) {
        uint32_t xbase = (b << 3) + (t << 1);
        float4 xv0 = sx4[xbase];
        float4 xv1 = sx4[xbase + 1u];
        acc0 += q8_0_block_quarter(w0 + (uint64_t)b * 34ull, t, xv0, xv1);
        if (has_r1) {
            acc1 += q8_0_block_quarter(w1 + (uint64_t)b * 34ull, t, xv0, xv1);
        }
    }
    acc0 = warp_reduce_sum(acc0);
    if (has_r1) {
        acc1 = warp_reduce_sum(acc1);
    }
    if (lane == 0u) {
        out[r0] = acc0;
        if (has_r1) {
            out[r1] = acc1;
        }
    }
}

extern "C" __global__ void gemv_q8_0_argmax_stage1(
    const uint8_t *w,
    const float *x,
    uint32_t n_in,
    uint32_t n_out,
    float *block_vals,
    uint32_t *block_ids,
    uint32_t *done_cnt,
    uint32_t *out_id
) {
    __shared__ float sx[3072];
    __shared__ float wvals[4];
    __shared__ uint32_t wids[4];
    __shared__ uint32_t s_last;
    const float4 *x4g = (const float4 *)x;
    float4 *sx4 = (float4 *)sx;
    uint32_t n4 = n_in >> 2;
    for (uint32_t i = threadIdx.x; i < n4; i += 128u) {
        sx4[i] = x4g[i];
    }
    __syncthreads();

    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t nb = n_in >> 5;
    uint64_t row_bytes = (uint64_t)nb * 34ull;
    uint32_t g = lane >> 2;
    uint32_t t = lane & 3u;

    float best_v = -INFINITY;
    uint32_t best_id = 0xFFFFFFFFu;

    uint32_t step = gridDim.x * 8u;
    for (uint32_t r0 = (blockIdx.x * 4u + wid) * 2u; r0 < n_out; r0 += step) {
        uint32_t r1 = r0 + 1u;
        bool has_r1 = r1 < n_out;
        const uint8_t *w0 = w + (uint64_t)r0 * row_bytes;
        const uint8_t *w1 = has_r1 ? (w0 + row_bytes) : w0;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint32_t b = g; b < nb; b += 8u) {
            uint32_t xbase = (b << 3) + (t << 1);
            float4 xv0 = sx4[xbase];
            float4 xv1 = sx4[xbase + 1u];
            acc0 += q8_0_block_quarter(w0 + (uint64_t)b * 34ull, t, xv0, xv1);
            if (has_r1) {
                acc1 += q8_0_block_quarter(w1 + (uint64_t)b * 34ull, t, xv0, xv1);
            }
        }
        acc0 = warp_reduce_sum(acc0);
        if (has_r1) {
            acc1 = warp_reduce_sum(acc1);
        }
        if (lane == 0u) {
            if (!isnan(acc0) && (best_id == 0xFFFFFFFFu || acc0 > best_v || (acc0 == best_v && r0 < best_id))) {
                best_v = acc0;
                best_id = r0;
            }
            if (has_r1 && !isnan(acc1) && (best_id == 0xFFFFFFFFu || acc1 > best_v || (acc1 == best_v && r1 < best_id))) {
                best_v = acc1;
                best_id = r1;
            }
        }
    }

    if (lane == 0u) {
        wvals[wid] = best_v;
        wids[wid] = best_id;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float bv = wvals[0];
        uint32_t bi = wids[0];
        for (uint32_t widx = 1u; widx < 4u; widx++) {
            float ov = wvals[widx];
            uint32_t oi = wids[widx];
            if (oi != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        __hip_atomic_store(&block_vals[blockIdx.x], bv, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(&block_ids[blockIdx.x], bi, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __threadfence();
        if (done_cnt != nullptr && out_id != nullptr) {
            uint32_t done = __hip_atomic_fetch_add(done_cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            s_last = (done + 1u == gridDim.x) ? 1u : 0u;
        } else {
            s_last = 0u;
        }
    }
    __syncthreads();
    if (s_last == 0u) {
        return;
    }
    __threadfence();
    if (threadIdx.x == 0u) {
        __hip_atomic_store(done_cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    if (wid == 0u) {
        float bv = -INFINITY;
        uint32_t bi = 0xFFFFFFFFu;
        for (uint32_t i = lane; i < gridDim.x; i += 32u) {
            float ov = __hip_atomic_load(&block_vals[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            uint32_t oi = __hip_atomic_load(&block_ids[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            if (oi != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(bv, off, 32);
            uint32_t oi = __shfl_xor(bi, off, 32);
            if (oi != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            *out_id = (bi == 0xFFFFFFFFu) ? 0u : bi;
        }
    }
}

extern "C" __global__ void gemv_q8_0_softcap_logits(
    const uint8_t *w,
    const float *x,
    uint32_t n_in,
    uint32_t n_out,
    float cap,
    float *out
) {
    __shared__ float sx[3072];
    const float4 *x4g = (const float4 *)x;
    float4 *sx4 = (float4 *)sx;
    uint32_t n4 = n_in >> 2;
    for (uint32_t i = threadIdx.x; i < n4; i += 128u) {
        sx4[i] = x4g[i];
    }
    __syncthreads();

    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t nb = n_in >> 5;
    uint64_t row_bytes = (uint64_t)nb * 34ull;
    uint32_t g = lane >> 2;
    uint32_t t = lane & 3u;
    float inv_cap = (cap > 0.0f) ? (1.0f / cap) : 0.0f;

    uint32_t step = gridDim.x * 8u;
    for (uint32_t r0 = (blockIdx.x * 4u + wid) * 2u; r0 < n_out; r0 += step) {
        uint32_t r1 = r0 + 1u;
        bool has_r1 = r1 < n_out;
        const uint8_t *w0 = w + (uint64_t)r0 * row_bytes;
        const uint8_t *w1 = has_r1 ? (w0 + row_bytes) : w0;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint32_t b = g; b < nb; b += 8u) {
            uint32_t xbase = (b << 3) + (t << 1);
            float4 xv0 = sx4[xbase];
            float4 xv1 = sx4[xbase + 1u];
            acc0 += q8_0_block_quarter(w0 + (uint64_t)b * 34ull, t, xv0, xv1);
            if (has_r1) {
                acc1 += q8_0_block_quarter(w1 + (uint64_t)b * 34ull, t, xv0, xv1);
            }
        }
        acc0 = warp_reduce_sum(acc0);
        if (has_r1) {
            acc1 = warp_reduce_sum(acc1);
        }
        if (lane == 0u) {
            if (cap > 0.0f) {
                acc0 = cap * tanhf(acc0 * inv_cap);
            }
            out[r0] = acc0;
            if (has_r1) {
                if (cap > 0.0f) {
                    acc1 = cap * tanhf(acc1 * inv_cap);
                }
                out[r1] = acc1;
            }
        }
    }
}

__device__ __forceinline__ float q8_0_block_half(
    const uint8_t *bp,
    uint32_t h,
    float4 x0,
    float4 x1,
    float4 x2,
    float4 x3
) {
    float d = f16_bytes_to_f32(bp);
    uint4 q;
    memcpy(&q, bp + 2u + h * 16u, 16);
    float s = (float)(int8_t)(q.x & 0xFFu) * x0.x;
    s = fmaf((float)(int8_t)((q.x >> 8) & 0xFFu), x0.y, s);
    s = fmaf((float)(int8_t)((q.x >> 16) & 0xFFu), x0.z, s);
    s = fmaf((float)(int8_t)((q.x >> 24) & 0xFFu), x0.w, s);
    s = fmaf((float)(int8_t)(q.y & 0xFFu), x1.x, s);
    s = fmaf((float)(int8_t)((q.y >> 8) & 0xFFu), x1.y, s);
    s = fmaf((float)(int8_t)((q.y >> 16) & 0xFFu), x1.z, s);
    s = fmaf((float)(int8_t)((q.y >> 24) & 0xFFu), x1.w, s);
    s = fmaf((float)(int8_t)(q.z & 0xFFu), x2.x, s);
    s = fmaf((float)(int8_t)((q.z >> 8) & 0xFFu), x2.y, s);
    s = fmaf((float)(int8_t)((q.z >> 16) & 0xFFu), x2.z, s);
    s = fmaf((float)(int8_t)((q.z >> 24) & 0xFFu), x2.w, s);
    s = fmaf((float)(int8_t)(q.w & 0xFFu), x3.x, s);
    s = fmaf((float)(int8_t)((q.w >> 8) & 0xFFu), x3.y, s);
    s = fmaf((float)(int8_t)((q.w >> 16) & 0xFFu), x3.z, s);
    s = fmaf((float)(int8_t)((q.w >> 24) & 0xFFu), x3.w, s);
    return d * s;
}

extern "C" __global__ void gemv_q8_0_postconv(
    const uint8_t *w,
    const float *x,
    uint32_t n_in,
    uint32_t n_out,
    const float *conv_w,
    float *conv_state,
    const float *inp_sa,
    float *block_dst,
    uint64_t block_dup_stride_floats,
    uint32_t block_dup_count,
    float *out,
    const float *mix_blocks,
    uint32_t mix_n_blocks,
    const float *mix_query,
    const float *mix_post_norm_w,
    float *mix_out,
    float *mix_inv_rms_out,
    uint32_t *mix_sync,
    float eps
) {
    __shared__ AttnResMix128Q1Smem sm_mix;
    __shared__ uint32_t s_last;
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t nb = n_in >> 5;
    uint64_t row_bytes = (uint64_t)nb * 34ull;
    const float4 *x4 = (const float4 *)x;
    const float4 *cw4 = (const float4 *)conv_w;
    uint32_t g = lane >> 1;
    uint32_t h = lane & 1u;
    uint32_t step = gridDim.x * 8u;

    for (uint32_t r0 = (blockIdx.x * 4u + wid) * 2u; r0 < n_out; r0 += step) {
        uint32_t r1 = r0 + 1u;
        bool has_r1 = r1 < n_out;
        const uint8_t *w0 = w + (uint64_t)r0 * row_bytes;
        const uint8_t *w1 = has_r1 ? (w0 + row_bytes) : w0;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint32_t b = g; b < nb; b += 16u) {
            uint32_t xb = (b << 3) + (h << 2);
            float4 xv0 = x4[xb];
            float4 xv1 = x4[xb + 1u];
            float4 xv2 = x4[xb + 2u];
            float4 xv3 = x4[xb + 3u];
            uint64_t boff = (uint64_t)b * 34ull;
            acc0 += q8_0_block_half(w0 + boff, h, xv0, xv1, xv2, xv3);
            if (has_r1) {
                acc1 += q8_0_block_half(w1 + boff, h, xv0, xv1, xv2, xv3);
            }
        }
        acc0 = warp_reduce_sum(acc0);
        if (has_r1) {
            acc1 = warp_reduce_sum(acc1);
        }
        if (lane == 0u) {
            uint32_t s0 = r0 * 3u;
            float p0 = conv_state[s0];
            float p1 = conv_state[s0 + 1u];
            float p2 = conv_state[s0 + 2u];
            conv_state[s0] = p1;
            conv_state[s0 + 1u] = p2;
            conv_state[s0 + 2u] = acc0;
            float4 wv0 = cw4[r0];
            float y0 = (acc0 + fmaf(p0, wv0.x, fmaf(p1, wv0.y, fmaf(p2, wv0.z, acc0 * wv0.w)))) * 0.44721359549995793f;
            float sa0 = inp_sa[r0];
            if (block_dst != nullptr) {
                for (uint32_t d = 0u; d < block_dup_count; d++) {
                    block_dst[(uint64_t)d * block_dup_stride_floats + r0] = sa0;
                }
                out[r0] = y0;
            } else {
                out[r0] = sa0 + y0;
            }
            if (has_r1) {
                uint32_t s1 = r1 * 3u;
                float q0 = conv_state[s1];
                float q1 = conv_state[s1 + 1u];
                float q2 = conv_state[s1 + 2u];
                conv_state[s1] = q1;
                conv_state[s1 + 1u] = q2;
                conv_state[s1 + 2u] = acc1;
                float4 wv1 = cw4[r1];
                float y1 = (acc1 + fmaf(q0, wv1.x, fmaf(q1, wv1.y, fmaf(q2, wv1.z, acc1 * wv1.w)))) * 0.44721359549995793f;
                float sa1 = inp_sa[r1];
                if (block_dst != nullptr) {
                    for (uint32_t d = 0u; d < block_dup_count; d++) {
                        block_dst[(uint64_t)d * block_dup_stride_floats + r1] = sa1;
                    }
                    out[r1] = y1;
                } else {
                    out[r1] = sa1 + y1;
                }
            }
        }
    }

    if (mix_query == nullptr || mix_sync == nullptr) {
        return;
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0u) {
        uint32_t done = __hip_atomic_fetch_add(mix_sync, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_last = (done + 1u == gridDim.x) ? 1u : 0u;
    }
    __syncthreads();
    if (s_last == 0u) {
        return;
    }
    if (threadIdx.x == 0u) {
        __hip_atomic_store(mix_sync, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __threadfence();
    attn_res_mix_128_q1_core(
        sm_mix, mix_blocks, mix_n_blocks, out, mix_query, n_out, eps,
        mix_out, nullptr, mix_post_norm_w, mix_inv_rms_out
    );
}

extern "C" __global__ void gemv_q8_0_qkvgr_bf16(
    const uint8_t *wq,
    const uint8_t *wk,
    const uint8_t *wv,
    const uint8_t *wgate,
    const uint8_t *wrel,
    const uint16_t *wsink,
    const uint16_t *wk_dyn,
    const uint16_t *wv_dyn,
    const float *xq,
    const float *xk,
    const float *xv,
    uint32_t n_in,
    uint32_t q_dim,
    uint32_t kv_dim,
    uint32_t rel_dim,
    uint32_t n_head,
    uint32_t dyn_len,
    float *out_q,
    float *out_k,
    float *out_v,
    float *out_gate,
    float *out_rel,
    float *out_sink,
    float *out_k_dyn,
    float *out_v_dyn
) {
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t gw = blockIdx.x * 4u + wid;
    uint32_t total_warps = gridDim.x * 4u;

    uint32_t total_bf = n_head + 2u * dyn_len;
    uint32_t bf_gw = (gw >= 192u) ? (gw - 192u) : (gw + 64u);
    for (uint32_t br = bf_gw; br < total_bf; br += total_warps) {
        const uint16_t *bw;
        const float *x;
        float *out;
        uint32_t row;
        if (br < n_head) {
            bw = wsink; x = xq; out = out_sink; row = br;
        } else if (br < n_head + dyn_len) {
            bw = wk_dyn; x = xk; out = out_k_dyn; row = br - n_head;
        } else {
            bw = wv_dyn; x = xv; out = out_v_dyn; row = br - n_head - dyn_len;
        }
        const uint4 *wr8 = (const uint4 *)(bw + (uint64_t)row * n_in);
        const float4 *x4 = (const float4 *)x;
        uint32_t n8 = n_in >> 3;
        float acc = 0.0f;
        for (uint32_t i = lane; i < n8; i += 32u) {
            uint4 wpack = wr8[i];
            float4 xv0 = x4[i * 2u];
            float4 xv1 = x4[i * 2u + 1u];
            acc = fmaf(bf16_to_f32((uint16_t)(wpack.x & 0xFFFFu)), xv0.x, acc);
            acc = fmaf(bf16_to_f32((uint16_t)(wpack.x >> 16)), xv0.y, acc);
            acc = fmaf(bf16_to_f32((uint16_t)(wpack.y & 0xFFFFu)), xv0.z, acc);
            acc = fmaf(bf16_to_f32((uint16_t)(wpack.y >> 16)), xv0.w, acc);
            acc = fmaf(bf16_to_f32((uint16_t)(wpack.z & 0xFFFFu)), xv1.x, acc);
            acc = fmaf(bf16_to_f32((uint16_t)(wpack.z >> 16)), xv1.y, acc);
            acc = fmaf(bf16_to_f32((uint16_t)(wpack.w & 0xFFFFu)), xv1.z, acc);
            acc = fmaf(bf16_to_f32((uint16_t)(wpack.w >> 16)), xv1.w, acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0u) {
            out[row] = acc;
        }
    }

    uint32_t nb = n_in >> 5;
    uint64_t row_bytes = (uint64_t)nb * 34ull;
    uint32_t g = lane >> 1;
    uint32_t h = lane & 1u;
    uint32_t total_q8 = 2u * q_dim + 2u * kv_dim + rel_dim;
    uint32_t step = total_warps * 2u;

    for (uint32_t qr = gw * 2u; qr < total_q8; qr += step) {
        const uint8_t *w;
        const float *x;
        float *out;
        uint32_t r0;
        uint32_t n_out;
        if (qr < q_dim) {
            w = wq; x = xq; out = out_q; r0 = qr; n_out = q_dim;
        } else if (qr < q_dim + kv_dim) {
            w = wk; x = xk; out = out_k; r0 = qr - q_dim; n_out = kv_dim;
        } else if (qr < q_dim + 2u * kv_dim) {
            w = wv; x = xv; out = out_v; r0 = qr - q_dim - kv_dim; n_out = kv_dim;
        } else if (qr < 2u * q_dim + 2u * kv_dim) {
            w = wgate; x = xq; out = out_gate; r0 = qr - q_dim - 2u * kv_dim; n_out = q_dim;
        } else {
            w = wrel; x = xq; out = out_rel; r0 = qr - 2u * q_dim - 2u * kv_dim; n_out = rel_dim;
        }
        uint32_t r1 = r0 + 1u;
        bool has_r1 = r1 < n_out;
        const uint8_t *w0 = w + (uint64_t)r0 * row_bytes;
        const uint8_t *w1 = has_r1 ? (w0 + row_bytes) : w0;
        const float4 *x4 = (const float4 *)x;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint32_t b = g; b < nb; b += 16u) {
            uint32_t xb = (b << 3) + (h << 2);
            float4 xv0 = x4[xb];
            float4 xv1 = x4[xb + 1u];
            float4 xv2 = x4[xb + 2u];
            float4 xv3 = x4[xb + 3u];
            uint64_t boff = (uint64_t)b * 34ull;
            acc0 += q8_0_block_half(w0 + boff, h, xv0, xv1, xv2, xv3);
            if (has_r1) {
                acc1 += q8_0_block_half(w1 + boff, h, xv0, xv1, xv2, xv3);
            }
        }
        acc0 = warp_reduce_sum(acc0);
        if (has_r1) {
            acc1 = warp_reduce_sum(acc1);
        }
        if (lane == 0u) {
            out[r0] = acc0;
            if (has_r1) {
                out[r1] = acc1;
            }
        }
    }
}

extern "C" __global__ void qk_conv_clip_vnorm_kv_store(
    float *q_cur,
    const float *k_raw,
    const float *v_raw,
    float *r_cur,
    const float *k_conv_w,
    const float *v_conv_w,
    float *k_conv_state,
    float *v_conv_state,
    const float *k_dyn,
    const float *v_dyn,
    const float *q_clip,
    const float *rel_clip,
    uint8_t *k_cache,
    uint8_t *v_cache,
    const uint32_t *step_params,
    uint32_t is_swa,
    uint32_t swa_cap,
    uint32_t kv_is_q8,
    uint32_t n_head,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t d_rel,
    float qk_clip_thr,
    float rel_clip_thr,
    float eps
) {
    __shared__ float smem[4];
    uint32_t bid = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t pos = step_params[1];
    uint32_t full_idx = step_params[4];
    uint32_t kv_slot_idx = (is_swa != 0u) ? (pos % swa_cap) : full_idx;
    float tau = (is_swa != 0u) ? 1.0f : __uint_as_float(step_params[2]);

    if (bid < n_head) {
        uint32_t base = bid * head_dim;
        float val = (tid < head_dim) ? (q_cur[base + tid] * q_clip[base + tid]) : 0.0f;
        float total_sq = block_reduce_sum_128(val * val, smem);
        float norm = sqrtf(total_sq);
        float factor = (norm > qk_clip_thr) ? (qk_clip_thr / norm) : 1.0f;
        if (tid < head_dim) {
            q_cur[base + tid] = (val * factor) * tau;
        }
        if (tid < 32u) {
            uint32_t rbase = bid * d_rel;
            float rval = (tid < d_rel) ? (r_cur[rbase + tid] * rel_clip[rbase + tid]) : 0.0f;
            float rsq = warp_reduce_sum(rval * rval);
            float rnorm = sqrtf(rsq);
            float rfac = (rnorm > rel_clip_thr) ? (rel_clip_thr / rnorm) : 1.0f;
            if (tid < d_rel) {
                r_cur[rbase + tid] = (rval * rfac) * tau;
            }
        }
        return;
    }
    bid -= n_head;

    if (bid < n_head_kv) {
        uint32_t c = bid * head_dim + tid;
        float val = 0.0f;
        if (tid < head_dim) {
            uint32_t s = c * 3u;
            float p0 = k_conv_state[s];
            float p1 = k_conv_state[s + 1u];
            float p2 = k_conv_state[s + 2u];
            float p3 = k_raw[c];
            k_conv_state[s] = p1;
            k_conv_state[s + 1u] = p2;
            k_conv_state[s + 2u] = p3;
            float4 wv = ((const float4 *)k_conv_w)[c];
            float sv = fmaf(p0, wv.x, fmaf(p1, wv.y, fmaf(p2, wv.z, p3 * wv.w)));
            if (k_dyn != nullptr) {
                float4 dv = ((const float4 *)k_dyn)[bid];
                float dynv = fmaf(p3, dv.x, fmaf(p2, dv.y, fmaf(p1, dv.z, p0 * dv.w)));
                val = (p3 + sv + dynv) * (1.0f / 3.0f);
            } else {
                val = (p3 + sv) * 0.44721359549995793f;
            }
        }
        float total_sq = block_reduce_sum_128(val * val, smem);
        float norm = sqrtf(total_sq);
        float factor = (norm > qk_clip_thr) ? (qk_clip_thr / norm) : 1.0f;
        float out_v = val * factor;
        if (kv_is_q8 != 0u) {
            q8_0_store_head_128(k_cache, swa_cap, kv_slot_idx, bid, n_head_kv, head_dim, tid, out_v);
        } else if (tid < head_dim) {
            uint64_t dst = ((uint64_t)kv_slot_idx * n_head_kv + bid) * head_dim + tid;
            ((__half *)k_cache)[dst] = __float2half(out_v);
        }
        return;
    }
    bid -= n_head_kv;

    if (bid < n_head_kv) {
        uint32_t c = bid * head_dim + tid;
        float val = 0.0f;
        if (tid < head_dim) {
            uint32_t s = c * 3u;
            float p0 = v_conv_state[s];
            float p1 = v_conv_state[s + 1u];
            float p2 = v_conv_state[s + 2u];
            float p3 = v_raw[c];
            v_conv_state[s] = p1;
            v_conv_state[s + 1u] = p2;
            v_conv_state[s + 2u] = p3;
            float4 wv = ((const float4 *)v_conv_w)[c];
            float sv = fmaf(p0, wv.x, fmaf(p1, wv.y, fmaf(p2, wv.z, p3 * wv.w)));
            if (v_dyn != nullptr) {
                float4 dv = ((const float4 *)v_dyn)[bid];
                float dynv = fmaf(p3, dv.x, fmaf(p2, dv.y, fmaf(p1, dv.z, p0 * dv.w)));
                val = (p3 + sv + dynv) * (1.0f / 3.0f);
            } else {
                val = (p3 + sv) * 0.44721359549995793f;
            }
        }
        float total_sq = block_reduce_sum_128(val * val, smem);
        float inv = rsqrtf(total_sq / (float)head_dim + eps);
        float out_v = val * inv;
        if (kv_is_q8 != 0u) {
            q8_0_store_head_128(v_cache, swa_cap, kv_slot_idx, bid, n_head_kv, head_dim, tid, out_v);
        } else if (tid < head_dim) {
            uint64_t dst = ((uint64_t)kv_slot_idx * n_head_kv + bid) * head_dim + tid;
            ((__half *)v_cache)[dst] = __float2half(out_v);
        }
        return;
    }
}

template<bool Q8_KV>
__device__ __forceinline__ void relbias_sink_attn_gate_impl(
    const float *q_cur,
    const float *k_raw,
    const float *v_raw,
    const float *r_cur,
    const float *k_conv_w,
    const float *v_conv_w,
    float *k_conv_state,
    float *v_conv_state,
    const float *k_dyn,
    const float *v_dyn,
    const float *q_clip,
    const float *rel_clip,
    const float *sinks,
    const float *rel_bias,
    uint8_t *k_cache,
    uint8_t *v_cache,
    const float *gate_vec,
    const uint32_t *step_params,
    const uint32_t *key_pos,
    uint32_t is_swa,
    uint32_t sliding_window,
    uint32_t swa_cap,
    uint32_t rel_extent,
    uint32_t n_head,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t d_rel,
    float qk_clip_thr,
    float rel_clip_thr,
    float eps,
    float *split_m,
    float *split_l,
    float *split_o,
    uint32_t *attn_sync,
    float *attn_o
) {
    __shared__ float smem_r[3][16];
    __shared__ float smem_m[3][8];
    __shared__ float smem_l[3][8];
    __shared__ float smem_o[3][8][128];
    __shared__ uint32_t s_cur_kq[32];
    __shared__ uint32_t s_cur_vq[32];
    __shared__ float s_cur_kd[4];
    __shared__ float s_cur_vd[4];
    __shared__ uint2 s_cur_kf[32];
    __shared__ uint2 s_cur_vf[32];
    __shared__ uint32_t s_last;

    bool grouped3 = (gridDim.x == n_head_kv && n_head == 3u * n_head_kv);
    uint32_t h0 = grouped3 ? (blockIdx.x * 3u) : blockIdx.x;
    if (h0 >= n_head) {
        return;
    }
    uint32_t pos = step_params[1];
    uint32_t full_idx = step_params[4];
    uint32_t start_pos = (is_swa != 0u && pos >= sliding_window) ? (pos + 1u - sliding_window) : 0u;
    uint32_t n_attend = (is_swa != 0u) ? (pos - start_pos + 1u) : (full_idx + 1u);
    uint32_t max_splits = gridDim.y;
    uint32_t split_id = blockIdx.y;
    uint32_t n_splits = attn_num_splits(n_attend, max_splits);
    if (split_id >= n_splits) {
        return;
    }

    uint32_t g_cnt = grouped3 ? 3u : 1u;
    uint32_t kv_h = grouped3 ? blockIdx.x : (h0 / (n_head / n_head_kv));
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t lane16 = lane & 15u;
    float tau = (is_swa != 0u) ? 1.0f : __uint_as_float(step_params[2]);
    uint32_t kv_slot_idx = (is_swa != 0u) ? (pos % swa_cap) : full_idx;

    if (k_conv_w != nullptr) {
        if (wid < g_cnt && lane < 16u) {
            uint32_t rbase = (h0 + wid) * d_rel;
            float rval = (lane < d_rel) ? (r_cur[rbase + lane] * rel_clip[rbase + lane]) : 0.0f;
            float rnorm = sqrtf(halfwarp_reduce_sum(rval * rval));
            float rfac = ((rnorm > rel_clip_thr) ? (rel_clip_thr / rnorm) : 1.0f) * tau;
            if (lane < d_rel) {
                smem_r[wid][lane] = rval * rfac;
            }
        } else if (split_id + 1u == n_splits && wid == 3u) {
            uint32_t c0 = kv_h * head_dim + lane * 4u;
            const float4 *cw4 = (const float4 *)k_conv_w;
            float kv[4];
            float4 dv = (k_dyn != nullptr) ? ((const float4 *)k_dyn)[kv_h] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; j++) {
                uint32_t c = c0 + j;
                uint32_t s = c * 3u;
                float p0 = k_conv_state[s];
                float p1 = k_conv_state[s + 1u];
                float p2 = k_conv_state[s + 2u];
                float p3 = k_raw[c];
                k_conv_state[s] = p1;
                k_conv_state[s + 1u] = p2;
                k_conv_state[s + 2u] = p3;
                float4 wv = cw4[c];
                float sv = fmaf(p0, wv.x, fmaf(p1, wv.y, fmaf(p2, wv.z, p3 * wv.w)));
                if (k_dyn != nullptr) {
                    float dynv = fmaf(p3, dv.x, fmaf(p2, dv.y, fmaf(p1, dv.z, p0 * dv.w)));
                    kv[j] = (p3 + sv + dynv) * (1.0f / 3.0f);
                } else {
                    kv[j] = (p3 + sv) * 0.44721359549995793f;
                }
            }
            float sq = fmaf(kv[0], kv[0], fmaf(kv[1], kv[1], fmaf(kv[2], kv[2], kv[3] * kv[3])));
            float norm = sqrtf(warp_reduce_sum(sq));
            float fac = (norm > qk_clip_thr) ? (qk_clip_thr / norm) : 1.0f;
            float4 out_k = make_float4(kv[0] * fac, kv[1] * fac, kv[2] * fac, kv[3] * fac);
            if (Q8_KV) {
                uint32_t kv_dim_s = n_head_kv * head_dim;
                uint64_t qp_s = q8_0_q_plane_bytes(swa_cap, kv_dim_s);
                uint64_t hs_s = (uint64_t)kv_h * swa_cap + (uint64_t)kv_slot_idx;
                float amax = fmaxf(fmaxf(fabsf(out_k.x), fabsf(out_k.y)), fmaxf(fabsf(out_k.z), fabsf(out_k.w)));
                amax = sub8_reduce_max(amax);
                __half dh = __float2half(amax * (1.0f / 127.0f));
                float df = __half2float(dh);
                float inv_d = (df > 0.0f) ? (1.0f / df) : 0.0f;
                uint8_t q0 = (uint8_t)quant_q8_elem(out_k.x, inv_d);
                uint8_t q1 = (uint8_t)quant_q8_elem(out_k.y, inv_d);
                uint8_t q2 = (uint8_t)quant_q8_elem(out_k.z, inv_d);
                uint8_t q3 = (uint8_t)quant_q8_elem(out_k.w, inv_d);
                uint32_t packed = (uint32_t)q0 | ((uint32_t)q1 << 8) | ((uint32_t)q2 << 16) | ((uint32_t)q3 << 24);
                ((uint32_t *)(k_cache + hs_s * head_dim))[lane] = packed;
                s_cur_kq[lane] = packed;
                if ((lane & 7u) == 0u) {
                    ((__half *)(k_cache + qp_s + hs_s * (head_dim >> 4)))[lane >> 3] = dh;
                    s_cur_kd[lane >> 3] = df;
                }
            } else {
                half2_v h0 = {(__fp16)out_k.x, (__fp16)out_k.y};
                half2_v h1 = {(__fp16)out_k.z, (__fp16)out_k.w};
                uint2 kp;
                memcpy(&kp.x, &h0, 4);
                memcpy(&kp.y, &h1, 4);
                uint64_t dst = ((uint64_t)kv_slot_idx * n_head_kv + kv_h) * head_dim + (uint64_t)lane * 4u;
                *(uint2 *)(((__half *)k_cache) + dst) = kp;
                s_cur_kf[lane] = kp;
            }
        } else if (split_id + 1u == n_splits && wid == 4u) {
            uint32_t c0 = kv_h * head_dim + lane * 4u;
            const float4 *cw4 = (const float4 *)v_conv_w;
            float vv[4];
            float4 dv = (v_dyn != nullptr) ? ((const float4 *)v_dyn)[kv_h] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; j++) {
                uint32_t c = c0 + j;
                uint32_t s = c * 3u;
                float p0 = v_conv_state[s];
                float p1 = v_conv_state[s + 1u];
                float p2 = v_conv_state[s + 2u];
                float p3 = v_raw[c];
                v_conv_state[s] = p1;
                v_conv_state[s + 1u] = p2;
                v_conv_state[s + 2u] = p3;
                float4 wv = cw4[c];
                float sv = fmaf(p0, wv.x, fmaf(p1, wv.y, fmaf(p2, wv.z, p3 * wv.w)));
                if (v_dyn != nullptr) {
                    float dynv = fmaf(p3, dv.x, fmaf(p2, dv.y, fmaf(p1, dv.z, p0 * dv.w)));
                    vv[j] = (p3 + sv + dynv) * (1.0f / 3.0f);
                } else {
                    vv[j] = (p3 + sv) * 0.44721359549995793f;
                }
            }
            float sq = fmaf(vv[0], vv[0], fmaf(vv[1], vv[1], fmaf(vv[2], vv[2], vv[3] * vv[3])));
            float inv = rsqrtf(warp_reduce_sum(sq) / (float)head_dim + eps);
            float4 out_v = make_float4(vv[0] * inv, vv[1] * inv, vv[2] * inv, vv[3] * inv);
            if (Q8_KV) {
                uint32_t kv_dim_s = n_head_kv * head_dim;
                uint64_t qp_s = q8_0_q_plane_bytes(swa_cap, kv_dim_s);
                uint64_t hs_s = (uint64_t)kv_h * swa_cap + (uint64_t)kv_slot_idx;
                float amax = fmaxf(fmaxf(fabsf(out_v.x), fabsf(out_v.y)), fmaxf(fabsf(out_v.z), fabsf(out_v.w)));
                amax = sub8_reduce_max(amax);
                __half dh = __float2half(amax * (1.0f / 127.0f));
                float df = __half2float(dh);
                float inv_d = (df > 0.0f) ? (1.0f / df) : 0.0f;
                uint8_t q0 = (uint8_t)quant_q8_elem(out_v.x, inv_d);
                uint8_t q1 = (uint8_t)quant_q8_elem(out_v.y, inv_d);
                uint8_t q2 = (uint8_t)quant_q8_elem(out_v.z, inv_d);
                uint8_t q3 = (uint8_t)quant_q8_elem(out_v.w, inv_d);
                uint32_t packed = (uint32_t)q0 | ((uint32_t)q1 << 8) | ((uint32_t)q2 << 16) | ((uint32_t)q3 << 24);
                ((uint32_t *)(v_cache + hs_s * head_dim))[lane] = packed;
                s_cur_vq[lane] = packed;
                if ((lane & 7u) == 0u) {
                    ((__half *)(v_cache + qp_s + hs_s * (head_dim >> 4)))[lane >> 3] = dh;
                    s_cur_vd[lane >> 3] = df;
                }
            } else {
                half2_v h0 = {(__fp16)out_v.x, (__fp16)out_v.y};
                half2_v h1 = {(__fp16)out_v.z, (__fp16)out_v.w};
                uint2 vp;
                memcpy(&vp.x, &h0, 4);
                memcpy(&vp.y, &h1, 4);
                uint64_t dst = ((uint64_t)kv_slot_idx * n_head_kv + kv_h) * head_dim + (uint64_t)lane * 4u;
                *(uint2 *)(((__half *)v_cache) + dst) = vp;
                s_cur_vf[lane] = vp;
            }
        }
        __syncthreads();
    } else {
        if (tid < g_cnt * d_rel) {
            uint32_t g = tid / d_rel;
            uint32_t d = tid - g * d_rel;
            smem_r[g][d] = r_cur[(h0 + g) * d_rel + d];
        }
        __syncthreads();
    }

    const float log2e = 1.4426950408889634f;
    float inv_sqrt_dh = rsqrtf((float)head_dim);
    float q00, q01, q02, q03;
    float q10 = 0.0f, q11 = 0.0f, q12 = 0.0f, q13 = 0.0f;
    float q20 = 0.0f, q21 = 0.0f, q22 = 0.0f, q23 = 0.0f;
    if (k_conv_w != nullptr) {
        float4 qv0 = ((const float4 *)(q_cur + h0 * head_dim))[lane];
        float4 cw0 = ((const float4 *)(q_clip + h0 * head_dim))[lane];
        qv0.x *= cw0.x; qv0.y *= cw0.y; qv0.z *= cw0.z; qv0.w *= cw0.w;
        float qn0 = sqrtf(warp_reduce_sum(fmaf(qv0.x, qv0.x, fmaf(qv0.y, qv0.y, fmaf(qv0.z, qv0.z, qv0.w * qv0.w)))));
        float qf0 = ((qn0 > qk_clip_thr) ? (qk_clip_thr / qn0) : 1.0f) * tau * inv_sqrt_dh;
        q00 = qv0.x * qf0; q01 = qv0.y * qf0; q02 = qv0.z * qf0; q03 = qv0.w * qf0;
        if (grouped3) {
            float4 qv1 = ((const float4 *)(q_cur + (h0 + 1u) * head_dim))[lane];
            float4 cw1 = ((const float4 *)(q_clip + (h0 + 1u) * head_dim))[lane];
            qv1.x *= cw1.x; qv1.y *= cw1.y; qv1.z *= cw1.z; qv1.w *= cw1.w;
            float qn1 = sqrtf(warp_reduce_sum(fmaf(qv1.x, qv1.x, fmaf(qv1.y, qv1.y, fmaf(qv1.z, qv1.z, qv1.w * qv1.w)))));
            float qf1 = ((qn1 > qk_clip_thr) ? (qk_clip_thr / qn1) : 1.0f) * tau * inv_sqrt_dh;
            q10 = qv1.x * qf1; q11 = qv1.y * qf1; q12 = qv1.z * qf1; q13 = qv1.w * qf1;

            float4 qv2 = ((const float4 *)(q_cur + (h0 + 2u) * head_dim))[lane];
            float4 cw2 = ((const float4 *)(q_clip + (h0 + 2u) * head_dim))[lane];
            qv2.x *= cw2.x; qv2.y *= cw2.y; qv2.z *= cw2.z; qv2.w *= cw2.w;
            float qn2 = sqrtf(warp_reduce_sum(fmaf(qv2.x, qv2.x, fmaf(qv2.y, qv2.y, fmaf(qv2.z, qv2.z, qv2.w * qv2.w)))));
            float qf2 = ((qn2 > qk_clip_thr) ? (qk_clip_thr / qn2) : 1.0f) * tau * inv_sqrt_dh;
            q20 = qv2.x * qf2; q21 = qv2.y * qf2; q22 = qv2.z * qf2; q23 = qv2.w * qf2;
        }
    } else {
        float4 qv0 = ((const float4 *)(q_cur + h0 * head_dim))[lane];
        q00 = qv0.x * inv_sqrt_dh; q01 = qv0.y * inv_sqrt_dh; q02 = qv0.z * inv_sqrt_dh; q03 = qv0.w * inv_sqrt_dh;
        if (grouped3) {
            float4 qv1 = ((const float4 *)(q_cur + (h0 + 1u) * head_dim))[lane];
            q10 = qv1.x * inv_sqrt_dh; q11 = qv1.y * inv_sqrt_dh; q12 = qv1.z * inv_sqrt_dh; q13 = qv1.w * inv_sqrt_dh;
            float4 qv2 = ((const float4 *)(q_cur + (h0 + 2u) * head_dim))[lane];
            q20 = qv2.x * inv_sqrt_dh; q21 = qv2.y * inv_sqrt_dh; q22 = qv2.z * inv_sqrt_dh; q23 = qv2.w * inv_sqrt_dh;
        }
    }

    uint32_t chunk = (n_attend + n_splits - 1u) / n_splits;
    uint32_t idx_start = split_id * chunk;
    uint32_t idx_end = idx_start + chunk;
    if (idx_end > n_attend) {
        idx_end = n_attend;
    }

    float m0 = -INFINITY, l0 = 0.0f, o00 = 0.0f, o01 = 0.0f, o02 = 0.0f, o03 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f, o10 = 0.0f, o11 = 0.0f, o12 = 0.0f, o13 = 0.0f;
    float m2 = -INFINITY, l2 = 0.0f, o20 = 0.0f, o21 = 0.0f, o22 = 0.0f, o23 = 0.0f;

    uint32_t kv_dim = n_head_kv * head_dim;
    uint64_t kv_stride = (uint64_t)kv_dim;
    uint64_t q_plane = q8_0_q_plane_bytes(swa_cap, kv_dim);
    uint32_t blk = lane >> 3;
    uint64_t q_head_base = (uint64_t)kv_h * swa_cap * head_dim + (uint64_t)lane * 4u;
    uint64_t d_head_base = q_plane + (uint64_t)kv_h * swa_cap * (head_dim >> 4);
    uint64_t head_q_off = (uint64_t)kv_h * head_dim + (uint64_t)lane * 4u;

    for (uint32_t idx = idx_start + wid; idx < idx_end; idx += 8u) {
        uint32_t p = (is_swa != 0u) ? (start_pos + idx) : key_pos[idx];
        uint32_t slot = (is_swa != 0u) ? (p % swa_cap) : idx;
        uint32_t dist = pos - p;

        float k0, k1, k2, k3, kd;
        float v0, v1, v2, v3, vd;
        bool is_cur_tok = (k_conv_w != nullptr) && (idx + 1u == n_attend);
        if (Q8_KV) {
            uint32_t kpack, vpack;
            if (is_cur_tok) {
                kpack = s_cur_kq[lane];
                kd = s_cur_kd[blk];
                vpack = s_cur_vq[lane];
                vd = s_cur_vd[blk];
            } else {
                uint64_t qoff = q_head_base + (uint64_t)slot * head_dim;
                uint64_t doff = d_head_base + (uint64_t)slot * (head_dim >> 4);
                kpack = *(const uint32_t *)(k_cache + qoff);
                kd = load_q8_scale(k_cache + doff, blk);
                vpack = *(const uint32_t *)(v_cache + qoff);
                vd = load_q8_scale(v_cache + doff, blk);
            }
            k0 = (float)(int8_t)(kpack & 0xFFu);
            k1 = (float)(int8_t)((kpack >> 8) & 0xFFu);
            k2 = (float)(int8_t)((kpack >> 16) & 0xFFu);
            k3 = (float)(int8_t)((kpack >> 24) & 0xFFu);
            v0 = (float)(int8_t)(vpack & 0xFFu);
            v1 = (float)(int8_t)((vpack >> 8) & 0xFFu);
            v2 = (float)(int8_t)((vpack >> 16) & 0xFFu);
            v3 = (float)(int8_t)((vpack >> 24) & 0xFFu);
        } else {
            uint2 kpack, vpack;
            if (is_cur_tok) {
                kpack = s_cur_kf[lane];
                vpack = s_cur_vf[lane];
            } else {
                uint64_t kv_base = (uint64_t)slot * kv_stride + head_q_off;
                kpack = *(const uint2 *)(((const __half *)k_cache) + kv_base);
                vpack = *(const uint2 *)(((const __half *)v_cache) + kv_base);
            }
            __half2 kh0, kh1;
            memcpy(&kh0, &kpack.x, 4);
            memcpy(&kh1, &kpack.y, 4);
            float2 kf0 = __half22float2(kh0);
            float2 kf1 = __half22float2(kh1);
            k0 = kf0.x; k1 = kf0.y; k2 = kf1.x; k3 = kf1.y; kd = 1.0f;

            __half2 vh0, vh1;
            memcpy(&vh0, &vpack.x, 4);
            memcpy(&vh1, &vpack.y, 4);
            float2 vf0 = __half22float2(vh0);
            float2 vf1 = __half22float2(vh1);
            v0 = vf0.x; v1 = vf0.y; v2 = vf1.x; v3 = vf1.y; vd = 1.0f;
        }

        float rb_val = (dist < rel_extent && lane16 < d_rel) ? rel_bias[(uint64_t)dist * d_rel + lane16] : 0.0f;

        float qk0 = warp_reduce_sum(fmaf(q00, k0, fmaf(q01, k1, fmaf(q02, k2, q03 * k3))) * kd);
        float b0 = (dist < rel_extent) ? halfwarp_reduce_sum((lane16 < d_rel) ? (smem_r[0][lane16] * rb_val) : 0.0f) : 0.0f;
        float s0 = qk0 + b0;
        float mn0 = (s0 > m0) ? s0 : m0;
        float al0 = (l0 > 0.0f) ? exp2f((m0 - mn0) * log2e) : 0.0f;
        float bt0 = exp2f((s0 - mn0) * log2e);
        float bt0_v = bt0 * vd;
        l0 = l0 * al0 + bt0;
        o00 = fmaf(o00, al0, bt0_v * v0);
        o01 = fmaf(o01, al0, bt0_v * v1);
        o02 = fmaf(o02, al0, bt0_v * v2);
        o03 = fmaf(o03, al0, bt0_v * v3);
        m0 = mn0;

        if (grouped3) {
            float qk1 = warp_reduce_sum(fmaf(q10, k0, fmaf(q11, k1, fmaf(q12, k2, q13 * k3))) * kd);
            float b1 = (dist < rel_extent) ? halfwarp_reduce_sum((lane16 < d_rel) ? (smem_r[1][lane16] * rb_val) : 0.0f) : 0.0f;
            float s1 = qk1 + b1;
            float mn1 = (s1 > m1) ? s1 : m1;
            float al1 = (l1 > 0.0f) ? exp2f((m1 - mn1) * log2e) : 0.0f;
            float bt1 = exp2f((s1 - mn1) * log2e);
            float bt1_v = bt1 * vd;
            l1 = l1 * al1 + bt1;
            o10 = fmaf(o10, al1, bt1_v * v0);
            o11 = fmaf(o11, al1, bt1_v * v1);
            o12 = fmaf(o12, al1, bt1_v * v2);
            o13 = fmaf(o13, al1, bt1_v * v3);
            m1 = mn1;

            float qk2 = warp_reduce_sum(fmaf(q20, k0, fmaf(q21, k1, fmaf(q22, k2, q23 * k3))) * kd);
            float b2 = (dist < rel_extent) ? halfwarp_reduce_sum((lane16 < d_rel) ? (smem_r[2][lane16] * rb_val) : 0.0f) : 0.0f;
            float s2 = qk2 + b2;
            float mn2 = (s2 > m2) ? s2 : m2;
            float al2 = (l2 > 0.0f) ? exp2f((m2 - mn2) * log2e) : 0.0f;
            float bt2 = exp2f((s2 - mn2) * log2e);
            float bt2_v = bt2 * vd;
            l2 = l2 * al2 + bt2;
            o20 = fmaf(o20, al2, bt2_v * v0);
            o21 = fmaf(o21, al2, bt2_v * v1);
            o22 = fmaf(o22, al2, bt2_v * v2);
            o23 = fmaf(o23, al2, bt2_v * v3);
            m2 = mn2;
        }
    }

    if (lane == 0u) {
        smem_m[0][wid] = m0;
        smem_l[0][wid] = l0;
        if (grouped3) {
            smem_m[1][wid] = m1;
            smem_l[1][wid] = l1;
            smem_m[2][wid] = m2;
            smem_l[2][wid] = l2;
        }
    }
    smem_o[0][wid][lane * 4u + 0u] = o00;
    smem_o[0][wid][lane * 4u + 1u] = o01;
    smem_o[0][wid][lane * 4u + 2u] = o02;
    smem_o[0][wid][lane * 4u + 3u] = o03;
    if (grouped3) {
        smem_o[1][wid][lane * 4u + 0u] = o10;
        smem_o[1][wid][lane * 4u + 1u] = o11;
        smem_o[1][wid][lane * 4u + 2u] = o12;
        smem_o[1][wid][lane * 4u + 3u] = o13;
        smem_o[2][wid][lane * 4u + 0u] = o20;
        smem_o[2][wid][lane * 4u + 1u] = o21;
        smem_o[2][wid][lane * 4u + 2u] = o22;
        smem_o[2][wid][lane * 4u + 3u] = o23;
    }
    __syncthreads();

    uint32_t total_out = g_cnt * head_dim;
    for (uint32_t out_i = tid; out_i < total_out; out_i += 256u) {
        uint32_t g = out_i >> 7;
        uint32_t d = out_i & 127u;
        uint32_t h = h0 + g;
        if (n_splits == 1u) {
            float sink = sinks[h];
            float m_max = sink;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; w++) {
                if (smem_l[g][w] > 0.0f && smem_m[g][w] > m_max) {
                    m_max = smem_m[g][w];
                }
            }
            float denom = expf(sink - m_max);
            float acc = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; w++) {
                if (smem_l[g][w] > 0.0f) {
                    float sc = expf(smem_m[g][w] - m_max);
                    denom += smem_l[g][w] * sc;
                    acc = fmaf(smem_o[g][w][d], sc, acc);
                }
            }
            uint32_t out_idx = h * head_dim + d;
            attn_o[out_idx] = (acc / denom) * sigmoid_f32(gate_vec[out_idx]);
        } else {
            float m_s = -INFINITY;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; w++) {
                if (smem_l[g][w] > 0.0f && smem_m[g][w] > m_s) {
                    m_s = smem_m[g][w];
                }
            }
            float l_s = 0.0f;
            float acc_s = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; w++) {
                if (smem_l[g][w] > 0.0f) {
                    float sc = expf(smem_m[g][w] - m_s);
                    l_s += smem_l[g][w] * sc;
                    acc_s = fmaf(smem_o[g][w][d], sc, acc_s);
                }
            }
            uint32_t s_slot = h * max_splits + split_id;
            if (d == 0u) {
                __hip_atomic_store(&split_m[s_slot], m_s, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&split_l[s_slot], l_s, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
            __hip_atomic_store(&split_o[(uint64_t)s_slot * head_dim + d], acc_s, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }

    if (n_splits == 1u || attn_sync == nullptr) {
        return;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0u) {
        uint32_t done = __hip_atomic_fetch_add(&attn_sync[blockIdx.x], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_last = (done + 1u == n_splits) ? 1u : 0u;
    }
    __syncthreads();
    if (s_last == 0u) {
        return;
    }
    if (tid == 0u) {
        __hip_atomic_store(&attn_sync[blockIdx.x], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __threadfence();
    for (uint32_t out_i = tid; out_i < total_out; out_i += 256u) {
        uint32_t g = out_i >> 7;
        uint32_t d = out_i & 127u;
        uint32_t h = h0 + g;
        uint32_t base = h * max_splits;
        float sink = sinks[h];
        float m_max = sink;
        for (uint32_t s = 0u; s < n_splits; s++) {
            float ls = __hip_atomic_load(&split_l[base + s], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            float ms = __hip_atomic_load(&split_m[base + s], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            if (ls > 0.0f && ms > m_max) {
                m_max = ms;
            }
        }
        float denom = expf(sink - m_max);
        float acc = 0.0f;
        for (uint32_t s = 0u; s < n_splits; s++) {
            float ls = __hip_atomic_load(&split_l[base + s], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            if (ls > 0.0f) {
                float ms = __hip_atomic_load(&split_m[base + s], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                float os = __hip_atomic_load(&split_o[(uint64_t)(base + s) * head_dim + d], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                float sc = expf(ms - m_max);
                denom += ls * sc;
                acc = fmaf(os, sc, acc);
            }
        }
        uint32_t out_idx = h * head_dim + d;
        attn_o[out_idx] = (acc / denom) * sigmoid_f32(gate_vec[out_idx]);
    }
}

extern "C" __global__ void relbias_sink_attn_gate(
    const float *q_cur,
    const float *k_raw,
    const float *v_raw,
    const float *r_cur,
    const float *k_conv_w,
    const float *v_conv_w,
    float *k_conv_state,
    float *v_conv_state,
    const float *k_dyn,
    const float *v_dyn,
    const float *q_clip,
    const float *rel_clip,
    const float *sinks,
    const float *rel_bias,
    uint8_t *k_cache,
    uint8_t *v_cache,
    const float *gate_vec,
    const uint32_t *step_params,
    const uint32_t *key_pos,
    uint32_t is_swa,
    uint32_t sliding_window,
    uint32_t swa_cap,
    uint32_t rel_extent,
    uint32_t n_head,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t d_rel,
    float qk_clip_thr,
    float rel_clip_thr,
    float eps,
    float *split_m,
    float *split_l,
    float *split_o,
    uint32_t *attn_sync,
    float *attn_o
) {
    relbias_sink_attn_gate_impl<false>(
        q_cur, k_raw, v_raw, r_cur, k_conv_w, v_conv_w, k_conv_state, v_conv_state,
        k_dyn, v_dyn, q_clip, rel_clip, sinks, rel_bias, k_cache, v_cache, gate_vec,
        step_params, key_pos, is_swa, sliding_window, swa_cap, rel_extent,
        n_head, n_head_kv, head_dim, d_rel, qk_clip_thr, rel_clip_thr, eps,
        split_m, split_l, split_o, attn_sync, attn_o
    );
}

extern "C" __global__ void relbias_sink_attn_gate_q8_0(
    const float *q_cur,
    const float *k_raw,
    const float *v_raw,
    const float *r_cur,
    const float *k_conv_w,
    const float *v_conv_w,
    float *k_conv_state,
    float *v_conv_state,
    const float *k_dyn,
    const float *v_dyn,
    const float *q_clip,
    const float *rel_clip,
    const float *sinks,
    const float *rel_bias,
    uint8_t *k_cache,
    uint8_t *v_cache,
    const float *gate_vec,
    const uint32_t *step_params,
    const uint32_t *key_pos,
    uint32_t is_swa,
    uint32_t sliding_window,
    uint32_t swa_cap,
    uint32_t rel_extent,
    uint32_t n_head,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t d_rel,
    float qk_clip_thr,
    float rel_clip_thr,
    float eps,
    float *split_m,
    float *split_l,
    float *split_o,
    uint32_t *attn_sync,
    float *attn_o
) {
    relbias_sink_attn_gate_impl<true>(
        q_cur, k_raw, v_raw, r_cur, k_conv_w, v_conv_w, k_conv_state, v_conv_state,
        k_dyn, v_dyn, q_clip, rel_clip, sinks, rel_bias, k_cache, v_cache, gate_vec,
        step_params, key_pos, is_swa, sliding_window, swa_cap, rel_extent,
        n_head, n_head_kv, head_dim, d_rel, qk_clip_thr, rel_clip_thr, eps,
        split_m, split_l, split_o, attn_sync, attn_o
    );
}

extern "C" __global__ void relbias_sink_attn_combine(
    const float *sinks,
    const float *gate_vec,
    const uint32_t *step_params,
    uint32_t is_swa,
    uint32_t sliding_window,
    uint32_t max_splits,
    uint32_t n_head,
    uint32_t head_dim,
    const float *split_m,
    const float *split_l,
    const float *split_o,
    float *attn_o
) {
    uint32_t pos = step_params[1];
    uint32_t full_idx = step_params[4];
    uint32_t start_pos = (is_swa != 0u && pos >= sliding_window) ? (pos + 1u - sliding_window) : 0u;
    uint32_t n_attend = (is_swa != 0u) ? (pos - start_pos + 1u) : (full_idx + 1u);
    uint32_t n_splits = attn_num_splits(n_attend, max_splits);
    if (n_splits <= 1u) {
        return;
    }
    uint32_t h = blockIdx.x;
    uint32_t d = threadIdx.x;
    if (h >= n_head || d >= head_dim) {
        return;
    }
    uint32_t base = h * max_splits;
    float sink = sinks[h];
    float m_max = sink;
    for (uint32_t s = 0u; s < n_splits; s++) {
        float ls = split_l[base + s];
        float ms = split_m[base + s];
        if (ls > 0.0f && ms > m_max) {
            m_max = ms;
        }
    }
    float denom = expf(sink - m_max);
    float acc = 0.0f;
    for (uint32_t s = 0u; s < n_splits; s++) {
        float ls = split_l[base + s];
        if (ls > 0.0f) {
            float sc = expf(split_m[base + s] - m_max);
            denom += ls * sc;
            acc = fmaf(split_o[(uint64_t)(base + s) * head_dim + d], sc, acc);
        }
    }
    uint32_t out_idx = h * head_dim + d;
    attn_o[out_idx] = (acc / denom) * sigmoid_f32(gate_vec[out_idx]);
}

template<bool BF16_W>
__device__ __forceinline__ void moe_router_top8_impl(
    const void *w,
    const float *x,
    const float *exp_probs_b,
    uint32_t n_in,
    uint32_t n_exp,
    uint32_t top_k,
    float route_scale,
    float *router_logits,
    uint32_t *done_cnt,
    uint32_t *sel_ids,
    float *sel_weights
) {
    __shared__ float s_part[2];
    __shared__ uint32_t s_last;
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t n4 = n_in >> 2;
    const float4 *x4 = (const float4 *)x;

    uint32_t r = blockIdx.x;
    if (r < n_exp) {
        uint64_t row_off4 = (uint64_t)r * n4;
        float acc = 0.0f;
        for (uint32_t i = tid; i < n4; i += 64u) {
            float4 xv = x4[i];
            float4 wv = load_w4<BF16_W>(w, row_off4 + i);
            acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0u) {
            s_part[wid] = acc;
        }
    }
    __syncthreads();
    if (tid == 0u) {
        if (r < n_exp) {
            __hip_atomic_store(&router_logits[r], s_part[0] + s_part[1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        __threadfence();
        uint32_t c = __hip_atomic_fetch_add(done_cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_last = (c + 1u == gridDim.x) ? 1u : 0u;
    }
    __syncthreads();
    if (s_last == 0u || wid != 0u) {
        return;
    }
    __threadfence();
    if (lane == 0u) {
        __hip_atomic_store(done_cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }

    float p[4];
    float s[4];
    uint32_t id[4];
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; j++) {
        uint32_t e = j * 32u + lane;
        id[j] = e;
        if (e < n_exp) {
            float rl = __hip_atomic_load(&router_logits[e], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            float prob = sigmoid_f32(rl);
            p[j] = prob;
            s[j] = prob + exp_probs_b[e];
        } else {
            p[j] = 0.0f;
            s[j] = -INFINITY;
        }
    }

    uint32_t out_ids[8];
    float out_probs[8];
    for (uint32_t k = 0u; k < top_k; k++) {
        float bv = s[0];
        uint32_t bi = id[0];
        float bp = p[0];
        #pragma unroll
        for (uint32_t j = 1u; j < 4u; j++) {
            if (s[j] > bv || (s[j] == bv && id[j] < bi)) {
                bv = s[j];
                bi = id[j];
                bp = p[j];
            }
        }
        for (uint32_t off = 16u; off > 0u; off >>= 1) {
            float ov = __shfl_xor(bv, off, 32);
            uint32_t oi = __shfl_xor(bi, off, 32);
            float op = __shfl_xor(bp, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
                bp = op;
            }
        }
        out_ids[k] = bi;
        out_probs[k] = bp;
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; j++) {
            if (id[j] == bi) {
                s[j] = -INFINITY;
            }
        }
    }

    if (lane == 0u) {
        float w_sum = 1.0e-20f;
        for (uint32_t k = 0u; k < top_k; k++) {
            w_sum += out_probs[k];
        }
        float scale = route_scale / w_sum;
        for (uint32_t k = 0u; k < top_k; k++) {
            sel_ids[k] = out_ids[k];
            sel_weights[k] = out_probs[k] * scale;
        }
    }
}

extern "C" __global__ void moe_router_top8_f32(
    const float *w, const float *x, const float *exp_probs_b,
    uint32_t n_in, uint32_t n_exp, uint32_t top_k, float route_scale,
    float *router_logits, uint32_t *done_cnt, uint32_t *sel_ids, float *sel_weights
) {
    moe_router_top8_impl<false>(w, x, exp_probs_b, n_in, n_exp, top_k, route_scale, router_logits, done_cnt, sel_ids, sel_weights);
}

extern "C" __global__ void moe_router_top8_bf16(
    const uint16_t *w, const float *x, const float *exp_probs_b,
    uint32_t n_in, uint32_t n_exp, uint32_t top_k, float route_scale,
    float *router_logits, uint32_t *done_cnt, uint32_t *sel_ids, float *sel_weights
) {
    moe_router_top8_impl<true>(w, x, exp_probs_b, n_in, n_exp, top_k, route_scale, router_logits, done_cnt, sel_ids, sel_weights);
}

__device__ __forceinline__ float nvfp4_subblock_dot_fdot2(
    uint8_t d_raw,
    uint2 q,
    half2_v x01,
    half2_v x23,
    half2_v x45,
    half2_v x67,
    half2_v x89,
    half2_v xab,
    half2_v xcd,
    half2_v xef
) {
    const uint32_t lut_lo = 0x3E3C3800u;
    const uint32_t lut_hi = 0x46444240u;
    float s = 0.0f;

    uint32_t q0 = q.x;
    uint32_t hi0 = __builtin_amdgcn_perm(lut_hi, lut_lo, q0 & 0x07070707u) | ((q0 & 0x08080808u) << 4);
    uint32_t w01 = __builtin_amdgcn_perm(0u, hi0, 0x01040004u);
    uint32_t w23 = __builtin_amdgcn_perm(0u, hi0, 0x03040204u);
    half2_v hw01, hw23;
    memcpy(&hw01, &w01, 4);
    memcpy(&hw23, &w23, 4);
    s = __builtin_amdgcn_fdot2(hw01, x01, s, false);
    s = __builtin_amdgcn_fdot2(hw23, x23, s, false);

    uint32_t q0h = q0 >> 4;
    uint32_t hi1 = __builtin_amdgcn_perm(lut_hi, lut_lo, q0h & 0x07070707u) | ((q0h & 0x08080808u) << 4);
    uint32_t w89 = __builtin_amdgcn_perm(0u, hi1, 0x01040004u);
    uint32_t wab = __builtin_amdgcn_perm(0u, hi1, 0x03040204u);
    half2_v hw89, hwab;
    memcpy(&hw89, &w89, 4);
    memcpy(&hwab, &wab, 4);
    s = __builtin_amdgcn_fdot2(hw89, x89, s, false);
    s = __builtin_amdgcn_fdot2(hwab, xab, s, false);

    uint32_t q1 = q.y;
    uint32_t hi2 = __builtin_amdgcn_perm(lut_hi, lut_lo, q1 & 0x07070707u) | ((q1 & 0x08080808u) << 4);
    uint32_t w45 = __builtin_amdgcn_perm(0u, hi2, 0x01040004u);
    uint32_t w67 = __builtin_amdgcn_perm(0u, hi2, 0x03040204u);
    half2_v hw45, hw67;
    memcpy(&hw45, &w45, 4);
    memcpy(&hw67, &w67, 4);
    s = __builtin_amdgcn_fdot2(hw45, x45, s, false);
    s = __builtin_amdgcn_fdot2(hw67, x67, s, false);

    uint32_t q1h = q1 >> 4;
    uint32_t hi3 = __builtin_amdgcn_perm(lut_hi, lut_lo, q1h & 0x07070707u) | ((q1h & 0x08080808u) << 4);
    uint32_t wcd = __builtin_amdgcn_perm(0u, hi3, 0x01040004u);
    uint32_t wef = __builtin_amdgcn_perm(0u, hi3, 0x03040204u);
    half2_v hwcd, hwef;
    memcpy(&hwcd, &wcd, 4);
    memcpy(&hwef, &wef, 4);
    s = __builtin_amdgcn_fdot2(hwcd, xcd, s, false);
    s = __builtin_amdgcn_fdot2(hwef, xef, s, false);

    return ue4m3_to_f32(d_raw) * s;
}

extern "C" __global__ void moe_gate_up_situ_nvfp4(
    const uint8_t *gu_weights,
    const float *gu_scales,
    const float *moe_in,
    const uint32_t *sel_ids,
    uint32_t n_in,
    uint32_t d_ff,
    uint32_t top_k,
    uint64_t exp_byte_stride,
    float beta,
    float lb,
    float *hidden_out
) {
    __shared__ __fp16 sx[2304];
    const float4 *x4g = (const float4 *)moe_in;
    half2_v *sx2 = (half2_v *)sx;
    uint32_t n4 = n_in >> 2;
    for (uint32_t i = threadIdx.x; i < n4; i += 128u) {
        float4 v = x4g[i];
        sx2[i * 2u] = half2_v{ (__fp16)v.x, (__fp16)v.y };
        sx2[i * 2u + 1u] = half2_v{ (__fp16)v.z, (__fp16)v.w };
    }
    __syncthreads();

    uint32_t hw = threadIdx.x >> 4;
    uint32_t lane16 = threadIdx.x & 15u;
    uint32_t nb = n_in >> 6;
    uint64_t row_bytes = (uint64_t)nb * 36ull;
    uint32_t blk = lane16 >> 2;
    uint32_t sub = lane16 & 3u;
    uint32_t total = top_k * d_ff;
    uint32_t step = gridDim.x * 8u;
    __fp16 *hout = (__fp16 *)hidden_out;

    for (uint32_t idx = blockIdx.x * 8u + hw; idx < total; idx += step) {
        uint32_t k = idx / d_ff;
        uint32_t r = idx - k * d_ff;
        uint32_t e = sel_ids[k];
        float sc = (gu_scales != nullptr) ? gu_scales[e] : 1.0f;
        const uint8_t *exp_base = gu_weights + (uint64_t)e * exp_byte_stride;
        const uint8_t *wg = exp_base + (uint64_t)r * row_bytes;
        const uint8_t *wu = exp_base + (uint64_t)(r + d_ff) * row_bytes;

        float acc_g = 0.0f;
        float acc_u = 0.0f;
        uint32_t b = blk;
        if (b < nb) {
            uint64_t boff = (uint64_t)b * 36ull;
            const uint8_t *bg = wg + boff;
            const uint8_t *bu = wu + boff;
            uint8_t dg = bg[sub];
            uint8_t du = bu[sub];
            const uint32_t *qpg = (const uint32_t *)(bg + 4u + sub * 8u);
            const uint32_t *qpu = (const uint32_t *)(bu + 4u + sub * 8u);
            uint2 qg = make_uint2(qpg[0], qpg[1]);
            uint2 qu = make_uint2(qpu[0], qpu[1]);
            #pragma unroll 1
            for (; b + 4u < nb; b += 4u) {
                uint64_t boff_n = (uint64_t)(b + 4u) * 36ull;
                const uint8_t *bg_n = wg + boff_n;
                const uint8_t *bu_n = wu + boff_n;
                uint8_t dg_n = bg_n[sub];
                uint8_t du_n = bu_n[sub];
                const uint32_t *qpg_n = (const uint32_t *)(bg_n + 4u + sub * 8u);
                const uint32_t *qpu_n = (const uint32_t *)(bu_n + 4u + sub * 8u);
                uint2 qg_n = make_uint2(qpg_n[0], qpg_n[1]);
                uint2 qu_n = make_uint2(qpu_n[0], qpu_n[1]);
                uint32_t xbase = (b << 5) + (sub << 3);
                half2_v x01 = sx2[xbase];
                half2_v x23 = sx2[xbase + 1u];
                half2_v x45 = sx2[xbase + 2u];
                half2_v x67 = sx2[xbase + 3u];
                half2_v x89 = sx2[xbase + 4u];
                half2_v xab = sx2[xbase + 5u];
                half2_v xcd = sx2[xbase + 6u];
                half2_v xef = sx2[xbase + 7u];
                acc_g += nvfp4_subblock_dot_fdot2(dg, qg, x01, x23, x45, x67, x89, xab, xcd, xef);
                acc_u += nvfp4_subblock_dot_fdot2(du, qu, x01, x23, x45, x67, x89, xab, xcd, xef);
                dg = dg_n;
                du = du_n;
                qg = qg_n;
                qu = qu_n;
            }
            uint32_t xbase = (b << 5) + (sub << 3);
            half2_v x01 = sx2[xbase];
            half2_v x23 = sx2[xbase + 1u];
            half2_v x45 = sx2[xbase + 2u];
            half2_v x67 = sx2[xbase + 3u];
            half2_v x89 = sx2[xbase + 4u];
            half2_v xab = sx2[xbase + 5u];
            half2_v xcd = sx2[xbase + 6u];
            half2_v xef = sx2[xbase + 7u];
            acc_g += nvfp4_subblock_dot_fdot2(dg, qg, x01, x23, x45, x67, x89, xab, xcd, xef);
            acc_u += nvfp4_subblock_dot_fdot2(du, qu, x01, x23, x45, x67, x89, xab, xcd, xef);
        }

        acc_g = halfwarp_reduce_sum(acc_g) * sc;
        acc_u = halfwarp_reduce_sum(acc_u) * sc;

        if (lane16 == 0u) {
            float act = (beta * tanhf(acc_g / beta)) * sigmoid_f32(acc_g);
            float lin = lb * tanhf(acc_u / lb);
            hout[idx] = (__fp16)(act * lin);
        }
    }
}

extern "C" __global__ void moe_down_accum_nvfp4(
    const uint8_t *down_weights,
    const float *down_scales,
    const float *hidden_in,
    const uint32_t *sel_ids,
    const float *sel_weights,
    uint32_t n_in,
    uint32_t n_out,
    uint32_t top_k,
    uint64_t exp_byte_stride,
    const float *conv_w,
    float *conv_state,
    const float *residual,
    float *out,
    const float *mix_blocks,
    uint32_t mix_n_blocks,
    const float *mix_cur,
    const float *mix_queries,
    uint32_t mix_n_queries,
    float *mix_out0,
    float *mix_out1,
    float *mix_out2,
    float *mix_copy_cur_dst,
    const float *mix_norm_w0,
    const float *mix_norm_w1,
    const float *mix_norm_w2,
    uint32_t mix_replicate_3,
    float *mix_inv_rms_out,
    const float *bank_blocks,
    uint32_t bank_n_blocks,
    const float *bank_cur,
    const float *bank_queries,
    float *bank_out,
    float *bank_inv_rms_out,
    uint32_t *mix_sync,
    float eps
) {
    __shared__ AttnResMix128Smem sm_mix;
    __shared__ uint32_t s_last;

    uint32_t tid = threadIdx.x;
    uint32_t grp = tid >> 2;
    uint32_t lane4 = tid & 3u;
    uint32_t r = blockIdx.x * 32u + grp;
    bool valid_r = r < n_out;

    uint32_t nb = n_in >> 6;
    uint64_t row_bytes = (uint64_t)nb * 36ull;
    uint32_t blk = lane4 >> 1;
    uint32_t half_b = lane4 & 1u;
    uint32_t sub0 = half_b * 2u;
    const __fp16 *hin = (const __fp16 *)hidden_in;
    const float4 *cw4 = (const float4 *)conv_w;

    float total = 0.0f;
    if (valid_r) {
        for (uint32_t k = 0u; k < top_k; k++) {
            uint32_t e = sel_ids[k];
            float sc = (down_scales != nullptr) ? down_scales[e] : 1.0f;
            float wk = sel_weights[k] * sc;
            const uint8_t *exp_base = down_weights + (uint64_t)e * exp_byte_stride;
            const uint8_t *w0 = exp_base + (uint64_t)r * row_bytes;
            const half2_v *x2 = (const half2_v *)(hin + (uint64_t)k * n_in);

            float acc = 0.0f;
            uint32_t b = blk;
            if (b < nb) {
                const uint8_t *bp = w0 + (uint64_t)b * 36ull;
                uint16_t d2;
                memcpy(&d2, bp + sub0, 2);
                uint4 q;
                memcpy(&q, bp + 4u + half_b * 16u, 16);
                #pragma unroll 1
                for (; b + 2u < nb; b += 2u) {
                    const uint8_t *bp_n = w0 + (uint64_t)(b + 2u) * 36ull;
                    uint16_t d2_n;
                    memcpy(&d2_n, bp_n + sub0, 2);
                    uint4 q_n;
                    memcpy(&q_n, bp_n + 4u + half_b * 16u, 16);
                    uint32_t xb0 = (b << 5) + (sub0 << 3);
                    acc += nvfp4_subblock_dot_fdot2(
                        (uint8_t)(d2 & 0xFFu), make_uint2(q.x, q.y),
                        x2[xb0], x2[xb0 + 1u], x2[xb0 + 2u], x2[xb0 + 3u],
                        x2[xb0 + 4u], x2[xb0 + 5u], x2[xb0 + 6u], x2[xb0 + 7u]
                    );
                    acc += nvfp4_subblock_dot_fdot2(
                        (uint8_t)(d2 >> 8), make_uint2(q.z, q.w),
                        x2[xb0 + 8u], x2[xb0 + 9u], x2[xb0 + 10u], x2[xb0 + 11u],
                        x2[xb0 + 12u], x2[xb0 + 13u], x2[xb0 + 14u], x2[xb0 + 15u]
                    );
                    d2 = d2_n;
                    q = q_n;
                }
                uint32_t xb0 = (b << 5) + (sub0 << 3);
                acc += nvfp4_subblock_dot_fdot2(
                    (uint8_t)(d2 & 0xFFu), make_uint2(q.x, q.y),
                    x2[xb0], x2[xb0 + 1u], x2[xb0 + 2u], x2[xb0 + 3u],
                    x2[xb0 + 4u], x2[xb0 + 5u], x2[xb0 + 6u], x2[xb0 + 7u]
                );
                acc += nvfp4_subblock_dot_fdot2(
                    (uint8_t)(d2 >> 8), make_uint2(q.z, q.w),
                    x2[xb0 + 8u], x2[xb0 + 9u], x2[xb0 + 10u], x2[xb0 + 11u],
                    x2[xb0 + 12u], x2[xb0 + 13u], x2[xb0 + 14u], x2[xb0 + 15u]
                );
            }
            total = fmaf(acc, wk, total);
        }
    }

    total += __shfl_xor(total, 2, 32);
    total += __shfl_xor(total, 1, 32);
    if (valid_r && lane4 == 0u) {
        uint32_t s0 = r * 3u;
        float p0 = conv_state[s0];
        float p1 = conv_state[s0 + 1u];
        float p2 = conv_state[s0 + 2u];
        conv_state[s0] = p1;
        conv_state[s0 + 1u] = p2;
        conv_state[s0 + 2u] = total;
        float4 wv0 = cw4[r];
        float y0 = (total + fmaf(p0, wv0.x, fmaf(p1, wv0.y, fmaf(p2, wv0.z, total * wv0.w)))) * 0.44721359549995793f;
        out[r] = residual[r] + y0;
    }

    if ((mix_queries == nullptr && bank_queries == nullptr) || mix_sync == nullptr) {
        return;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0u) {
        uint32_t done = __hip_atomic_fetch_add(mix_sync, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_last = (done + 1u == gridDim.x) ? 1u : 0u;
    }
    __syncthreads();
    if (s_last == 0u) {
        return;
    }
    if (tid == 0u) {
        __hip_atomic_store(mix_sync, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __threadfence();
    if (bank_queries != nullptr) {
        attn_res_mix_128_core(
            sm_mix, bank_blocks, bank_n_blocks, bank_cur, bank_queries, 4u, n_out, eps,
            bank_out, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0u, bank_inv_rms_out
        );
        __syncthreads();
    }
    if (mix_queries != nullptr) {
        attn_res_mix_128_core(
            sm_mix, mix_blocks, mix_n_blocks, mix_cur, mix_queries, mix_n_queries, n_out, eps,
            mix_out0, mix_out1, mix_out2, mix_copy_cur_dst, mix_norm_w0, mix_norm_w1, mix_norm_w2,
            mix_replicate_3, mix_inv_rms_out
        );
    }
}

extern "C" __global__ void moe_gate_up_situ_q8_0(
    const uint8_t *gu_weights,
    const float *gu_scales,
    const float *moe_in,
    const uint32_t *sel_ids,
    uint32_t n_in,
    uint32_t d_ff,
    uint32_t top_k,
    uint64_t exp_byte_stride,
    float beta,
    float lb,
    float *hidden_out
) {
    __shared__ float sx[2304];
    const float4 *x4g = (const float4 *)moe_in;
    float4 *sx4 = (float4 *)sx;
    uint32_t n4 = n_in >> 2;
    for (uint32_t i = threadIdx.x; i < n4; i += 128u) {
        sx4[i] = x4g[i];
    }
    __syncthreads();

    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t nb = n_in >> 5;
    uint64_t row_bytes = (uint64_t)nb * 34ull;
    uint32_t g = lane >> 1;
    uint32_t h = lane & 1u;
    uint32_t total = top_k * d_ff;
    uint32_t step = gridDim.x * 4u;

    for (uint32_t idx = blockIdx.x * 4u + wid; idx < total; idx += step) {
        uint32_t k = idx / d_ff;
        uint32_t r = idx - k * d_ff;
        uint32_t e = sel_ids[k];
        float sc = (gu_scales != nullptr) ? gu_scales[e] : 1.0f;
        const uint8_t *exp_base = gu_weights + (uint64_t)e * exp_byte_stride;
        const uint8_t *wg = exp_base + (uint64_t)r * row_bytes;
        const uint8_t *wu = exp_base + (uint64_t)(r + d_ff) * row_bytes;

        float acc_g = 0.0f;
        float acc_u = 0.0f;
        for (uint32_t b = g; b < nb; b += 16u) {
            uint32_t xb = (b << 3) + (h << 2);
            float4 xv0 = sx4[xb];
            float4 xv1 = sx4[xb + 1u];
            float4 xv2 = sx4[xb + 2u];
            float4 xv3 = sx4[xb + 3u];
            uint64_t boff = (uint64_t)b * 34ull;
            acc_g += q8_0_block_half(wg + boff, h, xv0, xv1, xv2, xv3);
            acc_u += q8_0_block_half(wu + boff, h, xv0, xv1, xv2, xv3);
        }

        acc_g = warp_reduce_sum(acc_g) * sc;
        acc_u = warp_reduce_sum(acc_u) * sc;

        if (lane == 0u) {
            float act = (beta * tanhf(acc_g / beta)) * sigmoid_f32(acc_g);
            float lin = lb * tanhf(acc_u / lb);
            hidden_out[idx] = act * lin;
        }
    }
}

extern "C" __global__ void moe_down_accum_q8_0(
    const uint8_t *down_weights,
    const float *down_scales,
    const float *hidden_in,
    const uint32_t *sel_ids,
    const float *sel_weights,
    uint32_t n_in,
    uint32_t n_out,
    uint32_t top_k,
    uint64_t exp_byte_stride,
    const float *conv_w,
    float *conv_state,
    const float *residual,
    float *out,
    const float *mix_blocks,
    uint32_t mix_n_blocks,
    const float *mix_cur,
    const float *mix_queries,
    uint32_t mix_n_queries,
    float *mix_out0,
    float *mix_out1,
    float *mix_out2,
    float *mix_copy_cur_dst,
    const float *mix_norm_w0,
    const float *mix_norm_w1,
    const float *mix_norm_w2,
    uint32_t mix_replicate_3,
    float *mix_inv_rms_out,
    const float *bank_blocks,
    uint32_t bank_n_blocks,
    const float *bank_cur,
    const float *bank_queries,
    float *bank_out,
    float *bank_inv_rms_out,
    uint32_t *mix_sync,
    float eps
) {
    __shared__ AttnResMix128Smem sm_mix;
    __shared__ uint32_t s_last;

    uint32_t tid = threadIdx.x;
    uint32_t hw = tid >> 4;
    uint32_t lane16 = tid & 15u;
    uint32_t r = blockIdx.x * 8u + hw;
    bool valid_r = r < n_out;

    uint32_t nb = n_in >> 5;
    uint64_t row_bytes = (uint64_t)nb * 34ull;
    uint32_t g = lane16 >> 1;
    uint32_t h = lane16 & 1u;

    float total = 0.0f;
    if (valid_r) {
        for (uint32_t k = 0u; k < top_k; k++) {
            uint32_t e = sel_ids[k];
            float sc = (down_scales != nullptr) ? down_scales[e] : 1.0f;
            float wk = sel_weights[k] * sc;
            const uint8_t *exp_base = down_weights + (uint64_t)e * exp_byte_stride;
            const uint8_t *w0 = exp_base + (uint64_t)r * row_bytes;
            const float4 *hin4 = (const float4 *)(hidden_in + (uint64_t)k * n_in);

            float acc = 0.0f;
            for (uint32_t b = g; b < nb; b += 8u) {
                uint32_t xb = (b << 3) + (h << 2);
                acc += q8_0_block_half(
                    w0 + (uint64_t)b * 34ull, h,
                    hin4[xb], hin4[xb + 1u], hin4[xb + 2u], hin4[xb + 3u]
                );
            }
            total = fmaf(acc, wk, total);
        }
    }

    total = halfwarp_reduce_sum(total);
    if (valid_r && lane16 == 0u) {
        const float4 *cw4 = (const float4 *)conv_w;
        uint32_t s0 = r * 3u;
        float p0 = conv_state[s0];
        float p1 = conv_state[s0 + 1u];
        float p2 = conv_state[s0 + 2u];
        conv_state[s0] = p1;
        conv_state[s0 + 1u] = p2;
        conv_state[s0 + 2u] = total;
        float4 wv0 = cw4[r];
        float y0 = (total + fmaf(p0, wv0.x, fmaf(p1, wv0.y, fmaf(p2, wv0.z, total * wv0.w)))) * 0.44721359549995793f;
        out[r] = residual[r] + y0;
    }

    if ((mix_queries == nullptr && bank_queries == nullptr) || mix_sync == nullptr) {
        return;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0u) {
        uint32_t done = __hip_atomic_fetch_add(mix_sync, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_last = (done + 1u == gridDim.x) ? 1u : 0u;
    }
    __syncthreads();
    if (s_last == 0u) {
        return;
    }
    if (tid == 0u) {
        __hip_atomic_store(mix_sync, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __threadfence();
    if (bank_queries != nullptr) {
        attn_res_mix_128_core(
            sm_mix, bank_blocks, bank_n_blocks, bank_cur, bank_queries, 4u, n_out, eps,
            bank_out, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0u, bank_inv_rms_out
        );
        __syncthreads();
    }
    if (mix_queries != nullptr) {
        attn_res_mix_128_core(
            sm_mix, mix_blocks, mix_n_blocks, mix_cur, mix_queries, mix_n_queries, n_out, eps,
            mix_out0, mix_out1, mix_out2, mix_copy_cur_dst, mix_norm_w0, mix_norm_w1, mix_norm_w2,
            mix_replicate_3, mix_inv_rms_out
        );
    }
}

extern "C" __global__ void softcap_argmax_stage1(
    float *logits,
    uint32_t n,
    float cap,
    float *block_vals,
    uint32_t *block_ids
) {
    __shared__ float svals[256];
    __shared__ uint32_t sids[256];

    uint32_t tid = threadIdx.x;
    uint32_t stride = gridDim.x * 256u;
    float best_val = -INFINITY;
    uint32_t best_id = 0u;
    bool found = false;
    float inv_cap = (cap > 0.0f) ? (1.0f / cap) : 0.0f;

    for (uint32_t i = blockIdx.x * 256u + tid; i < n; i += stride) {
        float v = logits[i];
        if (cap > 0.0f) {
            v = cap * tanhf(v * inv_cap);
            logits[i] = v;
        }
        if (!isnan(v) && (!found || v > best_val || (v == best_val && i < best_id))) {
            best_val = v;
            best_id = i;
            found = true;
        }
    }

    svals[tid] = found ? best_val : -INFINITY;
    sids[tid] = found ? best_id : 0xFFFFFFFFu;
    __syncthreads();

    for (uint32_t s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            float bv = svals[tid + s];
            uint32_t bi = sids[tid + s];
            float av = svals[tid];
            uint32_t ai = sids[tid];
            if (bi != 0xFFFFFFFFu && (ai == 0xFFFFFFFFu || bv > av || (bv == av && bi < ai))) {
                svals[tid] = bv;
                sids[tid] = bi;
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        block_vals[blockIdx.x] = svals[0];
        block_ids[blockIdx.x] = sids[0];
    }
}

extern "C" __global__ void argmax_stage2(
    const float *block_vals,
    const uint32_t *block_ids,
    uint32_t n_blocks,
    uint32_t *out_id
) {
    __shared__ float svals[256];
    __shared__ uint32_t sids[256];

    uint32_t tid = threadIdx.x;
    if (tid < n_blocks) {
        svals[tid] = block_vals[tid];
        sids[tid] = block_ids[tid];
    } else {
        svals[tid] = -INFINITY;
        sids[tid] = 0xFFFFFFFFu;
    }
    __syncthreads();

    for (uint32_t s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            float bv = svals[tid + s];
            uint32_t bi = sids[tid + s];
            float av = svals[tid];
            uint32_t ai = sids[tid];
            if (bi != 0xFFFFFFFFu && (ai == 0xFFFFFFFFu || bv > av || (bv == av && bi < ai))) {
                svals[tid] = bv;
                sids[tid] = bi;
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        *out_id = (sids[0] == 0xFFFFFFFFu) ? 0u : sids[0];
    }
}


__device__ __forceinline__ void lds_barrier() {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

__device__ __forceinline__ half16_v load_half16_aligned(const __fp16 *p) {
    half16_v out;
    out.lo = *(const half8_v *)p;
    out.hi = *(const half8_v *)(p + 8u);
    return out;
}

__device__ __forceinline__ float halfwarp_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

extern "C" __global__ void embed_norm_q8_0_batch(
    const uint8_t *embd_weight,
    const float *norm_weight,
    const uint32_t *token_ids,
    uint32_t m_tokens,
    uint32_t d_model,
    float eps,
    float *out
) {
    __shared__ float smem[8];
    uint32_t t = blockIdx.x;
    if (t >= m_tokens) {
        return;
    }
    uint32_t tid = threadIdx.x;
    uint32_t token_id = token_ids[t];
    uint32_t nb = d_model >> 5;
    uint64_t row_bytes = (uint64_t)nb * 34ull;
    const uint8_t *row = embd_weight + (uint64_t)token_id * row_bytes;
    float *dst = out + (uint64_t)t * d_model;

    float sum_sq = 0.0f;
    for (uint32_t i = tid; i < d_model; i += 256u) {
        uint32_t b = i >> 5;
        uint32_t j = i & 31u;
        const uint8_t *bp = row + (uint64_t)b * 34ull;
        float d = f16_bytes_to_f32(bp);
        int8_t q = (int8_t)bp[2u + j];
        float v = (float)q * d;
        dst[i] = v;
        sum_sq = fmaf(v, v, sum_sq);
    }
    float total_sq = block_reduce_sum_256(sum_sq, smem);
    float inv = rsqrtf(total_sq / (float)d_model + eps);
    for (uint32_t i = tid; i < d_model; i += 256u) {
        dst[i] = (dst[i] * inv) * norm_weight[i];
    }
}

__device__ __forceinline__ float block_reduce_sum_192(float v, float *smem) {
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0u) {
        smem[wid] = v;
    }
    lds_barrier();
    if (wid == 0u) {
        float sum = (lane < 6u) ? smem[lane] : 0.0f;
        sum += __shfl_xor(sum, 4, 32);
        sum += __shfl_xor(sum, 2, 32);
        sum += __shfl_xor(sum, 1, 32);
        if (lane == 0u) {
            smem[0] = sum;
        }
    }
    lds_barrier();
    return smem[0];
}

extern "C" __global__ void rmsnorm_weighted_batch(
    const float *x0,
    const float *x1,
    const float *x2,
    const float *w0,
    const float *w1,
    const float *w2,
    uint32_t m_tokens,
    uint32_t n,
    float eps,
    __fp16 *out0,
    __fp16 *out1,
    __fp16 *out2
) {
    __shared__ float smem[6];
    uint32_t t = blockIdx.x;
    uint32_t c = blockIdx.y;
    if (t >= m_tokens) {
        return;
    }
    uint32_t tid = threadIdx.x;
    uint32_t n4 = n >> 2;
    const float *xb = (c == 0u) ? x0 : ((c == 1u) ? x1 : x2);
    const float *wb = (c == 0u) ? w0 : ((c == 1u) ? w1 : w2);
    __fp16 *ob = (c == 0u) ? out0 : ((c == 1u) ? out1 : out2);
    const float4 *x4 = (const float4 *)(xb + (uint64_t)t * n);
    const float4 *w4 = (const float4 *)wb;
    __fp16 *o_row = ob + (uint64_t)t * n;

    float sum_sq = 0.0f;
    for (uint32_t i = tid; i < n4; i += 192u) {
        float4 v = x4[i];
        sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
    }
    float total_sq = block_reduce_sum_192(sum_sq, smem);
    float inv = rsqrtf(total_sq / (float)n + eps);
    for (uint32_t i = tid; i < n4; i += 192u) {
        float4 v = x4[i];
        float4 wv = w4[i];
        float4 r = make_float4((v.x * inv) * wv.x, (v.y * inv) * wv.y, (v.z * inv) * wv.z, (v.w * inv) * wv.w);
        half2_v h0 = {(__fp16)r.x, (__fp16)r.y};
        half2_v h1 = {(__fp16)r.z, (__fp16)r.w};
        uint2 p;
        memcpy(&p.x, &h0, 4);
        memcpy(&p.y, &h1, 4);
        *(uint2 *)(o_row + (i << 2)) = p;
    }
}

__device__ __forceinline__ float4 load_f4_from_h4(const __fp16 *p) {
    uint2 pack = *(const uint2 *)p;
    __half2 h0, h1;
    memcpy(&h0, &pack.x, 4);
    memcpy(&h1, &pack.y, 4);
    float2 f0 = __half22float2(h0);
    float2 f1 = __half22float2(h1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ float block_reduce_sum_256_lds(float v, float *smem) {
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0u) {
        smem[wid] = v;
    }
    lds_barrier();
    if (wid == 0u) {
        float sum = (lane < 8u) ? smem[lane] : 0.0f;
        sum += __shfl_xor(sum, 4, 32);
        sum += __shfl_xor(sum, 2, 32);
        sum += __shfl_xor(sum, 1, 32);
        if (lane == 0u) {
            smem[0] = sum;
        }
    }
    lds_barrier();
    return smem[0];
}

extern "C" __global__ void attn_res_mix_batch(
    const __fp16 *blocks,
    uint32_t m_blocks,
    const float *cur,
    const float *queries,
    uint32_t n_queries,
    uint32_t m_tokens,
    uint32_t d_model,
    float eps,
    float *out,
    float *copy_cur_dst,
    const float *post_norm_w,
    uint32_t replicate_3,
    uint32_t only_last
) {
    __shared__ float smem[16][5][8];
    __shared__ float inv_rms[16];
    __shared__ float scores[4][16];
    __shared__ float w_eff[4][16];

    uint32_t t = (only_last == 1u) ? (m_tokens - 1u) : blockIdx.x;
    if (t >= m_tokens) {
        return;
    }
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t n4 = d_model >> 2;
    uint64_t block_stride = (uint64_t)m_tokens * d_model;
    uint64_t tok_off = (uint64_t)t * d_model;

    const float4 *cur4 = (const float4 *)(cur + tok_off);
    if (copy_cur_dst != nullptr) {
        float4 *dst4 = (float4 *)(copy_cur_dst + tok_off);
        for (uint32_t i = tid; i < n4; i += 256u) {
            dst4[i] = cur4[i];
        }
    }

    uint32_t n_states = m_blocks + 1u;
    float inv_sqrt_d = rsqrtf((float)d_model);
    const float4 *q0 = (const float4 *)queries;
    const float4 *q1 = (n_queries > 1u) ? (const float4 *)(queries + (uint64_t)d_model) : q0;
    const float4 *q2 = (n_queries > 2u) ? (const float4 *)(queries + (uint64_t)2u * d_model) : q0;
    const float4 *q3 = (n_queries > 3u) ? (const float4 *)(queries + (uint64_t)3u * d_model) : q0;

    for (uint32_t s = 0u; s < n_states; s++) {
        const __fp16 *bh = (s < m_blocks) ? (blocks + (uint64_t)(m_blocks - 1u - s) * block_stride + tok_off) : nullptr;
        float sum_sq = 0.0f;
        float d0 = 0.0f;
        float d1 = 0.0f;
        float d2 = 0.0f;
        float d3 = 0.0f;

        for (uint32_t i = tid; i < n4; i += 256u) {
            float4 v = (bh != nullptr) ? load_f4_from_h4(bh + (i << 2)) : cur4[i];
            sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
            float4 qv0 = q0[i];
            d0 = fmaf(qv0.x, v.x, fmaf(qv0.y, v.y, fmaf(qv0.z, v.z, fmaf(qv0.w, v.w, d0))));
            if (n_queries > 1u) {
                float4 qv1 = q1[i];
                d1 = fmaf(qv1.x, v.x, fmaf(qv1.y, v.y, fmaf(qv1.z, v.z, fmaf(qv1.w, v.w, d1))));
            }
            if (n_queries > 2u) {
                float4 qv2 = q2[i];
                d2 = fmaf(qv2.x, v.x, fmaf(qv2.y, v.y, fmaf(qv2.z, v.z, fmaf(qv2.w, v.w, d2))));
            }
            if (n_queries > 3u) {
                float4 qv3 = q3[i];
                d3 = fmaf(qv3.x, v.x, fmaf(qv3.y, v.y, fmaf(qv3.z, v.z, fmaf(qv3.w, v.w, d3))));
            }
        }
        sum_sq = warp_reduce_sum(sum_sq);
        d0 = warp_reduce_sum(d0);
        if (n_queries > 1u) { d1 = warp_reduce_sum(d1); }
        if (n_queries > 2u) { d2 = warp_reduce_sum(d2); }
        if (n_queries > 3u) { d3 = warp_reduce_sum(d3); }
        if (lane == 0u) {
            smem[s][0][wid] = sum_sq;
            smem[s][1][wid] = d0;
            if (n_queries > 1u) { smem[s][2][wid] = d1; }
            if (n_queries > 2u) { smem[s][3][wid] = d2; }
            if (n_queries > 3u) { smem[s][4][wid] = d3; }
        }
    }
    lds_barrier();

    if (wid == 0u) {
        for (uint32_t s = 0u; s < n_states; s++) {
            float tsq = (lane < 8u) ? smem[s][0][lane] : 0.0f;
            tsq += __shfl_xor(tsq, 4, 32);
            tsq += __shfl_xor(tsq, 2, 32);
            tsq += __shfl_xor(tsq, 1, 32);
            float inv = rsqrtf(tsq / (float)d_model + eps);
            float td0 = (lane < 8u) ? smem[s][1][lane] : 0.0f;
            td0 += __shfl_xor(td0, 4, 32);
            td0 += __shfl_xor(td0, 2, 32);
            td0 += __shfl_xor(td0, 1, 32);
            if (lane == 0u) {
                inv_rms[s] = inv;
                scores[0][s] = (td0 * inv) * inv_sqrt_d;
            }
            if (n_queries > 1u) {
                float td1 = (lane < 8u) ? smem[s][2][lane] : 0.0f;
                td1 += __shfl_xor(td1, 4, 32);
                td1 += __shfl_xor(td1, 2, 32);
                td1 += __shfl_xor(td1, 1, 32);
                if (lane == 0u) { scores[1][s] = (td1 * inv) * inv_sqrt_d; }
            }
            if (n_queries > 2u) {
                float td2 = (lane < 8u) ? smem[s][3][lane] : 0.0f;
                td2 += __shfl_xor(td2, 4, 32);
                td2 += __shfl_xor(td2, 2, 32);
                td2 += __shfl_xor(td2, 1, 32);
                if (lane == 0u) { scores[2][s] = (td2 * inv) * inv_sqrt_d; }
            }
            if (n_queries > 3u) {
                float td3 = (lane < 8u) ? smem[s][4][lane] : 0.0f;
                td3 += __shfl_xor(td3, 4, 32);
                td3 += __shfl_xor(td3, 2, 32);
                td3 += __shfl_xor(td3, 1, 32);
                if (lane == 0u) { scores[3][s] = (td3 * inv) * inv_sqrt_d; }
            }
        }
        if (lane == 0u) {
            for (uint32_t q = 0u; q < n_queries; q++) {
                float max_s = scores[q][0];
                for (uint32_t s = 1u; s < n_states; s++) {
                    if (scores[q][s] > max_s) {
                        max_s = scores[q][s];
                    }
                }
                float denom = 0.0f;
                for (uint32_t s = 0u; s < n_states; s++) {
                    float ex = expf(scores[q][s] - max_s);
                    w_eff[q][s] = ex;
                    denom += ex;
                }
                float inv_denom = 1.0f / denom;
                for (uint32_t s = 0u; s < n_states; s++) {
                    w_eff[q][s] = (w_eff[q][s] * inv_denom) * inv_rms[s];
                }
            }
        }
    }
    lds_barrier();

    uint64_t out_tok_off = (only_last == 1u) ? 0ull : tok_off;
    uint64_t out_q_stride = (only_last == 1u) ? (uint64_t)d_model : block_stride;
    uint64_t out_q_stride4 = out_q_stride >> 2;

    if (n_queries == 1u) {
        float4 *dst4 = (float4 *)(out + out_tok_off);
        if (post_norm_w != nullptr && n4 <= 768u) {
            float4 acc_r[3];
            float out_sum_sq = 0.0f;
            #pragma unroll
            for (uint32_t k = 0u; k < 3u; k++) {
                uint32_t i = tid + k * 256u;
                float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (i < n4) {
                    for (uint32_t s = 0u; s < m_blocks; s++) {
                        float4 v = load_f4_from_h4(blocks + (uint64_t)(m_blocks - 1u - s) * block_stride + tok_off + (i << 2));
                        float w = w_eff[0][s];
                        acc.x = fmaf(w, v.x, acc.x);
                        acc.y = fmaf(w, v.y, acc.y);
                        acc.z = fmaf(w, v.z, acc.z);
                        acc.w = fmaf(w, v.w, acc.w);
                    }
                    {
                        float4 v = cur4[i];
                        float w = w_eff[0][m_blocks];
                        acc.x = fmaf(w, v.x, acc.x);
                        acc.y = fmaf(w, v.y, acc.y);
                        acc.z = fmaf(w, v.z, acc.z);
                        acc.w = fmaf(w, v.w, acc.w);
                    }
                    out_sum_sq = fmaf(acc.x, acc.x, fmaf(acc.y, acc.y, fmaf(acc.z, acc.z, fmaf(acc.w, acc.w, out_sum_sq))));
                }
                acc_r[k] = acc;
            }
            float total_out_sq = block_reduce_sum_256_lds(out_sum_sq, smem[0][0]);
            float out_inv = rsqrtf(total_out_sq / (float)d_model + eps);
            const float4 *nw4 = (const float4 *)post_norm_w;
            if (only_last == 0u) {
                __fp16 *dst_h = ((__fp16 *)out) + out_tok_off;
                #pragma unroll
                for (uint32_t k = 0u; k < 3u; k++) {
                    uint32_t i = tid + k * 256u;
                    if (i < n4) {
                        float4 v = acc_r[k];
                        float4 nw = nw4[i];
                        float4 r = make_float4(
                            (v.x * out_inv) * nw.x,
                            (v.y * out_inv) * nw.y,
                            (v.z * out_inv) * nw.z,
                            (v.w * out_inv) * nw.w
                        );
                        half2_v h0 = {(__fp16)r.x, (__fp16)r.y};
                        half2_v h1 = {(__fp16)r.z, (__fp16)r.w};
                        uint2 p;
                        memcpy(&p.x, &h0, 4);
                        memcpy(&p.y, &h1, 4);
                        *(uint2 *)(dst_h + (i << 2)) = p;
                    }
                }
            } else {
                #pragma unroll
                for (uint32_t k = 0u; k < 3u; k++) {
                    uint32_t i = tid + k * 256u;
                    if (i < n4) {
                        float4 v = acc_r[k];
                        float4 nw = nw4[i];
                        dst4[i] = make_float4(
                            (v.x * out_inv) * nw.x,
                            (v.y * out_inv) * nw.y,
                            (v.z * out_inv) * nw.z,
                            (v.w * out_inv) * nw.w
                        );
                    }
                }
            }
            return;
        }
        float out_sum_sq = 0.0f;
        for (uint32_t i = tid; i < n4; i += 256u) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint32_t s = 0u; s < m_blocks; s++) {
                float4 v = load_f4_from_h4(blocks + (uint64_t)(m_blocks - 1u - s) * block_stride + tok_off + (i << 2));
                float w = w_eff[0][s];
                acc.x = fmaf(w, v.x, acc.x);
                acc.y = fmaf(w, v.y, acc.y);
                acc.z = fmaf(w, v.z, acc.z);
                acc.w = fmaf(w, v.w, acc.w);
            }
            {
                float4 v = cur4[i];
                float w = w_eff[0][m_blocks];
                acc.x = fmaf(w, v.x, acc.x);
                acc.y = fmaf(w, v.y, acc.y);
                acc.z = fmaf(w, v.z, acc.z);
                acc.w = fmaf(w, v.w, acc.w);
            }
            dst4[i] = acc;
            if (replicate_3 != 0u) {
                dst4[i + out_q_stride4] = acc;
                dst4[i + 2u * out_q_stride4] = acc;
            }
            if (post_norm_w != nullptr) {
                out_sum_sq = fmaf(acc.x, acc.x, fmaf(acc.y, acc.y, fmaf(acc.z, acc.z, fmaf(acc.w, acc.w, out_sum_sq))));
            }
        }
        if (post_norm_w != nullptr) {
            float total_out_sq = block_reduce_sum_256_lds(out_sum_sq, smem[0][0]);
            float out_inv = rsqrtf(total_out_sq / (float)d_model + eps);
            const float4 *nw4 = (const float4 *)post_norm_w;
            for (uint32_t i = tid; i < n4; i += 256u) {
                float4 v = dst4[i];
                float4 nw = nw4[i];
                dst4[i] = make_float4(
                    (v.x * out_inv) * nw.x,
                    (v.y * out_inv) * nw.y,
                    (v.z * out_inv) * nw.z,
                    (v.w * out_inv) * nw.w
                );
            }
        }
        return;
    }

    float4 *dst0 = (float4 *)(out + out_tok_off);
    float4 *dst1 = dst0 + out_q_stride4;
    float4 *dst2 = dst0 + 2u * out_q_stride4;
    float4 *dst3 = dst0 + 3u * out_q_stride4;
    for (uint32_t i = tid; i < n4; i += 256u) {
        float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 a2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 a3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t s = 0u; s < n_states; s++) {
            float4 v = (s < m_blocks)
                ? load_f4_from_h4(blocks + (uint64_t)(m_blocks - 1u - s) * block_stride + tok_off + (i << 2))
                : cur4[i];
            float w0 = w_eff[0][s];
            a0.x = fmaf(w0, v.x, a0.x); a0.y = fmaf(w0, v.y, a0.y); a0.z = fmaf(w0, v.z, a0.z); a0.w = fmaf(w0, v.w, a0.w);
            float w1 = w_eff[1][s];
            a1.x = fmaf(w1, v.x, a1.x); a1.y = fmaf(w1, v.y, a1.y); a1.z = fmaf(w1, v.z, a1.z); a1.w = fmaf(w1, v.w, a1.w);
            if (n_queries > 2u) {
                float w2 = w_eff[2][s];
                a2.x = fmaf(w2, v.x, a2.x); a2.y = fmaf(w2, v.y, a2.y); a2.z = fmaf(w2, v.z, a2.z); a2.w = fmaf(w2, v.w, a2.w);
            }
            if (n_queries > 3u) {
                float w3 = w_eff[3][s];
                a3.x = fmaf(w3, v.x, a3.x); a3.y = fmaf(w3, v.y, a3.y); a3.z = fmaf(w3, v.z, a3.z); a3.w = fmaf(w3, v.w, a3.w);
            }
        }
        dst0[i] = a0;
        dst1[i] = a1;
        if (n_queries > 2u) { dst2[i] = a2; }
        if (n_queries > 3u) { dst3[i] = a3; }
    }
}

template<bool BF16_W>
__device__ __forceinline__ void loop_ctrl_down_batch_impl(
    const void *w0,
    const void *w1,
    const void *w2,
    const float *a_base,
    const float *b_base,
    uint32_t M,
    uint32_t N,
    uint32_t d_model,
    float eps,
    float *out_base
) {
    __shared__ __fp16 sA[64][72];
    __shared__ __fp16 sB[64][72];
    __shared__ float s_inv[64];

    uint32_t cid = blockIdx.z;
    const void *w = (cid == 0u) ? w0 : ((cid == 1u) ? w1 : w2);
    const float *a = a_base + (uint64_t)cid * M * d_model;
    const float *b = b_base + (uint64_t)cid * M * d_model;
    float *out = out_base + (uint64_t)cid * M * N;

    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t wm = (wid >> 1) * 32u;
    uint32_t wn = (wid & 1u) * 32u;
    uint32_t lr = lane & 15u;
    uint32_t half_id = lane >> 4;
    uint32_t r_grp = tid >> 4;
    uint32_t c4 = (tid & 15u) << 2;

    uint32_t m0 = blockIdx.x * 64u;
    uint32_t n0 = blockIdx.y * 64u;
    uint32_t m_tile = (m0 + 64u <= M) ? 64u : (M - m0);
    bool do_m0 = wm < m_tile;
    bool do_m1 = (wm + 16u) < m_tile;

    uint32_t K = 2u * d_model;
    uint32_t K4 = K >> 2;
    uint32_t dm4 = d_model >> 2;
    float8_v acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            acc[i][j] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }
    float sq[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t k0 = 0u; k0 < d_model; k0 += 64u) {
        uint32_t k0_4 = k0 >> 2;
        uint32_t c4_4 = c4 >> 2;
        #pragma unroll
        for (uint32_t rb = 0u; rb < 8u; rb++) {
            uint32_t r = rb * 8u + r_grp;
            if (r < m_tile && k0 + c4 < d_model) {
                float4 av = *(const float4 *)(a + (uint64_t)(m0 + r) * d_model + k0 + c4);
                sq[rb] = fmaf(av.x, av.x, fmaf(av.y, av.y, fmaf(av.z, av.z, fmaf(av.w, av.w, sq[rb]))));
                store_f4_as_h4_base(&sA[r][c4], av);
            } else {
                *(uint2 *)&sA[r][c4] = make_uint2(0u, 0u);
            }
            uint32_t gn = n0 + r;
            if (gn < N && k0 + c4 < d_model) {
                store_f4_as_h4_base(&sB[r][c4], load_w4<BF16_W>(w, (uint64_t)gn * K4 + k0_4 + c4_4));
            } else {
                *(uint2 *)&sB[r][c4] = make_uint2(0u, 0u);
            }
        }
        lds_barrier();

        if (do_m0) {
            #pragma unroll
            for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
                half16_v a0 = load_half16_aligned(&sA[wm + lr][ks]);
                half16_v b0 = load_half16_aligned(&sB[wn + lr][ks]);
                half16_v b1 = load_half16_aligned(&sB[wn + 16u + lr][ks]);
                acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[0][0]);
                acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, acc[0][1]);
                if (do_m1) {
                    half16_v a1 = load_half16_aligned(&sA[wm + 16u + lr][ks]);
                    acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, acc[1][0]);
                    acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[1][1]);
                }
            }
        }
        lds_barrier();
    }

    #pragma unroll
    for (uint32_t rb = 0u; rb < 8u; rb++) {
        uint32_t r = rb * 8u + r_grp;
        float tot = halfwarp_reduce_sum(sq[rb]);
        if ((tid & 15u) == 0u && r < m_tile) {
            s_inv[r] = rsqrtf(tot / (float)d_model + eps);
        }
    }
    lds_barrier();

    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
        #pragma unroll
        for (int ni = 0; ni < 2; ni++) {
            uint32_t c0 = n0 + wn + (uint32_t)ni * 16u + lr;
            if (c0 < N) {
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    uint32_t lr_m = wm + (uint32_t)mi * 16u + (uint32_t)i * 2u + half_id;
                    if (lr_m < m_tile) {
                        out[(uint64_t)(m0 + lr_m) * N + c0] = acc[mi][ni][i] * s_inv[lr_m];
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 2; i++) {
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            acc[i][j] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }
    #pragma unroll
    for (int rb = 0; rb < 8; rb++) {
        sq[rb] = 0.0f;
    }

    for (uint32_t k0 = 0u; k0 < d_model; k0 += 64u) {
        uint32_t k0_4 = k0 >> 2;
        uint32_t c4_4 = c4 >> 2;
        #pragma unroll
        for (uint32_t rb = 0u; rb < 8u; rb++) {
            uint32_t r = rb * 8u + r_grp;
            if (r < m_tile && k0 + c4 < d_model) {
                float4 bv = *(const float4 *)(b + (uint64_t)(m0 + r) * d_model + k0 + c4);
                sq[rb] = fmaf(bv.x, bv.x, fmaf(bv.y, bv.y, fmaf(bv.z, bv.z, fmaf(bv.w, bv.w, sq[rb]))));
                store_f4_as_h4_base(&sA[r][c4], bv);
            } else {
                *(uint2 *)&sA[r][c4] = make_uint2(0u, 0u);
            }
            uint32_t gn = n0 + r;
            if (gn < N && k0 + c4 < d_model) {
                store_f4_as_h4_base(&sB[r][c4], load_w4<BF16_W>(w, (uint64_t)gn * K4 + dm4 + k0_4 + c4_4));
            } else {
                *(uint2 *)&sB[r][c4] = make_uint2(0u, 0u);
            }
        }
        lds_barrier();

        if (do_m0) {
            #pragma unroll
            for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
                half16_v a0 = load_half16_aligned(&sA[wm + lr][ks]);
                half16_v b0 = load_half16_aligned(&sB[wn + lr][ks]);
                half16_v b1 = load_half16_aligned(&sB[wn + 16u + lr][ks]);
                acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[0][0]);
                acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, acc[0][1]);
                if (do_m1) {
                    half16_v a1 = load_half16_aligned(&sA[wm + 16u + lr][ks]);
                    acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, acc[1][0]);
                    acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[1][1]);
                }
            }
        }
        lds_barrier();
    }

    #pragma unroll
    for (uint32_t rb = 0u; rb < 8u; rb++) {
        uint32_t r = rb * 8u + r_grp;
        float tot = halfwarp_reduce_sum(sq[rb]);
        if ((tid & 15u) == 0u && r < m_tile) {
            s_inv[r] = rsqrtf(tot / (float)d_model + eps);
        }
    }
    lds_barrier();

    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
        #pragma unroll
        for (int ni = 0; ni < 2; ni++) {
            uint32_t c0 = n0 + wn + (uint32_t)ni * 16u + lr;
            if (c0 < N) {
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    uint32_t lr_m = wm + (uint32_t)mi * 16u + (uint32_t)i * 2u + half_id;
                    if (lr_m < m_tile) {
                        out[(uint64_t)(m0 + lr_m) * N + c0] += acc[mi][ni][i] * s_inv[lr_m];
                    }
                }
            }
        }
    }
}

extern "C" __global__ void loop_ctrl_down_batch(
    const float *w0, const float *w1, const float *w2,
    const float *a_base, const float *b_base,
    uint32_t M, uint32_t N, uint32_t d_model, float eps, float *out_base
) {
    loop_ctrl_down_batch_impl<false>(w0, w1, w2, a_base, b_base, M, N, d_model, eps, out_base);
}

extern "C" __global__ void loop_ctrl_down_batch_bf16(
    const uint16_t *w0, const uint16_t *w1, const uint16_t *w2,
    const float *a_base, const float *b_base,
    uint32_t M, uint32_t N, uint32_t d_model, float eps, float *out_base
) {
    __shared__ __fp16 sA[2][32][72];
    __shared__ __fp16 sB[2][64][72];
    __shared__ float s_inv[32];

    uint32_t cid = blockIdx.z;
    const uint16_t *w = (cid == 0u) ? w0 : ((cid == 1u) ? w1 : w2);
    const float *a = a_base + (uint64_t)cid * M * d_model;
    const float *b = b_base + (uint64_t)cid * M * d_model;
    float *out = out_base + (uint64_t)cid * M * N;

    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t wm = (wid >> 1) * 16u;
    uint32_t wn = (wid & 1u) * 32u;
    uint32_t lr = lane & 15u;
    uint32_t half_id = lane >> 4;
    uint32_t r_grp = tid >> 4;
    uint32_t c4 = (tid & 15u) << 2;
    uint32_t c4_4 = tid & 15u;

    uint32_t m0 = blockIdx.x * 32u;
    uint32_t n0 = blockIdx.y * 64u;
    uint32_t m_tile = (m0 + 32u <= M) ? 32u : (M - m0);
    bool do_m = wm < m_tile;

    uint32_t K4 = (2u * d_model) >> 2;
    uint32_t dm4 = d_model >> 2;
    uint32_t nk = (d_model + 63u) >> 6;
    float8_v acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float8_v acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sq[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t ki = 0u; ki < nk; ki++) {
        uint32_t k0 = ki << 6;
        uint32_t k0_4 = k0 >> 2;
        uint32_t buf = ki & 1u;
        #pragma unroll
        for (uint32_t rb = 0u; rb < 4u; rb++) {
            uint32_t r = rb * 8u + r_grp;
            if (r < m_tile && k0 + c4 < d_model) {
                float4 av = *(const float4 *)(a + (uint64_t)(m0 + r) * d_model + k0 + c4);
                sq[rb] = fmaf(av.x, av.x, fmaf(av.y, av.y, fmaf(av.z, av.z, fmaf(av.w, av.w, sq[rb]))));
                store_f4_as_h4_base(&sA[buf][r][c4], av);
            } else {
                *(uint2 *)&sA[buf][r][c4] = make_uint2(0u, 0u);
            }
            uint32_t br0 = rb * 16u + r_grp;
            uint32_t gn0 = n0 + br0;
            if (gn0 < N && k0 + c4 < d_model) {
                store_f4_as_h4_base(&sB[buf][br0][c4], load_w4<true>(w, (uint64_t)gn0 * K4 + k0_4 + c4_4));
            } else {
                *(uint2 *)&sB[buf][br0][c4] = make_uint2(0u, 0u);
            }
            uint32_t br1 = br0 + 8u;
            uint32_t gn1 = n0 + br1;
            if (gn1 < N && k0 + c4 < d_model) {
                store_f4_as_h4_base(&sB[buf][br1][c4], load_w4<true>(w, (uint64_t)gn1 * K4 + k0_4 + c4_4));
            } else {
                *(uint2 *)&sB[buf][br1][c4] = make_uint2(0u, 0u);
            }
        }
        lds_barrier();

        if (do_m) {
            #pragma unroll
            for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
                half16_v a0 = load_half16_aligned(&sA[buf][wm + lr][ks]);
                half16_v b0 = load_half16_aligned(&sB[buf][wn + lr][ks]);
                half16_v b1 = load_half16_aligned(&sB[buf][wn + 16u + lr][ks]);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, acc1);
            }
        }
    }

    #pragma unroll
    for (uint32_t rb = 0u; rb < 4u; rb++) {
        uint32_t r = rb * 8u + r_grp;
        float tot = halfwarp_reduce_sum(sq[rb]);
        if ((tid & 15u) == 0u && r < m_tile) {
            s_inv[r] = rsqrtf(tot / (float)d_model + eps);
        }
    }
    lds_barrier();

    if (do_m) {
        uint32_t c0 = n0 + wn + lr;
        uint32_t c1 = c0 + 16u;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            uint32_t lr_m = wm + (uint32_t)i * 2u + half_id;
            if (lr_m < m_tile) {
                float iv = s_inv[lr_m];
                if (c0 < N) { out[(uint64_t)(m0 + lr_m) * N + c0] = acc0[i] * iv; }
                if (c1 < N) { out[(uint64_t)(m0 + lr_m) * N + c1] = acc1[i] * iv; }
            }
        }
    }

    acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int rb = 0; rb < 4; rb++) {
        sq[rb] = 0.0f;
    }

    for (uint32_t ki = 0u; ki < nk; ki++) {
        uint32_t k0 = ki << 6;
        uint32_t k0_4 = k0 >> 2;
        uint32_t buf = ki & 1u;
        #pragma unroll
        for (uint32_t rb = 0u; rb < 4u; rb++) {
            uint32_t r = rb * 8u + r_grp;
            if (r < m_tile && k0 + c4 < d_model) {
                float4 bv = *(const float4 *)(b + (uint64_t)(m0 + r) * d_model + k0 + c4);
                sq[rb] = fmaf(bv.x, bv.x, fmaf(bv.y, bv.y, fmaf(bv.z, bv.z, fmaf(bv.w, bv.w, sq[rb]))));
                store_f4_as_h4_base(&sA[buf][r][c4], bv);
            } else {
                *(uint2 *)&sA[buf][r][c4] = make_uint2(0u, 0u);
            }
            uint32_t br0 = rb * 16u + r_grp;
            uint32_t gn0 = n0 + br0;
            if (gn0 < N && k0 + c4 < d_model) {
                store_f4_as_h4_base(&sB[buf][br0][c4], load_w4<true>(w, (uint64_t)gn0 * K4 + dm4 + k0_4 + c4_4));
            } else {
                *(uint2 *)&sB[buf][br0][c4] = make_uint2(0u, 0u);
            }
            uint32_t br1 = br0 + 8u;
            uint32_t gn1 = n0 + br1;
            if (gn1 < N && k0 + c4 < d_model) {
                store_f4_as_h4_base(&sB[buf][br1][c4], load_w4<true>(w, (uint64_t)gn1 * K4 + dm4 + k0_4 + c4_4));
            } else {
                *(uint2 *)&sB[buf][br1][c4] = make_uint2(0u, 0u);
            }
        }
        lds_barrier();

        if (do_m) {
            #pragma unroll
            for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
                half16_v a0 = load_half16_aligned(&sA[buf][wm + lr][ks]);
                half16_v b0 = load_half16_aligned(&sB[buf][wn + lr][ks]);
                half16_v b1 = load_half16_aligned(&sB[buf][wn + 16u + lr][ks]);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, acc1);
            }
        }
    }

    #pragma unroll
    for (uint32_t rb = 0u; rb < 4u; rb++) {
        uint32_t r = rb * 8u + r_grp;
        float tot = halfwarp_reduce_sum(sq[rb]);
        if ((tid & 15u) == 0u && r < m_tile) {
            s_inv[r] = rsqrtf(tot / (float)d_model + eps);
        }
    }
    lds_barrier();

    if (do_m) {
        uint32_t c0 = n0 + wn + lr;
        uint32_t c1 = c0 + 16u;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            uint32_t lr_m = wm + (uint32_t)i * 2u + half_id;
            if (lr_m < m_tile) {
                float iv = s_inv[lr_m];
                if (c0 < N) { out[(uint64_t)(m0 + lr_m) * N + c0] += acc0[i] * iv; }
                if (c1 < N) { out[(uint64_t)(m0 + lr_m) * N + c1] += acc1[i] * iv; }
            }
        }
    }
}

template<bool BF16_W>
__device__ __forceinline__ void gemm_router_batch_impl(
    const void *w,
    const __fp16 *x,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float *out
) {
    __shared__ __fp16 sA[32][72];
    __shared__ __fp16 sB[32][72];

    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t wm = (wid >> 1) * 16u;
    uint32_t wn = (wid & 1u) * 16u;
    uint32_t lr = lane & 15u;

    uint32_t m0 = blockIdx.x * 32u;
    uint32_t n0 = blockIdx.y * 32u;
    uint32_t m_tile = (m0 + 32u <= M) ? 32u : (M - m0);
    uint32_t m_pad16 = (m_tile + 15u) & ~15u;
    bool do_m = wm < m_tile;
    uint32_t K4 = K >> 2;

    float8_v acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t k0 = 0u; k0 < K; k0 += 64u) {
        uint32_t k0_4 = k0 >> 2;
        for (uint32_t idx = tid; idx < m_pad16 * 8u; idx += 128u) {
            uint32_t r = idx >> 3;
            uint32_t c8 = (idx & 7u) << 3;
            if (r < m_tile && k0 + c8 < K) {
                *(uint4 *)&sA[r][c8] = *(const uint4 *)(x + (uint64_t)(m0 + r) * K + k0 + c8);
            } else {
                *(uint4 *)&sA[r][c8] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        for (uint32_t idx = tid; idx < 32u * 16u; idx += 128u) {
            uint32_t r = idx >> 4;
            uint32_t c4_4 = idx & 15u;
            uint32_t c4 = c4_4 << 2;
            uint32_t gn = n0 + r;
            if (gn < N && k0 + c4 < K) {
                store_f4_as_h4_base(&sB[r][c4], load_w4<BF16_W>(w, (uint64_t)gn * K4 + k0_4 + c4_4));
            } else {
                *(uint2 *)&sB[r][c4] = make_uint2(0u, 0u);
            }
        }
        lds_barrier();

        if (do_m) {
            #pragma unroll
            for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
                half16_v a = load_half16_aligned(&sA[wm + lr][ks]);
                half16_v b = load_half16_aligned(&sB[wn + lr][ks]);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
            }
        }
        lds_barrier();
    }

    uint32_t half_id = lane >> 4;
    uint32_t c = n0 + wn + lr;
    if (c < N) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            uint32_t r = m0 + wm + (uint32_t)i * 2u + half_id;
            if (r < M) {
                out[(uint64_t)r * N + c] = acc[i];
            }
        }
    }
}

extern "C" __global__ void gemm_f32_batch(
    const float *w, const __fp16 *x, uint32_t M, uint32_t N, uint32_t K, float *out
) {
    gemm_router_batch_impl<false>(w, x, M, N, K, out);
}

extern "C" __global__ void gemm_bf16_w_f16_x_batch(
    const uint16_t *w, const __fp16 *x, uint32_t M, uint32_t N, uint32_t K, float *out
) {
    gemm_router_batch_impl<true>(w, x, M, N, K, out);
}

extern "C" __global__ void gemm_bf16_batch(
    const uint16_t *w,
    const __fp16 *x,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float *out
) {
    __shared__ __fp16 sA[16][72];
    __shared__ __fp16 sB[32][72];

    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t wn = wid * 16u;
    uint32_t lr = lane & 15u;

    uint32_t m0 = blockIdx.x * 16u;
    uint32_t n0 = blockIdx.y * 32u;
    uint32_t m_tile = (m0 + 16u <= M) ? 16u : (M - m0);

    float8_v acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t k0 = 0u; k0 < K; k0 += 64u) {
        for (uint32_t idx = tid; idx < 16u * 8u; idx += 64u) {
            uint32_t r = idx >> 3;
            uint32_t c8 = (idx & 7u) << 3;
            if (r < m_tile && k0 + c8 < K) {
                *(uint4 *)&sA[r][c8] = *(const uint4 *)(x + (uint64_t)(m0 + r) * K + k0 + c8);
            } else {
                *(uint4 *)&sA[r][c8] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        for (uint32_t idx = tid; idx < 32u * 16u; idx += 64u) {
            uint32_t r = idx >> 4;
            uint32_t c4 = (idx & 15u) << 2;
            uint32_t gn = n0 + r;
            if (gn < N && k0 + c4 < K) {
                uint2 p = *(const uint2 *)(w + (uint64_t)gn * K + k0 + c4);
                float4 fv = make_float4(
                    bf16_to_f32((uint16_t)(p.x & 0xFFFFu)),
                    bf16_to_f32((uint16_t)(p.x >> 16)),
                    bf16_to_f32((uint16_t)(p.y & 0xFFFFu)),
                    bf16_to_f32((uint16_t)(p.y >> 16))
                );
                store_f4_as_h4_base(&sB[r][c4], fv);
            } else {
                *(uint2 *)&sB[r][c4] = make_uint2(0u, 0u);
            }
        }
        lds_barrier();

        #pragma unroll
        for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
            half16_v a0 = load_half16_aligned(&sA[lr][ks]);
            half16_v b0 = load_half16_aligned(&sB[wn + lr][ks]);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc);
        }
        lds_barrier();
    }

    uint32_t half_id = lane >> 4;
    uint32_t c = n0 + wn + lr;
    if (c < N) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            uint32_t r = m0 + (uint32_t)i * 2u + half_id;
            if (r < M) {
                out[(uint64_t)r * N + c] = acc[i];
            }
        }
    }
}

template<bool BF16_W>
__device__ __forceinline__ void loop_ctrl_apply_batch_impl(
    float *cur_base,
    const float *msg_base,
    const void *wg0,
    const void *wg1,
    const void *wg2,
    const void *wf0,
    const void *wf1,
    const void *wf2,
    const float *h_base,
    uint32_t M,
    uint32_t gate_rank,
    uint32_t d_model
) {
    __shared__ __fp16 sH[64][72];
    __shared__ __fp16 sWg[64][72];
    __shared__ __fp16 sWf[64][72];

    uint32_t cid = blockIdx.z;
    float *cur = cur_base + (uint64_t)cid * M * d_model;
    const float *msg = msg_base + (uint64_t)cid * M * d_model;
    const void *w_gain = (cid == 0u) ? wg0 : ((cid == 1u) ? wg1 : wg2);
    const void *w_forget = (cid == 0u) ? wf0 : ((cid == 1u) ? wf1 : wf2);
    const float *h = h_base + (uint64_t)cid * M * gate_rank;

    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t wm = (wid >> 1) * 32u;
    uint32_t wn = (wid & 1u) * 32u;
    uint32_t lr = lane & 15u;

    uint32_t m0 = blockIdx.x * 64u;
    uint32_t n0 = blockIdx.y * 64u;
    uint32_t m_tile = (m0 + 64u <= M) ? 64u : (M - m0);
    uint32_t m_pad16 = (m_tile + 15u) & ~15u;
    bool do_m0 = wm < m_tile;
    bool do_m1 = (wm + 16u) < m_tile;
    uint32_t gr4 = gate_rank >> 2;

    float8_v ga[2][2];
    float8_v fa[2][2];
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            ga[i][j] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            fa[i][j] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    for (uint32_t k0 = 0u; k0 < gate_rank; k0 += 64u) {
        uint32_t k0_4 = k0 >> 2;
        for (uint32_t idx = tid; idx < m_pad16 * 16u; idx += 128u) {
            uint32_t r = idx >> 4;
            uint32_t c4 = (idx & 15u) << 2;
            if (r < m_tile && k0 + c4 < gate_rank) {
                float4 hv = *(const float4 *)(h + (uint64_t)(m0 + r) * gate_rank + k0 + c4);
                store_f4_as_h4_base(&sH[r][c4], hv);
            } else {
                *(uint2 *)&sH[r][c4] = make_uint2(0u, 0u);
            }
        }
        for (uint32_t idx = tid; idx < 64u * 16u; idx += 128u) {
            uint32_t r = idx >> 4;
            uint32_t c4_4 = idx & 15u;
            uint32_t c4 = c4_4 << 2;
            uint32_t gn = n0 + r;
            if (gn < d_model && k0 + c4 < gate_rank) {
                uint64_t off4 = (uint64_t)gn * gr4 + k0_4 + c4_4;
                store_f4_as_h4_base(&sWg[r][c4], load_w4<BF16_W>(w_gain, off4));
                store_f4_as_h4_base(&sWf[r][c4], load_w4<BF16_W>(w_forget, off4));
            } else {
                *(uint2 *)&sWg[r][c4] = make_uint2(0u, 0u);
                *(uint2 *)&sWf[r][c4] = make_uint2(0u, 0u);
            }
        }
        lds_barrier();

        if (do_m0) {
            #pragma unroll
            for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
                half16_v h0 = load_half16_aligned(&sH[wm + lr][ks]);
                half16_v g0 = load_half16_aligned(&sWg[wn + lr][ks]);
                half16_v g1 = load_half16_aligned(&sWg[wn + 16u + lr][ks]);
                half16_v f0 = load_half16_aligned(&sWf[wn + lr][ks]);
                half16_v f1 = load_half16_aligned(&sWf[wn + 16u + lr][ks]);
                ga[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(h0, g0, ga[0][0]);
                ga[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(h0, g1, ga[0][1]);
                fa[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(h0, f0, fa[0][0]);
                fa[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(h0, f1, fa[0][1]);
                if (do_m1) {
                    half16_v h1 = load_half16_aligned(&sH[wm + 16u + lr][ks]);
                    ga[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(h1, g0, ga[1][0]);
                    ga[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(h1, g1, ga[1][1]);
                    fa[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(h1, f0, fa[1][0]);
                    fa[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(h1, f1, fa[1][1]);
                }
            }
        }
        if (k0 + 64u < gate_rank) {
            lds_barrier();
        }
    }

    uint32_t half_id = lane >> 4;
    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
        #pragma unroll
        for (int ni = 0; ni < 2; ni++) {
            uint32_t gn = n0 + wn + (uint32_t)ni * 16u + lr;
            if (gn < d_model) {
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    uint32_t gm = m0 + wm + (uint32_t)mi * 16u + (uint32_t)i * 2u + half_id;
                    if (gm < M) {
                        uint64_t off = (uint64_t)gm * d_model + gn;
                        float g = tanhf(ga[mi][ni][i]);
                        float f = tanhf(fa[mi][ni][i]);
                        float cv = cur[off];
                        cur[off] = (cv - f * cv) + g * msg[off];
                    }
                }
            }
        }
    }
}

extern "C" __global__ void loop_ctrl_apply_batch(
    float *cur_base, const float *msg_base,
    const float *wg0, const float *wg1, const float *wg2,
    const float *wf0, const float *wf1, const float *wf2,
    const float *h_base, uint32_t M, uint32_t gate_rank, uint32_t d_model
) {
    loop_ctrl_apply_batch_impl<false>(cur_base, msg_base, wg0, wg1, wg2, wf0, wf1, wf2, h_base, M, gate_rank, d_model);
}

extern "C" __global__ void loop_ctrl_apply_batch_bf16(
    float *cur_base, const float *msg_base,
    const uint16_t *wg0, const uint16_t *wg1, const uint16_t *wg2,
    const uint16_t *wf0, const uint16_t *wf1, const uint16_t *wf2,
    const float *h_base, uint32_t M, uint32_t gate_rank, uint32_t d_model
) {
    loop_ctrl_apply_batch_impl<true>(cur_base, msg_base, wg0, wg1, wg2, wf0, wf1, wf2, h_base, M, gate_rank, d_model);
}

__device__ __forceinline__ half2_v i8x2_to_h2_scaled(int8_t a, int8_t b, half2_v dh2) {
    half2_v h = {(__fp16)a, (__fp16)b};
    return h * dh2;
}

__device__ __forceinline__ void load_q8_quarter_regs(
    const uint8_t *bp,
    uint32_t q_off,
    bool valid,
    __fp16 &dh,
    uint32_t &q0,
    uint32_t &q1
) {
    if (valid) {
        memcpy(&dh, bp, 2);
        memcpy(&q0, bp + 2u + q_off, 4);
        memcpy(&q1, bp + 6u + q_off, 4);
    } else {
        dh = (__fp16)0.0f;
        q0 = 0u;
        q1 = 0u;
    }
}

__device__ __forceinline__ void unpack_q8_quarter_h8(__fp16 *dst, __fp16 dh, uint32_t q0, uint32_t q1) {
    half2_v dh2 = {dh, dh};
    half2_v v0 = i8x2_to_h2_scaled((int8_t)(q0 & 0xFFu), (int8_t)((q0 >> 8) & 0xFFu), dh2);
    half2_v v1 = i8x2_to_h2_scaled((int8_t)((q0 >> 16) & 0xFFu), (int8_t)((q0 >> 24) & 0xFFu), dh2);
    half2_v v2 = i8x2_to_h2_scaled((int8_t)(q1 & 0xFFu), (int8_t)((q1 >> 8) & 0xFFu), dh2);
    half2_v v3 = i8x2_to_h2_scaled((int8_t)((q1 >> 16) & 0xFFu), (int8_t)((q1 >> 24) & 0xFFu), dh2);
    uint4 pack;
    memcpy(&pack.x, &v0, 4);
    memcpy(&pack.y, &v1, 4);
    memcpy(&pack.z, &v2, 4);
    memcpy(&pack.w, &v3, 4);
    *(uint4 *)dst = pack;
}

__device__ __forceinline__ void load_q8_half_regs(
    const uint8_t *bp,
    uint32_t half_b,
    bool valid,
    __fp16 &dh,
    uint4 &qv
) {
    if (valid) {
        memcpy(&dh, bp, 2);
        memcpy(&qv, bp + 2u + (half_b << 4), 16);
    } else {
        dh = (__fp16)0.0f;
        qv = make_uint4(0u, 0u, 0u, 0u);
    }
}

__device__ __forceinline__ half16_v unpack_q8_half_to_half16(__fp16 dh, uint4 qv) {
    half2_v dh2 = {dh, dh};
    half2_v arr[8] = {
        i8x2_to_h2_scaled((int8_t)(qv.x & 0xFFu), (int8_t)((qv.x >> 8) & 0xFFu), dh2),
        i8x2_to_h2_scaled((int8_t)((qv.x >> 16) & 0xFFu), (int8_t)((qv.x >> 24) & 0xFFu), dh2),
        i8x2_to_h2_scaled((int8_t)(qv.y & 0xFFu), (int8_t)((qv.y >> 8) & 0xFFu), dh2),
        i8x2_to_h2_scaled((int8_t)((qv.y >> 16) & 0xFFu), (int8_t)((qv.y >> 24) & 0xFFu), dh2),
        i8x2_to_h2_scaled((int8_t)(qv.z & 0xFFu), (int8_t)((qv.z >> 8) & 0xFFu), dh2),
        i8x2_to_h2_scaled((int8_t)((qv.z >> 16) & 0xFFu), (int8_t)((qv.z >> 24) & 0xFFu), dh2),
        i8x2_to_h2_scaled((int8_t)(qv.w & 0xFFu), (int8_t)((qv.w >> 8) & 0xFFu), dh2),
        i8x2_to_h2_scaled((int8_t)((qv.w >> 16) & 0xFFu), (int8_t)((qv.w >> 24) & 0xFFu), dh2)
    };
    half16_v out;
    memcpy(&out, arr, 32);
    return out;
}

__device__ __forceinline__ void gemm_q8_0_wmma_128x128_f16_core(
    const uint8_t *w,
    const __fp16 *x,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t m0,
    uint32_t n0,
    float *out
) {
    __shared__ __fp16 sA[2][128][40];
    __shared__ __fp16 sB[2][128][40];

    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t wm = (wid >> 2) * 32u;
    uint32_t wn = (wid & 3u) * 32u;
    uint32_t lr = lane & 15u;

    uint32_t m_tile = (m0 + 128u <= M) ? 128u : (M - m0);
    uint32_t nb = K >> 5;
    uint64_t row_bytes = (uint64_t)nb * 34ull;

    float8_v acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            acc[i][j] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    bool do_m0 = wm < m_tile;
    bool do_m1 = (wm + 16u) < m_tile;

    uint32_t ar = tid >> 2;
    uint32_t ac8 = (tid & 3u) << 3;
    bool valid_a = ar < m_tile;

    uint32_t br = tid >> 2;
    uint32_t q_sub = tid & 3u;
    uint32_t b_cs = q_sub << 3;
    bool vr = (n0 + br) < N;
    const uint8_t *pw = w + (uint64_t)(n0 + br) * row_bytes;

    uint4 a_reg = (valid_a && (0u < nb))
        ? *(const uint4 *)(x + (uint64_t)(m0 + ar) * K + ac8)
        : make_uint4(0u, 0u, 0u, 0u);
    __fp16 dh;
    uint32_t q0, q1;
    load_q8_quarter_regs(pw, q_sub << 3, vr && (0u < nb), dh, q0, q1);

    for (uint32_t b = 0u; b < nb; b++) {
        uint32_t buf = b & 1u;
        *(uint4 *)&sA[buf][ar][ac8] = a_reg;
        unpack_q8_quarter_h8(&sB[buf][br][b_cs], dh, q0, q1);
        lds_barrier();

        if (b + 1u < nb) {
            uint32_t k_next = (b + 1u) << 5;
            a_reg = valid_a
                ? *(const uint4 *)(x + (uint64_t)(m0 + ar) * K + k_next + ac8)
                : make_uint4(0u, 0u, 0u, 0u);
            load_q8_quarter_regs(pw + (uint64_t)(b + 1u) * 34ull, q_sub << 3, vr, dh, q0, q1);
        }

        if (do_m0) {
            #pragma unroll
            for (uint32_t ks = 0u; ks < 32u; ks += 16u) {
                half16_v a0 = load_half16_aligned(&sA[buf][wm + lr][ks]);
                half16_v b0 = load_half16_aligned(&sB[buf][wn + lr][ks]);
                half16_v b1 = load_half16_aligned(&sB[buf][wn + 16u + lr][ks]);
                acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[0][0]);
                acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, acc[0][1]);
                if (do_m1) {
                    half16_v a1 = load_half16_aligned(&sA[buf][wm + 16u + lr][ks]);
                    acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, acc[1][0]);
                    acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[1][1]);
                }
            }
        }
    }

    uint32_t half_id = lane >> 4;
    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
        #pragma unroll
        for (int ni = 0; ni < 2; ni++) {
            uint32_t c = n0 + wn + (uint32_t)ni * 16u + lr;
            if (c < N) {
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    uint32_t r = m0 + wm + (uint32_t)mi * 16u + (uint32_t)i * 2u + half_id;
                    if (r < M) {
                        out[(uint64_t)r * N + c] = acc[mi][ni][i];
                    }
                }
            }
        }
    }
}

extern "C" __global__ void gemm_q8_0_wmma_128(
    const uint8_t *w,
    const __fp16 *x,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float *out
) {
    gemm_q8_0_wmma_128x128_f16_core(w, x, M, N, K, blockIdx.x * 128u, blockIdx.y * 128u, out);
}

extern "C" __global__ void gemm_q8_0_wmma_qkvgr_128(
    const uint8_t *wq,
    const uint8_t *wk,
    const uint8_t *wv,
    const uint8_t *wgate,
    const uint8_t *wrel,
    const __fp16 *xq,
    const __fp16 *xk,
    const __fp16 *xv,
    uint32_t M,
    uint32_t K,
    uint32_t q_dim,
    uint32_t kv_dim,
    uint32_t rel_dim,
    float *out_q,
    float *out_k,
    float *out_v,
    float *out_gate,
    float *out_rel
) {
    uint32_t gn0 = blockIdx.y * 128u;
    const uint8_t *w;
    const __fp16 *x;
    float *out;
    uint32_t n0;
    uint32_t N;
    if (gn0 < q_dim) {
        w = wq; x = xq; out = out_q; n0 = gn0; N = q_dim;
    } else if (gn0 < q_dim + kv_dim) {
        w = wk; x = xk; out = out_k; n0 = gn0 - q_dim; N = kv_dim;
    } else if (gn0 < q_dim + 2u * kv_dim) {
        w = wv; x = xv; out = out_v; n0 = gn0 - q_dim - kv_dim; N = kv_dim;
    } else if (gn0 < 2u * q_dim + 2u * kv_dim) {
        w = wgate; x = xq; out = out_gate; n0 = gn0 - q_dim - 2u * kv_dim; N = q_dim;
    } else {
        w = wrel; x = xq; out = out_rel; n0 = gn0 - 2u * q_dim - 2u * kv_dim; N = rel_dim;
    }
    gemm_q8_0_wmma_128x128_f16_core(w, x, M, N, K, blockIdx.x * 128u, n0, out);
}

extern "C" __global__ void gemm_q8_0_wmma(
    const uint8_t *w,
    const __fp16 *x,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float *out
) {
    __shared__ __fp16 sA[64][72];
    __shared__ __fp16 sB[64][72];

    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t wm = (wid >> 1) * 32u;
    uint32_t wn = (wid & 1u) * 32u;

    uint32_t m0 = blockIdx.x * 64u;
    uint32_t n0 = blockIdx.y * 64u;
    uint32_t m_tile = (m0 + 64u <= M) ? 64u : (M - m0);
    uint32_t m_pad16 = (m_tile + 15u) & ~15u;
    uint32_t nb = K >> 5;
    uint64_t row_bytes = (uint64_t)nb * 34ull;

    float8_v acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            acc[i][j] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    uint32_t lr = lane & 15u;
    bool do_m0 = wm < m_tile;
    bool do_m1 = (wm + 16u) < m_tile;

    for (uint32_t b = 0u; b < nb; b += 2u) {
        uint32_t k0 = b << 5;
        bool has_b1 = (b + 1u) < nb;
        uint32_t k_lim = has_b1 ? 64u : 32u;
        for (uint32_t idx = tid; idx < m_pad16 * 8u; idx += 128u) {
            uint32_t r = idx >> 3;
            uint32_t c8 = (idx & 7u) << 3;
            if (r < m_tile && c8 < k_lim) {
                *(uint4 *)&sA[r][c8] = *(const uint4 *)(x + (uint64_t)(m0 + r) * K + k0 + c8);
            } else {
                *(uint4 *)&sA[r][c8] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        for (uint32_t idx = tid; idx < 64u * 8u; idx += 128u) {
            uint32_t r = idx >> 3;
            uint32_t ql = idx & 7u;
            uint32_t sub_b = b + (ql >> 2);
            uint32_t c8 = ql << 3;
            uint32_t gn = n0 + r;
            if (gn < N && sub_b < nb) {
                const uint8_t *bp = w + (uint64_t)gn * row_bytes + (uint64_t)sub_b * 34ull;
                __fp16 dh;
                uint32_t q0, q1;
                load_q8_quarter_regs(bp, (ql & 3u) << 3, true, dh, q0, q1);
                unpack_q8_quarter_h8(&sB[r][c8], dh, q0, q1);
            } else {
                *(uint4 *)&sB[r][c8] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        lds_barrier();

        if (do_m0) {
            #pragma unroll
            for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
                half16_v a0 = load_half16_aligned(&sA[wm + lr][ks]);
                half16_v b0 = load_half16_aligned(&sB[wn + lr][ks]);
                half16_v b1 = load_half16_aligned(&sB[wn + 16u + lr][ks]);
                acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[0][0]);
                acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, acc[0][1]);
                if (do_m1) {
                    half16_v a1 = load_half16_aligned(&sA[wm + 16u + lr][ks]);
                    acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, acc[1][0]);
                    acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[1][1]);
                }
            }
        }
        lds_barrier();
    }

    uint32_t half_id = lane >> 4;
    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
        #pragma unroll
        for (int ni = 0; ni < 2; ni++) {
            uint32_t c = n0 + wn + (uint32_t)ni * 16u + lr;
            if (c < N) {
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    uint32_t r = m0 + wm + (uint32_t)mi * 16u + (uint32_t)i * 2u + half_id;
                    if (r < M) {
                        out[(uint64_t)r * N + c] = acc[mi][ni][i];
                    }
                }
            }
        }
    }
}

__device__ __forceinline__ float4 load_fir_tap4(
    const float *raw,
    const float *conv_state,
    uint32_t t,
    uint32_t lag,
    uint32_t stride,
    uint32_t c0
) {
    if (t >= lag) {
        return *(const float4 *)(raw + (uint64_t)(t - lag) * stride + c0);
    }
    uint32_t idx = 3u + t - lag;
    return make_float4(
        conv_state[c0 * 3u + idx],
        conv_state[(c0 + 1u) * 3u + idx],
        conv_state[(c0 + 2u) * 3u + idx],
        conv_state[(c0 + 3u) * 3u + idx]
    );
}

extern "C" __global__ void update_shortconv_state_batch(
    const float *raw0,
    const float *raw1,
    float *state0,
    float *state1,
    uint32_t m_tokens,
    uint32_t dim
) {
    uint32_t c = blockIdx.x * 64u + threadIdx.x;
    if (c >= dim) {
        return;
    }
    const float *raw = (blockIdx.y == 0u) ? raw0 : raw1;
    float *st = (blockIdx.y == 0u) ? state0 : state1;
    uint32_t s = c * 3u;
    float o0 = st[s];
    float o1 = st[s + 1u];
    float o2 = st[s + 2u];
    float n0, n1, n2;
    if (m_tokens >= 3u) {
        n0 = raw[(uint64_t)(m_tokens - 3u) * dim + c];
        n1 = raw[(uint64_t)(m_tokens - 2u) * dim + c];
        n2 = raw[(uint64_t)(m_tokens - 1u) * dim + c];
    } else if (m_tokens == 2u) {
        n0 = o2;
        n1 = raw[c];
        n2 = raw[(uint64_t)dim + c];
    } else {
        n0 = o1;
        n1 = o2;
        n2 = raw[c];
    }
    st[s] = n0;
    st[s + 1u] = n1;
    st[s + 2u] = n2;
}

extern "C" __global__ void qk_conv_clip_vnorm_kv_store_batch(
    float *q_cur,
    const float *k_raw,
    const float *v_raw,
    float *r_cur,
    const float *k_conv_w,
    const float *v_conv_w,
    const float *k_conv_state,
    const float *v_conv_state,
    const float *k_dyn,
    const float *v_dyn,
    const float *q_clip,
    const float *rel_clip,
    uint8_t *k_cache,
    uint8_t *v_cache,
    const uint32_t *verify_params,
    uint32_t pos0_arg,
    uint32_t full_pos0_arg,
    uint32_t m_tokens,
    uint32_t is_swa,
    uint32_t swa_cap,
    uint32_t kv_is_q8,
    uint32_t n_head,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t d_rel,
    float qk_clip_thr,
    float rel_clip_thr,
    float eps,
    float log_scale_floor,
    float log_scale_alpha
) {
    uint32_t t = blockIdx.y * 4u + (threadIdx.x >> 5);
    if (t >= m_tokens) {
        return;
    }
    uint32_t pos0 = (verify_params != nullptr) ? verify_params[0] : pos0_arg;
    uint32_t full_pos0 = (verify_params != nullptr) ? verify_params[1] : full_pos0_arg;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t bid = blockIdx.x;
    uint32_t q_dim = n_head * head_dim;
    uint32_t kv_dim = n_head_kv * head_dim;
    uint32_t rel_dim = n_head * d_rel;
    uint32_t pos = pos0 + t;
    uint32_t full_slot = full_pos0 + t;

    if (bid < n_head_kv) {
        uint32_t c0 = bid * head_dim + lane * 4u;
        float4 p0 = load_fir_tap4(k_raw, k_conv_state, t, 3u, kv_dim, c0);
        float4 p1 = load_fir_tap4(k_raw, k_conv_state, t, 2u, kv_dim, c0);
        float4 p2 = load_fir_tap4(k_raw, k_conv_state, t, 1u, kv_dim, c0);
        float4 p3 = *(const float4 *)(k_raw + (uint64_t)t * kv_dim + c0);
        const float4 *cw4 = (const float4 *)k_conv_w;
        float4 w0 = cw4[c0];
        float4 w1 = cw4[c0 + 1u];
        float4 w2 = cw4[c0 + 2u];
        float4 w3 = cw4[c0 + 3u];
        float4 sv = make_float4(
            fmaf(p0.x, w0.x, fmaf(p1.x, w0.y, fmaf(p2.x, w0.z, p3.x * w0.w))),
            fmaf(p0.y, w1.x, fmaf(p1.y, w1.y, fmaf(p2.y, w1.z, p3.y * w1.w))),
            fmaf(p0.z, w2.x, fmaf(p1.z, w2.y, fmaf(p2.z, w2.z, p3.z * w2.w))),
            fmaf(p0.w, w3.x, fmaf(p1.w, w3.y, fmaf(p2.w, w3.z, p3.w * w3.w)))
        );
        float4 val;
        if (k_dyn != nullptr) {
            float4 dv = ((const float4 *)k_dyn)[(uint64_t)t * n_head_kv + bid];
            val.x = (p3.x + sv.x + fmaf(p3.x, dv.x, fmaf(p2.x, dv.y, fmaf(p1.x, dv.z, p0.x * dv.w)))) * (1.0f / 3.0f);
            val.y = (p3.y + sv.y + fmaf(p3.y, dv.x, fmaf(p2.y, dv.y, fmaf(p1.y, dv.z, p0.y * dv.w)))) * (1.0f / 3.0f);
            val.z = (p3.z + sv.z + fmaf(p3.z, dv.x, fmaf(p2.z, dv.y, fmaf(p1.z, dv.z, p0.z * dv.w)))) * (1.0f / 3.0f);
            val.w = (p3.w + sv.w + fmaf(p3.w, dv.x, fmaf(p2.w, dv.y, fmaf(p1.w, dv.z, p0.w * dv.w)))) * (1.0f / 3.0f);
        } else {
            val.x = (p3.x + sv.x) * 0.44721359549995793f;
            val.y = (p3.y + sv.y) * 0.44721359549995793f;
            val.z = (p3.z + sv.z) * 0.44721359549995793f;
            val.w = (p3.w + sv.w) * 0.44721359549995793f;
        }
        float sq = fmaf(val.x, val.x, fmaf(val.y, val.y, fmaf(val.z, val.z, val.w * val.w)));
        float norm = sqrtf(warp_reduce_sum(sq));
        float factor = (norm > qk_clip_thr) ? (qk_clip_thr / norm) : 1.0f;
        uint32_t slot = (is_swa != 0u) ? (pos % swa_cap) : full_slot;
        float4 out_k = make_float4(val.x * factor, val.y * factor, val.z * factor, val.w * factor);
        if (kv_is_q8 != 0u) {
            q8_0_store_head4_lane(k_cache, swa_cap, slot, bid, n_head_kv, head_dim, lane, out_k);
        } else {
            uint64_t dst = ((uint64_t)slot * n_head_kv + bid) * head_dim + lane * 4u;
            store_f4_as_h4_base((__fp16 *)(((__half *)k_cache) + dst), out_k);
        }
        return;
    }
    bid -= n_head_kv;

    if (bid < n_head_kv) {
        uint32_t c0 = bid * head_dim + lane * 4u;
        float4 p0 = load_fir_tap4(v_raw, v_conv_state, t, 3u, kv_dim, c0);
        float4 p1 = load_fir_tap4(v_raw, v_conv_state, t, 2u, kv_dim, c0);
        float4 p2 = load_fir_tap4(v_raw, v_conv_state, t, 1u, kv_dim, c0);
        float4 p3 = *(const float4 *)(v_raw + (uint64_t)t * kv_dim + c0);
        const float4 *cw4 = (const float4 *)v_conv_w;
        float4 w0 = cw4[c0];
        float4 w1 = cw4[c0 + 1u];
        float4 w2 = cw4[c0 + 2u];
        float4 w3 = cw4[c0 + 3u];
        float4 sv = make_float4(
            fmaf(p0.x, w0.x, fmaf(p1.x, w0.y, fmaf(p2.x, w0.z, p3.x * w0.w))),
            fmaf(p0.y, w1.x, fmaf(p1.y, w1.y, fmaf(p2.y, w1.z, p3.y * w1.w))),
            fmaf(p0.z, w2.x, fmaf(p1.z, w2.y, fmaf(p2.z, w2.z, p3.z * w2.w))),
            fmaf(p0.w, w3.x, fmaf(p1.w, w3.y, fmaf(p2.w, w3.z, p3.w * w3.w)))
        );
        float4 val;
        if (v_dyn != nullptr) {
            float4 dv = ((const float4 *)v_dyn)[(uint64_t)t * n_head_kv + bid];
            val.x = (p3.x + sv.x + fmaf(p3.x, dv.x, fmaf(p2.x, dv.y, fmaf(p1.x, dv.z, p0.x * dv.w)))) * (1.0f / 3.0f);
            val.y = (p3.y + sv.y + fmaf(p3.y, dv.x, fmaf(p2.y, dv.y, fmaf(p1.y, dv.z, p0.y * dv.w)))) * (1.0f / 3.0f);
            val.z = (p3.z + sv.z + fmaf(p3.z, dv.x, fmaf(p2.z, dv.y, fmaf(p1.z, dv.z, p0.z * dv.w)))) * (1.0f / 3.0f);
            val.w = (p3.w + sv.w + fmaf(p3.w, dv.x, fmaf(p2.w, dv.y, fmaf(p1.w, dv.z, p0.w * dv.w)))) * (1.0f / 3.0f);
        } else {
            val.x = (p3.x + sv.x) * 0.44721359549995793f;
            val.y = (p3.y + sv.y) * 0.44721359549995793f;
            val.z = (p3.z + sv.z) * 0.44721359549995793f;
            val.w = (p3.w + sv.w) * 0.44721359549995793f;
        }
        float sq = fmaf(val.x, val.x, fmaf(val.y, val.y, fmaf(val.z, val.z, val.w * val.w)));
        float inv = rsqrtf(warp_reduce_sum(sq) / (float)head_dim + eps);
        uint32_t slot = (is_swa != 0u) ? (pos % swa_cap) : full_slot;
        float4 out_v = make_float4(val.x * inv, val.y * inv, val.z * inv, val.w * inv);
        if (kv_is_q8 != 0u) {
            q8_0_store_head4_lane(v_cache, swa_cap, slot, bid, n_head_kv, head_dim, lane, out_v);
        } else {
            uint64_t dst = ((uint64_t)slot * n_head_kv + bid) * head_dim + lane * 4u;
            store_f4_as_h4_base((__fp16 *)(((__half *)v_cache) + dst), out_v);
        }
        return;
    }
    bid -= n_head_kv;

    uint32_t h = bid;
    float ratio = (float)(full_slot + 1u) / log_scale_floor;
    float tau = (is_swa != 0u || ratio <= 1.0f) ? 1.0f : (1.0f + log_scale_alpha * logf(ratio));

    uint32_t hbase = h * head_dim + lane * 4u;
    float4 cw = *(const float4 *)(q_clip + hbase);
    float4 *qptr = (float4 *)(q_cur + (uint64_t)t * q_dim + hbase);
    float4 qv = *qptr;
    qv.x *= cw.x; qv.y *= cw.y; qv.z *= cw.z; qv.w *= cw.w;
    float qsq = fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w)));
    float qnorm = sqrtf(warp_reduce_sum(qsq));
    float qfac = ((qnorm > qk_clip_thr) ? (qk_clip_thr / qnorm) : 1.0f) * tau;
    *qptr = make_float4(qv.x * qfac, qv.y * qfac, qv.z * qfac, qv.w * qfac);

    if (lane < 16u) {
        uint32_t rbase = h * d_rel;
        uint64_t roff = (uint64_t)t * rel_dim + rbase + lane;
        float rval = (lane < d_rel) ? (r_cur[roff] * rel_clip[rbase + lane]) : 0.0f;
        float rnorm = sqrtf(halfwarp_reduce_sum(rval * rval));
        float rfac = ((rnorm > rel_clip_thr) ? (rel_clip_thr / rnorm) : 1.0f) * tau;
        if (lane < d_rel) {
            r_cur[roff] = rval * rfac;
        }
    }
}

extern "C" __global__ void qk_conv_clip_vnorm_kv_store_mb(
    float *q_cur,
    const float *k_raw,
    const float *v_raw,
    float *r_cur,
    const float *k_conv_w,
    const float *v_conv_w,
    float *k_conv_state,
    float *v_conv_state,
    float *k_conv_snap,
    float *v_conv_snap,
    uint64_t snap_stride_floats,
    const float *k_dyn,
    const float *v_dyn,
    const float *q_clip,
    const float *rel_clip,
    uint8_t *k_cache,
    uint8_t *v_cache,
    const uint32_t *verify_params,
    uint32_t pos0_arg,
    uint32_t full_pos0_arg,
    uint32_t m_tokens,
    uint32_t is_swa,
    uint32_t swa_cap,
    uint32_t kv_is_q8,
    uint32_t n_head,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t d_rel,
    float qk_clip_thr,
    float rel_clip_thr,
    float eps,
    float log_scale_floor,
    float log_scale_alpha
) {
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t bid = blockIdx.x;
    uint32_t pos0 = (verify_params != nullptr) ? verify_params[0] : pos0_arg;
    uint32_t full_pos0 = (verify_params != nullptr) ? verify_params[1] : full_pos0_arg;
    uint32_t q_dim = n_head * head_dim;
    uint32_t kv_dim = n_head_kv * head_dim;
    uint32_t rel_dim = n_head * d_rel;

    if (bid < n_head_kv) {
        uint32_t c0 = bid * head_dim + lane * 4u;
        if (wid < m_tokens) {
            uint32_t t = wid;
            uint32_t pos = pos0 + t;
            uint32_t full_slot = full_pos0 + t;
            float4 p0 = load_fir_tap4(k_raw, k_conv_state, t, 3u, kv_dim, c0);
            float4 p1 = load_fir_tap4(k_raw, k_conv_state, t, 2u, kv_dim, c0);
            float4 p2 = load_fir_tap4(k_raw, k_conv_state, t, 1u, kv_dim, c0);
            float4 p3 = *(const float4 *)(k_raw + (uint64_t)t * kv_dim + c0);
            const float4 *cw4 = (const float4 *)k_conv_w;
            float4 w0 = cw4[c0];
            float4 w1 = cw4[c0 + 1u];
            float4 w2 = cw4[c0 + 2u];
            float4 w3 = cw4[c0 + 3u];
            float4 sv = make_float4(
                fmaf(p0.x, w0.x, fmaf(p1.x, w0.y, fmaf(p2.x, w0.z, p3.x * w0.w))),
                fmaf(p0.y, w1.x, fmaf(p1.y, w1.y, fmaf(p2.y, w1.z, p3.y * w1.w))),
                fmaf(p0.z, w2.x, fmaf(p1.z, w2.y, fmaf(p2.z, w2.z, p3.z * w2.w))),
                fmaf(p0.w, w3.x, fmaf(p1.w, w3.y, fmaf(p2.w, w3.z, p3.w * w3.w)))
            );
            float4 val;
            if (k_dyn != nullptr) {
                float4 dv = ((const float4 *)k_dyn)[(uint64_t)t * n_head_kv + bid];
                val.x = (p3.x + sv.x + fmaf(p3.x, dv.x, fmaf(p2.x, dv.y, fmaf(p1.x, dv.z, p0.x * dv.w)))) * (1.0f / 3.0f);
                val.y = (p3.y + sv.y + fmaf(p3.y, dv.x, fmaf(p2.y, dv.y, fmaf(p1.y, dv.z, p0.y * dv.w)))) * (1.0f / 3.0f);
                val.z = (p3.z + sv.z + fmaf(p3.z, dv.x, fmaf(p2.z, dv.y, fmaf(p1.z, dv.z, p0.z * dv.w)))) * (1.0f / 3.0f);
                val.w = (p3.w + sv.w + fmaf(p3.w, dv.x, fmaf(p2.w, dv.y, fmaf(p1.w, dv.z, p0.w * dv.w)))) * (1.0f / 3.0f);
            } else {
                val.x = (p3.x + sv.x) * 0.44721359549995793f;
                val.y = (p3.y + sv.y) * 0.44721359549995793f;
                val.z = (p3.z + sv.z) * 0.44721359549995793f;
                val.w = (p3.w + sv.w) * 0.44721359549995793f;
            }
            float sq = fmaf(val.x, val.x, fmaf(val.y, val.y, fmaf(val.z, val.z, val.w * val.w)));
            float norm = sqrtf(warp_reduce_sum(sq));
            float factor = (norm > qk_clip_thr) ? (qk_clip_thr / norm) : 1.0f;
            uint32_t slot = (is_swa != 0u) ? (pos % swa_cap) : full_slot;
            float4 out_k = make_float4(val.x * factor, val.y * factor, val.z * factor, val.w * factor);
            if (kv_is_q8 != 0u) {
                q8_0_store_head4_lane(k_cache, swa_cap, slot, bid, n_head_kv, head_dim, lane, out_k);
            } else {
                uint64_t dst = ((uint64_t)slot * n_head_kv + bid) * head_dim + lane * 4u;
                store_f4_as_h4_base((__fp16 *)(((__half *)k_cache) + dst), out_k);
            }
        }
        __syncthreads();
        if (wid == 0u) {
            for (uint32_t k = 0u; k < 4u; k++) {
                uint32_t c = c0 + k;
                uint32_t s = c * 3u;
                float p0 = k_conv_state[s];
                float p1 = k_conv_state[s + 1u];
                float p2 = k_conv_state[s + 2u];
                for (uint32_t m = 0u; m < m_tokens; m++) {
                    float v = k_raw[(uint64_t)m * kv_dim + c];
                    p0 = p1; p1 = p2; p2 = v;
                    if (snap_stride_floats > 0ull && k_conv_snap != nullptr && m + 1u < m_tokens) {
                        uint64_t off = (uint64_t)m * snap_stride_floats + s;
                        k_conv_snap[off] = p0;
                        k_conv_snap[off + 1u] = p1;
                        k_conv_snap[off + 2u] = p2;
                    }
                }
                k_conv_state[s] = p0;
                k_conv_state[s + 1u] = p1;
                k_conv_state[s + 2u] = p2;
            }
        }
        return;
    }
    bid -= n_head_kv;

    if (bid < n_head_kv) {
        uint32_t c0 = bid * head_dim + lane * 4u;
        if (wid < m_tokens) {
            uint32_t t = wid;
            uint32_t pos = pos0 + t;
            uint32_t full_slot = full_pos0 + t;
            float4 p0 = load_fir_tap4(v_raw, v_conv_state, t, 3u, kv_dim, c0);
            float4 p1 = load_fir_tap4(v_raw, v_conv_state, t, 2u, kv_dim, c0);
            float4 p2 = load_fir_tap4(v_raw, v_conv_state, t, 1u, kv_dim, c0);
            float4 p3 = *(const float4 *)(v_raw + (uint64_t)t * kv_dim + c0);
            const float4 *cw4 = (const float4 *)v_conv_w;
            float4 w0 = cw4[c0];
            float4 w1 = cw4[c0 + 1u];
            float4 w2 = cw4[c0 + 2u];
            float4 w3 = cw4[c0 + 3u];
            float4 sv = make_float4(
                fmaf(p0.x, w0.x, fmaf(p1.x, w0.y, fmaf(p2.x, w0.z, p3.x * w0.w))),
                fmaf(p0.y, w1.x, fmaf(p1.y, w1.y, fmaf(p2.y, w1.z, p3.y * w1.w))),
                fmaf(p0.z, w2.x, fmaf(p1.z, w2.y, fmaf(p2.z, w2.z, p3.z * w2.w))),
                fmaf(p0.w, w3.x, fmaf(p1.w, w3.y, fmaf(p2.w, w3.z, p3.w * w3.w)))
            );
            float4 val;
            if (v_dyn != nullptr) {
                float4 dv = ((const float4 *)v_dyn)[(uint64_t)t * n_head_kv + bid];
                val.x = (p3.x + sv.x + fmaf(p3.x, dv.x, fmaf(p2.x, dv.y, fmaf(p1.x, dv.z, p0.x * dv.w)))) * (1.0f / 3.0f);
                val.y = (p3.y + sv.y + fmaf(p3.y, dv.x, fmaf(p2.y, dv.y, fmaf(p1.y, dv.z, p0.y * dv.w)))) * (1.0f / 3.0f);
                val.z = (p3.z + sv.z + fmaf(p3.z, dv.x, fmaf(p2.z, dv.y, fmaf(p1.z, dv.z, p0.z * dv.w)))) * (1.0f / 3.0f);
                val.w = (p3.w + sv.w + fmaf(p3.w, dv.x, fmaf(p2.w, dv.y, fmaf(p1.w, dv.z, p0.w * dv.w)))) * (1.0f / 3.0f);
            } else {
                val.x = (p3.x + sv.x) * 0.44721359549995793f;
                val.y = (p3.y + sv.y) * 0.44721359549995793f;
                val.z = (p3.z + sv.z) * 0.44721359549995793f;
                val.w = (p3.w + sv.w) * 0.44721359549995793f;
            }
            float sq = fmaf(val.x, val.x, fmaf(val.y, val.y, fmaf(val.z, val.z, val.w * val.w)));
            float inv = rsqrtf(warp_reduce_sum(sq) / (float)head_dim + eps);
            uint32_t slot = (is_swa != 0u) ? (pos % swa_cap) : full_slot;
            float4 out_v = make_float4(val.x * inv, val.y * inv, val.z * inv, val.w * inv);
            if (kv_is_q8 != 0u) {
                q8_0_store_head4_lane(v_cache, swa_cap, slot, bid, n_head_kv, head_dim, lane, out_v);
            } else {
                uint64_t dst = ((uint64_t)slot * n_head_kv + bid) * head_dim + lane * 4u;
                store_f4_as_h4_base((__fp16 *)(((__half *)v_cache) + dst), out_v);
            }
        }
        __syncthreads();
        if (wid == 0u) {
            for (uint32_t k = 0u; k < 4u; k++) {
                uint32_t c = c0 + k;
                uint32_t s = c * 3u;
                float p0 = v_conv_state[s];
                float p1 = v_conv_state[s + 1u];
                float p2 = v_conv_state[s + 2u];
                for (uint32_t m = 0u; m < m_tokens; m++) {
                    float v = v_raw[(uint64_t)m * kv_dim + c];
                    p0 = p1; p1 = p2; p2 = v;
                    if (snap_stride_floats > 0ull && v_conv_snap != nullptr && m + 1u < m_tokens) {
                        uint64_t off = (uint64_t)m * snap_stride_floats + s;
                        v_conv_snap[off] = p0;
                        v_conv_snap[off + 1u] = p1;
                        v_conv_snap[off + 2u] = p2;
                    }
                }
                v_conv_state[s] = p0;
                v_conv_state[s + 1u] = p1;
                v_conv_state[s + 2u] = p2;
            }
        }
        return;
    }
    bid -= n_head_kv;

    if (wid >= m_tokens) {
        return;
    }
    uint32_t t = wid;
    uint32_t full_slot = full_pos0 + t;
    uint32_t h = bid;
    float ratio = (float)(full_slot + 1u) / log_scale_floor;
    float tau = (is_swa != 0u || ratio <= 1.0f) ? 1.0f : (1.0f + log_scale_alpha * logf(ratio));

    uint32_t hbase = h * head_dim + lane * 4u;
    float4 cw = *(const float4 *)(q_clip + hbase);
    float4 *qptr = (float4 *)(q_cur + (uint64_t)t * q_dim + hbase);
    float4 qv = *qptr;
    qv.x *= cw.x; qv.y *= cw.y; qv.z *= cw.z; qv.w *= cw.w;
    float qsq = fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w)));
    float qnorm = sqrtf(warp_reduce_sum(qsq));
    float qfac = ((qnorm > qk_clip_thr) ? (qk_clip_thr / qnorm) : 1.0f) * tau;
    *qptr = make_float4(qv.x * qfac, qv.y * qfac, qv.z * qfac, qv.w * qfac);

    if (lane < 16u) {
        uint32_t rbase = h * d_rel;
        uint64_t roff = (uint64_t)t * rel_dim + rbase + lane;
        float rval = (lane < d_rel) ? (r_cur[roff] * rel_clip[rbase + lane]) : 0.0f;
        float rnorm = sqrtf(halfwarp_reduce_sum(rval * rval));
        float rfac = ((rnorm > rel_clip_thr) ? (rel_clip_thr / rnorm) : 1.0f) * tau;
        if (lane < d_rel) {
            r_cur[roff] = rval * rfac;
        }
    }
}

__device__ __forceinline__ float dot16_h16_fdot2(const __fp16 *a, const __fp16 *b) {
    uint4 va0 = *(const uint4 *)a;
    uint4 va1 = *(const uint4 *)(a + 8u);
    uint4 vb0 = *(const uint4 *)b;
    uint4 vb1 = *(const uint4 *)(b + 8u);
    half2_v a0, a1, a2, a3, a4, a5, a6, a7;
    half2_v b0, b1, b2, b3, b4, b5, b6, b7;
    memcpy(&a0, &va0.x, 4); memcpy(&a1, &va0.y, 4); memcpy(&a2, &va0.z, 4); memcpy(&a3, &va0.w, 4);
    memcpy(&a4, &va1.x, 4); memcpy(&a5, &va1.y, 4); memcpy(&a6, &va1.z, 4); memcpy(&a7, &va1.w, 4);
    memcpy(&b0, &vb0.x, 4); memcpy(&b1, &vb0.y, 4); memcpy(&b2, &vb0.z, 4); memcpy(&b3, &vb0.w, 4);
    memcpy(&b4, &vb1.x, 4); memcpy(&b5, &vb1.y, 4); memcpy(&b6, &vb1.z, 4); memcpy(&b7, &vb1.w, 4);
    float s = 0.0f;
    s = __builtin_amdgcn_fdot2(a0, b0, s, false);
    s = __builtin_amdgcn_fdot2(a1, b1, s, false);
    s = __builtin_amdgcn_fdot2(a2, b2, s, false);
    s = __builtin_amdgcn_fdot2(a3, b3, s, false);
    s = __builtin_amdgcn_fdot2(a4, b4, s, false);
    s = __builtin_amdgcn_fdot2(a5, b5, s, false);
    s = __builtin_amdgcn_fdot2(a6, b6, s, false);
    s = __builtin_amdgcn_fdot2(a7, b7, s, false);
    return s;
}

__device__ __forceinline__ float dot16_h16_f32(const __fp16 *a, const float *b) {
    uint4 va0 = *(const uint4 *)a;
    uint4 va1 = *(const uint4 *)(a + 8u);
    const float4 *b4 = (const float4 *)b;
    float4 f0 = b4[0];
    float4 f1 = b4[1];
    float4 f2 = b4[2];
    float4 f3 = b4[3];
    half2_v a0, a1, a2, a3, a4, a5, a6, a7;
    memcpy(&a0, &va0.x, 4); memcpy(&a1, &va0.y, 4); memcpy(&a2, &va0.z, 4); memcpy(&a3, &va0.w, 4);
    memcpy(&a4, &va1.x, 4); memcpy(&a5, &va1.y, 4); memcpy(&a6, &va1.z, 4); memcpy(&a7, &va1.w, 4);
    float s = 0.0f;
    s = __builtin_amdgcn_fdot2(a0, half2_v{(__fp16)f0.x, (__fp16)f0.y}, s, false);
    s = __builtin_amdgcn_fdot2(a1, half2_v{(__fp16)f0.z, (__fp16)f0.w}, s, false);
    s = __builtin_amdgcn_fdot2(a2, half2_v{(__fp16)f1.x, (__fp16)f1.y}, s, false);
    s = __builtin_amdgcn_fdot2(a3, half2_v{(__fp16)f1.z, (__fp16)f1.w}, s, false);
    s = __builtin_amdgcn_fdot2(a4, half2_v{(__fp16)f2.x, (__fp16)f2.y}, s, false);
    s = __builtin_amdgcn_fdot2(a5, half2_v{(__fp16)f2.z, (__fp16)f2.w}, s, false);
    s = __builtin_amdgcn_fdot2(a6, half2_v{(__fp16)f3.x, (__fp16)f3.y}, s, false);
    s = __builtin_amdgcn_fdot2(a7, half2_v{(__fp16)f3.z, (__fp16)f3.w}, s, false);
    return s;
}

template<bool Q8_KV>
__device__ __forceinline__ void relbias_sink_attn_gate_batch_impl(
    const float *q_cur,
    const float *r_cur,
    const float *sinks,
    const float *rel_bias,
    const uint8_t *k_cache,
    const uint8_t *v_cache,
    const float *gate_vec,
    const uint32_t *key_pos,
    uint32_t pos0,
    uint32_t full_pos0,
    uint32_t m_tokens,
    uint32_t is_swa,
    uint32_t sliding_window,
    uint32_t swa_cap,
    uint32_t rel_extent,
    uint32_t n_head,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t d_rel,
    __fp16 *attn_o
) {
    __shared__ __fp16 sQ[64][136];
    __shared__ __fp16 sR[64][16];
    __shared__ union {
        __fp16 sK[16][136];
        __fp16 sVt[128][24];
    } kv_sm;
    __shared__ __fp16 sP[4][16][24];
    __shared__ __fp16 sRB[80][16];
    __shared__ uint32_t sKeyPos[16];

    uint32_t h = blockIdx.x;
    if (h >= n_head) {
        return;
    }
    uint32_t t_base = blockIdx.y * 64u;
    if (t_base >= m_tokens) {
        return;
    }

    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t lr = lane & 15u;
    uint32_t half_id = lane >> 4;
    uint32_t group = n_head / n_head_kv;
    uint32_t kv_h = h / group;
    uint32_t q_dim = n_head * head_dim;
    uint32_t rel_dim = n_head * d_rel;
    const float log2e = 1.4426950408889634f;
    float q_scale = rsqrtf((float)head_dim) * log2e;

    for (uint32_t idx = tid; idx < 64u * 32u; idx += 128u) {
        uint32_t qm = idx >> 5;
        uint32_t d4 = (idx & 31u) << 2;
        uint32_t t = t_base + qm;
        if (t < m_tokens) {
            float4 qv = *(const float4 *)(q_cur + (uint64_t)t * q_dim + (uint64_t)h * head_dim + d4);
            half2_v h0 = {(__fp16)(qv.x * q_scale), (__fp16)(qv.y * q_scale)};
            half2_v h1 = {(__fp16)(qv.z * q_scale), (__fp16)(qv.w * q_scale)};
            uint2 p;
            memcpy(&p.x, &h0, 4);
            memcpy(&p.y, &h1, 4);
            *(uint2 *)&sQ[qm][d4] = p;
        } else {
            *(uint2 *)&sQ[qm][d4] = make_uint2(0u, 0u);
        }
    }
    for (uint32_t idx = tid; idx < 64u * 4u; idx += 128u) {
        uint32_t qm = idx >> 2;
        uint32_t c4 = (idx & 3u) << 2;
        uint32_t t = t_base + qm;
        if (t < m_tokens) {
            float4 rv = *(const float4 *)(r_cur + (uint64_t)t * rel_dim + (uint64_t)h * d_rel + c4);
            half2_v h0 = {(__fp16)(rv.x * log2e), (__fp16)(rv.y * log2e)};
            half2_v h1 = {(__fp16)(rv.z * log2e), (__fp16)(rv.w * log2e)};
            uint2 p;
            memcpy(&p.x, &h0, 4);
            memcpy(&p.y, &h1, 4);
            *(uint2 *)&sR[qm][c4] = p;
        } else {
            *(uint2 *)&sR[qm][c4] = make_uint2(0u, 0u);
        }
    }
    lds_barrier();

    uint32_t wm = wid * 16u;
    float m_row[8];
    float l_row[8];
    float8_v o_frag[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint32_t qm = wm + (uint32_t)i * 2u + half_id;
        uint32_t t = t_base + qm;
        m_row[i] = (t < m_tokens) ? (sinks[(uint64_t)t * n_head + h] * log2e) : 0.0f;
        l_row[i] = 1.0f;
    }
    #pragma unroll
    for (int dt = 0; dt < 8; dt++) {
        o_frag[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    uint32_t t_last = (t_base + 63u < m_tokens) ? (t_base + 63u) : (m_tokens - 1u);
    uint32_t p_first = pos0 + t_base;
    uint32_t blk_start = (is_swa != 0u && p_first >= sliding_window) ? ((p_first + 1u - sliding_window) & ~15u) : 0u;
    uint32_t blk_end = ((is_swa != 0u) ? pos0 : full_pos0) + t_last;
    uint32_t kv_dim = n_head_kv * head_dim;
    uint64_t kv_stride = (uint64_t)kv_dim;
    uint64_t q_plane = q8_0_q_plane_bytes(swa_cap, kv_dim);
    uint64_t q_head_base = (uint64_t)kv_h * swa_cap * head_dim;
    uint64_t d_head_base = q_plane + (uint64_t)kv_h * swa_cap * (head_dim >> 4);

    for (uint32_t p0 = blk_start; p0 <= blk_end; p0 += 16u) {
        if (is_swa == 0u && tid < 16u) {
            uint32_t k_idx = p0 + tid;
            sKeyPos[tid] = (k_idx <= blk_end) ? key_pos[k_idx] : 0u;
        }
        uint2 v_reg[4];
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; s++) {
            uint32_t idx = s * 128u + tid;
            uint32_t j = idx >> 5;
            uint32_t l = idx & 31u;
            uint32_t p = p0 + j;
            if (p <= blk_end) {
                uint32_t slot = (is_swa != 0u) ? (p % swa_cap) : p;
                if (Q8_KV) {
                    uint64_t qoff = q_head_base + (uint64_t)slot * head_dim + (uint64_t)l * 4u;
                    uint64_t doff = d_head_base + (uint64_t)slot * (head_dim >> 4);
                    uint32_t kpack = *(const uint32_t *)(k_cache + qoff);
                    float kd = load_q8_scale(k_cache + doff, l >> 3);
                    half2_v kh0 = {(__fp16)((float)(int8_t)(kpack & 0xFFu) * kd), (__fp16)((float)(int8_t)((kpack >> 8) & 0xFFu) * kd)};
                    half2_v kh1 = {(__fp16)((float)(int8_t)((kpack >> 16) & 0xFFu) * kd), (__fp16)((float)(int8_t)((kpack >> 24) & 0xFFu) * kd)};
                    uint2 kp;
                    memcpy(&kp.x, &kh0, 4);
                    memcpy(&kp.y, &kh1, 4);
                    *(uint2 *)&kv_sm.sK[j][l * 4u] = kp;

                    uint32_t vpack = *(const uint32_t *)(v_cache + qoff);
                    float vd = load_q8_scale(v_cache + doff, l >> 3);
                    half2_v vh0 = {(__fp16)((float)(int8_t)(vpack & 0xFFu) * vd), (__fp16)((float)(int8_t)((vpack >> 8) & 0xFFu) * vd)};
                    half2_v vh1 = {(__fp16)((float)(int8_t)((vpack >> 16) & 0xFFu) * vd), (__fp16)((float)(int8_t)((vpack >> 24) & 0xFFu) * vd)};
                    memcpy(&v_reg[s].x, &vh0, 4);
                    memcpy(&v_reg[s].y, &vh1, 4);
                } else {
                    uint64_t kv_base = (uint64_t)slot * kv_stride + (uint64_t)kv_h * head_dim + (uint64_t)l * 4u;
                    *(uint2 *)&kv_sm.sK[j][l * 4u] = *(const uint2 *)(((const __half *)k_cache) + kv_base);
                    v_reg[s] = *(const uint2 *)(((const __half *)v_cache) + kv_base);
                }
            } else {
                *(uint2 *)&kv_sm.sK[j][l * 4u] = make_uint2(0u, 0u);
                v_reg[s] = make_uint2(0u, 0u);
            }
        }
        lds_barrier();

        bool contig_kp = (is_swa != 0u) || ((p0 + 15u <= blk_end) && (sKeyPos[15] - sKeyPos[0] == 15u));
        uint32_t kp_first = (is_swa != 0u) ? p0 : sKeyPos[0];
        uint32_t kp_last = kp_first + 15u;
        uint32_t d_min = (p_first > kp_last) ? (p_first - kp_last) : 0u;
        uint32_t d_max = (pos0 + t_last >= kp_first) ? (pos0 + t_last - kp_first) : 0u;
        bool use_srb = contig_kp && (d_min < rel_extent);
        bool skip_rb = contig_kp && (d_min >= rel_extent);
        if (use_srb) {
            uint32_t d_end = (d_max < rel_extent) ? d_max : (rel_extent - 1u);
            uint32_t n_rb = (d_end >= d_min) ? (d_end - d_min + 1u) : 0u;
            if (n_rb > 80u) {
                n_rb = 80u;
            }
            for (uint32_t idx = tid; idx < n_rb * 4u; idx += 128u) {
                uint32_t rr = idx >> 2;
                uint32_t c4 = (idx & 3u) << 2;
                float4 bv = *(const float4 *)(rel_bias + (uint64_t)(d_min + rr) * d_rel + c4);
                half2_v h0 = {(__fp16)bv.x, (__fp16)bv.y};
                half2_v h1 = {(__fp16)bv.z, (__fp16)bv.w};
                uint2 p;
                memcpy(&p.x, &h0, 4);
                memcpy(&p.y, &h1, 4);
                *(uint2 *)&sRB[rr][c4] = p;
            }
        }

        uint32_t q_key_base = ((is_swa != 0u) ? pos0 : full_pos0) + t_base + wm;
        bool active_w = (t_base + wm < m_tokens) && (p0 <= q_key_base + 15u);
        float8_v s_frag = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (active_w) {
            #pragma unroll
            for (uint32_t ds = 0u; ds < 128u; ds += 16u) {
                half16_v qf = load_half16_aligned(&sQ[wm + lr][ds]);
                half16_v kf = load_half16_aligned(&kv_sm.sK[lr][ds]);
                s_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf, kf, s_frag);
            }
        }
        lds_barrier();

        #pragma unroll
        for (uint32_t s = 0u; s < 4u; s++) {
            uint32_t idx = s * 128u + tid;
            uint32_t j = idx >> 5;
            uint32_t l = idx & 31u;
            const __fp16 *vp = (const __fp16 *)&v_reg[s];
            kv_sm.sVt[l * 4u + 0u][j] = vp[0];
            kv_sm.sVt[l * 4u + 1u][j] = vp[1];
            kv_sm.sVt[l * 4u + 2u][j] = vp[2];
            kv_sm.sVt[l * 4u + 3u][j] = vp[3];
        }

        if (active_w) {
            uint32_t k_idx = p0 + lr;
            uint32_t kp = (is_swa != 0u) ? k_idx : sKeyPos[lr];
            uint32_t pos_w0 = pos0 + t_base + wm;
            uint32_t pos_w15 = pos_w0 + 15u;
            uint32_t max_start = (is_swa != 0u && pos_w15 >= sliding_window) ? (pos_w15 + 1u - sliding_window) : 0u;
            bool full_valid = (t_base + wm + 15u < m_tokens) && (p0 + 15u <= q_key_base) && (is_swa == 0u || p0 >= max_start);
            if (full_valid) {
                uint32_t dist_base = pos_w0 + half_id - kp;
                #pragma unroll 1
                for (int i = 0; i < 8; i++) {
                    uint32_t local_m = (uint32_t)i * 2u + half_id;
                    float bias = 0.0f;
                    if (!skip_rb) {
                        uint32_t dist = dist_base + (uint32_t)i * 2u;
                        if (dist < rel_extent) {
                            if (use_srb) {
                                bias = dot16_h16_fdot2(sR[wm + local_m], sRB[dist - d_min]);
                            } else {
                                bias = dot16_h16_f32(sR[wm + local_m], rel_bias + (uint64_t)dist * d_rel);
                            }
                        }
                    }
                    float score = s_frag[i] + bias;
                    float tile_max = halfwarp_reduce_max(score);
                    float m_new = fmaxf(m_row[i], tile_max);
                    float alpha = exp2f(m_row[i] - m_new);
                    float pval = exp2f(score - m_new);
                    float tile_sum = halfwarp_reduce_sum(pval);
                    l_row[i] = l_row[i] * alpha + tile_sum;
                    m_row[i] = m_new;
                    #pragma unroll
                    for (int dt = 0; dt < 8; dt++) {
                        o_frag[dt][i] *= alpha;
                    }
                    sP[wid][local_m][lr] = (__fp16)pval;
                }
            } else {
                #pragma unroll 1
                for (int i = 0; i < 8; i++) {
                    uint32_t local_m = (uint32_t)i * 2u + half_id;
                    uint32_t qm = wm + local_m;
                    uint32_t t = t_base + qm;
                    uint32_t my_pos = pos0 + t;
                    uint32_t my_k_lim = (is_swa != 0u) ? my_pos : (full_pos0 + t);
                    uint32_t my_start = (is_swa != 0u && my_pos >= sliding_window) ? (my_pos + 1u - sliding_window) : 0u;
                    bool valid = (t < m_tokens) && (k_idx <= my_k_lim) && (is_swa == 0u || k_idx >= my_start);
                    float score = -INFINITY;
                    if (valid) {
                        float bias = 0.0f;
                        if (!skip_rb) {
                            uint32_t dist = my_pos - kp;
                            if (dist < rel_extent) {
                                if (use_srb) {
                                    bias = dot16_h16_fdot2(sR[qm], sRB[dist - d_min]);
                                } else {
                                    bias = dot16_h16_f32(sR[qm], rel_bias + (uint64_t)dist * d_rel);
                                }
                            }
                        }
                        score = s_frag[i] + bias;
                    }
                    float tile_max = halfwarp_reduce_max(score);
                    float m_new = fmaxf(m_row[i], tile_max);
                    float alpha = exp2f(m_row[i] - m_new);
                    float pval = valid ? exp2f(score - m_new) : 0.0f;
                    float tile_sum = halfwarp_reduce_sum(pval);
                    l_row[i] = l_row[i] * alpha + tile_sum;
                    m_row[i] = m_new;
                    #pragma unroll
                    for (int dt = 0; dt < 8; dt++) {
                        o_frag[dt][i] *= alpha;
                    }
                    sP[wid][local_m][lr] = (__fp16)pval;
                }
            }
        }
        lds_barrier();

        if (active_w) {
            half16_v pf = load_half16_aligned(&sP[wid][lr][0]);
            #pragma unroll
            for (int dt = 0; dt < 8; dt++) {
                half16_v vf = load_half16_aligned(&kv_sm.sVt[(uint32_t)dt * 16u + lr][0]);
                o_frag[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pf, vf, o_frag[dt]);
            }
        }
        lds_barrier();
    }

    if (t_base + wm < m_tokens) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            uint32_t local_m = (uint32_t)i * 2u + half_id;
            uint32_t t = t_base + wm + local_m;
            if (t < m_tokens) {
                float inv_l = 1.0f / l_row[i];
                uint64_t out_base = (uint64_t)t * q_dim + (uint64_t)h * head_dim;
                #pragma unroll
                for (int dt = 0; dt < 8; dt++) {
                    uint64_t off = out_base + (uint32_t)dt * 16u + lr;
                    attn_o[off] = (__fp16)((o_frag[dt][i] * inv_l) * sigmoid_f32(gate_vec[off]));
                }
            }
        }
    }
}

template<bool Q8_KV>
__device__ __forceinline__ void relbias_sink_attn_gate_batch_gqa3_impl(
    const float *q_cur,
    const float *r_cur,
    const float *sinks,
    const float *rel_bias,
    const uint8_t *k_cache,
    const uint8_t *v_cache,
    const float *gate_vec,
    const uint32_t *key_pos,
    uint32_t pos0,
    uint32_t full_pos0,
    uint32_t m_tokens,
    uint32_t is_swa,
    uint32_t sliding_window,
    uint32_t swa_cap,
    uint32_t rel_extent,
    uint32_t n_head,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t d_rel,
    __fp16 *attn_o
) {
    __shared__ __fp16 sQ[3][32][136];
    __shared__ __fp16 sR[3][32][16];
    __shared__ __fp16 sK[32][136];
    __shared__ __fp16 sVt[128][40];
    __shared__ __fp16 sP[6][16][24];
    __shared__ __fp16 sRB[64][24];
    __shared__ uint32_t sKeyPos[32];

    uint32_t kv_h = blockIdx.x;
    if (kv_h >= n_head_kv) {
        return;
    }
    uint32_t t_base = blockIdx.y * 32u;
    if (t_base >= m_tokens) {
        return;
    }

    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t lr = lane & 15u;
    uint32_t half_id = lane >> 4;
    uint32_t g = wid >> 1;
    uint32_t h = kv_h * 3u + g;
    uint32_t wm = (wid & 1u) * 16u;
    uint32_t q_dim = n_head * head_dim;
    uint32_t rel_dim = n_head * d_rel;
    const float log2e = 1.4426950408889634f;
    float q_scale = rsqrtf((float)head_dim) * log2e;

    for (uint32_t idx = tid; idx < 3u * 32u * 32u; idx += 192u) {
        uint32_t qrow = idx >> 5;
        uint32_t d4 = (idx & 31u) << 2;
        uint32_t gg = qrow >> 5;
        uint32_t qm = qrow & 31u;
        uint32_t t = t_base + qm;
        if (t < m_tokens) {
            float4 qv = *(const float4 *)(q_cur + (uint64_t)t * q_dim + (uint64_t)(kv_h * 3u + gg) * head_dim + d4);
            half2_v h0 = {(__fp16)(qv.x * q_scale), (__fp16)(qv.y * q_scale)};
            half2_v h1 = {(__fp16)(qv.z * q_scale), (__fp16)(qv.w * q_scale)};
            uint2 p;
            memcpy(&p.x, &h0, 4);
            memcpy(&p.y, &h1, 4);
            *(uint2 *)&sQ[gg][qm][d4] = p;
        } else {
            *(uint2 *)&sQ[gg][qm][d4] = make_uint2(0u, 0u);
        }
    }
    for (uint32_t idx = tid; idx < 3u * 32u * 4u; idx += 192u) {
        uint32_t qrow = idx >> 2;
        uint32_t c4 = (idx & 3u) << 2;
        uint32_t gg = qrow >> 5;
        uint32_t qm = qrow & 31u;
        uint32_t t = t_base + qm;
        if (t < m_tokens) {
            float4 rv = *(const float4 *)(r_cur + (uint64_t)t * rel_dim + (uint64_t)(kv_h * 3u + gg) * d_rel + c4);
            half2_v h0 = {(__fp16)(rv.x * log2e), (__fp16)(rv.y * log2e)};
            half2_v h1 = {(__fp16)(rv.z * log2e), (__fp16)(rv.w * log2e)};
            uint2 p;
            memcpy(&p.x, &h0, 4);
            memcpy(&p.y, &h1, 4);
            *(uint2 *)&sR[gg][qm][c4] = p;
        } else {
            *(uint2 *)&sR[gg][qm][c4] = make_uint2(0u, 0u);
        }
    }
    lds_barrier();

    float m_row[8];
    float l_row[8];
    float8_v o_frag[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint32_t qm = wm + (uint32_t)i * 2u + half_id;
        uint32_t t = t_base + qm;
        m_row[i] = (t < m_tokens) ? (sinks[(uint64_t)t * n_head + h] * log2e) : 0.0f;
        l_row[i] = 1.0f;
    }
    #pragma unroll
    for (int dt = 0; dt < 8; dt++) {
        o_frag[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    uint32_t t_last = (t_base + 31u < m_tokens) ? (t_base + 31u) : (m_tokens - 1u);
    uint32_t p_first = pos0 + t_base;
    uint32_t blk_start = (is_swa != 0u && p_first >= sliding_window) ? ((p_first + 1u - sliding_window) & ~31u) : 0u;
    uint32_t blk_end = ((is_swa != 0u) ? pos0 : full_pos0) + t_last;
    uint32_t kv_dim = n_head_kv * head_dim;
    uint64_t kv_stride = (uint64_t)kv_dim;
    uint64_t q_plane = q8_0_q_plane_bytes(swa_cap, kv_dim);
    uint64_t q_head_base = (uint64_t)kv_h * swa_cap * head_dim;
    uint64_t d_head_base = q_plane + (uint64_t)kv_h * swa_cap * (head_dim >> 4);

    for (uint32_t p0 = blk_start; p0 <= blk_end; p0 += 32u) {
        if (is_swa == 0u && tid < 32u) {
            uint32_t k_idx = p0 + tid;
            sKeyPos[tid] = (k_idx <= blk_end) ? key_pos[k_idx] : 0u;
        }
        for (uint32_t idx = tid; idx < 32u * 32u; idx += 192u) {
            uint32_t j = idx >> 5;
            uint32_t l = idx & 31u;
            uint32_t p = p0 + j;
            if (p <= blk_end) {
                uint32_t slot = (is_swa != 0u) ? (p % swa_cap) : p;
                if (Q8_KV) {
                    uint64_t qoff = q_head_base + (uint64_t)slot * head_dim + (uint64_t)l * 4u;
                    uint64_t doff = d_head_base + (uint64_t)slot * (head_dim >> 4);
                    uint32_t kpack = *(const uint32_t *)(k_cache + qoff);
                    float kd = load_q8_scale(k_cache + doff, l >> 3);
                    half2_v kh0 = {(__fp16)((float)(int8_t)(kpack & 0xFFu) * kd), (__fp16)((float)(int8_t)((kpack >> 8) & 0xFFu) * kd)};
                    half2_v kh1 = {(__fp16)((float)(int8_t)((kpack >> 16) & 0xFFu) * kd), (__fp16)((float)(int8_t)((kpack >> 24) & 0xFFu) * kd)};
                    uint2 kp;
                    memcpy(&kp.x, &kh0, 4);
                    memcpy(&kp.y, &kh1, 4);
                    *(uint2 *)&sK[j][l * 4u] = kp;

                    uint32_t vpack = *(const uint32_t *)(v_cache + qoff);
                    float vd = load_q8_scale(v_cache + doff, l >> 3);
                    sVt[l * 4u + 0u][j] = (__fp16)((float)(int8_t)(vpack & 0xFFu) * vd);
                    sVt[l * 4u + 1u][j] = (__fp16)((float)(int8_t)((vpack >> 8) & 0xFFu) * vd);
                    sVt[l * 4u + 2u][j] = (__fp16)((float)(int8_t)((vpack >> 16) & 0xFFu) * vd);
                    sVt[l * 4u + 3u][j] = (__fp16)((float)(int8_t)((vpack >> 24) & 0xFFu) * vd);
                } else {
                    uint64_t kv_base = (uint64_t)slot * kv_stride + (uint64_t)kv_h * head_dim + (uint64_t)l * 4u;
                    *(uint2 *)&sK[j][l * 4u] = *(const uint2 *)(((const __half *)k_cache) + kv_base);
                    const __fp16 *vp = (const __fp16 *)(((const __half *)v_cache) + kv_base);
                    sVt[l * 4u + 0u][j] = vp[0];
                    sVt[l * 4u + 1u][j] = vp[1];
                    sVt[l * 4u + 2u][j] = vp[2];
                    sVt[l * 4u + 3u][j] = vp[3];
                }
            } else {
                *(uint2 *)&sK[j][l * 4u] = make_uint2(0u, 0u);
                sVt[l * 4u + 0u][j] = (__fp16)0.0f;
                sVt[l * 4u + 1u][j] = (__fp16)0.0f;
                sVt[l * 4u + 2u][j] = (__fp16)0.0f;
                sVt[l * 4u + 3u][j] = (__fp16)0.0f;
            }
        }
        lds_barrier();

        bool contig_kp = (is_swa != 0u) || ((p0 + 31u <= blk_end) && (sKeyPos[31] - sKeyPos[0] == 31u));
        uint32_t kp_first = (is_swa != 0u) ? p0 : sKeyPos[0];
        uint32_t kp_last = kp_first + 31u;
        uint32_t d_min = (p_first > kp_last) ? (p_first - kp_last) : 0u;
        uint32_t d_max = (pos0 + t_last >= kp_first) ? (pos0 + t_last - kp_first) : 0u;
        bool use_srb = contig_kp && (d_min < rel_extent);
        bool skip_rb = contig_kp && (d_min >= rel_extent);
        if (use_srb) {
            uint32_t d_end = (d_max < rel_extent) ? d_max : (rel_extent - 1u);
            uint32_t n_rb = (d_end >= d_min) ? (d_end - d_min + 1u) : 0u;
            if (n_rb > 64u) {
                n_rb = 64u;
            }
            for (uint32_t idx = tid; idx < n_rb * 4u; idx += 192u) {
                uint32_t rr = idx >> 2;
                uint32_t c4 = (idx & 3u) << 2;
                float4 bv = *(const float4 *)(rel_bias + (uint64_t)(d_min + rr) * d_rel + c4);
                half2_v h0 = {(__fp16)bv.x, (__fp16)bv.y};
                half2_v h1 = {(__fp16)bv.z, (__fp16)bv.w};
                uint2 p;
                memcpy(&p.x, &h0, 4);
                memcpy(&p.y, &h1, 4);
                *(uint2 *)&sRB[rr][c4] = p;
            }
            lds_barrier();
        }

        uint32_t q_key_base = ((is_swa != 0u) ? pos0 : full_pos0) + t_base + wm;
        if (t_base + wm < m_tokens) {
            #pragma unroll
            for (uint32_t sub = 0u; sub < 2u; sub++) {
                uint32_t p_sub = p0 + sub * 16u;
                if (p_sub > blk_end || p_sub > q_key_base + 15u) {
                    continue;
                }
                float8_v s_frag = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (uint32_t ds = 0u; ds < 128u; ds += 16u) {
                    half16_v qf = load_half16_aligned(&sQ[g][wm + lr][ds]);
                    half16_v kf = load_half16_aligned(&sK[sub * 16u + lr][ds]);
                    s_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf, kf, s_frag);
                }

                uint32_t k_idx = p_sub + lr;
                uint32_t kp = (is_swa != 0u) ? k_idx : sKeyPos[sub * 16u + lr];
                uint32_t pos_w0 = pos0 + t_base + wm;
                uint32_t pos_w15 = pos_w0 + 15u;
                uint32_t max_start = (is_swa != 0u && pos_w15 >= sliding_window) ? (pos_w15 + 1u - sliding_window) : 0u;
                bool full_valid = (t_base + wm + 15u < m_tokens) && (p_sub + 15u <= q_key_base) && (is_swa == 0u || p_sub >= max_start);
                if (full_valid) {
                    uint32_t dist_base = pos_w0 + half_id - kp;
                    #pragma unroll 1
                    for (int i = 0; i < 8; i++) {
                        uint32_t local_m = (uint32_t)i * 2u + half_id;
                        float bias = 0.0f;
                        if (!skip_rb) {
                            uint32_t dist = dist_base + (uint32_t)i * 2u;
                            if (dist < rel_extent) {
                                if (use_srb) {
                                    bias = dot16_h16_fdot2(sR[g][wm + local_m], sRB[dist - d_min]);
                                } else {
                                    bias = dot16_h16_f32(sR[g][wm + local_m], rel_bias + (uint64_t)dist * d_rel);
                                }
                            }
                        }
                        float score = s_frag[i] + bias;
                        float tile_max = halfwarp_reduce_max(score);
                        float m_new = fmaxf(m_row[i], tile_max);
                        float alpha = exp2f(m_row[i] - m_new);
                        float pval = exp2f(score - m_new);
                        float tile_sum = halfwarp_reduce_sum(pval);
                        l_row[i] = l_row[i] * alpha + tile_sum;
                        m_row[i] = m_new;
                        #pragma unroll
                        for (int dt = 0; dt < 8; dt++) {
                            o_frag[dt][i] *= alpha;
                        }
                        sP[wid][local_m][lr] = (__fp16)pval;
                    }
                } else {
                    #pragma unroll 1
                    for (int i = 0; i < 8; i++) {
                        uint32_t local_m = (uint32_t)i * 2u + half_id;
                        uint32_t qm = wm + local_m;
                        uint32_t t = t_base + qm;
                        uint32_t my_pos = pos0 + t;
                        uint32_t my_k_lim = (is_swa != 0u) ? my_pos : (full_pos0 + t);
                        uint32_t my_start = (is_swa != 0u && my_pos >= sliding_window) ? (my_pos + 1u - sliding_window) : 0u;
                        bool valid = (t < m_tokens) && (k_idx <= my_k_lim) && (is_swa == 0u || k_idx >= my_start);
                        float score = -INFINITY;
                        if (valid) {
                            float bias = 0.0f;
                            if (!skip_rb) {
                                uint32_t dist = my_pos - kp;
                                if (dist < rel_extent) {
                                    if (use_srb) {
                                        bias = dot16_h16_fdot2(sR[g][qm], sRB[dist - d_min]);
                                    } else {
                                        bias = dot16_h16_f32(sR[g][qm], rel_bias + (uint64_t)dist * d_rel);
                                    }
                                }
                            }
                            score = s_frag[i] + bias;
                        }
                        float tile_max = halfwarp_reduce_max(score);
                        float m_new = fmaxf(m_row[i], tile_max);
                        float alpha = exp2f(m_row[i] - m_new);
                        float pval = valid ? exp2f(score - m_new) : 0.0f;
                        float tile_sum = halfwarp_reduce_sum(pval);
                        l_row[i] = l_row[i] * alpha + tile_sum;
                        m_row[i] = m_new;
                        #pragma unroll
                        for (int dt = 0; dt < 8; dt++) {
                            o_frag[dt][i] *= alpha;
                        }
                        sP[wid][local_m][lr] = (__fp16)pval;
                    }
                }
                __builtin_amdgcn_wave_barrier();

                half16_v pf = load_half16_aligned(&sP[wid][lr][0]);
                #pragma unroll
                for (int dt = 0; dt < 8; dt++) {
                    half16_v vf = load_half16_aligned(&sVt[(uint32_t)dt * 16u + lr][sub * 16u]);
                    o_frag[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pf, vf, o_frag[dt]);
                }
            }
        }
        lds_barrier();
    }

    if (t_base + wm < m_tokens) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            uint32_t local_m = (uint32_t)i * 2u + half_id;
            uint32_t t = t_base + wm + local_m;
            if (t < m_tokens) {
                float inv_l = 1.0f / l_row[i];
                uint64_t out_base = (uint64_t)t * q_dim + (uint64_t)h * head_dim;
                #pragma unroll
                for (int dt = 0; dt < 8; dt++) {
                    uint64_t off = out_base + (uint32_t)dt * 16u + lr;
                    attn_o[off] = (__fp16)((o_frag[dt][i] * inv_l) * sigmoid_f32(gate_vec[off]));
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(192, 1) void relbias_sink_attn_gate_batch_gqa3(
    const float *q_cur,
    const float *r_cur,
    const float *sinks,
    const float *rel_bias,
    const uint8_t *k_cache,
    const uint8_t *v_cache,
    const float *gate_vec,
    const uint32_t *key_pos,
    uint32_t pos0,
    uint32_t full_pos0,
    uint32_t m_tokens,
    uint32_t is_swa,
    uint32_t sliding_window,
    uint32_t swa_cap,
    uint32_t rel_extent,
    uint32_t n_head,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t d_rel,
    __fp16 *attn_o
) {
    relbias_sink_attn_gate_batch_gqa3_impl<false>(
        q_cur, r_cur, sinks, rel_bias, k_cache, v_cache, gate_vec, key_pos,
        pos0, full_pos0, m_tokens, is_swa, sliding_window, swa_cap, rel_extent,
        n_head, n_head_kv, head_dim, d_rel, attn_o
    );
}

extern "C" __global__ __launch_bounds__(192, 1) void relbias_sink_attn_gate_batch_gqa3_q8_0(
    const float *q_cur,
    const float *r_cur,
    const float *sinks,
    const float *rel_bias,
    const uint8_t *k_cache,
    const uint8_t *v_cache,
    const float *gate_vec,
    const uint32_t *key_pos,
    uint32_t pos0,
    uint32_t full_pos0,
    uint32_t m_tokens,
    uint32_t is_swa,
    uint32_t sliding_window,
    uint32_t swa_cap,
    uint32_t rel_extent,
    uint32_t n_head,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t d_rel,
    __fp16 *attn_o
) {
    relbias_sink_attn_gate_batch_gqa3_impl<true>(
        q_cur, r_cur, sinks, rel_bias, k_cache, v_cache, gate_vec, key_pos,
        pos0, full_pos0, m_tokens, is_swa, sliding_window, swa_cap, rel_extent,
        n_head, n_head_kv, head_dim, d_rel, attn_o
    );
}

extern "C" __global__ __launch_bounds__(128, 2) void relbias_sink_attn_gate_batch(
    const float *q_cur,
    const float *r_cur,
    const float *sinks,
    const float *rel_bias,
    const uint8_t *k_cache,
    const uint8_t *v_cache,
    const float *gate_vec,
    const uint32_t *key_pos,
    uint32_t pos0,
    uint32_t full_pos0,
    uint32_t m_tokens,
    uint32_t is_swa,
    uint32_t sliding_window,
    uint32_t swa_cap,
    uint32_t rel_extent,
    uint32_t n_head,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t d_rel,
    __fp16 *attn_o
) {
    relbias_sink_attn_gate_batch_impl<false>(
        q_cur, r_cur, sinks, rel_bias, k_cache, v_cache, gate_vec, key_pos,
        pos0, full_pos0, m_tokens, is_swa, sliding_window, swa_cap, rel_extent,
        n_head, n_head_kv, head_dim, d_rel, attn_o
    );
}

extern "C" __global__ __launch_bounds__(128, 2) void relbias_sink_attn_gate_batch_q8_0(
    const float *q_cur,
    const float *r_cur,
    const float *sinks,
    const float *rel_bias,
    const uint8_t *k_cache,
    const uint8_t *v_cache,
    const float *gate_vec,
    const uint32_t *key_pos,
    uint32_t pos0,
    uint32_t full_pos0,
    uint32_t m_tokens,
    uint32_t is_swa,
    uint32_t sliding_window,
    uint32_t swa_cap,
    uint32_t rel_extent,
    uint32_t n_head,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t d_rel,
    __fp16 *attn_o
) {
    relbias_sink_attn_gate_batch_impl<true>(
        q_cur, r_cur, sinks, rel_bias, k_cache, v_cache, gate_vec, key_pos,
        pos0, full_pos0, m_tokens, is_swa, sliding_window, swa_cap, rel_extent,
        n_head, n_head_kv, head_dim, d_rel, attn_o
    );
}

extern "C" __global__ void shortconv_post_batch(
    const float *raw,
    uint32_t m_tokens,
    uint32_t d_model,
    const float *conv_w,
    const float *conv_state,
    const float *inp_sa,
    __fp16 *block_dst,
    float *out
) {
    uint32_t c = blockIdx.x * 64u + threadIdx.x;
    if (c >= d_model) {
        return;
    }
    uint32_t t_start = blockIdx.y * 32u;
    if (t_start >= m_tokens) {
        return;
    }
    uint32_t t_end = (t_start + 32u < m_tokens) ? (t_start + 32u) : m_tokens;
    uint32_t s = c * 3u;
    float p0, p1, p2;
    if (t_start >= 3u) {
        p0 = raw[(uint64_t)(t_start - 3u) * d_model + c];
        p1 = raw[(uint64_t)(t_start - 2u) * d_model + c];
        p2 = raw[(uint64_t)(t_start - 1u) * d_model + c];
    } else if (t_start == 2u) {
        p0 = conv_state[s + 2u];
        p1 = raw[c];
        p2 = raw[(uint64_t)d_model + c];
    } else if (t_start == 1u) {
        p0 = conv_state[s + 1u];
        p1 = conv_state[s + 2u];
        p2 = raw[c];
    } else {
        p0 = conv_state[s];
        p1 = conv_state[s + 1u];
        p2 = conv_state[s + 2u];
    }
    float4 wv = ((const float4 *)conv_w)[c];
    for (uint32_t t = t_start; t < t_end; t++) {
        uint64_t off = (uint64_t)t * d_model + c;
        float p3 = raw[off];
        float y = (p3 + fmaf(p0, wv.x, fmaf(p1, wv.y, fmaf(p2, wv.z, p3 * wv.w)))) * 0.44721359549995793f;
        p0 = p1;
        p1 = p2;
        p2 = p3;
        float sa = inp_sa[off];
        if (block_dst != nullptr) {
            block_dst[off] = (__fp16)sa;
            out[off] = y;
        } else {
            out[off] = sa + y;
        }
    }
}

extern "C" __global__ void moe_select_top8_batch(
    const float *router_logits,
    const float *exp_probs_b,
    uint32_t m_tokens,
    uint32_t n_exp,
    uint32_t top_k,
    float route_scale,
    uint32_t *sel_ids,
    float *sel_weights
) {
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t t = blockIdx.x * 4u + wid;
    if (t >= m_tokens) {
        return;
    }

    const float *rl_row = router_logits + (uint64_t)t * n_exp;
    float p[4];
    float s[4];
    uint32_t id[4];
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; j++) {
        uint32_t e = j * 32u + lane;
        id[j] = e;
        if (e < n_exp) {
            float prob = sigmoid_f32(rl_row[e]);
            p[j] = prob;
            s[j] = prob + exp_probs_b[e];
        } else {
            p[j] = 0.0f;
            s[j] = -INFINITY;
        }
    }

    uint32_t out_ids[8];
    float out_probs[8];
    for (uint32_t k = 0u; k < top_k; k++) {
        float bv = s[0];
        uint32_t bi = id[0];
        float bp = p[0];
        #pragma unroll
        for (uint32_t j = 1u; j < 4u; j++) {
            if (s[j] > bv || (s[j] == bv && id[j] < bi)) {
                bv = s[j];
                bi = id[j];
                bp = p[j];
            }
        }
        for (uint32_t off = 16u; off > 0u; off >>= 1) {
            float ov = __shfl_xor(bv, off, 32);
            uint32_t oi = __shfl_xor(bi, off, 32);
            float op = __shfl_xor(bp, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
                bp = op;
            }
        }
        out_ids[k] = bi;
        out_probs[k] = bp;
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; j++) {
            if (id[j] == bi) {
                s[j] = -INFINITY;
            }
        }
    }

    if (lane == 0u) {
        float w_sum = 1.0e-20f;
        for (uint32_t k = 0u; k < top_k; k++) {
            w_sum += out_probs[k];
        }
        float scale = route_scale / w_sum;
        uint32_t *id_dst = sel_ids + (uint64_t)t * top_k;
        float *w_dst = sel_weights + (uint64_t)t * top_k;
        for (uint32_t k = 0u; k < top_k; k++) {
            id_dst[k] = out_ids[k];
            w_dst[k] = out_probs[k] * scale;
        }
    }
}

extern "C" __global__ void moe_bucket_sort_tiles(
    const uint32_t *sel_ids,
    const float *sel_weights,
    uint32_t m_tokens,
    uint32_t n_exp,
    uint32_t top_k,
    uint32_t n_gu_chunks,
    uint32_t n_dn_chunks,
    uint32_t *sorted_tok,
    uint32_t *sorted_slot,
    float *sorted_wt,
    uint32_t *tile_exp,
    uint32_t *tile_start,
    uint32_t *tile_len,
    uint32_t *n_tiles_out,
    uint32_t *gu_work,
    uint32_t *dn_work
) {
    __shared__ uint32_t s_counts[128];
    __shared__ uint32_t s_cursor[128];
    __shared__ uint32_t s_t0[128];

    uint32_t tid = threadIdx.x;
    if (tid < n_exp) {
        s_counts[tid] = 0u;
    }
    __syncthreads();

    uint32_t total = m_tokens * top_k;
    for (uint32_t i = tid; i < total; i += 128u) {
        atomicAdd(&s_counts[sel_ids[i]], 1u);
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t off = 0u;
        uint32_t nt = 0u;
        for (uint32_t e = 0u; e < n_exp; e++) {
            uint32_t cnt = s_counts[e];
            s_cursor[e] = off;
            s_t0[e] = nt;
            off += cnt;
            nt += (cnt + 63u) >> 6;
        }
        n_tiles_out[0] = nt;
        n_tiles_out[1] = nt * n_gu_chunks;
        n_tiles_out[2] = nt * n_dn_chunks;
    }
    __syncthreads();

    if (tid < n_exp) {
        uint32_t cnt = s_counts[tid];
        if (cnt > 0u) {
            uint32_t off = s_cursor[tid];
            uint32_t t0 = s_t0[tid];
            uint32_t nt_e = (cnt + 63u) >> 6;
            for (uint32_t k = 0u; k < nt_e; k++) {
                uint32_t s = k << 6;
                uint32_t len = (cnt - s < 64u) ? (cnt - s) : 64u;
                tile_exp[t0 + k] = tid;
                tile_start[t0 + k] = off + s;
                tile_len[t0 + k] = len;
            }
            uint32_t gu_base = t0 * n_gu_chunks;
            for (uint32_t r = 0u; r < n_gu_chunks; r++) {
                for (uint32_t k = 0u; k < nt_e; k++) {
                    gu_work[gu_base + r * nt_e + k] = ((t0 + k) << 8) | r;
                }
            }
            uint32_t dn_base = t0 * n_dn_chunks;
            for (uint32_t r = 0u; r < n_dn_chunks; r++) {
                for (uint32_t k = 0u; k < nt_e; k++) {
                    dn_work[dn_base + r * nt_e + k] = ((t0 + k) << 8) | r;
                }
            }
        }
    }
    __syncthreads();

    for (uint32_t slot = tid; slot < total; slot += 128u) {
        uint32_t e = sel_ids[slot];
        uint32_t dst = atomicAdd(&s_cursor[e], 1u);
        sorted_tok[dst] = slot / top_k;
        sorted_slot[dst] = slot;
        sorted_wt[dst] = sel_weights[slot];
    }
}

__device__ __forceinline__ uint2 e2m1_quad_to_h4_scaled(uint32_t q4, half2_v dh2) {
    uint32_t hi = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, q4 & 0x07070707u)
                | ((q4 & 0x08080808u) << 4);
    uint32_t w01 = __builtin_amdgcn_perm(0u, hi, 0x01040004u);
    uint32_t w23 = __builtin_amdgcn_perm(0u, hi, 0x03040204u);
    half2_v h01, h23;
    memcpy(&h01, &w01, 4);
    memcpy(&h23, &w23, 4);
    h01 = h01 * dh2;
    h23 = h23 * dh2;
    uint2 out;
    memcpy(&out.x, &h01, 4);
    memcpy(&out.y, &h23, 4);
    return out;
}

__device__ __forceinline__ half16_v unpack_nvfp4_sub_to_half16(uint8_t d_raw, uint32_t q0, uint32_t q1) {
    __fp16 dh = ue4m3_to_f16(d_raw);
    half2_v dh2 = {dh, dh};
    uint2 l0 = e2m1_quad_to_h4_scaled(q0, dh2);
    uint2 l1 = e2m1_quad_to_h4_scaled(q1, dh2);
    uint2 h0 = e2m1_quad_to_h4_scaled(q0 >> 4, dh2);
    uint2 h1 = e2m1_quad_to_h4_scaled(q1 >> 4, dh2);
    uint4 tmp[2] = {
        make_uint4(l0.x, l0.y, l1.x, l1.y),
        make_uint4(h0.x, h0.y, h1.x, h1.y)
    };
    half16_v out;
    memcpy(&out, tmp, 32);
    return out;
}

__device__ __forceinline__ void load_nvfp4_half_regs(
    const uint8_t *bp,
    uint32_t half_id,
    bool valid,
    uint32_t &d4,
    uint2 &qa,
    uint2 &qb
) {
    if (valid) {
        const uint32_t *u = (const uint32_t *)bp;
        uint32_t o = half_id << 1;
        d4 = u[0];
        qa = make_uint2(u[1u + o], u[2u + o]);
        qb = make_uint2(u[5u + o], u[6u + o]);
    } else {
        d4 = 0u;
        qa = make_uint2(0u, 0u);
        qb = make_uint2(0u, 0u);
    }
}

__device__ __forceinline__ void split_unpack_nvfp4_pair(
    uint8_t d_my,
    uint2 q_my,
    uint32_t half_id,
    half16_v &bf0,
    half16_v &bf1
) {
    half16_v mine = unpack_nvfp4_sub_to_half16(d_my, q_my.x, q_my.y);
    uint32_t r[8];
    uint32_t sw[8];
    uint32_t r0[8];
    uint32_t r1[8];
    memcpy(r, &mine, 32);
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        sw[i] = __shfl_xor(r[i], 16, 32);
        r0[i] = (half_id == 0u) ? r[i] : sw[i];
        r1[i] = (half_id == 0u) ? sw[i] : r[i];
    }
    memcpy(&bf0, r0, 32);
    memcpy(&bf1, r1, 32);
}

extern "C" __global__ void moe_gate_up_situ_batch_nvfp4(
    const uint8_t *gu_weights,
    const float *gu_scales,
    const __fp16 *moe_in,
    const uint32_t *sorted_tok,
    const uint32_t *tile_exp,
    const uint32_t *tile_start,
    const uint32_t *tile_len,
    const uint32_t *n_tiles_ptr,
    const uint32_t *work_list,
    uint32_t n_in,
    uint32_t d_ff,
    uint64_t exp_byte_stride,
    float beta,
    float lb,
    __fp16 *hidden_out
) {
    uint32_t bid = blockIdx.x;
    if (bid >= n_tiles_ptr[1]) {
        return;
    }
    uint32_t packed = work_list[bid];
    uint32_t tile_idx = packed >> 8;

    __shared__ uint32_t s_tok[64];
    __shared__ union {
        __fp16 sA[2][64][72];
        float sG[16][132];
    } sm;

    uint32_t tid = threadIdx.x;
    uint32_t t_start = tile_start[tile_idx];
    uint32_t t_len = tile_len[tile_idx];
    if (tid < t_len) {
        s_tok[tid] = sorted_tok[t_start + tid];
    }
    lds_barrier();

    uint32_t e = tile_exp[tile_idx];
    float sc = (gu_scales != nullptr) ? gu_scales[e] : 1.0f;
    uint32_t r_base = (packed & 0xFFu) * 128u;
    uint32_t nb = n_in >> 6;
    uint64_t row_bytes = (uint64_t)nb * 36ull;
    const uint8_t *exp_base = gu_weights + (uint64_t)e * exp_byte_stride;

    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t is_up = wid >> 3;
    uint32_t wn = (wid & 7u) * 16u;
    uint32_t lr = lane & 15u;
    uint32_t half_id = lane >> 4;

    float8_v acc[4];
    #pragma unroll
    for (int m = 0; m < 4; m++) {
        acc[m] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    uint32_t m_chunks = (t_len + 15u) >> 4;
    uint32_t t_len_pad16 = m_chunks << 4;

    uint32_t row_idx = r_base + wn + lr;
    bool v_row = row_idx < d_ff;
    uint64_t half_off = (is_up != 0u) ? ((uint64_t)d_ff * row_bytes) : 0ull;
    const uint8_t *pw = exp_base + half_off + (uint64_t)row_idx * row_bytes;

    uint32_t ar = tid >> 3;
    uint32_t ac8 = (tid & 7u) << 3;
    bool do_a = ar < t_len_pad16;
    bool valid_a = ar < t_len;
    uint32_t a_tok = valid_a ? s_tok[ar] : 0u;

    uint4 a_reg = valid_a
        ? *(const uint4 *)(moe_in + (uint64_t)a_tok * n_in + ac8)
        : make_uint4(0u, 0u, 0u, 0u);
    uint32_t d4;
    uint2 qa, qb;
    load_nvfp4_half_regs(pw, half_id, v_row, d4, qa, qb);

    for (uint32_t b = 0u; b < nb; b++) {
        uint32_t buf = b & 1u;
        if (do_a) {
            *(uint4 *)&sm.sA[buf][ar][ac8] = a_reg;
        }
        lds_barrier();

        uint32_t d4_c = d4;
        uint2 qa_c = qa;
        uint2 qb_c = qb;
        if (b + 1u < nb) {
            if (valid_a) {
                uint32_t k_next = (b + 1u) << 6;
                a_reg = *(const uint4 *)(moe_in + (uint64_t)a_tok * n_in + k_next + ac8);
            }
            load_nvfp4_half_regs(pw + (uint64_t)(b + 1u) * 36ull, half_id, v_row, d4, qa, qb);
        }

        half16_v bf0, bf1;
        split_unpack_nvfp4_pair((uint8_t)((d4_c >> (half_id << 3)) & 0xFFu), qa_c, half_id, bf0, bf1);
        acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sm.sA[buf][lr][0u]), bf0, acc[0]);
        if (m_chunks > 1u) {
            acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sm.sA[buf][16u + lr][0u]), bf0, acc[1]);
            if (m_chunks > 2u) {
                acc[2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sm.sA[buf][32u + lr][0u]), bf0, acc[2]);
                if (m_chunks > 3u) {
                    acc[3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sm.sA[buf][48u + lr][0u]), bf0, acc[3]);
                }
            }
        }
        acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sm.sA[buf][lr][16u]), bf1, acc[0]);
        if (m_chunks > 1u) {
            acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sm.sA[buf][16u + lr][16u]), bf1, acc[1]);
            if (m_chunks > 2u) {
                acc[2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sm.sA[buf][32u + lr][16u]), bf1, acc[2]);
                if (m_chunks > 3u) {
                    acc[3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sm.sA[buf][48u + lr][16u]), bf1, acc[3]);
                }
            }
        }
        half16_v bf2, bf3;
        split_unpack_nvfp4_pair((uint8_t)((d4_c >> (16u + (half_id << 3))) & 0xFFu), qb_c, half_id, bf2, bf3);
        acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sm.sA[buf][lr][32u]), bf2, acc[0]);
        if (m_chunks > 1u) {
            acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sm.sA[buf][16u + lr][32u]), bf2, acc[1]);
            if (m_chunks > 2u) {
                acc[2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sm.sA[buf][32u + lr][32u]), bf2, acc[2]);
                if (m_chunks > 3u) {
                    acc[3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sm.sA[buf][48u + lr][32u]), bf2, acc[3]);
                }
            }
        }
        acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sm.sA[buf][lr][48u]), bf3, acc[0]);
        if (m_chunks > 1u) {
            acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sm.sA[buf][16u + lr][48u]), bf3, acc[1]);
            if (m_chunks > 2u) {
                acc[2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sm.sA[buf][32u + lr][48u]), bf3, acc[2]);
                if (m_chunks > 3u) {
                    acc[3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sm.sA[buf][48u + lr][48u]), bf3, acc[3]);
                }
            }
        }
    }
    lds_barrier();

    uint32_t col = wn + lr;
    for (uint32_t m = 0u; m < m_chunks; m++) {
        if (is_up == 0u && v_row) {
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                uint32_t lm = (uint32_t)i * 2u + half_id;
                if (m * 16u + lm < t_len) {
                    sm.sG[lm][col] = acc[m][i] * sc;
                }
            }
        }
        lds_barrier();
        if (is_up != 0u && v_row) {
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                uint32_t lm = (uint32_t)i * 2u + half_id;
                uint32_t r = m * 16u + lm;
                if (r < t_len) {
                    float gv = sm.sG[lm][col];
                    float uv = acc[m][i] * sc;
                    float act = (beta * tanhf(gv / beta)) * sigmoid_f32(gv);
                    float lin = lb * tanhf(uv / lb);
                    hidden_out[(uint64_t)(t_start + r) * d_ff + row_idx] = (__fp16)(act * lin);
                }
            }
        }
        if (m + 1u < m_chunks) {
            lds_barrier();
        }
    }
}

extern "C" __global__ void moe_down_batch_nvfp4(
    const uint8_t *down_weights,
    const float *down_scales,
    const __fp16 *hidden_in,
    const uint32_t *sorted_slot,
    const float *sorted_wt,
    const uint32_t *tile_exp,
    const uint32_t *tile_start,
    const uint32_t *tile_len,
    const uint32_t *n_tiles_ptr,
    const uint32_t *work_list,
    uint32_t n_in,
    uint32_t n_out,
    uint64_t exp_byte_stride,
    float *down_slots_out
) {
    uint32_t bid = blockIdx.x;
    if (bid >= n_tiles_ptr[2]) {
        return;
    }
    uint32_t packed = work_list[bid];
    uint32_t tile_idx = packed >> 8;

    __shared__ uint32_t s_slot[64];
    __shared__ float s_wt[64];
    __shared__ __fp16 sA[2][64][72];

    uint32_t tid = threadIdx.x;
    uint32_t t_start = tile_start[tile_idx];
    uint32_t t_len = tile_len[tile_idx];
    uint32_t e = tile_exp[tile_idx];
    float sc = (down_scales != nullptr) ? down_scales[e] : 1.0f;
    if (tid < t_len) {
        s_slot[tid] = sorted_slot[t_start + tid];
        s_wt[tid] = sorted_wt[t_start + tid] * sc;
    }
    lds_barrier();

    uint32_t n0 = (packed & 0xFFu) * 256u;
    uint32_t nb = n_in >> 6;
    uint64_t row_bytes = (uint64_t)nb * 36ull;
    const uint8_t *exp_base = down_weights + (uint64_t)e * exp_byte_stride;

    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t lr = lane & 15u;
    uint32_t half_id = lane >> 4;

    float8_v acc[4];
    #pragma unroll
    for (int m = 0; m < 4; m++) {
        acc[m] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    uint32_t m_chunks = (t_len + 15u) >> 4;
    uint32_t t_len_pad16 = m_chunks << 4;

    uint32_t c = n0 + wid * 16u + lr;
    bool v_row = c < n_out;
    const uint8_t *pw = exp_base + (uint64_t)c * row_bytes;

    uint32_t ar = tid >> 3;
    uint32_t ac8 = (tid & 7u) << 3;
    bool do_a = ar < t_len_pad16;
    bool valid_a = ar < t_len;

    uint4 a_reg = valid_a
        ? *(const uint4 *)(hidden_in + (uint64_t)(t_start + ar) * n_in + ac8)
        : make_uint4(0u, 0u, 0u, 0u);
    uint32_t d4;
    uint2 qa, qb;
    load_nvfp4_half_regs(pw, half_id, v_row, d4, qa, qb);

    for (uint32_t b = 0u; b < nb; b++) {
        uint32_t buf = b & 1u;
        if (do_a) {
            *(uint4 *)&sA[buf][ar][ac8] = a_reg;
        }
        lds_barrier();

        uint32_t d4_c = d4;
        uint2 qa_c = qa;
        uint2 qb_c = qb;
        if (b + 1u < nb) {
            if (valid_a) {
                uint32_t k_next = (b + 1u) << 6;
                a_reg = *(const uint4 *)(hidden_in + (uint64_t)(t_start + ar) * n_in + k_next + ac8);
            }
            load_nvfp4_half_regs(pw + (uint64_t)(b + 1u) * 36ull, half_id, v_row, d4, qa, qb);
        }

        half16_v bf0, bf1;
        split_unpack_nvfp4_pair((uint8_t)((d4_c >> (half_id << 3)) & 0xFFu), qa_c, half_id, bf0, bf1);
        acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sA[buf][lr][0u]), bf0, acc[0]);
        if (m_chunks > 1u) {
            acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sA[buf][16u + lr][0u]), bf0, acc[1]);
            if (m_chunks > 2u) {
                acc[2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sA[buf][32u + lr][0u]), bf0, acc[2]);
                if (m_chunks > 3u) {
                    acc[3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sA[buf][48u + lr][0u]), bf0, acc[3]);
                }
            }
        }
        acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sA[buf][lr][16u]), bf1, acc[0]);
        if (m_chunks > 1u) {
            acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sA[buf][16u + lr][16u]), bf1, acc[1]);
            if (m_chunks > 2u) {
                acc[2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sA[buf][32u + lr][16u]), bf1, acc[2]);
                if (m_chunks > 3u) {
                    acc[3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sA[buf][48u + lr][16u]), bf1, acc[3]);
                }
            }
        }
        half16_v bf2, bf3;
        split_unpack_nvfp4_pair((uint8_t)((d4_c >> (16u + (half_id << 3))) & 0xFFu), qb_c, half_id, bf2, bf3);
        acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sA[buf][lr][32u]), bf2, acc[0]);
        if (m_chunks > 1u) {
            acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sA[buf][16u + lr][32u]), bf2, acc[1]);
            if (m_chunks > 2u) {
                acc[2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sA[buf][32u + lr][32u]), bf2, acc[2]);
                if (m_chunks > 3u) {
                    acc[3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sA[buf][48u + lr][32u]), bf2, acc[3]);
                }
            }
        }
        acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sA[buf][lr][48u]), bf3, acc[0]);
        if (m_chunks > 1u) {
            acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sA[buf][16u + lr][48u]), bf3, acc[1]);
            if (m_chunks > 2u) {
                acc[2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sA[buf][32u + lr][48u]), bf3, acc[2]);
                if (m_chunks > 3u) {
                    acc[3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sA[buf][48u + lr][48u]), bf3, acc[3]);
                }
            }
        }
    }

    if (v_row) {
        #pragma unroll
        for (uint32_t m = 0u; m < 4u; m++) {
            if (m < m_chunks) {
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    uint32_t lr_m = m * 16u + (uint32_t)i * 2u + half_id;
                    if (lr_m < t_len) {
                        uint64_t slot_base = (uint64_t)s_slot[lr_m] * n_out;
                        down_slots_out[slot_base + c] = acc[m][i] * s_wt[lr_m];
                    }
                }
            }
        }
    }
}

__device__ __forceinline__ void split_unpack_q8_pair(
    __fp16 dh,
    uint4 q_my,
    uint32_t half_id,
    half16_v &bf0,
    half16_v &bf1
) {
    half16_v mine = unpack_q8_half_to_half16(dh, q_my);
    uint32_t r[8];
    uint32_t sw[8];
    uint32_t r0[8];
    uint32_t r1[8];
    memcpy(r, &mine, 32);
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        sw[i] = __shfl_xor(r[i], 16, 32);
        r0[i] = (half_id == 0u) ? r[i] : sw[i];
        r1[i] = (half_id == 0u) ? sw[i] : r[i];
    }
    memcpy(&bf0, r0, 32);
    memcpy(&bf1, r1, 32);
}

extern "C" __global__ void moe_gate_up_situ_batch_q8_0(
    const uint8_t *gu_weights,
    const float *gu_scales,
    const __fp16 *moe_in,
    const uint32_t *sorted_tok,
    const uint32_t *tile_exp,
    const uint32_t *tile_start,
    const uint32_t *tile_len,
    const uint32_t *n_tiles_ptr,
    const uint32_t *work_list,
    uint32_t n_in,
    uint32_t d_ff,
    uint64_t exp_byte_stride,
    float beta,
    float lb,
    __fp16 *hidden_out
) {
    uint32_t bid = blockIdx.x;
    if (bid >= n_tiles_ptr[1]) {
        return;
    }
    uint32_t packed = work_list[bid];
    uint32_t tile_idx = packed >> 8;

    __shared__ uint32_t s_tok[64];
    __shared__ union {
        __fp16 sA[2][64][72];
        float sG[16][132];
    } sm;

    uint32_t tid = threadIdx.x;
    uint32_t t_start = tile_start[tile_idx];
    uint32_t t_len = tile_len[tile_idx];
    if (tid < t_len) {
        s_tok[tid] = sorted_tok[t_start + tid];
    }
    lds_barrier();

    uint32_t e = tile_exp[tile_idx];
    float sc = (gu_scales != nullptr) ? gu_scales[e] : 1.0f;
    uint32_t r_base = (packed & 0xFFu) * 128u;
    uint32_t nb = n_in >> 5;
    uint64_t row_bytes = (uint64_t)nb * 34ull;
    const uint8_t *exp_base = gu_weights + (uint64_t)e * exp_byte_stride;

    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t is_up = wid >> 3;
    uint32_t wn = (wid & 7u) * 16u;
    uint32_t lr = lane & 15u;
    uint32_t half_id = lane >> 4;

    float8_v acc[4];
    #pragma unroll
    for (int m = 0; m < 4; m++) {
        acc[m] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    uint32_t m_chunks = (t_len + 15u) >> 4;
    uint32_t t_len_pad16 = m_chunks << 4;

    uint32_t row_idx = r_base + wn + lr;
    bool v_row = row_idx < d_ff;
    uint64_t half_off = (is_up != 0u) ? ((uint64_t)d_ff * row_bytes) : 0ull;
    const uint8_t *pw = exp_base + half_off + (uint64_t)row_idx * row_bytes;

    uint32_t ar = tid >> 3;
    uint32_t ac8 = (tid & 7u) << 3;
    bool do_a = ar < t_len_pad16;
    bool valid_a = ar < t_len;
    uint32_t a_tok = valid_a ? s_tok[ar] : 0u;

    uint32_t k_lim0 = (1u < nb) ? 64u : 32u;
    uint4 a_reg = (valid_a && ac8 < k_lim0)
        ? *(const uint4 *)(moe_in + (uint64_t)a_tok * n_in + ac8)
        : make_uint4(0u, 0u, 0u, 0u);
    __fp16 dh_a;
    uint4 q_a;
    load_q8_half_regs(pw, half_id, v_row && (0u < nb), dh_a, q_a);

    for (uint32_t b = 0u; b < nb; b += 2u) {
        uint32_t buf = (b >> 1) & 1u;
        if (do_a) {
            *(uint4 *)&sm.sA[buf][ar][ac8] = a_reg;
        }
        lds_barrier();

        bool has_b1 = (b + 1u) < nb;
        __fp16 dh_b;
        uint4 q_b;
        load_q8_half_regs(pw + (uint64_t)(b + 1u) * 34ull, half_id, v_row && has_b1, dh_b, q_b);
        if (b + 2u < nb && do_a) {
            uint32_t k_next = (b + 2u) << 5;
            uint32_t k_lim_n = (b + 3u < nb) ? 64u : 32u;
            a_reg = (valid_a && ac8 < k_lim_n)
                ? *(const uint4 *)(moe_in + (uint64_t)a_tok * n_in + k_next + ac8)
                : make_uint4(0u, 0u, 0u, 0u);
        }

        {
            half16_v bf0, bf1;
            split_unpack_q8_pair(dh_a, q_a, half_id, bf0, bf1);
            acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sm.sA[buf][lr][0u]), bf0, acc[0]);
            if (m_chunks > 1u) {
                acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sm.sA[buf][16u + lr][0u]), bf0, acc[1]);
                if (m_chunks > 2u) {
                    acc[2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sm.sA[buf][32u + lr][0u]), bf0, acc[2]);
                    if (m_chunks > 3u) {
                        acc[3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sm.sA[buf][48u + lr][0u]), bf0, acc[3]);
                    }
                }
            }
            acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sm.sA[buf][lr][16u]), bf1, acc[0]);
            if (m_chunks > 1u) {
                acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sm.sA[buf][16u + lr][16u]), bf1, acc[1]);
                if (m_chunks > 2u) {
                    acc[2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sm.sA[buf][32u + lr][16u]), bf1, acc[2]);
                    if (m_chunks > 3u) {
                        acc[3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sm.sA[buf][48u + lr][16u]), bf1, acc[3]);
                    }
                }
            }
        }

        if (b + 2u < nb) {
            load_q8_half_regs(pw + (uint64_t)(b + 2u) * 34ull, half_id, v_row, dh_a, q_a);
        }

        if (has_b1) {
            half16_v bf0, bf1;
            split_unpack_q8_pair(dh_b, q_b, half_id, bf0, bf1);
            acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sm.sA[buf][lr][32u]), bf0, acc[0]);
            if (m_chunks > 1u) {
                acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sm.sA[buf][16u + lr][32u]), bf0, acc[1]);
                if (m_chunks > 2u) {
                    acc[2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sm.sA[buf][32u + lr][32u]), bf0, acc[2]);
                    if (m_chunks > 3u) {
                        acc[3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sm.sA[buf][48u + lr][32u]), bf0, acc[3]);
                    }
                }
            }
            acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sm.sA[buf][lr][48u]), bf1, acc[0]);
            if (m_chunks > 1u) {
                acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sm.sA[buf][16u + lr][48u]), bf1, acc[1]);
                if (m_chunks > 2u) {
                    acc[2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sm.sA[buf][32u + lr][48u]), bf1, acc[2]);
                    if (m_chunks > 3u) {
                        acc[3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sm.sA[buf][48u + lr][48u]), bf1, acc[3]);
                    }
                }
            }
        }
    }
    lds_barrier();

    uint32_t col = wn + lr;
    for (uint32_t m = 0u; m < m_chunks; m++) {
        if (is_up == 0u && v_row) {
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                uint32_t lm = (uint32_t)i * 2u + half_id;
                if (m * 16u + lm < t_len) {
                    sm.sG[lm][col] = acc[m][i] * sc;
                }
            }
        }
        lds_barrier();
        if (is_up != 0u && v_row) {
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                uint32_t lm = (uint32_t)i * 2u + half_id;
                uint32_t r = m * 16u + lm;
                if (r < t_len) {
                    float gv = sm.sG[lm][col];
                    float uv = acc[m][i] * sc;
                    float act = (beta * tanhf(gv / beta)) * sigmoid_f32(gv);
                    float lin = lb * tanhf(uv / lb);
                    hidden_out[(uint64_t)(t_start + r) * d_ff + row_idx] = (__fp16)(act * lin);
                }
            }
        }
        if (m + 1u < m_chunks) {
            lds_barrier();
        }
    }
}

extern "C" __global__ void moe_down_batch_q8_0(
    const uint8_t *down_weights,
    const float *down_scales,
    const __fp16 *hidden_in,
    const uint32_t *sorted_slot,
    const float *sorted_wt,
    const uint32_t *tile_exp,
    const uint32_t *tile_start,
    const uint32_t *tile_len,
    const uint32_t *n_tiles_ptr,
    const uint32_t *work_list,
    uint32_t n_in,
    uint32_t n_out,
    uint64_t exp_byte_stride,
    float *down_slots_out
) {
    uint32_t bid = blockIdx.x;
    if (bid >= n_tiles_ptr[2]) {
        return;
    }
    uint32_t packed = work_list[bid];
    uint32_t tile_idx = packed >> 8;

    __shared__ uint32_t s_slot[64];
    __shared__ float s_wt[64];
    __shared__ __fp16 sA[2][64][72];

    uint32_t tid = threadIdx.x;
    uint32_t t_start = tile_start[tile_idx];
    uint32_t t_len = tile_len[tile_idx];
    uint32_t e = tile_exp[tile_idx];
    float sc = (down_scales != nullptr) ? down_scales[e] : 1.0f;
    if (tid < t_len) {
        s_slot[tid] = sorted_slot[t_start + tid];
        s_wt[tid] = sorted_wt[t_start + tid] * sc;
    }
    lds_barrier();

    uint32_t n0 = (packed & 0xFFu) * 256u;
    uint32_t nb = n_in >> 5;
    uint64_t row_bytes = (uint64_t)nb * 34ull;
    const uint8_t *exp_base = down_weights + (uint64_t)e * exp_byte_stride;

    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t lr = lane & 15u;
    uint32_t half_id = lane >> 4;

    float8_v acc[4];
    #pragma unroll
    for (int m = 0; m < 4; m++) {
        acc[m] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    uint32_t m_chunks = (t_len + 15u) >> 4;
    uint32_t t_len_pad16 = m_chunks << 4;

    uint32_t c = n0 + wid * 16u + lr;
    bool v_row = c < n_out;
    const uint8_t *pw = exp_base + (uint64_t)c * row_bytes;

    uint32_t ar = tid >> 3;
    uint32_t ac8 = (tid & 7u) << 3;
    bool do_a = ar < t_len_pad16;
    bool valid_a = ar < t_len;

    uint32_t k_lim0 = (1u < nb) ? 64u : 32u;
    uint4 a_reg = (valid_a && ac8 < k_lim0)
        ? *(const uint4 *)(hidden_in + (uint64_t)(t_start + ar) * n_in + ac8)
        : make_uint4(0u, 0u, 0u, 0u);
    __fp16 dh_a;
    uint4 q_a;
    load_q8_half_regs(pw, half_id, v_row && (0u < nb), dh_a, q_a);

    for (uint32_t b = 0u; b < nb; b += 2u) {
        uint32_t buf = (b >> 1) & 1u;
        if (do_a) {
            *(uint4 *)&sA[buf][ar][ac8] = a_reg;
        }
        lds_barrier();

        bool has_b1 = (b + 1u) < nb;
        __fp16 dh_b;
        uint4 q_b;
        load_q8_half_regs(pw + (uint64_t)(b + 1u) * 34ull, half_id, v_row && has_b1, dh_b, q_b);
        if (b + 2u < nb && do_a) {
            uint32_t k_next = (b + 2u) << 5;
            uint32_t k_lim_n = (b + 3u < nb) ? 64u : 32u;
            a_reg = (valid_a && ac8 < k_lim_n)
                ? *(const uint4 *)(hidden_in + (uint64_t)(t_start + ar) * n_in + k_next + ac8)
                : make_uint4(0u, 0u, 0u, 0u);
        }

        {
            half16_v bf0, bf1;
            split_unpack_q8_pair(dh_a, q_a, half_id, bf0, bf1);
            acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sA[buf][lr][0u]), bf0, acc[0]);
            if (m_chunks > 1u) {
                acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sA[buf][16u + lr][0u]), bf0, acc[1]);
                if (m_chunks > 2u) {
                    acc[2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sA[buf][32u + lr][0u]), bf0, acc[2]);
                    if (m_chunks > 3u) {
                        acc[3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sA[buf][48u + lr][0u]), bf0, acc[3]);
                    }
                }
            }
            acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sA[buf][lr][16u]), bf1, acc[0]);
            if (m_chunks > 1u) {
                acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sA[buf][16u + lr][16u]), bf1, acc[1]);
                if (m_chunks > 2u) {
                    acc[2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sA[buf][32u + lr][16u]), bf1, acc[2]);
                    if (m_chunks > 3u) {
                        acc[3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sA[buf][48u + lr][16u]), bf1, acc[3]);
                    }
                }
            }
        }

        if (b + 2u < nb) {
            load_q8_half_regs(pw + (uint64_t)(b + 2u) * 34ull, half_id, v_row, dh_a, q_a);
        }

        if (has_b1) {
            half16_v bf0, bf1;
            split_unpack_q8_pair(dh_b, q_b, half_id, bf0, bf1);
            acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sA[buf][lr][32u]), bf0, acc[0]);
            if (m_chunks > 1u) {
                acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sA[buf][16u + lr][32u]), bf0, acc[1]);
                if (m_chunks > 2u) {
                    acc[2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sA[buf][32u + lr][32u]), bf0, acc[2]);
                    if (m_chunks > 3u) {
                        acc[3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sA[buf][48u + lr][32u]), bf0, acc[3]);
                    }
                }
            }
            acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sA[buf][lr][48u]), bf1, acc[0]);
            if (m_chunks > 1u) {
                acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sA[buf][16u + lr][48u]), bf1, acc[1]);
                if (m_chunks > 2u) {
                    acc[2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sA[buf][32u + lr][48u]), bf1, acc[2]);
                    if (m_chunks > 3u) {
                        acc[3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_half16_aligned(&sA[buf][48u + lr][48u]), bf1, acc[3]);
                    }
                }
            }
        }
    }

    if (v_row) {
        #pragma unroll
        for (uint32_t m = 0u; m < 4u; m++) {
            if (m < m_chunks) {
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    uint32_t lr_m = m * 16u + (uint32_t)i * 2u + half_id;
                    if (lr_m < t_len) {
                        uint64_t slot_base = (uint64_t)s_slot[lr_m] * n_out;
                        down_slots_out[slot_base + c] = acc[m][i] * s_wt[lr_m];
                    }
                }
            }
        }
    }
}

__device__ __forceinline__ float reduce_down_slot_f32(
    const float *down_slots,
    uint32_t t,
    uint32_t c,
    uint64_t dm,
    uint32_t top_k
) {
    if (top_k == 8u) {
        const float *p = down_slots + (uint64_t)t * 8ull * dm + c;
        return ((p[0ull * dm] + p[1ull * dm]) + (p[2ull * dm] + p[3ull * dm]))
             + ((p[4ull * dm] + p[5ull * dm]) + (p[6ull * dm] + p[7ull * dm]));
    }
    float acc = 0.0f;
    uint64_t slot_base = (uint64_t)t * top_k;
    for (uint32_t k = 0u; k < top_k; k++) {
        acc += down_slots[(slot_base + k) * dm + c];
    }
    return acc;
}

extern "C" __global__ void moe_reduce_postconv_batch(
    const float *down_slots,
    uint32_t m_tokens,
    uint32_t d_model,
    uint32_t top_k,
    const float *conv_w,
    float *conv_state,
    const float *residual,
    uint32_t update_state,
    float *out
) {
    uint32_t c = blockIdx.x * 64u + threadIdx.x;
    if (c >= d_model) {
        return;
    }
    uint32_t t_start = blockIdx.y * 32u;
    if (t_start >= m_tokens) {
        return;
    }
    uint32_t t_end = (t_start + 32u < m_tokens) ? (t_start + 32u) : m_tokens;
    uint64_t dm = (uint64_t)d_model;
    uint32_t s = c * 3u;
    float p0, p1, p2;
    if (t_start == 0u) {
        p0 = conv_state[s];
        p1 = conv_state[s + 1u];
        p2 = conv_state[s + 2u];
    } else {
        p0 = reduce_down_slot_f32(down_slots, t_start - 3u, c, dm, top_k);
        p1 = reduce_down_slot_f32(down_slots, t_start - 2u, c, dm, top_k);
        p2 = reduce_down_slot_f32(down_slots, t_start - 1u, c, dm, top_k);
    }
    float4 wv = ((const float4 *)conv_w)[c];
    for (uint32_t t = t_start; t < t_end; t++) {
        float acc = reduce_down_slot_f32(down_slots, t, c, dm, top_k);
        float y = (acc + fmaf(p0, wv.x, fmaf(p1, wv.y, fmaf(p2, wv.z, acc * wv.w)))) * 0.44721359549995793f;
        p0 = p1;
        p1 = p2;
        p2 = acc;
        uint64_t off = (uint64_t)t * dm + c;
        out[off] = residual[off] + y;
    }
    if (update_state != 0u) {
        conv_state[s] = p0;
        conv_state[s + 1u] = p1;
        conv_state[s + 2u] = p2;
    }
}

extern "C" __global__ void moe_update_shortconv_state_batch(
    const float *down_slots,
    uint32_t m_tokens,
    uint32_t d_model,
    uint32_t top_k,
    float *conv_state
) {
    uint32_t c = blockIdx.x * 64u + threadIdx.x;
    if (c >= d_model) {
        return;
    }
    uint64_t dm = (uint64_t)d_model;
    uint32_t s = c * 3u;
    conv_state[s] = reduce_down_slot_f32(down_slots, m_tokens - 3u, c, dm, top_k);
    conv_state[s + 1u] = reduce_down_slot_f32(down_slots, m_tokens - 2u, c, dm, top_k);
    conv_state[s + 2u] = reduce_down_slot_f32(down_slots, m_tokens - 1u, c, dm, top_k);
}


extern "C" __global__ void update_shortconv_state_batch_snap(
    const float *raw0,
    const float *raw1,
    float *state0,
    float *state1,
    float *snap0,
    float *snap1,
    uint64_t snap_stride_floats,
    uint32_t m_tokens,
    uint32_t dim
) {
    uint32_t c = blockIdx.x * 64u + threadIdx.x;
    if (c >= dim) {
        return;
    }
    const float *raw = (blockIdx.y == 0u) ? raw0 : raw1;
    float *st = (blockIdx.y == 0u) ? state0 : state1;
    float *snap = (blockIdx.y == 0u) ? snap0 : snap1;
    uint32_t s = c * 3u;
    float p0 = st[s];
    float p1 = st[s + 1u];
    float p2 = st[s + 2u];
    if (snap_stride_floats > 0ull && snap != nullptr) {
        for (uint32_t t = 0u; t < m_tokens; t++) {
            float v = raw[(uint64_t)t * dim + c];
            p0 = p1;
            p1 = p2;
            p2 = v;
            if (t + 1u < m_tokens) {
                uint64_t off = (uint64_t)t * snap_stride_floats + s;
                snap[off] = p0;
                snap[off + 1u] = p1;
                snap[off + 2u] = p2;
            }
        }
        st[s] = p0;
        st[s + 1u] = p1;
        st[s + 2u] = p2;
        return;
    }
    float n0, n1, n2;
    if (m_tokens >= 3u) {
        n0 = raw[(uint64_t)(m_tokens - 3u) * dim + c];
        n1 = raw[(uint64_t)(m_tokens - 2u) * dim + c];
        n2 = raw[(uint64_t)(m_tokens - 1u) * dim + c];
    } else if (m_tokens == 2u) {
        n0 = p2;
        n1 = raw[c];
        n2 = raw[(uint64_t)dim + c];
    } else {
        n0 = p1;
        n1 = p2;
        n2 = raw[c];
    }
    st[s] = n0;
    st[s + 1u] = n1;
    st[s + 2u] = n2;
}

extern "C" __global__ void moe_reduce_postconv_batch_snap(
    const float *down_slots,
    uint32_t m_tokens,
    uint32_t d_model,
    uint32_t top_k,
    const float *conv_w,
    float *conv_state,
    float *conv_snap,
    uint64_t snap_stride_floats,
    const float *residual,
    float *out
) {
    uint32_t c = blockIdx.x * 64u + threadIdx.x;
    if (c >= d_model) {
        return;
    }
    uint64_t dm = (uint64_t)d_model;
    uint32_t s = c * 3u;
    float p0 = conv_state[s];
    float p1 = conv_state[s + 1u];
    float p2 = conv_state[s + 2u];
    float4 wv = ((const float4 *)conv_w)[c];
    for (uint32_t t = 0u; t < m_tokens; t++) {
        float acc;
        if (top_k == 8u) {
            const float *p = down_slots + (uint64_t)t * 8ull * dm + c;
            acc = ((p[0ull * dm] + p[1ull * dm]) + (p[2ull * dm] + p[3ull * dm]))
                + ((p[4ull * dm] + p[5ull * dm]) + (p[6ull * dm] + p[7ull * dm]));
        } else {
            acc = 0.0f;
            uint64_t slot_base = (uint64_t)t * top_k;
            for (uint32_t k = 0u; k < top_k; k++) {
                acc += down_slots[(slot_base + k) * dm + c];
            }
        }
        float y = (acc + fmaf(p0, wv.x, fmaf(p1, wv.y, fmaf(p2, wv.z, acc * wv.w)))) * 0.44721359549995793f;
        p0 = p1;
        p1 = p2;
        p2 = acc;
        if (snap_stride_floats > 0ull && conv_snap != nullptr && t + 1u < m_tokens) {
            uint64_t soff = (uint64_t)t * snap_stride_floats + s;
            conv_snap[soff] = p0;
            conv_snap[soff + 1u] = p1;
            conv_snap[soff + 2u] = p2;
        }
        uint64_t off = (uint64_t)t * dm + c;
        out[off] = residual[off] + y;
    }
    conv_state[s] = p0;
    conv_state[s + 1u] = p1;
    conv_state[s + 2u] = p2;
}

extern "C" __global__ void rmsnorm_weighted_mb_f32(
    const float *x0,
    const float *x1,
    const float *x2,
    const float *w0,
    const float *w1,
    const float *w2,
    uint32_t m_tokens,
    uint32_t n,
    float eps,
    float *out0,
    float *out1,
    float *out2
) {
    __shared__ float smem[6];
    uint32_t t = blockIdx.x;
    uint32_t s = blockIdx.y;
    if (t >= m_tokens) {
        return;
    }
    const float *xb = (s == 0u) ? x0 : ((s == 1u) ? x1 : x2);
    const float *wb = (s == 0u) ? w0 : ((s == 1u) ? w1 : w2);
    float *ob = (s == 0u) ? out0 : ((s == 1u) ? out1 : out2);
    uint32_t tid = threadIdx.x;
    uint32_t n4 = n >> 2;
    const float4 *x4 = (const float4 *)(xb + (uint64_t)t * n);
    const float4 *w4 = (const float4 *)wb;
    float4 *o4 = (float4 *)(ob + (uint64_t)t * n);

    float sum_sq = 0.0f;
    for (uint32_t i = tid; i < n4; i += 192u) {
        float4 v = x4[i];
        sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
    }
    float total_sq = block_reduce_sum_192(sum_sq, smem);
    float inv = rsqrtf(total_sq / (float)n + eps);
    for (uint32_t i = tid; i < n4; i += 192u) {
        float4 v = x4[i];
        float4 wv = w4[i];
        o4[i] = make_float4((v.x * inv) * wv.x, (v.y * inv) * wv.y, (v.z * inv) * wv.z, (v.w * inv) * wv.w);
    }
}

__device__ __forceinline__ void attn_res_mix_256_mb_core(
    const float *blocks,
    uint32_t m_blocks,
    const float *cur,
    const float *queries,
    uint32_t n_queries,
    uint32_t m_tokens,
    uint32_t d_model,
    float eps,
    float *out,
    float *out1,
    float *out2,
    __fp16 *out0_f16,
    float *copy_cur_dst,
    const float *post_norm_w,
    const float *post_norm_w1,
    const float *post_norm_w2,
    uint32_t replicate_3,
    uint32_t only_last
) {
    __shared__ float smem[16][5][8];
    __shared__ float inv_rms[16];
    __shared__ float scores[4][16];
    __shared__ float w_eff[4][16];

    uint32_t t = (only_last == 1u) ? (m_tokens - 1u) : blockIdx.x;
    if (t >= m_tokens) {
        return;
    }
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t n4 = d_model >> 2;
    uint64_t block_stride = (uint64_t)m_tokens * d_model;
    uint64_t tok_off = (uint64_t)t * d_model;

    const float4 *cur4 = (const float4 *)(cur + tok_off);
    if (copy_cur_dst != nullptr) {
        float4 *dst4 = (float4 *)(copy_cur_dst + tok_off);
        for (uint32_t i = tid; i < n4; i += 256u) {
            dst4[i] = cur4[i];
        }
    }

    uint32_t n_states = m_blocks + 1u;
    float inv_sqrt_d = rsqrtf((float)d_model);
    const float4 *q0 = (const float4 *)queries;
    const float4 *q1 = (n_queries > 1u) ? (const float4 *)(queries + (uint64_t)d_model) : q0;
    const float4 *q2 = (n_queries > 2u) ? (const float4 *)(queries + (uint64_t)2u * d_model) : q0;
    const float4 *q3 = (n_queries > 3u) ? (const float4 *)(queries + (uint64_t)3u * d_model) : q0;

    for (uint32_t s = 0u; s < n_states; s++) {
        const float4 *b4 = (s < m_blocks) ? (const float4 *)(blocks + (uint64_t)(m_blocks - 1u - s) * block_stride + tok_off) : cur4;
        float sum_sq = 0.0f;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (uint32_t i = tid; i < n4; i += 256u) {
            float4 v = b4[i];
            sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
            float4 qv0 = q0[i];
            d0 = fmaf(qv0.x, v.x, fmaf(qv0.y, v.y, fmaf(qv0.z, v.z, fmaf(qv0.w, v.w, d0))));
            if (n_queries > 1u) {
                float4 qv1 = q1[i];
                d1 = fmaf(qv1.x, v.x, fmaf(qv1.y, v.y, fmaf(qv1.z, v.z, fmaf(qv1.w, v.w, d1))));
            }
            if (n_queries > 2u) {
                float4 qv2 = q2[i];
                d2 = fmaf(qv2.x, v.x, fmaf(qv2.y, v.y, fmaf(qv2.z, v.z, fmaf(qv2.w, v.w, d2))));
            }
            if (n_queries > 3u) {
                float4 qv3 = q3[i];
                d3 = fmaf(qv3.x, v.x, fmaf(qv3.y, v.y, fmaf(qv3.z, v.z, fmaf(qv3.w, v.w, d3))));
            }
        }
        sum_sq = warp_reduce_sum(sum_sq);
        d0 = warp_reduce_sum(d0);
        if (n_queries > 1u) { d1 = warp_reduce_sum(d1); }
        if (n_queries > 2u) { d2 = warp_reduce_sum(d2); }
        if (n_queries > 3u) { d3 = warp_reduce_sum(d3); }
        if (lane == 0u) {
            smem[s][0][wid] = sum_sq;
            smem[s][1][wid] = d0;
            if (n_queries > 1u) { smem[s][2][wid] = d1; }
            if (n_queries > 2u) { smem[s][3][wid] = d2; }
            if (n_queries > 3u) { smem[s][4][wid] = d3; }
        }
    }
    lds_barrier();

    if (wid == 0u) {
        for (uint32_t s = 0u; s < n_states; s++) {
            float tsq = (lane < 8u) ? smem[s][0][lane] : 0.0f;
            tsq += __shfl_xor(tsq, 4, 32);
            tsq += __shfl_xor(tsq, 2, 32);
            tsq += __shfl_xor(tsq, 1, 32);
            float inv = rsqrtf(tsq / (float)d_model + eps);
            float td0 = (lane < 8u) ? smem[s][1][lane] : 0.0f;
            td0 += __shfl_xor(td0, 4, 32);
            td0 += __shfl_xor(td0, 2, 32);
            td0 += __shfl_xor(td0, 1, 32);
            if (lane == 0u) {
                inv_rms[s] = inv;
                scores[0][s] = (td0 * inv) * inv_sqrt_d;
            }
            if (n_queries > 1u) {
                float td1 = (lane < 8u) ? smem[s][2][lane] : 0.0f;
                td1 += __shfl_xor(td1, 4, 32);
                td1 += __shfl_xor(td1, 2, 32);
                td1 += __shfl_xor(td1, 1, 32);
                if (lane == 0u) { scores[1][s] = (td1 * inv) * inv_sqrt_d; }
            }
            if (n_queries > 2u) {
                float td2 = (lane < 8u) ? smem[s][3][lane] : 0.0f;
                td2 += __shfl_xor(td2, 4, 32);
                td2 += __shfl_xor(td2, 2, 32);
                td2 += __shfl_xor(td2, 1, 32);
                if (lane == 0u) { scores[2][s] = (td2 * inv) * inv_sqrt_d; }
            }
            if (n_queries > 3u) {
                float td3 = (lane < 8u) ? smem[s][4][lane] : 0.0f;
                td3 += __shfl_xor(td3, 4, 32);
                td3 += __shfl_xor(td3, 2, 32);
                td3 += __shfl_xor(td3, 1, 32);
                if (lane == 0u) { scores[3][s] = (td3 * inv) * inv_sqrt_d; }
            }
        }
        if (lane == 0u) {
            for (uint32_t q = 0u; q < n_queries; q++) {
                float max_s = scores[q][0];
                for (uint32_t s = 1u; s < n_states; s++) {
                    if (scores[q][s] > max_s) {
                        max_s = scores[q][s];
                    }
                }
                float denom = 0.0f;
                for (uint32_t s = 0u; s < n_states; s++) {
                    float ex = expf(scores[q][s] - max_s);
                    w_eff[q][s] = ex;
                    denom += ex;
                }
                float inv_denom = 1.0f / denom;
                for (uint32_t s = 0u; s < n_states; s++) {
                    w_eff[q][s] = (w_eff[q][s] * inv_denom) * inv_rms[s];
                }
            }
        }
    }
    lds_barrier();

    uint64_t out_tok_off = (only_last == 1u) ? 0ull : tok_off;
    uint64_t out_q_stride = (only_last == 1u) ? (uint64_t)d_model : block_stride;
    uint64_t out_q_stride4 = out_q_stride >> 2;

    if (n_queries == 1u) {
        float4 *dst4 = (float4 *)(out + out_tok_off);
        half2_v *f16_dst = (out0_f16 != nullptr) ? (half2_v *)(out0_f16 + out_tok_off) : nullptr;
        if (post_norm_w != nullptr && n4 <= 768u) {
            float4 acc_r[3];
            float out_sum_sq = 0.0f;
            #pragma unroll
            for (uint32_t k = 0u; k < 3u; k++) {
                uint32_t i = tid + k * 256u;
                float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (i < n4) {
                    for (uint32_t s = 0u; s < m_blocks; s++) {
                        float4 v = ((const float4 *)(blocks + (uint64_t)(m_blocks - 1u - s) * block_stride + tok_off))[i];
                        float w = w_eff[0][s];
                        acc.x = fmaf(w, v.x, acc.x);
                        acc.y = fmaf(w, v.y, acc.y);
                        acc.z = fmaf(w, v.z, acc.z);
                        acc.w = fmaf(w, v.w, acc.w);
                    }
                    {
                        float4 v = cur4[i];
                        float w = w_eff[0][m_blocks];
                        acc.x = fmaf(w, v.x, acc.x);
                        acc.y = fmaf(w, v.y, acc.y);
                        acc.z = fmaf(w, v.z, acc.z);
                        acc.w = fmaf(w, v.w, acc.w);
                    }
                    out_sum_sq = fmaf(acc.x, acc.x, fmaf(acc.y, acc.y, fmaf(acc.z, acc.z, fmaf(acc.w, acc.w, out_sum_sq))));
                }
                acc_r[k] = acc;
            }
            float total_out_sq = block_reduce_sum_256_lds(out_sum_sq, smem[0][0]);
            float out_inv = rsqrtf(total_out_sq / (float)d_model + eps);
            const float4 *nw4 = (const float4 *)post_norm_w;
            #pragma unroll
            for (uint32_t k = 0u; k < 3u; k++) {
                uint32_t i = tid + k * 256u;
                if (i < n4) {
                    float4 v = acc_r[k];
                    float4 nw = nw4[i];
                    float4 nv = make_float4((v.x * out_inv) * nw.x, (v.y * out_inv) * nw.y, (v.z * out_inv) * nw.z, (v.w * out_inv) * nw.w);
                    dst4[i] = nv;
                    if (f16_dst != nullptr) {
                        f16_dst[i * 2u] = half2_v{ (__fp16)nv.x, (__fp16)nv.y };
                        f16_dst[i * 2u + 1u] = half2_v{ (__fp16)nv.z, (__fp16)nv.w };
                    }
                }
            }
            return;
        }
        float out_sum_sq = 0.0f;
        for (uint32_t i = tid; i < n4; i += 256u) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint32_t s = 0u; s < m_blocks; s++) {
                float4 v = ((const float4 *)(blocks + (uint64_t)(m_blocks - 1u - s) * block_stride + tok_off))[i];
                float w = w_eff[0][s];
                acc.x = fmaf(w, v.x, acc.x);
                acc.y = fmaf(w, v.y, acc.y);
                acc.z = fmaf(w, v.z, acc.z);
                acc.w = fmaf(w, v.w, acc.w);
            }
            {
                float4 v = cur4[i];
                float w = w_eff[0][m_blocks];
                acc.x = fmaf(w, v.x, acc.x);
                acc.y = fmaf(w, v.y, acc.y);
                acc.z = fmaf(w, v.z, acc.z);
                acc.w = fmaf(w, v.w, acc.w);
            }
            dst4[i] = acc;
            if (replicate_3 != 0u) {
                dst4[i + out_q_stride4] = acc;
                dst4[i + 2u * out_q_stride4] = acc;
            }
            if (post_norm_w != nullptr) {
                out_sum_sq = fmaf(acc.x, acc.x, fmaf(acc.y, acc.y, fmaf(acc.z, acc.z, fmaf(acc.w, acc.w, out_sum_sq))));
            }
        }
        if (post_norm_w != nullptr) {
            float total_out_sq = block_reduce_sum_256_lds(out_sum_sq, smem[0][0]);
            float out_inv = rsqrtf(total_out_sq / (float)d_model + eps);
            const float4 *nw4 = (const float4 *)post_norm_w;
            for (uint32_t i = tid; i < n4; i += 256u) {
                float4 v = dst4[i];
                float4 nw = nw4[i];
                float4 nv = make_float4((v.x * out_inv) * nw.x, (v.y * out_inv) * nw.y, (v.z * out_inv) * nw.z, (v.w * out_inv) * nw.w);
                dst4[i] = nv;
                if (f16_dst != nullptr) {
                    f16_dst[i * 2u] = half2_v{ (__fp16)nv.x, (__fp16)nv.y };
                    f16_dst[i * 2u + 1u] = half2_v{ (__fp16)nv.z, (__fp16)nv.w };
                }
            }
        }
        return;
    }

    float4 *dst0 = (float4 *)(out + out_tok_off);
    float4 *dst1 = (out1 != nullptr) ? (float4 *)(out1 + out_tok_off) : (dst0 + out_q_stride4);
    float4 *dst2 = (out2 != nullptr) ? (float4 *)(out2 + out_tok_off) : (dst0 + 2u * out_q_stride4);
    float4 *dst3 = dst0 + 3u * out_q_stride4;
    bool need_norm3 = (n_queries == 3u && post_norm_w != nullptr);
    float sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f;
    for (uint32_t i = tid; i < n4; i += 256u) {
        float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 a2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 a3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t s = 0u; s < n_states; s++) {
            float4 v = (s < m_blocks)
                ? ((const float4 *)(blocks + (uint64_t)(m_blocks - 1u - s) * block_stride + tok_off))[i]
                : cur4[i];
            float w0 = w_eff[0][s];
            a0.x = fmaf(w0, v.x, a0.x); a0.y = fmaf(w0, v.y, a0.y); a0.z = fmaf(w0, v.z, a0.z); a0.w = fmaf(w0, v.w, a0.w);
            float w1 = w_eff[1][s];
            a1.x = fmaf(w1, v.x, a1.x); a1.y = fmaf(w1, v.y, a1.y); a1.z = fmaf(w1, v.z, a1.z); a1.w = fmaf(w1, v.w, a1.w);
            if (n_queries > 2u) {
                float w2 = w_eff[2][s];
                a2.x = fmaf(w2, v.x, a2.x); a2.y = fmaf(w2, v.y, a2.y); a2.z = fmaf(w2, v.z, a2.z); a2.w = fmaf(w2, v.w, a2.w);
            }
            if (n_queries > 3u) {
                float w3 = w_eff[3][s];
                a3.x = fmaf(w3, v.x, a3.x); a3.y = fmaf(w3, v.y, a3.y); a3.z = fmaf(w3, v.z, a3.z); a3.w = fmaf(w3, v.w, a3.w);
            }
        }
        dst0[i] = a0;
        dst1[i] = a1;
        if (n_queries > 2u) { dst2[i] = a2; }
        if (n_queries > 3u) { dst3[i] = a3; }
        if (need_norm3) {
            sq0 = fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a0.z, a0.z, fmaf(a0.w, a0.w, sq0))));
            sq1 = fmaf(a1.x, a1.x, fmaf(a1.y, a1.y, fmaf(a1.z, a1.z, fmaf(a1.w, a1.w, sq1))));
            sq2 = fmaf(a2.x, a2.x, fmaf(a2.y, a2.y, fmaf(a2.z, a2.z, fmaf(a2.w, a2.w, sq2))));
        }
    }
    if (need_norm3) {
        float inv0 = rsqrtf(block_reduce_sum_256_lds(sq0, smem[0][0]) / (float)d_model + eps);
        float inv1 = rsqrtf(block_reduce_sum_256_lds(sq1, smem[0][0]) / (float)d_model + eps);
        float inv2 = rsqrtf(block_reduce_sum_256_lds(sq2, smem[0][0]) / (float)d_model + eps);
        const float4 *nw0 = (const float4 *)post_norm_w;
        const float4 *nw1 = (const float4 *)post_norm_w1;
        const float4 *nw2 = (const float4 *)post_norm_w2;
        for (uint32_t i = tid; i < n4; i += 256u) {
            float4 v0 = dst0[i], w0 = nw0[i];
            dst0[i] = make_float4((v0.x * inv0) * w0.x, (v0.y * inv0) * w0.y, (v0.z * inv0) * w0.z, (v0.w * inv0) * w0.w);
            float4 v1 = dst1[i], w1 = nw1[i];
            dst1[i] = make_float4((v1.x * inv1) * w1.x, (v1.y * inv1) * w1.y, (v1.z * inv1) * w1.z, (v1.w * inv1) * w1.w);
            float4 v2 = dst2[i], w2 = nw2[i];
            dst2[i] = make_float4((v2.x * inv2) * w2.x, (v2.y * inv2) * w2.y, (v2.z * inv2) * w2.z, (v2.w * inv2) * w2.w);
        }
    }
}

extern "C" __global__ void attn_res_mix_mb_f32(
    const float *blocks,
    uint32_t m_blocks,
    const float *cur,
    const float *queries,
    uint32_t n_queries,
    uint32_t m_tokens,
    uint32_t d_model,
    float eps,
    float *out,
    float *out1,
    float *out2,
    __fp16 *out0_f16,
    float *copy_cur_dst,
    const float *post_norm_w,
    const float *post_norm_w1,
    const float *post_norm_w2,
    uint32_t replicate_3,
    uint32_t only_last
) {
    attn_res_mix_256_mb_core(
        blocks, m_blocks, cur, queries, n_queries, m_tokens, d_model, eps,
        out, out1, out2, out0_f16, copy_cur_dst, post_norm_w, post_norm_w1, post_norm_w2, replicate_3, only_last
    );
}

extern "C" __global__ void attn_res_mix_pair_mb_f32(
    const float *blocks0,
    uint32_t m_blocks0,
    const float *cur0,
    const float *queries0,
    uint32_t n_queries0,
    float *out0,
    const float *blocks1,
    uint32_t m_blocks1,
    const float *cur1,
    const float *queries1,
    uint32_t n_queries1,
    float *out1,
    float *copy_cur_dst1,
    uint32_t replicate_3_1,
    uint32_t m_tokens,
    uint32_t d_model,
    float eps
) {
    if (blockIdx.y == 0u) {
        attn_res_mix_256_mb_core(
            blocks0, m_blocks0, cur0, queries0, n_queries0, m_tokens, d_model, eps,
            out0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0u, 0u
        );
    } else {
        attn_res_mix_256_mb_core(
            blocks1, m_blocks1, cur1, queries1, n_queries1, m_tokens, d_model, eps,
            out1, nullptr, nullptr, nullptr, copy_cur_dst1, nullptr, nullptr, nullptr, replicate_3_1, 0u
        );
    }
}

template<int M>
__device__ __forceinline__ void q8_0_block_half_1r_mb(
    const uint8_t *bp,
    uint32_t h,
    uint32_t xb,
    const float *x,
    uint32_t n_in,
    float (&acc)[M]
) {
    float d = f16_bytes_to_f32(bp);
    uint4 q;
    memcpy(&q, bp + 2u + h * 16u, 16);
    float a0 = (float)(int8_t)(q.x & 0xFFu);
    float a1 = (float)(int8_t)((q.x >> 8) & 0xFFu);
    float a2 = (float)(int8_t)((q.x >> 16) & 0xFFu);
    float a3 = (float)(int8_t)((q.x >> 24) & 0xFFu);
    float a4 = (float)(int8_t)(q.y & 0xFFu);
    float a5 = (float)(int8_t)((q.y >> 8) & 0xFFu);
    float a6 = (float)(int8_t)((q.y >> 16) & 0xFFu);
    float a7 = (float)(int8_t)((q.y >> 24) & 0xFFu);
    float s[M];
    #pragma unroll
    for (int m = 0; m < M; m++) {
        const float4 *xm4 = (const float4 *)(x + (uint64_t)m * n_in);
        float4 x0 = xm4[xb];
        float4 x1 = xm4[xb + 1u];
        s[m] = fmaf(a7, x1.w, fmaf(a6, x1.z, fmaf(a5, x1.y, fmaf(a4, x1.x,
               fmaf(a3, x0.w, fmaf(a2, x0.z, fmaf(a1, x0.y, a0 * x0.x)))))));
    }
    a0 = (float)(int8_t)(q.z & 0xFFu);
    a1 = (float)(int8_t)((q.z >> 8) & 0xFFu);
    a2 = (float)(int8_t)((q.z >> 16) & 0xFFu);
    a3 = (float)(int8_t)((q.z >> 24) & 0xFFu);
    a4 = (float)(int8_t)(q.w & 0xFFu);
    a5 = (float)(int8_t)((q.w >> 8) & 0xFFu);
    a6 = (float)(int8_t)((q.w >> 16) & 0xFFu);
    a7 = (float)(int8_t)((q.w >> 24) & 0xFFu);
    #pragma unroll
    for (int m = 0; m < M; m++) {
        const float4 *xm4 = (const float4 *)(x + (uint64_t)m * n_in);
        float4 x2 = xm4[xb + 2u];
        float4 x3 = xm4[xb + 3u];
        s[m] = fmaf(a7, x3.w, fmaf(a6, x3.z, fmaf(a5, x3.y, fmaf(a4, x3.x,
               fmaf(a3, x2.w, fmaf(a2, x2.z, fmaf(a1, x2.y, fmaf(a0, x2.x, s[m]))))))));
        acc[m] = fmaf(d, s[m], acc[m]);
    }
}

template<int M>
__device__ __forceinline__ void q8_0_block_half_2r_mb(
    const uint8_t *bp0,
    const uint8_t *bp1,
    bool has_r1,
    uint32_t h,
    uint32_t xb,
    const float *x,
    uint32_t n_in,
    float (&acc0)[M],
    float (&acc1)[M]
) {
    float d0 = f16_bytes_to_f32(bp0);
    uint4 q0;
    memcpy(&q0, bp0 + 2u + h * 16u, 16);
    float d1 = has_r1 ? f16_bytes_to_f32(bp1) : 0.0f;
    uint4 q1;
    if (has_r1) {
        memcpy(&q1, bp1 + 2u + h * 16u, 16);
    } else {
        q1 = make_uint4(0u, 0u, 0u, 0u);
    }
    float a0 = (float)(int8_t)(q0.x & 0xFFu);
    float a1 = (float)(int8_t)((q0.x >> 8) & 0xFFu);
    float a2 = (float)(int8_t)((q0.x >> 16) & 0xFFu);
    float a3 = (float)(int8_t)((q0.x >> 24) & 0xFFu);
    float a4 = (float)(int8_t)(q0.y & 0xFFu);
    float a5 = (float)(int8_t)((q0.y >> 8) & 0xFFu);
    float a6 = (float)(int8_t)((q0.y >> 16) & 0xFFu);
    float a7 = (float)(int8_t)((q0.y >> 24) & 0xFFu);
    float b0 = (float)(int8_t)(q1.x & 0xFFu);
    float b1 = (float)(int8_t)((q1.x >> 8) & 0xFFu);
    float b2 = (float)(int8_t)((q1.x >> 16) & 0xFFu);
    float b3 = (float)(int8_t)((q1.x >> 24) & 0xFFu);
    float b4 = (float)(int8_t)(q1.y & 0xFFu);
    float b5 = (float)(int8_t)((q1.y >> 8) & 0xFFu);
    float b6 = (float)(int8_t)((q1.y >> 16) & 0xFFu);
    float b7 = (float)(int8_t)((q1.y >> 24) & 0xFFu);
    float s0[M];
    float s1[M];
    #pragma unroll
    for (int m = 0; m < M; m++) {
        const float4 *xm4 = (const float4 *)(x + (uint64_t)m * n_in);
        float4 x0 = xm4[xb];
        float4 x1 = xm4[xb + 1u];
        s0[m] = fmaf(a7, x1.w, fmaf(a6, x1.z, fmaf(a5, x1.y, fmaf(a4, x1.x,
                fmaf(a3, x0.w, fmaf(a2, x0.z, fmaf(a1, x0.y, a0 * x0.x)))))));
        if (has_r1) {
            s1[m] = fmaf(b7, x1.w, fmaf(b6, x1.z, fmaf(b5, x1.y, fmaf(b4, x1.x,
                    fmaf(b3, x0.w, fmaf(b2, x0.z, fmaf(b1, x0.y, b0 * x0.x)))))));
        }
    }
    a0 = (float)(int8_t)(q0.z & 0xFFu);
    a1 = (float)(int8_t)((q0.z >> 8) & 0xFFu);
    a2 = (float)(int8_t)((q0.z >> 16) & 0xFFu);
    a3 = (float)(int8_t)((q0.z >> 24) & 0xFFu);
    a4 = (float)(int8_t)(q0.w & 0xFFu);
    a5 = (float)(int8_t)((q0.w >> 8) & 0xFFu);
    a6 = (float)(int8_t)((q0.w >> 16) & 0xFFu);
    a7 = (float)(int8_t)((q0.w >> 24) & 0xFFu);
    b0 = (float)(int8_t)(q1.z & 0xFFu);
    b1 = (float)(int8_t)((q1.z >> 8) & 0xFFu);
    b2 = (float)(int8_t)((q1.z >> 16) & 0xFFu);
    b3 = (float)(int8_t)((q1.z >> 24) & 0xFFu);
    b4 = (float)(int8_t)(q1.w & 0xFFu);
    b5 = (float)(int8_t)((q1.w >> 8) & 0xFFu);
    b6 = (float)(int8_t)((q1.w >> 16) & 0xFFu);
    b7 = (float)(int8_t)((q1.w >> 24) & 0xFFu);
    #pragma unroll
    for (int m = 0; m < M; m++) {
        const float4 *xm4 = (const float4 *)(x + (uint64_t)m * n_in);
        float4 x2 = xm4[xb + 2u];
        float4 x3 = xm4[xb + 3u];
        s0[m] = fmaf(a7, x3.w, fmaf(a6, x3.z, fmaf(a5, x3.y, fmaf(a4, x3.x,
                fmaf(a3, x2.w, fmaf(a2, x2.z, fmaf(a1, x2.y, fmaf(a0, x2.x, s0[m]))))))));
        acc0[m] = fmaf(d0, s0[m], acc0[m]);
        if (has_r1) {
            s1[m] = fmaf(b7, x3.w, fmaf(b6, x3.z, fmaf(b5, x3.y, fmaf(b4, x3.x,
                    fmaf(b3, x2.w, fmaf(b2, x2.z, fmaf(b1, x2.y, fmaf(b0, x2.x, s1[m]))))))));
            acc1[m] = fmaf(d1, s1[m], acc1[m]);
        }
    }
}

template<int M>
__device__ __forceinline__ void gemm_q8_0_qkvgr_bf16_mb_impl(
    const uint8_t *wq,
    const uint8_t *wk,
    const uint8_t *wv,
    const uint8_t *wgate,
    const uint8_t *wrel,
    const uint16_t *wsink,
    const uint16_t *wk_dyn,
    const uint16_t *wv_dyn,
    const float *xq,
    const float *xk,
    const float *xv,
    uint32_t n_in,
    uint32_t q_dim,
    uint32_t kv_dim,
    uint32_t rel_dim,
    uint32_t n_head,
    uint32_t dyn_len,
    float *out_q,
    float *out_k,
    float *out_v,
    float *out_gate,
    float *out_rel,
    float *out_sink,
    float *out_k_dyn,
    float *out_v_dyn
) {
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t gw = blockIdx.x * 4u + wid;
    uint32_t total_warps = gridDim.x * 4u;

    uint32_t total_bf = n_head + 2u * dyn_len;
    for (uint32_t br = gw; br < total_bf; br += total_warps) {
        const uint16_t *bw;
        const float *x;
        float *out;
        uint32_t row;
        uint32_t n_out;
        if (br < n_head) {
            bw = wsink; x = xq; out = out_sink; row = br; n_out = n_head;
        } else if (br < n_head + dyn_len) {
            bw = wk_dyn; x = xk; out = out_k_dyn; row = br - n_head; n_out = dyn_len;
        } else {
            bw = wv_dyn; x = xv; out = out_v_dyn; row = br - n_head - dyn_len; n_out = dyn_len;
        }
        const uint4 *wr8 = (const uint4 *)(bw + (uint64_t)row * n_in);
        uint32_t n8 = n_in >> 3;
        float acc[M];
        #pragma unroll
        for (int m = 0; m < M; m++) {
            acc[m] = 0.0f;
        }
        for (uint32_t i = lane; i < n8; i += 32u) {
            uint4 wpack = wr8[i];
            float w0 = bf16_to_f32((uint16_t)(wpack.x & 0xFFFFu));
            float w1 = bf16_to_f32((uint16_t)(wpack.x >> 16));
            float w2 = bf16_to_f32((uint16_t)(wpack.y & 0xFFFFu));
            float w3 = bf16_to_f32((uint16_t)(wpack.y >> 16));
            float w4 = bf16_to_f32((uint16_t)(wpack.z & 0xFFFFu));
            float w5 = bf16_to_f32((uint16_t)(wpack.z >> 16));
            float w6 = bf16_to_f32((uint16_t)(wpack.w & 0xFFFFu));
            float w7 = bf16_to_f32((uint16_t)(wpack.w >> 16));
            uint32_t xbase = i << 1;
            #pragma unroll
            for (int m = 0; m < M; m++) {
                const float4 *xm4 = (const float4 *)(x + (uint64_t)m * n_in);
                float4 xv0 = xm4[xbase];
                float4 xv1 = xm4[xbase + 1u];
                acc[m] = fmaf(w0, xv0.x, fmaf(w1, xv0.y, fmaf(w2, xv0.z, fmaf(w3, xv0.w,
                         fmaf(w4, xv1.x, fmaf(w5, xv1.y, fmaf(w6, xv1.z, fmaf(w7, xv1.w, acc[m]))))))));
            }
        }
        #pragma unroll
        for (int m = 0; m < M; m++) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0u) {
                out[(uint64_t)m * n_out + row] = v;
            }
        }
    }

    uint32_t nb = n_in >> 5;
    uint64_t row_bytes = (uint64_t)nb * 34ull;
    uint32_t g = lane >> 1;
    uint32_t h = lane & 1u;
    uint32_t total_q8 = 2u * q_dim + 2u * kv_dim + rel_dim;
    if constexpr (M <= 4) {
        uint32_t step = total_warps * 2u;
        for (uint32_t qr = gw * 2u; qr < total_q8; qr += step) {
            const uint8_t *w;
            const float *x;
            float *out;
            uint32_t r0;
            uint32_t n_out;
            if (qr < q_dim) {
                w = wq; x = xq; out = out_q; r0 = qr; n_out = q_dim;
            } else if (qr < q_dim + kv_dim) {
                w = wk; x = xk; out = out_k; r0 = qr - q_dim; n_out = kv_dim;
            } else if (qr < q_dim + 2u * kv_dim) {
                w = wv; x = xv; out = out_v; r0 = qr - q_dim - kv_dim; n_out = kv_dim;
            } else if (qr < 2u * q_dim + 2u * kv_dim) {
                w = wgate; x = xq; out = out_gate; r0 = qr - q_dim - 2u * kv_dim; n_out = q_dim;
            } else {
                w = wrel; x = xq; out = out_rel; r0 = qr - 2u * q_dim - 2u * kv_dim; n_out = rel_dim;
            }
            uint32_t r1 = r0 + 1u;
            bool has_r1 = r1 < n_out;
            const uint8_t *w0 = w + (uint64_t)r0 * row_bytes;
            const uint8_t *w1 = has_r1 ? (w0 + row_bytes) : w0;
            float acc0[M];
            float acc1[M];
            #pragma unroll
            for (int m = 0; m < M; m++) {
                acc0[m] = 0.0f;
                acc1[m] = 0.0f;
            }
            for (uint32_t b = g; b < nb; b += 16u) {
                uint64_t boff = (uint64_t)b * 34ull;
                uint32_t xb = (b << 3) + (h << 2);
                q8_0_block_half_2r_mb<M>(w0 + boff, w1 + boff, has_r1, h, xb, x, n_in, acc0, acc1);
            }
            #pragma unroll
            for (int m = 0; m < M; m++) {
                float v0 = warp_reduce_sum(acc0[m]);
                float v1 = has_r1 ? warp_reduce_sum(acc1[m]) : 0.0f;
                if (lane == 0u) {
                    out[(uint64_t)m * n_out + r0] = v0;
                    if (has_r1) {
                        out[(uint64_t)m * n_out + r1] = v1;
                    }
                }
            }
        }
    } else {
        for (uint32_t qr = gw; qr < total_q8; qr += total_warps) {
            const uint8_t *w;
            const float *x;
            float *out;
            uint32_t r0;
            uint32_t n_out;
            if (qr < q_dim) {
                w = wq; x = xq; out = out_q; r0 = qr; n_out = q_dim;
            } else if (qr < q_dim + kv_dim) {
                w = wk; x = xk; out = out_k; r0 = qr - q_dim; n_out = kv_dim;
            } else if (qr < q_dim + 2u * kv_dim) {
                w = wv; x = xv; out = out_v; r0 = qr - q_dim - kv_dim; n_out = kv_dim;
            } else if (qr < 2u * q_dim + 2u * kv_dim) {
                w = wgate; x = xq; out = out_gate; r0 = qr - q_dim - 2u * kv_dim; n_out = q_dim;
            } else {
                w = wrel; x = xq; out = out_rel; r0 = qr - 2u * q_dim - 2u * kv_dim; n_out = rel_dim;
            }
            const uint8_t *w0 = w + (uint64_t)r0 * row_bytes;
            float acc0[M];
            #pragma unroll
            for (int m = 0; m < M; m++) {
                acc0[m] = 0.0f;
            }
            for (uint32_t b = g; b < nb; b += 16u) {
                uint64_t boff = (uint64_t)b * 34ull;
                uint32_t xb = (b << 3) + (h << 2);
                q8_0_block_half_1r_mb<M>(w0 + boff, h, xb, x, n_in, acc0);
            }
            #pragma unroll
            for (int m = 0; m < M; m++) {
                float v0 = warp_reduce_sum(acc0[m]);
                if (lane == 0u) {
                    out[(uint64_t)m * n_out + r0] = v0;
                }
            }
        }
    }
}

#define DEFINE_QKVGR_MB(NAME, M_VAL) \
extern "C" __global__ void NAME( \
    const uint8_t *wq, const uint8_t *wk, const uint8_t *wv, const uint8_t *wgate, const uint8_t *wrel, \
    const uint16_t *wsink, const uint16_t *wk_dyn, const uint16_t *wv_dyn, \
    const float *xq, const float *xk, const float *xv, \
    uint32_t m_tokens, uint32_t n_in, uint32_t q_dim, uint32_t kv_dim, uint32_t rel_dim, uint32_t n_head, uint32_t dyn_len, \
    float *out_q, float *out_k, float *out_v, float *out_gate, float *out_rel, \
    float *out_sink, float *out_k_dyn, float *out_v_dyn \
) { \
    (void)m_tokens; \
    gemm_q8_0_qkvgr_bf16_mb_impl<M_VAL>( \
        wq, wk, wv, wgate, wrel, wsink, wk_dyn, wv_dyn, xq, xk, xv, \
        n_in, q_dim, kv_dim, rel_dim, n_head, dyn_len, \
        out_q, out_k, out_v, out_gate, out_rel, out_sink, out_k_dyn, out_v_dyn \
    ); \
}

DEFINE_QKVGR_MB(gemm_q8_0_qkvgr_bf16_mb_m2, 2)
DEFINE_QKVGR_MB(gemm_q8_0_qkvgr_bf16_mb_m3, 3)
DEFINE_QKVGR_MB(gemm_q8_0_qkvgr_bf16_mb_m4, 4)
DEFINE_QKVGR_MB(gemm_q8_0_qkvgr_bf16_mb_m5, 5)
DEFINE_QKVGR_MB(gemm_q8_0_qkvgr_bf16_mb_m6, 6)

extern "C" __global__ void gemm_q8_0_qkvgr_bf16_mb(
    const uint8_t *wq,
    const uint8_t *wk,
    const uint8_t *wv,
    const uint8_t *wgate,
    const uint8_t *wrel,
    const uint16_t *wsink,
    const uint16_t *wk_dyn,
    const uint16_t *wv_dyn,
    const float *xq,
    const float *xk,
    const float *xv,
    uint32_t m_tokens,
    uint32_t n_in,
    uint32_t q_dim,
    uint32_t kv_dim,
    uint32_t rel_dim,
    uint32_t n_head,
    uint32_t dyn_len,
    float *out_q,
    float *out_k,
    float *out_v,
    float *out_gate,
    float *out_rel,
    float *out_sink,
    float *out_k_dyn,
    float *out_v_dyn
) {
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t gw = blockIdx.x * 4u + wid;
    uint32_t total_warps = gridDim.x * 4u;

    uint32_t total_bf = n_head + 2u * dyn_len;
    for (uint32_t br = gw; br < total_bf; br += total_warps) {
        const uint16_t *bw;
        const float *x;
        float *out;
        uint32_t row;
        uint32_t n_out;
        if (br < n_head) {
            bw = wsink; x = xq; out = out_sink; row = br; n_out = n_head;
        } else if (br < n_head + dyn_len) {
            bw = wk_dyn; x = xk; out = out_k_dyn; row = br - n_head; n_out = dyn_len;
        } else {
            bw = wv_dyn; x = xv; out = out_v_dyn; row = br - n_head - dyn_len; n_out = dyn_len;
        }
        const uint4 *wr8 = (const uint4 *)(bw + (uint64_t)row * n_in);
        uint32_t n8 = n_in >> 3;
        float acc[8];
        #pragma unroll
        for (uint32_t m = 0u; m < 8u; m++) {
            acc[m] = 0.0f;
        }
        for (uint32_t i = lane; i < n8; i += 32u) {
            uint4 wpack = wr8[i];
            float w0 = bf16_to_f32((uint16_t)(wpack.x & 0xFFFFu));
            float w1 = bf16_to_f32((uint16_t)(wpack.x >> 16));
            float w2 = bf16_to_f32((uint16_t)(wpack.y & 0xFFFFu));
            float w3 = bf16_to_f32((uint16_t)(wpack.y >> 16));
            float w4 = bf16_to_f32((uint16_t)(wpack.z & 0xFFFFu));
            float w5 = bf16_to_f32((uint16_t)(wpack.z >> 16));
            float w6 = bf16_to_f32((uint16_t)(wpack.w & 0xFFFFu));
            float w7 = bf16_to_f32((uint16_t)(wpack.w >> 16));
            uint32_t xbase = i << 1;
            for (uint32_t m = 0u; m < m_tokens; m++) {
                const float4 *xm4 = (const float4 *)(x + (uint64_t)m * n_in);
                float4 xv0 = xm4[xbase];
                float4 xv1 = xm4[xbase + 1u];
                acc[m] = fmaf(w0, xv0.x, fmaf(w1, xv0.y, fmaf(w2, xv0.z, fmaf(w3, xv0.w,
                         fmaf(w4, xv1.x, fmaf(w5, xv1.y, fmaf(w6, xv1.z, fmaf(w7, xv1.w, acc[m]))))))));
            }
        }
        for (uint32_t m = 0u; m < m_tokens; m++) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0u) {
                out[(uint64_t)m * n_out + row] = v;
            }
        }
    }

    uint32_t nb = n_in >> 5;
    uint64_t row_bytes = (uint64_t)nb * 34ull;
    uint32_t g = lane >> 2;
    uint32_t t = lane & 3u;
    uint32_t total_q8 = 2u * q_dim + 2u * kv_dim + rel_dim;

    for (uint32_t qr = gw; qr < total_q8; qr += total_warps) {
        const uint8_t *w;
        const float *x;
        float *out;
        uint32_t r;
        uint32_t n_out;
        if (qr < q_dim) {
            w = wq; x = xq; out = out_q; r = qr; n_out = q_dim;
        } else if (qr < q_dim + kv_dim) {
            w = wk; x = xk; out = out_k; r = qr - q_dim; n_out = kv_dim;
        } else if (qr < q_dim + 2u * kv_dim) {
            w = wv; x = xv; out = out_v; r = qr - q_dim - kv_dim; n_out = kv_dim;
        } else if (qr < 2u * q_dim + 2u * kv_dim) {
            w = wgate; x = xq; out = out_gate; r = qr - q_dim - 2u * kv_dim; n_out = q_dim;
        } else {
            w = wrel; x = xq; out = out_rel; r = qr - 2u * q_dim - 2u * kv_dim; n_out = rel_dim;
        }
        const uint8_t *wr = w + (uint64_t)r * row_bytes;
        float acc[8];
        #pragma unroll
        for (uint32_t m = 0u; m < 8u; m++) {
            acc[m] = 0.0f;
        }
        for (uint32_t b = g; b < nb; b += 8u) {
            const uint8_t *bp = wr + (uint64_t)b * 34ull;
            float d = f16_bytes_to_f32(bp);
            uint32_t q0, q1;
            memcpy(&q0, bp + 2u + t * 8u, 4);
            memcpy(&q1, bp + 6u + t * 8u, 4);
            float w0 = (float)(int8_t)(q0 & 0xFFu);
            float w1 = (float)(int8_t)((q0 >> 8) & 0xFFu);
            float w2 = (float)(int8_t)((q0 >> 16) & 0xFFu);
            float w3 = (float)(int8_t)((q0 >> 24) & 0xFFu);
            float w4 = (float)(int8_t)(q1 & 0xFFu);
            float w5 = (float)(int8_t)((q1 >> 8) & 0xFFu);
            float w6 = (float)(int8_t)((q1 >> 16) & 0xFFu);
            float w7 = (float)(int8_t)((q1 >> 24) & 0xFFu);
            uint32_t xbase = (b << 3) + (t << 1);
            for (uint32_t m = 0u; m < m_tokens; m++) {
                const float4 *xm4 = (const float4 *)(x + (uint64_t)m * n_in);
                float4 x0 = xm4[xbase];
                float4 x1 = xm4[xbase + 1u];
                float s = w0 * x0.x;
                s = fmaf(w1, x0.y, s);
                s = fmaf(w2, x0.z, s);
                s = fmaf(w3, x0.w, s);
                s = fmaf(w4, x1.x, s);
                s = fmaf(w5, x1.y, s);
                s = fmaf(w6, x1.z, s);
                s = fmaf(w7, x1.w, s);
                acc[m] = fmaf(d, s, acc[m]);
            }
        }
        for (uint32_t m = 0u; m < m_tokens; m++) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0u) {
                out[(uint64_t)m * n_out + r] = v;
            }
        }
    }
}

template<int M>
__device__ __forceinline__ void gemm_q8_0_postconv_mb_impl(
    const uint8_t *w,
    const float *x,
    uint32_t n_in,
    uint32_t n_out,
    const float *conv_w,
    float *conv_state,
    float *conv_snap,
    uint64_t snap_stride_floats,
    const float *inp_sa,
    float *block_dst,
    uint64_t block_dup_stride_floats,
    uint32_t block_dup_count,
    float *out
) {
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t nb = n_in >> 5;
    uint64_t row_bytes = (uint64_t)nb * 34ull;
    const float4 *cw4 = (const float4 *)conv_w;
    uint32_t g = lane >> 1;
    uint32_t h = lane & 1u;

    if constexpr (M <= 4) {
        uint32_t step = gridDim.x * 8u;
        for (uint32_t r0 = (blockIdx.x * 4u + wid) * 2u; r0 < n_out; r0 += step) {
            uint32_t r1 = r0 + 1u;
            bool has_r1 = r1 < n_out;
            const uint8_t *w0 = w + (uint64_t)r0 * row_bytes;
            const uint8_t *w1 = has_r1 ? (w0 + row_bytes) : w0;
            float acc0[M];
            float acc1[M];
            #pragma unroll
            for (int m = 0; m < M; m++) {
                acc0[m] = 0.0f;
                acc1[m] = 0.0f;
            }
            for (uint32_t b = g; b < nb; b += 16u) {
                uint64_t boff = (uint64_t)b * 34ull;
                uint32_t xb = (b << 3) + (h << 2);
                q8_0_block_half_2r_mb<M>(w0 + boff, w1 + boff, has_r1, h, xb, x, n_in, acc0, acc1);
            }
            float raw0[M];
            float raw1[M];
            #pragma unroll
            for (int m = 0; m < M; m++) {
                raw0[m] = warp_reduce_sum(acc0[m]);
                raw1[m] = has_r1 ? warp_reduce_sum(acc1[m]) : 0.0f;
            }
            if (lane == 0u) {
                uint32_t s0 = r0 * 3u;
                float p0 = conv_state[s0];
                float p1 = conv_state[s0 + 1u];
                float p2 = conv_state[s0 + 2u];
                float4 wv0 = cw4[r0];
                #pragma unroll
                for (int m = 0; m < M; m++) {
                    float rv = raw0[m];
                    float y = (rv + fmaf(p0, wv0.x, fmaf(p1, wv0.y, fmaf(p2, wv0.z, rv * wv0.w)))) * 0.44721359549995793f;
                    p0 = p1; p1 = p2; p2 = rv;
                    if (snap_stride_floats > 0ull && conv_snap != nullptr && m + 1 < M) {
                        uint64_t soff = (uint64_t)m * snap_stride_floats + s0;
                        conv_snap[soff] = p0; conv_snap[soff + 1u] = p1; conv_snap[soff + 2u] = p2;
                    }
                    uint64_t off = (uint64_t)m * n_out + r0;
                    float sa = inp_sa[off];
                    if (block_dst != nullptr) {
                        for (uint32_t d = 0u; d < block_dup_count; d++) {
                            block_dst[(uint64_t)d * block_dup_stride_floats + off] = sa;
                        }
                        out[off] = y;
                    } else {
                        out[off] = sa + y;
                    }
                }
                conv_state[s0] = p0; conv_state[s0 + 1u] = p1; conv_state[s0 + 2u] = p2;
                if (has_r1) {
                    uint32_t s1 = r1 * 3u;
                    float q0 = conv_state[s1];
                    float q1 = conv_state[s1 + 1u];
                    float q2 = conv_state[s1 + 2u];
                    float4 wv1 = cw4[r1];
                    #pragma unroll
                    for (int m = 0; m < M; m++) {
                        float rv = raw1[m];
                        float y = (rv + fmaf(q0, wv1.x, fmaf(q1, wv1.y, fmaf(q2, wv1.z, rv * wv1.w)))) * 0.44721359549995793f;
                        q0 = q1; q1 = q2; q2 = rv;
                        if (snap_stride_floats > 0ull && conv_snap != nullptr && m + 1 < M) {
                            uint64_t soff = (uint64_t)m * snap_stride_floats + s1;
                            conv_snap[soff] = q0; conv_snap[soff + 1u] = q1; conv_snap[soff + 2u] = q2;
                        }
                        uint64_t off = (uint64_t)m * n_out + r1;
                        float sa = inp_sa[off];
                        if (block_dst != nullptr) {
                            for (uint32_t d = 0u; d < block_dup_count; d++) {
                                block_dst[(uint64_t)d * block_dup_stride_floats + off] = sa;
                            }
                            out[off] = y;
                        } else {
                            out[off] = sa + y;
                        }
                    }
                    conv_state[s1] = q0; conv_state[s1 + 1u] = q1; conv_state[s1 + 2u] = q2;
                }
            }
        }
    } else {
        uint32_t step = gridDim.x * 4u;
        for (uint32_t r0 = blockIdx.x * 4u + wid; r0 < n_out; r0 += step) {
            const uint8_t *w0 = w + (uint64_t)r0 * row_bytes;
            float acc0[M];
            #pragma unroll
            for (int m = 0; m < M; m++) {
                acc0[m] = 0.0f;
            }
            for (uint32_t b = g; b < nb; b += 16u) {
                uint64_t boff = (uint64_t)b * 34ull;
                uint32_t xb = (b << 3) + (h << 2);
                q8_0_block_half_1r_mb<M>(w0 + boff, h, xb, x, n_in, acc0);
            }
            float raw0[M];
            #pragma unroll
            for (int m = 0; m < M; m++) {
                raw0[m] = warp_reduce_sum(acc0[m]);
            }
            if (lane == 0u) {
                uint32_t s0 = r0 * 3u;
                float p0 = conv_state[s0];
                float p1 = conv_state[s0 + 1u];
                float p2 = conv_state[s0 + 2u];
                float4 wv0 = cw4[r0];
                #pragma unroll
                for (int m = 0; m < M; m++) {
                    float rv = raw0[m];
                    float y = (rv + fmaf(p0, wv0.x, fmaf(p1, wv0.y, fmaf(p2, wv0.z, rv * wv0.w)))) * 0.44721359549995793f;
                    p0 = p1; p1 = p2; p2 = rv;
                    if (snap_stride_floats > 0ull && conv_snap != nullptr && m + 1 < M) {
                        uint64_t soff = (uint64_t)m * snap_stride_floats + s0;
                        conv_snap[soff] = p0; conv_snap[soff + 1u] = p1; conv_snap[soff + 2u] = p2;
                    }
                    uint64_t off = (uint64_t)m * n_out + r0;
                    float sa = inp_sa[off];
                    if (block_dst != nullptr) {
                        for (uint32_t d = 0u; d < block_dup_count; d++) {
                            block_dst[(uint64_t)d * block_dup_stride_floats + off] = sa;
                        }
                        out[off] = y;
                    } else {
                        out[off] = sa + y;
                    }
                }
                conv_state[s0] = p0; conv_state[s0 + 1u] = p1; conv_state[s0 + 2u] = p2;
            }
        }
    }
}

#define DEFINE_POSTCONV_MB(NAME, M_VAL) \
extern "C" __global__ void NAME( \
    const uint8_t *w, const float *x, uint32_t m_tokens, uint32_t n_in, uint32_t n_out, \
    const float *conv_w, float *conv_state, float *conv_snap, uint64_t snap_stride_floats, \
    const float *inp_sa, float *block_dst, uint64_t block_dup_stride_floats, uint32_t block_dup_count, float *out \
) { \
    (void)m_tokens; \
    gemm_q8_0_postconv_mb_impl<M_VAL>( \
        w, x, n_in, n_out, conv_w, conv_state, conv_snap, snap_stride_floats, \
        inp_sa, block_dst, block_dup_stride_floats, block_dup_count, out \
    ); \
}

DEFINE_POSTCONV_MB(gemm_q8_0_postconv_mb_m2, 2)
DEFINE_POSTCONV_MB(gemm_q8_0_postconv_mb_m3, 3)
DEFINE_POSTCONV_MB(gemm_q8_0_postconv_mb_m4, 4)
DEFINE_POSTCONV_MB(gemm_q8_0_postconv_mb_m5, 5)
DEFINE_POSTCONV_MB(gemm_q8_0_postconv_mb_m6, 6)

extern "C" __global__ void gemm_q8_0_postconv_mb(
    const uint8_t *w,
    const float *x,
    uint32_t m_tokens,
    uint32_t n_in,
    uint32_t n_out,
    const float *conv_w,
    float *conv_state,
    float *conv_snap,
    uint64_t snap_stride_floats,
    const float *inp_sa,
    float *block_dst,
    uint64_t block_dup_stride_floats,
    uint32_t block_dup_count,
    float *out
) {
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t nb = n_in >> 5;
    uint64_t row_bytes = (uint64_t)nb * 34ull;
    const float4 *cw4 = (const float4 *)conv_w;
    uint32_t g = lane >> 2;
    uint32_t t = lane & 3u;
    uint32_t step = gridDim.x * 4u;

    for (uint32_t r = blockIdx.x * 4u + wid; r < n_out; r += step) {
        const uint8_t *wr = w + (uint64_t)r * row_bytes;
        float acc[8];
        #pragma unroll
        for (uint32_t m = 0u; m < 8u; m++) {
            acc[m] = 0.0f;
        }
        for (uint32_t b = g; b < nb; b += 8u) {
            const uint8_t *bp = wr + (uint64_t)b * 34ull;
            float d = f16_bytes_to_f32(bp);
            uint32_t q0, q1;
            memcpy(&q0, bp + 2u + t * 8u, 4);
            memcpy(&q1, bp + 6u + t * 8u, 4);
            float w0 = (float)(int8_t)(q0 & 0xFFu);
            float w1 = (float)(int8_t)((q0 >> 8) & 0xFFu);
            float w2 = (float)(int8_t)((q0 >> 16) & 0xFFu);
            float w3 = (float)(int8_t)((q0 >> 24) & 0xFFu);
            float w4 = (float)(int8_t)(q1 & 0xFFu);
            float w5 = (float)(int8_t)((q1 >> 8) & 0xFFu);
            float w6 = (float)(int8_t)((q1 >> 16) & 0xFFu);
            float w7 = (float)(int8_t)((q1 >> 24) & 0xFFu);
            uint32_t xbase = (b << 3) + (t << 1);
            for (uint32_t m = 0u; m < m_tokens; m++) {
                const float4 *xm4 = (const float4 *)(x + (uint64_t)m * n_in);
                float4 x0 = xm4[xbase];
                float4 x1 = xm4[xbase + 1u];
                float s = w0 * x0.x;
                s = fmaf(w1, x0.y, s);
                s = fmaf(w2, x0.z, s);
                s = fmaf(w3, x0.w, s);
                s = fmaf(w4, x1.x, s);
                s = fmaf(w5, x1.y, s);
                s = fmaf(w6, x1.z, s);
                s = fmaf(w7, x1.w, s);
                acc[m] = fmaf(d, s, acc[m]);
            }
        }
        float raw[8];
        for (uint32_t m = 0u; m < m_tokens; m++) {
            raw[m] = warp_reduce_sum(acc[m]);
        }
        if (lane == 0u) {
            uint32_t s0 = r * 3u;
            float p0 = conv_state[s0];
            float p1 = conv_state[s0 + 1u];
            float p2 = conv_state[s0 + 2u];
            float4 wv = cw4[r];
            for (uint32_t m = 0u; m < m_tokens; m++) {
                float rv = raw[m];
                float y = (rv + fmaf(p0, wv.x, fmaf(p1, wv.y, fmaf(p2, wv.z, rv * wv.w)))) * 0.44721359549995793f;
                p0 = p1;
                p1 = p2;
                p2 = rv;
                if (snap_stride_floats > 0ull && conv_snap != nullptr && m + 1u < m_tokens) {
                    uint64_t soff = (uint64_t)m * snap_stride_floats + s0;
                    conv_snap[soff] = p0;
                    conv_snap[soff + 1u] = p1;
                    conv_snap[soff + 2u] = p2;
                }
                uint64_t off = (uint64_t)m * n_out + r;
                float sa = inp_sa[off];
                if (block_dst != nullptr) {
                    for (uint32_t d = 0u; d < block_dup_count; d++) {
                        block_dst[(uint64_t)d * block_dup_stride_floats + off] = sa;
                    }
                    out[off] = y;
                } else {
                    out[off] = sa + y;
                }
            }
            conv_state[s0] = p0;
            conv_state[s0 + 1u] = p1;
            conv_state[s0 + 2u] = p2;
        }
    }
}

template<int M, bool BF16_W>
__device__ __forceinline__ void loop_ctrl_down_mb_impl(
    const void *w0,
    const void *w1,
    const void *w2,
    const float *cur_base,
    const float *msg_base,
    uint32_t gate_rank,
    uint32_t d_model,
    float eps,
    float *h_base
) {
    uint32_t c = blockIdx.y;
    uint32_t row = blockIdx.x * 2u + (threadIdx.x >> 5);
    uint32_t lane = threadIdx.x & 31u;
    if (row >= gate_rank) {
        return;
    }
    const void *w = (c == 0u) ? w0 : ((c == 1u) ? w1 : w2);
    const float *cur = cur_base + (uint64_t)c * (uint32_t)M * d_model;
    const float *msg = msg_base + (uint64_t)c * (uint32_t)M * d_model;
    float *h = h_base + (uint64_t)c * (uint32_t)M * gate_rank;
    uint32_t n4 = d_model >> 2;
    uint64_t row_off4 = (uint64_t)row * (2u * n4);

    float sq0[M], sq1[M], ac0[M], ac1[M];
    #pragma unroll
    for (int m = 0; m < M; m++) {
        sq0[m] = 0.0f; sq1[m] = 0.0f; ac0[m] = 0.0f; ac1[m] = 0.0f;
    }
    for (uint32_t i = lane; i < n4; i += 32u) {
        float4 wcv = load_w4<BF16_W>(w, row_off4 + i);
        float4 wmv = load_w4<BF16_W>(w, row_off4 + n4 + i);
        #pragma unroll
        for (int m = 0; m < M; m++) {
            float4 cv = ((const float4 *)(cur + (uint64_t)m * d_model))[i];
            float4 mv = ((const float4 *)(msg + (uint64_t)m * d_model))[i];
            sq0[m] = fmaf(cv.x, cv.x, fmaf(cv.y, cv.y, fmaf(cv.z, cv.z, fmaf(cv.w, cv.w, sq0[m]))));
            sq1[m] = fmaf(mv.x, mv.x, fmaf(mv.y, mv.y, fmaf(mv.z, mv.z, fmaf(mv.w, mv.w, sq1[m]))));
            ac0[m] = fmaf(wcv.x, cv.x, fmaf(wcv.y, cv.y, fmaf(wcv.z, cv.z, fmaf(wcv.w, cv.w, ac0[m]))));
            ac1[m] = fmaf(wmv.x, mv.x, fmaf(wmv.y, mv.y, fmaf(wmv.z, mv.z, fmaf(wmv.w, mv.w, ac1[m]))));
        }
    }
    #pragma unroll
    for (int m = 0; m < M; m++) {
        float s0 = warp_reduce_sum(sq0[m]);
        float s1 = warp_reduce_sum(sq1[m]);
        float a0 = warp_reduce_sum(ac0[m]);
        float a1 = warp_reduce_sum(ac1[m]);
        if (lane == 0u) {
            float ic = rsqrtf(s0 / (float)d_model + eps);
            float im = rsqrtf(s1 / (float)d_model + eps);
            h[(uint64_t)m * gate_rank + row] = a0 * ic + a1 * im;
        }
    }
}

#define DEFINE_LC_DOWN_MB(NAME, M_VAL) \
extern "C" __global__ void NAME( \
    const float *w0, const float *w1, const float *w2, \
    const float *cur_base, const float *msg_base, \
    uint32_t m_tokens, uint32_t gate_rank, uint32_t d_model, float eps, float *h_base \
) { \
    (void)m_tokens; \
    loop_ctrl_down_mb_impl<M_VAL, false>(w0, w1, w2, cur_base, msg_base, gate_rank, d_model, eps, h_base); \
}

#define DEFINE_LC_DOWN_MB_BF16(NAME, M_VAL) \
extern "C" __global__ void NAME( \
    const uint16_t *w0, const uint16_t *w1, const uint16_t *w2, \
    const float *cur_base, const float *msg_base, \
    uint32_t m_tokens, uint32_t gate_rank, uint32_t d_model, float eps, float *h_base \
) { \
    (void)m_tokens; \
    loop_ctrl_down_mb_impl<M_VAL, true>(w0, w1, w2, cur_base, msg_base, gate_rank, d_model, eps, h_base); \
}

DEFINE_LC_DOWN_MB(loop_ctrl_down_mb_m2, 2)
DEFINE_LC_DOWN_MB(loop_ctrl_down_mb_m3, 3)
DEFINE_LC_DOWN_MB(loop_ctrl_down_mb_m4, 4)
DEFINE_LC_DOWN_MB(loop_ctrl_down_mb_m5, 5)
DEFINE_LC_DOWN_MB(loop_ctrl_down_mb_m6, 6)
DEFINE_LC_DOWN_MB_BF16(loop_ctrl_down_mb_bf16_m2, 2)
DEFINE_LC_DOWN_MB_BF16(loop_ctrl_down_mb_bf16_m3, 3)
DEFINE_LC_DOWN_MB_BF16(loop_ctrl_down_mb_bf16_m4, 4)
DEFINE_LC_DOWN_MB_BF16(loop_ctrl_down_mb_bf16_m5, 5)
DEFINE_LC_DOWN_MB_BF16(loop_ctrl_down_mb_bf16_m6, 6)

template<bool BF16_W>
__device__ __forceinline__ void loop_ctrl_down_mb_gen_impl(
    const void *w0,
    const void *w1,
    const void *w2,
    const float *cur_base,
    const float *msg_base,
    uint32_t m_tokens,
    uint32_t gate_rank,
    uint32_t d_model,
    float eps,
    float *h_base
) {
    uint32_t c = blockIdx.y;
    uint32_t row = blockIdx.x * 2u + (threadIdx.x >> 5);
    uint32_t lane = threadIdx.x & 31u;
    if (row >= gate_rank) {
        return;
    }
    const void *w = (c == 0u) ? w0 : ((c == 1u) ? w1 : w2);
    const float *cur = cur_base + (uint64_t)c * m_tokens * d_model;
    const float *msg = msg_base + (uint64_t)c * m_tokens * d_model;
    float *h = h_base + (uint64_t)c * m_tokens * gate_rank;
    uint32_t n4 = d_model >> 2;
    uint64_t row_off4 = (uint64_t)row * (2u * n4);

    float sq0[8], sq1[8], ac0[8], ac1[8];
    #pragma unroll
    for (uint32_t m = 0u; m < 8u; m++) {
        sq0[m] = 0.0f; sq1[m] = 0.0f; ac0[m] = 0.0f; ac1[m] = 0.0f;
    }
    for (uint32_t i = lane; i < n4; i += 32u) {
        float4 wcv = load_w4<BF16_W>(w, row_off4 + i);
        float4 wmv = load_w4<BF16_W>(w, row_off4 + n4 + i);
        for (uint32_t m = 0u; m < m_tokens; m++) {
            float4 cv = ((const float4 *)(cur + (uint64_t)m * d_model))[i];
            float4 mv = ((const float4 *)(msg + (uint64_t)m * d_model))[i];
            sq0[m] = fmaf(cv.x, cv.x, fmaf(cv.y, cv.y, fmaf(cv.z, cv.z, fmaf(cv.w, cv.w, sq0[m]))));
            sq1[m] = fmaf(mv.x, mv.x, fmaf(mv.y, mv.y, fmaf(mv.z, mv.z, fmaf(mv.w, mv.w, sq1[m]))));
            ac0[m] = fmaf(wcv.x, cv.x, fmaf(wcv.y, cv.y, fmaf(wcv.z, cv.z, fmaf(wcv.w, cv.w, ac0[m]))));
            ac1[m] = fmaf(wmv.x, mv.x, fmaf(wmv.y, mv.y, fmaf(wmv.z, mv.z, fmaf(wmv.w, mv.w, ac1[m]))));
        }
    }
    for (uint32_t m = 0u; m < m_tokens; m++) {
        float s0 = warp_reduce_sum(sq0[m]);
        float s1 = warp_reduce_sum(sq1[m]);
        float a0 = warp_reduce_sum(ac0[m]);
        float a1 = warp_reduce_sum(ac1[m]);
        if (lane == 0u) {
            float ic = rsqrtf(s0 / (float)d_model + eps);
            float im = rsqrtf(s1 / (float)d_model + eps);
            h[(uint64_t)m * gate_rank + row] = a0 * ic + a1 * im;
        }
    }
}

extern "C" __global__ void loop_ctrl_down_mb(
    const float *w0, const float *w1, const float *w2,
    const float *cur_base, const float *msg_base,
    uint32_t m_tokens, uint32_t gate_rank, uint32_t d_model, float eps, float *h_base
) {
    loop_ctrl_down_mb_gen_impl<false>(w0, w1, w2, cur_base, msg_base, m_tokens, gate_rank, d_model, eps, h_base);
}

extern "C" __global__ void loop_ctrl_down_mb_bf16(
    const uint16_t *w0, const uint16_t *w1, const uint16_t *w2,
    const float *cur_base, const float *msg_base,
    uint32_t m_tokens, uint32_t gate_rank, uint32_t d_model, float eps, float *h_base
) {
    loop_ctrl_down_mb_gen_impl<true>(w0, w1, w2, cur_base, msg_base, m_tokens, gate_rank, d_model, eps, h_base);
}

template<int M, bool BF16_W>
__device__ __forceinline__ void loop_ctrl_apply_mb_impl(
    float *cur_base,
    const float *msg_base,
    const void *wg0,
    const void *wg1,
    const void *wg2,
    const void *wf0,
    const void *wf1,
    const void *wf2,
    const float *h_base,
    const float *nw0,
    const float *nw1,
    const float *nw2,
    float *out0,
    float *out1,
    float *out2,
    __fp16 *out_f16,
    uint32_t *norm_sync,
    uint32_t gate_rank,
    uint32_t d_model,
    float eps
) {
    __shared__ float s_sq[M][8];
    __shared__ float s_inv[M];
    __shared__ uint32_t s_last;

    uint32_t tid = threadIdx.x;
    uint32_t c = blockIdx.y;
    uint32_t hw = tid >> 4;
    uint32_t lane16 = tid & 15u;
    const void *w_gain = (c == 0u) ? wg0 : ((c == 1u) ? wg1 : wg2);
    const void *w_forget = (c == 0u) ? wf0 : ((c == 1u) ? wf1 : wf2);
    float *cur = cur_base + (uint64_t)c * (uint32_t)M * d_model;
    const float *msg = msg_base + (uint64_t)c * (uint32_t)M * d_model;
    const float *h = h_base + (uint64_t)c * (uint32_t)M * gate_rank;
    uint32_t n4 = gate_rank >> 2;
    uint32_t step = gridDim.x * 8u;

    float my_sq[M];
    #pragma unroll
    for (int m = 0; m < M; m++) {
        my_sq[m] = 0.0f;
    }

    for (uint32_t row = blockIdx.x * 8u + hw; row < d_model; row += step) {
        uint64_t roff4 = (uint64_t)row * n4;
        float ga[M], fa[M];
        #pragma unroll
        for (int m = 0; m < M; m++) {
            ga[m] = 0.0f; fa[m] = 0.0f;
        }
        for (uint32_t i = lane16; i < n4; i += 16u) {
            float4 gv = load_w4<BF16_W>(w_gain, roff4 + i);
            float4 fv = load_w4<BF16_W>(w_forget, roff4 + i);
            #pragma unroll
            for (int m = 0; m < M; m++) {
                float4 hv = ((const float4 *)(h + (uint64_t)m * gate_rank))[i];
                ga[m] = fmaf(gv.x, hv.x, fmaf(gv.y, hv.y, fmaf(gv.z, hv.z, fmaf(gv.w, hv.w, ga[m]))));
                fa[m] = fmaf(fv.x, hv.x, fmaf(fv.y, hv.y, fmaf(fv.z, hv.z, fmaf(fv.w, hv.w, fa[m]))));
            }
        }
        #pragma unroll
        for (int m = 0; m < M; m++) {
            float g = halfwarp_reduce_sum(ga[m]);
            float f = halfwarp_reduce_sum(fa[m]);
            if (lane16 == 0u) {
                uint64_t off = (uint64_t)m * d_model + row;
                float cv = cur[off];
                float nv = (cv - tanhf(f) * cv) + tanhf(g) * msg[off];
                cur[off] = nv;
                my_sq[m] = fmaf(nv, nv, my_sq[m]);
            }
        }
    }

    if (norm_sync == nullptr || out0 == nullptr) {
        return;
    }
    if (lane16 == 0u) {
        #pragma unroll
        for (int m = 0; m < M; m++) {
            s_sq[m][hw] = my_sq[m];
        }
    }
    __threadfence();
    __syncthreads();

    float *partial_sq = (float *)(norm_sync + 16u);
    if (tid == 0u) {
        #pragma unroll
        for (int m = 0; m < M; m++) {
            float bsq = s_sq[m][0] + s_sq[m][1] + s_sq[m][2] + s_sq[m][3]
                      + s_sq[m][4] + s_sq[m][5] + s_sq[m][6] + s_sq[m][7];
            __hip_atomic_store(&partial_sq[(c * 8u + (uint32_t)m) * 32u + blockIdx.x], bsq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        uint32_t done = __hip_atomic_fetch_add(&norm_sync[c], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_last = (done + 1u == gridDim.x) ? 1u : 0u;
    }
    __syncthreads();
    if (s_last == 0u) {
        return;
    }
    __threadfence();
    if (tid < 32u) {
        #pragma unroll
        for (int m = 0; m < M; m++) {
            float v = (tid < gridDim.x) ? __hip_atomic_load(&partial_sq[(c * 8u + (uint32_t)m) * 32u + tid], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) : 0.0f;
            v = warp_reduce_sum(v);
            if (tid == 0u) {
                s_inv[m] = rsqrtf(v / (float)d_model + eps);
            }
        }
        if (tid == 0u) {
            __hip_atomic_store(&norm_sync[c], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __syncthreads();

    const float4 *nw4 = (const float4 *)((c == 0u) ? nw0 : ((c == 1u) ? nw1 : nw2));
    float *ob = (c == 0u) ? out0 : ((c == 1u) ? out1 : out2);
    uint32_t dn4 = d_model >> 2;
    #pragma unroll 1
    for (int m = 0; m < M; m++) {
        float inv = s_inv[m];
        uint64_t tok_off = (uint64_t)m * d_model;
        const float4 *cur4 = (const float4 *)(cur + tok_off);
        float4 *o4 = (float4 *)(ob + tok_off);
        half2_v *f16_dst = (out_f16 != nullptr && c == 0u) ? (half2_v *)(out_f16 + tok_off) : nullptr;
        for (uint32_t i = tid; i < dn4; i += 128u) {
            float4 v = cur4[i];
            float4 w = nw4[i];
            float4 nv = make_float4((v.x * inv) * w.x, (v.y * inv) * w.y, (v.z * inv) * w.z, (v.w * inv) * w.w);
            o4[i] = nv;
            if (f16_dst != nullptr) {
                f16_dst[i * 2u] = half2_v{ (__fp16)nv.x, (__fp16)nv.y };
                f16_dst[i * 2u + 1u] = half2_v{ (__fp16)nv.z, (__fp16)nv.w };
            }
        }
    }
}

#define DEFINE_LC_APPLY_MB(NAME, M_VAL) \
extern "C" __global__ void NAME( \
    float *cur_base, const float *msg_base, \
    const float *wg0, const float *wg1, const float *wg2, \
    const float *wf0, const float *wf1, const float *wf2, \
    const float *h_base, const float *nw0, const float *nw1, const float *nw2, \
    float *out0, float *out1, float *out2, __fp16 *out_f16, uint32_t *norm_sync, \
    uint32_t m_tokens, uint32_t gate_rank, uint32_t d_model, float eps \
) { \
    (void)m_tokens; \
    loop_ctrl_apply_mb_impl<M_VAL, false>(cur_base, msg_base, wg0, wg1, wg2, wf0, wf1, wf2, h_base, nw0, nw1, nw2, out0, out1, out2, out_f16, norm_sync, gate_rank, d_model, eps); \
}

#define DEFINE_LC_APPLY_MB_BF16(NAME, M_VAL) \
extern "C" __global__ void NAME( \
    float *cur_base, const float *msg_base, \
    const uint16_t *wg0, const uint16_t *wg1, const uint16_t *wg2, \
    const uint16_t *wf0, const uint16_t *wf1, const uint16_t *wf2, \
    const float *h_base, const float *nw0, const float *nw1, const float *nw2, \
    float *out0, float *out1, float *out2, __fp16 *out_f16, uint32_t *norm_sync, \
    uint32_t m_tokens, uint32_t gate_rank, uint32_t d_model, float eps \
) { \
    (void)m_tokens; \
    loop_ctrl_apply_mb_impl<M_VAL, true>(cur_base, msg_base, wg0, wg1, wg2, wf0, wf1, wf2, h_base, nw0, nw1, nw2, out0, out1, out2, out_f16, norm_sync, gate_rank, d_model, eps); \
}

DEFINE_LC_APPLY_MB(loop_ctrl_apply_mb_m2, 2)
DEFINE_LC_APPLY_MB(loop_ctrl_apply_mb_m3, 3)
DEFINE_LC_APPLY_MB(loop_ctrl_apply_mb_m4, 4)
DEFINE_LC_APPLY_MB(loop_ctrl_apply_mb_m5, 5)
DEFINE_LC_APPLY_MB(loop_ctrl_apply_mb_m6, 6)
DEFINE_LC_APPLY_MB_BF16(loop_ctrl_apply_mb_bf16_m2, 2)
DEFINE_LC_APPLY_MB_BF16(loop_ctrl_apply_mb_bf16_m3, 3)
DEFINE_LC_APPLY_MB_BF16(loop_ctrl_apply_mb_bf16_m4, 4)
DEFINE_LC_APPLY_MB_BF16(loop_ctrl_apply_mb_bf16_m5, 5)
DEFINE_LC_APPLY_MB_BF16(loop_ctrl_apply_mb_bf16_m6, 6)

template<bool BF16_W>
__device__ __forceinline__ void loop_ctrl_apply_mb_gen_impl(
    float *cur_base,
    const float *msg_base,
    const void *wg0,
    const void *wg1,
    const void *wg2,
    const void *wf0,
    const void *wf1,
    const void *wf2,
    const float *h_base,
    const float *nw0,
    const float *nw1,
    const float *nw2,
    float *out0,
    float *out1,
    float *out2,
    __fp16 *out_f16,
    uint32_t *norm_sync,
    uint32_t m_tokens,
    uint32_t gate_rank,
    uint32_t d_model,
    float eps
) {
    __shared__ float s_sq[8][8];
    __shared__ float s_inv[8];
    __shared__ uint32_t s_last;

    uint32_t tid = threadIdx.x;
    uint32_t c = blockIdx.y;
    uint32_t hw = tid >> 4;
    uint32_t lane16 = tid & 15u;
    const void *w_gain = (c == 0u) ? wg0 : ((c == 1u) ? wg1 : wg2);
    const void *w_forget = (c == 0u) ? wf0 : ((c == 1u) ? wf1 : wf2);
    float *cur = cur_base + (uint64_t)c * m_tokens * d_model;
    const float *msg = msg_base + (uint64_t)c * m_tokens * d_model;
    const float *h = h_base + (uint64_t)c * m_tokens * gate_rank;
    uint32_t n4 = gate_rank >> 2;
    uint32_t step = gridDim.x * 8u;

    float my_sq[8];
    #pragma unroll
    for (uint32_t m = 0u; m < 8u; m++) {
        my_sq[m] = 0.0f;
    }

    for (uint32_t row = blockIdx.x * 8u + hw; row < d_model; row += step) {
        uint64_t roff4 = (uint64_t)row * n4;
        float ga[8], fa[8];
        #pragma unroll
        for (uint32_t m = 0u; m < 8u; m++) {
            ga[m] = 0.0f; fa[m] = 0.0f;
        }
        for (uint32_t i = lane16; i < n4; i += 16u) {
            float4 gv = load_w4<BF16_W>(w_gain, roff4 + i);
            float4 fv = load_w4<BF16_W>(w_forget, roff4 + i);
            for (uint32_t m = 0u; m < m_tokens; m++) {
                float4 hv = ((const float4 *)(h + (uint64_t)m * gate_rank))[i];
                ga[m] = fmaf(gv.x, hv.x, fmaf(gv.y, hv.y, fmaf(gv.z, hv.z, fmaf(gv.w, hv.w, ga[m]))));
                fa[m] = fmaf(fv.x, hv.x, fmaf(fv.y, hv.y, fmaf(fv.z, hv.z, fmaf(fv.w, hv.w, fa[m]))));
            }
        }
        for (uint32_t m = 0u; m < m_tokens; m++) {
            float g = halfwarp_reduce_sum(ga[m]);
            float f = halfwarp_reduce_sum(fa[m]);
            if (lane16 == 0u) {
                uint64_t off = (uint64_t)m * d_model + row;
                float cv = cur[off];
                float nv = (cv - tanhf(f) * cv) + tanhf(g) * msg[off];
                cur[off] = nv;
                my_sq[m] = fmaf(nv, nv, my_sq[m]);
            }
        }
    }

    if (norm_sync == nullptr || out0 == nullptr) {
        return;
    }
    if (lane16 == 0u) {
        for (uint32_t m = 0u; m < m_tokens; m++) {
            s_sq[m][hw] = my_sq[m];
        }
    }
    __threadfence();
    __syncthreads();

    float *partial_sq = (float *)(norm_sync + 16u);
    if (tid == 0u) {
        for (uint32_t m = 0u; m < m_tokens; m++) {
            float bsq = s_sq[m][0] + s_sq[m][1] + s_sq[m][2] + s_sq[m][3]
                      + s_sq[m][4] + s_sq[m][5] + s_sq[m][6] + s_sq[m][7];
            __hip_atomic_store(&partial_sq[(c * 8u + m) * 32u + blockIdx.x], bsq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        uint32_t done = __hip_atomic_fetch_add(&norm_sync[c], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_last = (done + 1u == gridDim.x) ? 1u : 0u;
    }
    __syncthreads();
    if (s_last == 0u) {
        return;
    }
    __threadfence();
    if (tid < 32u) {
        for (uint32_t m = 0u; m < m_tokens; m++) {
            float v = (tid < gridDim.x) ? __hip_atomic_load(&partial_sq[(c * 8u + m) * 32u + tid], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) : 0.0f;
            v = warp_reduce_sum(v);
            if (tid == 0u) {
                s_inv[m] = rsqrtf(v / (float)d_model + eps);
            }
        }
        if (tid == 0u) {
            __hip_atomic_store(&norm_sync[c], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __syncthreads();

    const float4 *nw4 = (const float4 *)((c == 0u) ? nw0 : ((c == 1u) ? nw1 : nw2));
    float *ob = (c == 0u) ? out0 : ((c == 1u) ? out1 : out2);
    uint32_t dn4 = d_model >> 2;
    for (uint32_t m = 0u; m < m_tokens; m++) {
        float inv = s_inv[m];
        uint64_t tok_off = (uint64_t)m * d_model;
        const float4 *cur4 = (const float4 *)(cur + tok_off);
        float4 *o4 = (float4 *)(ob + tok_off);
        half2_v *f16_dst = (out_f16 != nullptr && c == 0u) ? (half2_v *)(out_f16 + tok_off) : nullptr;
        for (uint32_t i = tid; i < dn4; i += 128u) {
            float4 v = cur4[i];
            float4 w = nw4[i];
            float4 nv = make_float4((v.x * inv) * w.x, (v.y * inv) * w.y, (v.z * inv) * w.z, (v.w * inv) * w.w);
            o4[i] = nv;
            if (f16_dst != nullptr) {
                f16_dst[i * 2u] = half2_v{ (__fp16)nv.x, (__fp16)nv.y };
                f16_dst[i * 2u + 1u] = half2_v{ (__fp16)nv.z, (__fp16)nv.w };
            }
        }
    }
}

extern "C" __global__ void loop_ctrl_apply_mb(
    float *cur_base, const float *msg_base,
    const float *wg0, const float *wg1, const float *wg2,
    const float *wf0, const float *wf1, const float *wf2,
    const float *h_base, const float *nw0, const float *nw1, const float *nw2,
    float *out0, float *out1, float *out2, __fp16 *out_f16, uint32_t *norm_sync,
    uint32_t m_tokens, uint32_t gate_rank, uint32_t d_model, float eps
) {
    loop_ctrl_apply_mb_gen_impl<false>(cur_base, msg_base, wg0, wg1, wg2, wf0, wf1, wf2, h_base, nw0, nw1, nw2, out0, out1, out2, out_f16, norm_sync, m_tokens, gate_rank, d_model, eps);
}

extern "C" __global__ void loop_ctrl_apply_mb_bf16(
    float *cur_base, const float *msg_base,
    const uint16_t *wg0, const uint16_t *wg1, const uint16_t *wg2,
    const uint16_t *wf0, const uint16_t *wf1, const uint16_t *wf2,
    const float *h_base, const float *nw0, const float *nw1, const float *nw2,
    float *out0, float *out1, float *out2, __fp16 *out_f16, uint32_t *norm_sync,
    uint32_t m_tokens, uint32_t gate_rank, uint32_t d_model, float eps
) {
    loop_ctrl_apply_mb_gen_impl<true>(cur_base, msg_base, wg0, wg1, wg2, wf0, wf1, wf2, h_base, nw0, nw1, nw2, out0, out1, out2, out_f16, norm_sync, m_tokens, gate_rank, d_model, eps);
}

template<bool Q8_KV>
__device__ __forceinline__ void relbias_sink_attn_gate_mb_wmma_impl(
    const float *q_cur,
    const float *r_cur,
    const float *sinks,
    const float *rel_bias,
    const uint8_t *k_cache,
    const uint8_t *v_cache,
    const float *gate_vec,
    const uint32_t *key_pos,
    const uint32_t *verify_params,
    uint32_t pos0_arg,
    uint32_t full_pos0_arg,
    uint32_t m_tokens,
    uint32_t is_swa,
    uint32_t sliding_window,
    uint32_t swa_cap,
    uint32_t rel_extent,
    uint32_t n_head,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t d_rel,
    float *split_m,
    float *split_l,
    float *split_o,
    uint32_t *attn_sync,
    float *attn_o
) {
    __shared__ __fp16 sQ[16][136];
    __shared__ float sR[16][16];
    __shared__ uint32_t s_last;
    __shared__ union {
        struct {
            union {
                __fp16 sK[16][136];
                __fp16 sVt[128][16];
            } kv[4];
            __fp16 sP[4][16][16];
            uint32_t sKeyPos[4][16];
        } run;
        struct {
            float m[4][2];
            float l[4][2];
            float o[4][2][128];
        } red;
    } smem;

    uint32_t kv_h = blockIdx.x;
    if (kv_h >= n_head_kv) {
        return;
    }
    uint32_t pos0 = (verify_params != nullptr) ? verify_params[0] : pos0_arg;
    uint32_t full_pos0 = (verify_params != nullptr) ? verify_params[1] : full_pos0_arg;
    uint32_t start_pos0 = (is_swa != 0u && pos0 >= sliding_window) ? (pos0 + 1u - sliding_window) : 0u;
    uint32_t n_attend = (is_swa != 0u) ? (pos0 + m_tokens - 1u - start_pos0 + 1u) : (full_pos0 + m_tokens);
    uint32_t max_splits = gridDim.y;
    uint32_t split_id = blockIdx.y;
    uint32_t n_splits = attn_num_splits(n_attend, max_splits);
    if (split_id >= n_splits) {
        return;
    }

    uint32_t g_cnt = n_head / n_head_kv;
    uint32_t h0 = kv_h * g_cnt;
    uint32_t n_q = g_cnt * m_tokens;
    uint32_t q_base = blockIdx.z * 16u;
    if (q_base >= n_q) {
        return;
    }

    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t lr = lane & 15u;
    uint32_t half_id = lane >> 4;
    uint32_t q_dim = n_head * head_dim;
    uint32_t rel_dim = n_head * d_rel;
    const float log2e = 1.4426950408889634f;
    float q_scale = rsqrtf((float)head_dim) * log2e;

    for (uint32_t idx = tid; idx < 16u * 32u; idx += 128u) {
        uint32_t ql = idx >> 5;
        uint32_t d4 = (idx & 31u) << 2;
        uint32_t qm = q_base + ql;
        if (qm < n_q) {
            uint32_t t = qm / g_cnt;
            uint32_t g = qm - t * g_cnt;
            float4 qv = *(const float4 *)(q_cur + (uint64_t)t * q_dim + (uint64_t)(h0 + g) * head_dim + d4);
            half2_v h0v = {(__fp16)(qv.x * q_scale), (__fp16)(qv.y * q_scale)};
            half2_v h1v = {(__fp16)(qv.z * q_scale), (__fp16)(qv.w * q_scale)};
            uint2 p;
            memcpy(&p.x, &h0v, 4);
            memcpy(&p.y, &h1v, 4);
            *(uint2 *)&sQ[ql][d4] = p;
        } else {
            *(uint2 *)&sQ[ql][d4] = make_uint2(0u, 0u);
        }
    }
    if (tid < 64u) {
        uint32_t ql = tid >> 2;
        uint32_t c4 = (tid & 3u) << 2;
        uint32_t qm = q_base + ql;
        if (qm < n_q) {
            uint32_t t = qm / g_cnt;
            uint32_t g = qm - t * g_cnt;
            float4 rv = *(const float4 *)(r_cur + (uint64_t)t * rel_dim + (uint64_t)(h0 + g) * d_rel + c4);
            *(float4 *)&sR[ql][c4] = make_float4(rv.x * log2e, rv.y * log2e, rv.z * log2e, rv.w * log2e);
        } else {
            *(float4 *)&sR[ql][c4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    lds_barrier();

    float m_row[8];
    float l_row[8];
    float8_v o_frag[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        m_row[i] = -INFINITY;
        l_row[i] = 0.0f;
    }
    #pragma unroll
    for (int dt = 0; dt < 8; dt++) {
        o_frag[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    uint32_t chunk = (n_attend + n_splits - 1u) / n_splits;
    uint32_t idx_start = split_id * chunk;
    uint32_t idx_end = idx_start + chunk;
    if (idx_end > n_attend) {
        idx_end = n_attend;
    }

    uint32_t kv_dim = n_head_kv * head_dim;
    uint64_t kv_stride = (uint64_t)kv_dim;
    uint64_t q_plane = q8_0_q_plane_bytes(swa_cap, kv_dim);
    uint64_t q_head_base = (uint64_t)kv_h * swa_cap * head_dim;
    uint64_t d_head_base = q_plane + (uint64_t)kv_h * swa_cap * (head_dim >> 4);
    uint64_t head_base = (uint64_t)kv_h * head_dim;

    for (uint32_t tile_base = idx_start + wid * 16u; tile_base < idx_end; tile_base += 64u) {
        uint32_t tile_len = (idx_end - tile_base < 16u) ? (idx_end - tile_base) : 16u;
        if (lane < 16u) {
            if (lane < tile_len) {
                uint32_t k_idx = tile_base + lane;
                smem.run.sKeyPos[wid][lane] = (is_swa != 0u) ? (start_pos0 + k_idx) : key_pos[k_idx];
            } else {
                smem.run.sKeyPos[wid][lane] = 0u;
            }
        }
        __builtin_amdgcn_wave_barrier();

        #pragma unroll 1
        for (uint32_t j = 0u; j < 16u; j++) {
            if (j < tile_len) {
                uint32_t k_idx = tile_base + j;
                uint32_t p = smem.run.sKeyPos[wid][j];
                uint32_t slot = (is_swa != 0u) ? (p % swa_cap) : k_idx;
                if (Q8_KV) {
                    uint64_t qoff = q_head_base + (uint64_t)slot * head_dim + (uint64_t)lane * 4u;
                    uint64_t doff = d_head_base + (uint64_t)slot * (head_dim >> 4);
                    uint32_t kpack = *(const uint32_t *)(k_cache + qoff);
                    float kd = load_q8_scale(k_cache + doff, lane >> 3);
                    half2_v kh0 = {(__fp16)((float)(int8_t)(kpack & 0xFFu) * kd), (__fp16)((float)(int8_t)((kpack >> 8) & 0xFFu) * kd)};
                    half2_v kh1 = {(__fp16)((float)(int8_t)((kpack >> 16) & 0xFFu) * kd), (__fp16)((float)(int8_t)((kpack >> 24) & 0xFFu) * kd)};
                    uint2 kp;
                    memcpy(&kp.x, &kh0, 4);
                    memcpy(&kp.y, &kh1, 4);
                    *(uint2 *)&smem.run.kv[wid].sK[j][lane * 4u] = kp;
                } else {
                    uint64_t kv_base = (uint64_t)slot * kv_stride + head_base + (uint64_t)lane * 4u;
                    *(uint2 *)&smem.run.kv[wid].sK[j][lane * 4u] = *(const uint2 *)(((const __half *)k_cache) + kv_base);
                }
            } else {
                *(uint2 *)&smem.run.kv[wid].sK[j][lane * 4u] = make_uint2(0u, 0u);
            }
        }
        __builtin_amdgcn_wave_barrier();

        float8_v s_frag = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (uint32_t ds = 0u; ds < 128u; ds += 16u) {
            half16_v qf = load_half16_aligned(&sQ[lr][ds]);
            half16_v kf = load_half16_aligned(&smem.run.kv[wid].sK[lr][ds]);
            s_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf, kf, s_frag);
        }

        uint32_t k_idx = tile_base + lr;
        uint32_t kp = smem.run.sKeyPos[wid][lr];
        bool key_in_tile = (lr < tile_len);
        #pragma unroll 1
        for (int i = 0; i < 8; i++) {
            uint32_t local_m = (uint32_t)i * 2u + half_id;
            uint32_t qm = q_base + local_m;
            bool valid = false;
            float score = -INFINITY;
            if (qm < n_q && key_in_tile) {
                uint32_t t = qm / g_cnt;
                uint32_t my_pos = pos0 + t;
                valid = (is_swa != 0u)
                    ? (kp <= my_pos && (my_pos - kp) < sliding_window)
                    : (k_idx <= full_pos0 + t);
                if (valid) {
                    uint32_t dist = my_pos - kp;
                    float bias = 0.0f;
                    if (dist < rel_extent) {
                        const float4 *rb4 = (const float4 *)(rel_bias + (uint64_t)dist * d_rel);
                        const float4 *rr4 = (const float4 *)sR[local_m];
                        #pragma unroll
                        for (int k = 0; k < 4; k++) {
                            float4 bv = rb4[k];
                            float4 rv = rr4[k];
                            bias = fmaf(rv.x, bv.x, fmaf(rv.y, bv.y, fmaf(rv.z, bv.z, fmaf(rv.w, bv.w, bias))));
                        }
                    }
                    score = s_frag[i] + bias;
                }
            }
            float tile_max = halfwarp_reduce_max(score);
            float m_new = fmaxf(m_row[i], tile_max);
            float alpha = (l_row[i] > 0.0f && m_new > -INFINITY) ? exp2f(m_row[i] - m_new) : 0.0f;
            float pval = (valid && m_new > -INFINITY) ? exp2f(score - m_new) : 0.0f;
            float tile_sum = halfwarp_reduce_sum(pval);
            l_row[i] = l_row[i] * alpha + tile_sum;
            m_row[i] = m_new;
            #pragma unroll
            for (int dt = 0; dt < 8; dt++) {
                o_frag[dt][i] *= alpha;
            }
            smem.run.sP[wid][local_m][lr] = (__fp16)pval;
        }
        __builtin_amdgcn_wave_barrier();

        #pragma unroll 1
        for (uint32_t j = 0u; j < 16u; j++) {
            if (j < tile_len) {
                uint32_t k_idx = tile_base + j;
                uint32_t p = smem.run.sKeyPos[wid][j];
                uint32_t slot = (is_swa != 0u) ? (p % swa_cap) : k_idx;
                if (Q8_KV) {
                    uint64_t qoff = q_head_base + (uint64_t)slot * head_dim + (uint64_t)lane * 4u;
                    uint64_t doff = d_head_base + (uint64_t)slot * (head_dim >> 4);
                    uint32_t vpack = *(const uint32_t *)(v_cache + qoff);
                    float vd = load_q8_scale(v_cache + doff, lane >> 3);
                    smem.run.kv[wid].sVt[lane * 4u + 0u][j] = (__fp16)((float)(int8_t)(vpack & 0xFFu) * vd);
                    smem.run.kv[wid].sVt[lane * 4u + 1u][j] = (__fp16)((float)(int8_t)((vpack >> 8) & 0xFFu) * vd);
                    smem.run.kv[wid].sVt[lane * 4u + 2u][j] = (__fp16)((float)(int8_t)((vpack >> 16) & 0xFFu) * vd);
                    smem.run.kv[wid].sVt[lane * 4u + 3u][j] = (__fp16)((float)(int8_t)((vpack >> 24) & 0xFFu) * vd);
                } else {
                    uint64_t kv_base = (uint64_t)slot * kv_stride + head_base + (uint64_t)lane * 4u;
                    const __fp16 *vp = (const __fp16 *)(((const __half *)v_cache) + kv_base);
                    smem.run.kv[wid].sVt[lane * 4u + 0u][j] = vp[0];
                    smem.run.kv[wid].sVt[lane * 4u + 1u][j] = vp[1];
                    smem.run.kv[wid].sVt[lane * 4u + 2u][j] = vp[2];
                    smem.run.kv[wid].sVt[lane * 4u + 3u][j] = vp[3];
                }
            } else {
                smem.run.kv[wid].sVt[lane * 4u + 0u][j] = (__fp16)0.0f;
                smem.run.kv[wid].sVt[lane * 4u + 1u][j] = (__fp16)0.0f;
                smem.run.kv[wid].sVt[lane * 4u + 2u][j] = (__fp16)0.0f;
                smem.run.kv[wid].sVt[lane * 4u + 3u][j] = (__fp16)0.0f;
            }
        }
        __builtin_amdgcn_wave_barrier();

        half16_v pf = load_half16_aligned(&smem.run.sP[wid][lr][0]);
        #pragma unroll
        for (int dt = 0; dt < 8; dt++) {
            half16_v vf = load_half16_aligned(&smem.run.kv[wid].sVt[(uint32_t)dt * 16u + lr][0]);
            o_frag[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pf, vf, o_frag[dt]);
        }
        __builtin_amdgcn_wave_barrier();
    }

    lds_barrier();
    uint32_t d = tid;
    #pragma unroll 1
    for (int i = 0; i < 8; i++) {
        if (lr == 0u) {
            smem.red.m[wid][half_id] = m_row[i];
            smem.red.l[wid][half_id] = l_row[i];
        }
        #pragma unroll
        for (int dt = 0; dt < 8; dt++) {
            smem.red.o[wid][half_id][(uint32_t)dt * 16u + lr] = o_frag[dt][i];
        }
        lds_barrier();
        #pragma unroll
        for (uint32_t hi = 0u; hi < 2u; hi++) {
            uint32_t ql = (uint32_t)i * 2u + hi;
            uint32_t qm = q_base + ql;
            if (qm < n_q) {
                uint32_t t = qm / g_cnt;
                uint32_t g = qm - t * g_cnt;
                uint32_t h = h0 + g;
                if (n_splits == 1u) {
                    float sink2 = sinks[(uint64_t)t * n_head + h] * log2e;
                    float m_max = sink2;
                    #pragma unroll
                    for (uint32_t w = 0u; w < 4u; w++) {
                        if (smem.red.l[w][hi] > 0.0f && smem.red.m[w][hi] > m_max) {
                            m_max = smem.red.m[w][hi];
                        }
                    }
                    float denom = exp2f(sink2 - m_max);
                    float acc = 0.0f;
                    #pragma unroll
                    for (uint32_t w = 0u; w < 4u; w++) {
                        if (smem.red.l[w][hi] > 0.0f) {
                            float sc = exp2f(smem.red.m[w][hi] - m_max);
                            denom += smem.red.l[w][hi] * sc;
                            acc = fmaf(smem.red.o[w][hi][d], sc, acc);
                        }
                    }
                    uint64_t out_idx = (uint64_t)t * q_dim + (uint64_t)h * head_dim + d;
                    attn_o[out_idx] = (acc / denom) * sigmoid_f32(gate_vec[out_idx]);
                } else {
                    float m_s = -INFINITY;
                    #pragma unroll
                    for (uint32_t w = 0u; w < 4u; w++) {
                        if (smem.red.l[w][hi] > 0.0f && smem.red.m[w][hi] > m_s) {
                            m_s = smem.red.m[w][hi];
                        }
                    }
                    float l_s = 0.0f;
                    float acc_s = 0.0f;
                    #pragma unroll
                    for (uint32_t w = 0u; w < 4u; w++) {
                        if (smem.red.l[w][hi] > 0.0f) {
                            float sc = exp2f(smem.red.m[w][hi] - m_s);
                            l_s += smem.red.l[w][hi] * sc;
                            acc_s = fmaf(smem.red.o[w][hi][d], sc, acc_s);
                        }
                    }
                    uint32_t s_slot = (t * n_head + h) * max_splits + split_id;
                    if (d == 0u) {
                        __hip_atomic_store(&split_m[s_slot], m_s, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                        __hip_atomic_store(&split_l[s_slot], l_s, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    }
                    split_o[(uint64_t)s_slot * head_dim + d] = acc_s;
                }
            }
        }
        lds_barrier();
    }

    if (n_splits == 1u || attn_sync == nullptr) {
        return;
    }
    __threadfence();
    __syncthreads();
    uint32_t sync_idx = blockIdx.x * gridDim.z + blockIdx.z;
    if (tid == 0u) {
        uint32_t done = __hip_atomic_fetch_add(&attn_sync[sync_idx], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_last = (done + 1u == n_splits) ? 1u : 0u;
    }
    __syncthreads();
    if (s_last == 0u) {
        return;
    }
    if (tid == 0u) {
        __hip_atomic_store(&attn_sync[sync_idx], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __threadfence();
    for (uint32_t ql = 0u; ql < 16u; ql++) {
        uint32_t qm = q_base + ql;
        if (qm < n_q) {
            uint32_t t = qm / g_cnt;
            uint32_t g = qm - t * g_cnt;
            uint32_t h = h0 + g;
            uint32_t base = (t * n_head + h) * max_splits;
            float sink2 = sinks[(uint64_t)t * n_head + h] * log2e;
            float m_max = sink2;
            for (uint32_t s = 0u; s < n_splits; s++) {
                float ls = __hip_atomic_load(&split_l[base + s], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                float ms = __hip_atomic_load(&split_m[base + s], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                if (ls > 0.0f && ms > m_max) {
                    m_max = ms;
                }
            }
            float denom = exp2f(sink2 - m_max);
            float acc = 0.0f;
            for (uint32_t s = 0u; s < n_splits; s++) {
                float ls = __hip_atomic_load(&split_l[base + s], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                if (ls > 0.0f) {
                    float ms = __hip_atomic_load(&split_m[base + s], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    float os = split_o[(uint64_t)(base + s) * head_dim + d];
                    float sc = exp2f(ms - m_max);
                    denom += ls * sc;
                    acc = fmaf(os, sc, acc);
                }
            }
            uint64_t out_idx = (uint64_t)t * q_dim + (uint64_t)h * head_dim + d;
            attn_o[out_idx] = (acc / denom) * sigmoid_f32(gate_vec[out_idx]);
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 2) void relbias_sink_attn_gate_mb(
    const float *q_cur,
    const float *r_cur,
    const float *sinks,
    const float *rel_bias,
    const uint8_t *k_cache,
    const uint8_t *v_cache,
    const float *gate_vec,
    const uint32_t *key_pos,
    const uint32_t *verify_params,
    uint32_t pos0,
    uint32_t full_pos0,
    uint32_t m_tokens,
    uint32_t is_swa,
    uint32_t sliding_window,
    uint32_t swa_cap,
    uint32_t rel_extent,
    uint32_t n_head,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t d_rel,
    float *split_m,
    float *split_l,
    float *split_o,
    uint32_t *attn_sync,
    float *attn_o
) {
    relbias_sink_attn_gate_mb_wmma_impl<false>(
        q_cur, r_cur, sinks, rel_bias, k_cache, v_cache, gate_vec, key_pos,
        verify_params, pos0, full_pos0, m_tokens, is_swa, sliding_window, swa_cap, rel_extent,
        n_head, n_head_kv, head_dim, d_rel, split_m, split_l, split_o, attn_sync, attn_o
    );
}

extern "C" __global__ __launch_bounds__(128, 2) void relbias_sink_attn_gate_mb_q8_0(
    const float *q_cur,
    const float *r_cur,
    const float *sinks,
    const float *rel_bias,
    const uint8_t *k_cache,
    const uint8_t *v_cache,
    const float *gate_vec,
    const uint32_t *key_pos,
    const uint32_t *verify_params,
    uint32_t pos0,
    uint32_t full_pos0,
    uint32_t m_tokens,
    uint32_t is_swa,
    uint32_t sliding_window,
    uint32_t swa_cap,
    uint32_t rel_extent,
    uint32_t n_head,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t d_rel,
    float *split_m,
    float *split_l,
    float *split_o,
    uint32_t *attn_sync,
    float *attn_o
) {
    relbias_sink_attn_gate_mb_wmma_impl<true>(
        q_cur, r_cur, sinks, rel_bias, k_cache, v_cache, gate_vec, key_pos,
        verify_params, pos0, full_pos0, m_tokens, is_swa, sliding_window, swa_cap, rel_extent,
        n_head, n_head_kv, head_dim, d_rel, split_m, split_l, split_o, attn_sync, attn_o
    );
}

extern "C" __global__ void relbias_sink_attn_mb_combine(
    const float *sinks,
    const float *gate_vec,
    const uint32_t *verify_params,
    uint32_t pos0_arg,
    uint32_t full_pos0_arg,
    uint32_t m_tokens,
    uint32_t is_swa,
    uint32_t sliding_window,
    uint32_t max_splits,
    uint32_t n_head,
    uint32_t head_dim,
    const float *split_m,
    const float *split_l,
    const float *split_o,
    float *attn_o
) {
    uint32_t pos0 = (verify_params != nullptr) ? verify_params[0] : pos0_arg;
    uint32_t full_pos0 = (verify_params != nullptr) ? verify_params[1] : full_pos0_arg;
    uint32_t start_pos0 = (is_swa != 0u && pos0 >= sliding_window) ? (pos0 + 1u - sliding_window) : 0u;
    uint32_t n_attend = (is_swa != 0u) ? (pos0 + m_tokens - 1u - start_pos0 + 1u) : (full_pos0 + m_tokens);
    uint32_t n_splits = attn_num_splits(n_attend, max_splits);
    if (n_splits <= 1u) {
        return;
    }
    uint32_t h = blockIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t d = threadIdx.x;
    if (h >= n_head || t >= m_tokens || d >= head_dim) {
        return;
    }
    const float log2e = 1.4426950408889634f;
    uint32_t base = (t * n_head + h) * max_splits;
    float sink2 = sinks[(uint64_t)t * n_head + h] * log2e;
    float m_max = sink2;
    for (uint32_t s = 0u; s < n_splits; s++) {
        float ls = split_l[base + s];
        float ms = split_m[base + s];
        if (ls > 0.0f && ms > m_max) {
            m_max = ms;
        }
    }
    float denom = exp2f(sink2 - m_max);
    float acc = 0.0f;
    for (uint32_t s = 0u; s < n_splits; s++) {
        float ls = split_l[base + s];
        if (ls > 0.0f) {
            float sc = exp2f(split_m[base + s] - m_max);
            denom += ls * sc;
            acc = fmaf(split_o[(uint64_t)(base + s) * head_dim + d], sc, acc);
        }
    }
    uint64_t out_idx = (uint64_t)t * n_head * head_dim + h * head_dim + d;
    attn_o[out_idx] = (acc / denom) * sigmoid_f32(gate_vec[out_idx]);
}

__device__ __forceinline__ void moe_router_mb_finish_tail(
    const float *router_logits,
    const float *exp_probs_b,
    uint32_t m_tokens,
    uint32_t n_exp,
    uint32_t top_k,
    float route_scale,
    uint32_t *sorted_tok,
    uint32_t *sorted_slot,
    float *sorted_wt,
    uint32_t *tile_exp,
    uint32_t *tile_start,
    uint32_t *tile_len,
    uint32_t *n_tiles_out
) {
    __shared__ uint32_t s_sel_ids[64];
    __shared__ float s_sel_wt[64];
    __shared__ uint32_t s_counts[128];
    __shared__ uint32_t s_cursor[128];

    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;

    for (uint32_t t = wid; t < m_tokens; t += 4u) {
        const float *rl_row = router_logits + (uint64_t)t * n_exp;
        float p[4];
        float s[4];
        uint32_t id[4];
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; j++) {
            uint32_t e = j * 32u + lane;
            id[j] = e;
            if (e < n_exp) {
                float rl = __hip_atomic_load(&rl_row[e], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                float prob = sigmoid_f32(rl);
                p[j] = prob;
                s[j] = prob + exp_probs_b[e];
            } else {
                p[j] = 0.0f;
                s[j] = -INFINITY;
            }
        }
        uint32_t out_ids[8];
        float out_probs[8];
        for (uint32_t k = 0u; k < top_k; k++) {
            float bv = s[0];
            uint32_t bi = id[0];
            float bp = p[0];
            #pragma unroll
            for (uint32_t j = 1u; j < 4u; j++) {
                if (s[j] > bv || (s[j] == bv && id[j] < bi)) {
                    bv = s[j]; bi = id[j]; bp = p[j];
                }
            }
            for (uint32_t off = 16u; off > 0u; off >>= 1) {
                float ov = __shfl_xor(bv, off, 32);
                uint32_t oi = __shfl_xor(bi, off, 32);
                float op = __shfl_xor(bp, off, 32);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov; bi = oi; bp = op;
                }
            }
            out_ids[k] = bi;
            out_probs[k] = bp;
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; j++) {
                if (id[j] == bi) {
                    s[j] = -INFINITY;
                }
            }
        }
        if (lane == 0u) {
            float w_sum = 1.0e-20f;
            for (uint32_t k = 0u; k < top_k; k++) {
                w_sum += out_probs[k];
            }
            float scale = route_scale / w_sum;
            uint32_t base = t * top_k;
            for (uint32_t k = 0u; k < top_k; k++) {
                s_sel_ids[base + k] = out_ids[k];
                s_sel_wt[base + k] = out_probs[k] * scale;
            }
        }
    }
    if (tid < n_exp) {
        s_counts[tid] = 0u;
    }
    __syncthreads();

    uint32_t total = m_tokens * top_k;
    if (tid < total) {
        atomicAdd(&s_counts[s_sel_ids[tid]], 1u);
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t off = 0u;
        uint32_t nt = 0u;
        for (uint32_t e = 0u; e < n_exp; e++) {
            uint32_t cnt = s_counts[e];
            if (cnt > 0u) {
                s_cursor[e] = off;
                tile_exp[nt] = e;
                tile_start[nt] = off;
                tile_len[nt] = cnt;
                off += cnt;
                nt += 1u;
            }
        }
        n_tiles_out[0] = nt;
    }
    __syncthreads();

    if (tid < total) {
        uint32_t e = s_sel_ids[tid];
        uint32_t dst = atomicAdd(&s_cursor[e], 1u);
        sorted_tok[dst] = tid / top_k;
        sorted_slot[dst] = tid;
        sorted_wt[dst] = s_sel_wt[tid];
    }
}

template<int M, bool BF16_W>
__device__ __forceinline__ void moe_router_mb_impl(
    const void *w,
    const float *x,
    const float *exp_probs_b,
    uint32_t n_exp,
    uint32_t n_in,
    uint32_t top_k,
    float route_scale,
    float *out,
    uint32_t *router_done,
    uint32_t *sorted_tok,
    uint32_t *sorted_slot,
    float *sorted_wt,
    uint32_t *tile_exp,
    uint32_t *tile_start,
    uint32_t *tile_len,
    uint32_t *n_tiles_out
) {
    __shared__ uint32_t s_last;
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t r = blockIdx.x * 4u + wid;
    if (r < n_exp) {
        uint32_t n4 = n_in >> 2;
        uint64_t row_off4 = (uint64_t)r * n4;
        float acc[M];
        #pragma unroll
        for (int m = 0; m < M; m++) {
            acc[m] = 0.0f;
        }
        for (uint32_t i = lane; i < n4; i += 32u) {
            float4 wv = load_w4<BF16_W>(w, row_off4 + i);
            #pragma unroll
            for (int m = 0; m < M; m++) {
                float4 xv = ((const float4 *)(x + (uint64_t)m * n_in))[i];
                acc[m] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[m]))));
            }
        }
        #pragma unroll
        for (int m = 0; m < M; m++) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0u) {
                __hip_atomic_store(&out[(uint64_t)m * n_exp + r], v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
    if (router_done == nullptr) {
        return;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0u) {
        uint32_t done = __hip_atomic_fetch_add(router_done, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_last = (done + 1u == gridDim.x) ? 1u : 0u;
    }
    __syncthreads();
    if (s_last == 0u) {
        return;
    }
    if (tid == 0u) {
        __hip_atomic_store(router_done, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __threadfence();
    moe_router_mb_finish_tail(
        out, exp_probs_b, (uint32_t)M, n_exp, top_k, route_scale,
        sorted_tok, sorted_slot, sorted_wt, tile_exp, tile_start, tile_len, n_tiles_out
    );
}

#define DEFINE_MOE_ROUTER_MB(NAME, M_VAL) \
extern "C" __global__ void NAME( \
    const float *w, const float *x, const float *exp_probs_b, \
    uint32_t m_tokens, uint32_t n_exp, uint32_t n_in, uint32_t top_k, float route_scale, \
    float *out, uint32_t *router_done, uint32_t *sorted_tok, uint32_t *sorted_slot, float *sorted_wt, \
    uint32_t *tile_exp, uint32_t *tile_start, uint32_t *tile_len, uint32_t *n_tiles_out \
) { \
    (void)m_tokens; \
    moe_router_mb_impl<M_VAL, false>(w, x, exp_probs_b, n_exp, n_in, top_k, route_scale, out, router_done, sorted_tok, sorted_slot, sorted_wt, tile_exp, tile_start, tile_len, n_tiles_out); \
}

#define DEFINE_MOE_ROUTER_MB_BF16(NAME, M_VAL) \
extern "C" __global__ void NAME( \
    const uint16_t *w, const float *x, const float *exp_probs_b, \
    uint32_t m_tokens, uint32_t n_exp, uint32_t n_in, uint32_t top_k, float route_scale, \
    float *out, uint32_t *router_done, uint32_t *sorted_tok, uint32_t *sorted_slot, float *sorted_wt, \
    uint32_t *tile_exp, uint32_t *tile_start, uint32_t *tile_len, uint32_t *n_tiles_out \
) { \
    (void)m_tokens; \
    moe_router_mb_impl<M_VAL, true>(w, x, exp_probs_b, n_exp, n_in, top_k, route_scale, out, router_done, sorted_tok, sorted_slot, sorted_wt, tile_exp, tile_start, tile_len, n_tiles_out); \
}

DEFINE_MOE_ROUTER_MB(moe_router_mb_f32_m2, 2)
DEFINE_MOE_ROUTER_MB(moe_router_mb_f32_m3, 3)
DEFINE_MOE_ROUTER_MB(moe_router_mb_f32_m4, 4)
DEFINE_MOE_ROUTER_MB(moe_router_mb_f32_m5, 5)
DEFINE_MOE_ROUTER_MB(moe_router_mb_f32_m6, 6)
DEFINE_MOE_ROUTER_MB_BF16(moe_router_mb_bf16_m2, 2)
DEFINE_MOE_ROUTER_MB_BF16(moe_router_mb_bf16_m3, 3)
DEFINE_MOE_ROUTER_MB_BF16(moe_router_mb_bf16_m4, 4)
DEFINE_MOE_ROUTER_MB_BF16(moe_router_mb_bf16_m5, 5)
DEFINE_MOE_ROUTER_MB_BF16(moe_router_mb_bf16_m6, 6)

template<bool BF16_W>
__device__ __forceinline__ void moe_router_mb_gen_impl(
    const void *w,
    const float *x,
    const float *exp_probs_b,
    uint32_t m_tokens,
    uint32_t n_exp,
    uint32_t n_in,
    uint32_t top_k,
    float route_scale,
    float *out,
    uint32_t *router_done,
    uint32_t *sorted_tok,
    uint32_t *sorted_slot,
    float *sorted_wt,
    uint32_t *tile_exp,
    uint32_t *tile_start,
    uint32_t *tile_len,
    uint32_t *n_tiles_out
) {
    __shared__ uint32_t s_last;
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t r = blockIdx.x * 4u + wid;
    if (r < n_exp) {
        uint32_t n4 = n_in >> 2;
        uint64_t row_off4 = (uint64_t)r * n4;
        float acc[8];
        #pragma unroll
        for (uint32_t m = 0u; m < 8u; m++) {
            acc[m] = 0.0f;
        }
        for (uint32_t i = lane; i < n4; i += 32u) {
            float4 wv = load_w4<BF16_W>(w, row_off4 + i);
            for (uint32_t m = 0u; m < m_tokens; m++) {
                float4 xv = ((const float4 *)(x + (uint64_t)m * n_in))[i];
                acc[m] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[m]))));
            }
        }
        for (uint32_t m = 0u; m < m_tokens; m++) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0u) {
                __hip_atomic_store(&out[(uint64_t)m * n_exp + r], v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
    if (router_done == nullptr) {
        return;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0u) {
        uint32_t done = __hip_atomic_fetch_add(router_done, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_last = (done + 1u == gridDim.x) ? 1u : 0u;
    }
    __syncthreads();
    if (s_last == 0u) {
        return;
    }
    if (tid == 0u) {
        __hip_atomic_store(router_done, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __threadfence();
    moe_router_mb_finish_tail(
        out, exp_probs_b, m_tokens, n_exp, top_k, route_scale,
        sorted_tok, sorted_slot, sorted_wt, tile_exp, tile_start, tile_len, n_tiles_out
    );
}

extern "C" __global__ void moe_router_mb_f32(
    const float *w, const float *x, const float *exp_probs_b,
    uint32_t m_tokens, uint32_t n_exp, uint32_t n_in, uint32_t top_k, float route_scale,
    float *out, uint32_t *router_done, uint32_t *sorted_tok, uint32_t *sorted_slot, float *sorted_wt,
    uint32_t *tile_exp, uint32_t *tile_start, uint32_t *tile_len, uint32_t *n_tiles_out
) {
    moe_router_mb_gen_impl<false>(w, x, exp_probs_b, m_tokens, n_exp, n_in, top_k, route_scale, out, router_done, sorted_tok, sorted_slot, sorted_wt, tile_exp, tile_start, tile_len, n_tiles_out);
}

extern "C" __global__ void moe_router_mb_bf16(
    const uint16_t *w, const float *x, const float *exp_probs_b,
    uint32_t m_tokens, uint32_t n_exp, uint32_t n_in, uint32_t top_k, float route_scale,
    float *out, uint32_t *router_done, uint32_t *sorted_tok, uint32_t *sorted_slot, float *sorted_wt,
    uint32_t *tile_exp, uint32_t *tile_start, uint32_t *tile_len, uint32_t *n_tiles_out
) {
    moe_router_mb_gen_impl<true>(w, x, exp_probs_b, m_tokens, n_exp, n_in, top_k, route_scale, out, router_done, sorted_tok, sorted_slot, sorted_wt, tile_exp, tile_start, tile_len, n_tiles_out);
}

__device__ __forceinline__ void nvfp4_unpack_subblock_h2(
    uint2 q,
    half2_v &hw01,
    half2_v &hw23,
    half2_v &hw45,
    half2_v &hw67,
    half2_v &hw89,
    half2_v &hwab,
    half2_v &hwcd,
    half2_v &hwef
) {
    const uint32_t lut_lo = 0x3E3C3800u;
    const uint32_t lut_hi = 0x46444240u;

    uint32_t q0 = q.x;
    uint32_t hi0 = __builtin_amdgcn_perm(lut_hi, lut_lo, q0 & 0x07070707u) | ((q0 & 0x08080808u) << 4);
    uint32_t w01 = __builtin_amdgcn_perm(0u, hi0, 0x01040004u);
    uint32_t w23 = __builtin_amdgcn_perm(0u, hi0, 0x03040204u);
    memcpy(&hw01, &w01, 4);
    memcpy(&hw23, &w23, 4);

    uint32_t q0h = q0 >> 4;
    uint32_t hi1 = __builtin_amdgcn_perm(lut_hi, lut_lo, q0h & 0x07070707u) | ((q0h & 0x08080808u) << 4);
    uint32_t w89 = __builtin_amdgcn_perm(0u, hi1, 0x01040004u);
    uint32_t wab = __builtin_amdgcn_perm(0u, hi1, 0x03040204u);
    memcpy(&hw89, &w89, 4);
    memcpy(&hwab, &wab, 4);

    uint32_t q1 = q.y;
    uint32_t hi2 = __builtin_amdgcn_perm(lut_hi, lut_lo, q1 & 0x07070707u) | ((q1 & 0x08080808u) << 4);
    uint32_t w45 = __builtin_amdgcn_perm(0u, hi2, 0x01040004u);
    uint32_t w67 = __builtin_amdgcn_perm(0u, hi2, 0x03040204u);
    memcpy(&hw45, &w45, 4);
    memcpy(&hw67, &w67, 4);

    uint32_t q1h = q1 >> 4;
    uint32_t hi3 = __builtin_amdgcn_perm(lut_hi, lut_lo, q1h & 0x07070707u) | ((q1h & 0x08080808u) << 4);
    uint32_t wcd = __builtin_amdgcn_perm(0u, hi3, 0x01040004u);
    uint32_t wef = __builtin_amdgcn_perm(0u, hi3, 0x03040204u);
    memcpy(&hwcd, &wcd, 4);
    memcpy(&hwef, &wef, 4);
}

__device__ __forceinline__ float nvfp4_fdot2_8(
    half2_v w01, half2_v w23, half2_v w45, half2_v w67,
    half2_v w89, half2_v wab, half2_v wcd, half2_v wef,
    const half2_v *x2
) {
    float s = 0.0f;
    s = __builtin_amdgcn_fdot2(w01, x2[0], s, false);
    s = __builtin_amdgcn_fdot2(w23, x2[1], s, false);
    s = __builtin_amdgcn_fdot2(w45, x2[2], s, false);
    s = __builtin_amdgcn_fdot2(w67, x2[3], s, false);
    s = __builtin_amdgcn_fdot2(w89, x2[4], s, false);
    s = __builtin_amdgcn_fdot2(wab, x2[5], s, false);
    s = __builtin_amdgcn_fdot2(wcd, x2[6], s, false);
    s = __builtin_amdgcn_fdot2(wef, x2[7], s, false);
    return s;
}

extern "C" __global__ void f32_to_f16_vec(const float *src, __fp16 *dst, uint32_t n) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t n4 = n >> 2;
    if (idx < n4) {
        float4 v = ((const float4 *)src)[idx];
        half2_v *d2 = (half2_v *)dst;
        d2[idx * 2u] = half2_v{ (__fp16)v.x, (__fp16)v.y };
        d2[idx * 2u + 1u] = half2_v{ (__fp16)v.z, (__fp16)v.w };
    }
}

template<int C>
__device__ __forceinline__ void moe_gu_nvfp4_rows(
    const uint8_t *exp_base,
    const __fp16 *moe_in_f16,
    const uint32_t *sorted_tok,
    uint32_t base_pos,
    uint32_t r_start,
    uint32_t r_end,
    uint32_t n_in,
    uint32_t d_ff,
    uint32_t nb,
    uint64_t row_bytes,
    float sc,
    float beta,
    float lb,
    __fp16 *hidden_out
) {
    uint32_t tid = threadIdx.x;
    uint32_t hw = tid >> 4;
    uint32_t lane16 = tid & 15u;
    uint32_t blk = lane16 >> 2;
    uint32_t sub = lane16 & 3u;
    const half2_v *x_ptrs[C];
    #pragma unroll
    for (int m = 0; m < C; m++) {
        uint32_t tok = sorted_tok[base_pos + (uint32_t)m];
        x_ptrs[m] = (const half2_v *)(moe_in_f16 + (uint64_t)tok * n_in);
    }

    for (uint32_t r = r_start + hw; r < r_end; r += 8u) {
        const uint8_t *wg = exp_base + (uint64_t)r * row_bytes;
        const uint8_t *wu = exp_base + (uint64_t)(r + d_ff) * row_bytes;
        float ag[C];
        float au[C];
        #pragma unroll
        for (int m = 0; m < C; m++) {
            ag[m] = 0.0f;
            au[m] = 0.0f;
        }
        uint32_t b = blk;
        if (b < nb) {
            uint64_t boff = (uint64_t)b * 36ull;
            const uint8_t *bg = wg + boff;
            const uint8_t *bu = wu + boff;
            uint8_t dg = bg[sub];
            uint8_t du = bu[sub];
            const uint32_t *qpg = (const uint32_t *)(bg + 4u + sub * 8u);
            const uint32_t *qpu = (const uint32_t *)(bu + 4u + sub * 8u);
            uint2 qg = make_uint2(qpg[0], qpg[1]);
            uint2 qu = make_uint2(qpu[0], qpu[1]);
            #pragma unroll 1
            for (; b + 4u < nb; b += 4u) {
                uint64_t boff_n = (uint64_t)(b + 4u) * 36ull;
                const uint8_t *bg_n = wg + boff_n;
                const uint8_t *bu_n = wu + boff_n;
                uint8_t dg_n = bg_n[sub];
                uint8_t du_n = bu_n[sub];
                const uint32_t *qpg_n = (const uint32_t *)(bg_n + 4u + sub * 8u);
                const uint32_t *qpu_n = (const uint32_t *)(bu_n + 4u + sub * 8u);
                uint2 qg_n = make_uint2(qpg_n[0], qpg_n[1]);
                uint2 qu_n = make_uint2(qpu_n[0], qpu_n[1]);
                uint32_t xbase = (b << 5) + (sub << 3);
                if (C == 1) {
                    const half2_v *x2 = x_ptrs[0] + xbase;
                    half2_v x01 = x2[0], x23 = x2[1], x45 = x2[2], x67 = x2[3];
                    half2_v x89 = x2[4], xab = x2[5], xcd = x2[6], xef = x2[7];
                    ag[0] += nvfp4_subblock_dot_fdot2(dg, qg, x01, x23, x45, x67, x89, xab, xcd, xef);
                    au[0] += nvfp4_subblock_dot_fdot2(du, qu, x01, x23, x45, x67, x89, xab, xcd, xef);
                } else {
                    float fdg = ue4m3_to_f32(dg);
                    float fdu = ue4m3_to_f32(du);
                    half2_v g01, g23, g45, g67, g89, gab, gcd, gef;
                    half2_v u01, u23, u45, u67, u89, uab, ucd, uef;
                    nvfp4_unpack_subblock_h2(qg, g01, g23, g45, g67, g89, gab, gcd, gef);
                    nvfp4_unpack_subblock_h2(qu, u01, u23, u45, u67, u89, uab, ucd, uef);
                    #pragma unroll
                    for (int m = 0; m < C; m++) {
                        const half2_v *x2 = x_ptrs[m] + xbase;
                        ag[m] = fmaf(fdg, nvfp4_fdot2_8(g01, g23, g45, g67, g89, gab, gcd, gef, x2), ag[m]);
                        au[m] = fmaf(fdu, nvfp4_fdot2_8(u01, u23, u45, u67, u89, uab, ucd, uef, x2), au[m]);
                    }
                }
                dg = dg_n; du = du_n; qg = qg_n; qu = qu_n;
            }
            uint32_t xbase = (b << 5) + (sub << 3);
            if (C == 1) {
                const half2_v *x2 = x_ptrs[0] + xbase;
                half2_v x01 = x2[0], x23 = x2[1], x45 = x2[2], x67 = x2[3];
                half2_v x89 = x2[4], xab = x2[5], xcd = x2[6], xef = x2[7];
                ag[0] += nvfp4_subblock_dot_fdot2(dg, qg, x01, x23, x45, x67, x89, xab, xcd, xef);
                au[0] += nvfp4_subblock_dot_fdot2(du, qu, x01, x23, x45, x67, x89, xab, xcd, xef);
            } else {
                float fdg = ue4m3_to_f32(dg);
                float fdu = ue4m3_to_f32(du);
                half2_v g01, g23, g45, g67, g89, gab, gcd, gef;
                half2_v u01, u23, u45, u67, u89, uab, ucd, uef;
                nvfp4_unpack_subblock_h2(qg, g01, g23, g45, g67, g89, gab, gcd, gef);
                nvfp4_unpack_subblock_h2(qu, u01, u23, u45, u67, u89, uab, ucd, uef);
                #pragma unroll
                for (int m = 0; m < C; m++) {
                    const half2_v *x2 = x_ptrs[m] + xbase;
                    ag[m] = fmaf(fdg, nvfp4_fdot2_8(g01, g23, g45, g67, g89, gab, gcd, gef, x2), ag[m]);
                    au[m] = fmaf(fdu, nvfp4_fdot2_8(u01, u23, u45, u67, u89, uab, ucd, uef, x2), au[m]);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < C; m++) {
            float gv = halfwarp_reduce_sum(ag[m]) * sc;
            float uv = halfwarp_reduce_sum(au[m]) * sc;
            if (lane16 == 0u) {
                float act = (beta * tanhf(gv / beta)) * sigmoid_f32(gv);
                float lin = lb * tanhf(uv / lb);
                hidden_out[(uint64_t)(base_pos + (uint32_t)m) * d_ff + r] = (__fp16)(act * lin);
            }
        }
    }
}

extern "C" __global__ void moe_gate_up_situ_mb_nvfp4(
    const uint8_t *gu_weights,
    const float *gu_scales,
    const __fp16 *moe_in_f16,
    const uint32_t *sorted_tok,
    const uint32_t *tile_exp,
    const uint32_t *tile_start,
    const uint32_t *tile_len,
    const uint32_t *n_tiles_ptr,
    uint32_t n_in,
    uint32_t d_ff,
    uint64_t exp_byte_stride,
    float beta,
    float lb,
    __fp16 *hidden_out
) {
    uint32_t tile_idx = blockIdx.x;
    if (tile_idx >= n_tiles_ptr[0]) {
        return;
    }
    uint32_t t_start = tile_start[tile_idx];
    uint32_t t_len = tile_len[tile_idx];
    uint32_t e = tile_exp[tile_idx];
    float sc = (gu_scales != nullptr) ? gu_scales[e] : 1.0f;
    uint32_t r_start = blockIdx.y * 64u;
    uint32_t r_end = (r_start + 64u < d_ff) ? (r_start + 64u) : d_ff;
    uint32_t nb = n_in >> 6;
    uint64_t row_bytes = (uint64_t)nb * 36ull;
    const uint8_t *exp_base = gu_weights + (uint64_t)e * exp_byte_stride;

    switch (t_len) {
        case 1u: moe_gu_nvfp4_rows<1>(exp_base, moe_in_f16, sorted_tok, t_start, r_start, r_end, n_in, d_ff, nb, row_bytes, sc, beta, lb, hidden_out); return;
        case 2u: moe_gu_nvfp4_rows<2>(exp_base, moe_in_f16, sorted_tok, t_start, r_start, r_end, n_in, d_ff, nb, row_bytes, sc, beta, lb, hidden_out); return;
        case 3u: moe_gu_nvfp4_rows<3>(exp_base, moe_in_f16, sorted_tok, t_start, r_start, r_end, n_in, d_ff, nb, row_bytes, sc, beta, lb, hidden_out); return;
        case 4u: moe_gu_nvfp4_rows<4>(exp_base, moe_in_f16, sorted_tok, t_start, r_start, r_end, n_in, d_ff, nb, row_bytes, sc, beta, lb, hidden_out); return;
        case 5u: moe_gu_nvfp4_rows<5>(exp_base, moe_in_f16, sorted_tok, t_start, r_start, r_end, n_in, d_ff, nb, row_bytes, sc, beta, lb, hidden_out); return;
        case 6u: moe_gu_nvfp4_rows<6>(exp_base, moe_in_f16, sorted_tok, t_start, r_start, r_end, n_in, d_ff, nb, row_bytes, sc, beta, lb, hidden_out); return;
        default:
            for (uint32_t c_off = 0u; c_off < t_len; c_off += 4u) {
                uint32_t rem = t_len - c_off;
                if (rem >= 4u) { moe_gu_nvfp4_rows<4>(exp_base, moe_in_f16, sorted_tok, t_start + c_off, r_start, r_end, n_in, d_ff, nb, row_bytes, sc, beta, lb, hidden_out); }
                else if (rem == 3u) { moe_gu_nvfp4_rows<3>(exp_base, moe_in_f16, sorted_tok, t_start + c_off, r_start, r_end, n_in, d_ff, nb, row_bytes, sc, beta, lb, hidden_out); }
                else if (rem == 2u) { moe_gu_nvfp4_rows<2>(exp_base, moe_in_f16, sorted_tok, t_start + c_off, r_start, r_end, n_in, d_ff, nb, row_bytes, sc, beta, lb, hidden_out); }
                else { moe_gu_nvfp4_rows<1>(exp_base, moe_in_f16, sorted_tok, t_start + c_off, r_start, r_end, n_in, d_ff, nb, row_bytes, sc, beta, lb, hidden_out); }
            }
            return;
    }
}

template<int C>
__device__ __forceinline__ void moe_dn_nvfp4_rows(
    const uint8_t *exp_base,
    const __fp16 *hidden_in,
    const uint32_t *sorted_slot,
    const float *sorted_wt,
    uint32_t base_pos,
    uint32_t r_start,
    uint32_t r_end,
    uint32_t n_in,
    uint32_t n_out,
    uint32_t nb,
    uint64_t row_bytes,
    float sc,
    float *down_slots_out
) {
    uint32_t tid = threadIdx.x;
    uint32_t grp = tid >> 2;
    uint32_t lane4 = tid & 3u;
    uint32_t blk = lane4 >> 1;
    uint32_t half_b = lane4 & 1u;
    uint32_t sub0 = half_b * 2u;

    uint32_t slots[C];
    float wts[C];
    const half2_v *h_ptrs[C];
    #pragma unroll
    for (int m = 0; m < C; m++) {
        slots[m] = sorted_slot[base_pos + (uint32_t)m];
        wts[m] = sorted_wt[base_pos + (uint32_t)m] * sc;
        h_ptrs[m] = (const half2_v *)(hidden_in + (uint64_t)(base_pos + (uint32_t)m) * n_in);
    }

    for (uint32_t r = r_start + grp; r < r_end; r += 32u) {
        const uint8_t *w0 = exp_base + (uint64_t)r * row_bytes;
        float acc[C];
        #pragma unroll
        for (int m = 0; m < C; m++) {
            acc[m] = 0.0f;
        }
        uint32_t b = blk;
        if (b < nb) {
            const uint8_t *b0 = w0 + (uint64_t)b * 36ull;
            uint16_t d2;
            memcpy(&d2, b0 + sub0, 2);
            uint4 q;
            memcpy(&q, b0 + 4u + half_b * 16u, 16);
            #pragma unroll 1
            for (; b + 2u < nb; b += 2u) {
                const uint8_t *bn = w0 + (uint64_t)(b + 2u) * 36ull;
                uint16_t d2_n;
                memcpy(&d2_n, bn + sub0, 2);
                uint4 q_n;
                memcpy(&q_n, bn + 4u + half_b * 16u, 16);
                uint32_t xb0 = (b << 5) + (sub0 << 3);
                if (C == 1) {
                    const half2_v *x2 = h_ptrs[0] + xb0;
                    acc[0] += nvfp4_subblock_dot_fdot2(
                        (uint8_t)(d2 & 0xFFu), make_uint2(q.x, q.y),
                        x2[0], x2[1], x2[2], x2[3], x2[4], x2[5], x2[6], x2[7]
                    );
                    acc[0] += nvfp4_subblock_dot_fdot2(
                        (uint8_t)(d2 >> 8), make_uint2(q.z, q.w),
                        x2[8], x2[9], x2[10], x2[11], x2[12], x2[13], x2[14], x2[15]
                    );
                } else {
                    float da = ue4m3_to_f32((uint8_t)(d2 & 0xFFu));
                    float db = ue4m3_to_f32((uint8_t)(d2 >> 8));
                    half2_v a01, a23, a45, a67, a89, aab, acd, aef;
                    half2_v b01, b23, b45, b67, b89, bab, bcd, bef;
                    nvfp4_unpack_subblock_h2(make_uint2(q.x, q.y), a01, a23, a45, a67, a89, aab, acd, aef);
                    nvfp4_unpack_subblock_h2(make_uint2(q.z, q.w), b01, b23, b45, b67, b89, bab, bcd, bef);
                    #pragma unroll
                    for (int m = 0; m < C; m++) {
                        const half2_v *x2 = h_ptrs[m] + xb0;
                        acc[m] = fmaf(da, nvfp4_fdot2_8(a01, a23, a45, a67, a89, aab, acd, aef, x2), acc[m]);
                        acc[m] = fmaf(db, nvfp4_fdot2_8(b01, b23, b45, b67, b89, bab, bcd, bef, x2 + 8u), acc[m]);
                    }
                }
                d2 = d2_n;
                q = q_n;
            }
            uint32_t xb0 = (b << 5) + (sub0 << 3);
            if (C == 1) {
                const half2_v *x2 = h_ptrs[0] + xb0;
                acc[0] += nvfp4_subblock_dot_fdot2(
                    (uint8_t)(d2 & 0xFFu), make_uint2(q.x, q.y),
                    x2[0], x2[1], x2[2], x2[3], x2[4], x2[5], x2[6], x2[7]
                );
                acc[0] += nvfp4_subblock_dot_fdot2(
                    (uint8_t)(d2 >> 8), make_uint2(q.z, q.w),
                    x2[8], x2[9], x2[10], x2[11], x2[12], x2[13], x2[14], x2[15]
                );
            } else {
                float da = ue4m3_to_f32((uint8_t)(d2 & 0xFFu));
                float db = ue4m3_to_f32((uint8_t)(d2 >> 8));
                half2_v a01, a23, a45, a67, a89, aab, acd, aef;
                half2_v b01, b23, b45, b67, b89, bab, bcd, bef;
                nvfp4_unpack_subblock_h2(make_uint2(q.x, q.y), a01, a23, a45, a67, a89, aab, acd, aef);
                nvfp4_unpack_subblock_h2(make_uint2(q.z, q.w), b01, b23, b45, b67, b89, bab, bcd, bef);
                #pragma unroll
                for (int m = 0; m < C; m++) {
                    const half2_v *x2 = h_ptrs[m] + xb0;
                    acc[m] = fmaf(da, nvfp4_fdot2_8(a01, a23, a45, a67, a89, aab, acd, aef, x2), acc[m]);
                    acc[m] = fmaf(db, nvfp4_fdot2_8(b01, b23, b45, b67, b89, bab, bcd, bef, x2 + 8u), acc[m]);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < C; m++) {
            float v = acc[m];
            v += __shfl_xor(v, 2, 32);
            v += __shfl_xor(v, 1, 32);
            if (lane4 == 0u) {
                down_slots_out[(uint64_t)slots[m] * n_out + r] = v * wts[m];
            }
        }
    }
}

__device__ __forceinline__ void moe_down_mb_postconv_tail(
    uint32_t &s_last,
    uint32_t nt,
    uint32_t r_start,
    uint32_t r_end,
    const float *down_slots,
    uint32_t m_tokens,
    uint32_t d_model,
    uint32_t top_k,
    const float *conv_w,
    float *conv_state,
    float *conv_snap,
    uint64_t snap_stride_floats,
    const float *residual,
    float *out,
    float *tap_dst,
    uint32_t *moe_sync
) {
    if (moe_sync == nullptr || conv_w == nullptr) {
        return;
    }
    uint32_t tid = threadIdx.x;
    __threadfence();
    __syncthreads();
    if (tid == 0u) {
        uint32_t done = __hip_atomic_fetch_add(&moe_sync[blockIdx.y], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_last = (done + 1u == nt) ? 1u : 0u;
    }
    __syncthreads();
    if (s_last == 0u) {
        return;
    }
    if (tid == 0u) {
        __hip_atomic_store(&moe_sync[blockIdx.y], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __threadfence();

    uint64_t dm = (uint64_t)d_model;
    const float4 *cw4 = (const float4 *)conv_w;
    for (uint32_t c = r_start + tid; c < r_end; c += 128u) {
        uint32_t s = c * 3u;
        float p0 = conv_state[s];
        float p1 = conv_state[s + 1u];
        float p2 = conv_state[s + 2u];
        float4 wv = cw4[c];
        for (uint32_t t = 0u; t < m_tokens; t++) {
            float acc;
            if (top_k == 8u) {
                const float *p = down_slots + (uint64_t)t * 8ull * dm + c;
                acc = ((p[0ull * dm] + p[1ull * dm]) + (p[2ull * dm] + p[3ull * dm]))
                    + ((p[4ull * dm] + p[5ull * dm]) + (p[6ull * dm] + p[7ull * dm]));
            } else {
                acc = 0.0f;
                uint64_t slot_base = (uint64_t)t * top_k;
                for (uint32_t k = 0u; k < top_k; k++) {
                    acc += down_slots[(slot_base + k) * dm + c];
                }
            }
            float y = (acc + fmaf(p0, wv.x, fmaf(p1, wv.y, fmaf(p2, wv.z, acc * wv.w)))) * 0.44721359549995793f;
            p0 = p1;
            p1 = p2;
            p2 = acc;
            if (snap_stride_floats > 0ull && conv_snap != nullptr && t + 1u < m_tokens) {
                uint64_t soff = (uint64_t)t * snap_stride_floats + s;
                conv_snap[soff] = p0;
                conv_snap[soff + 1u] = p1;
                conv_snap[soff + 2u] = p2;
            }
            uint64_t off = (uint64_t)t * dm + c;
            float res_v = residual[off] + y;
            out[off] = res_v;
            if (tap_dst != nullptr) {
                tap_dst[off] = res_v;
            }
        }
        conv_state[s] = p0;
        conv_state[s + 1u] = p1;
        conv_state[s + 2u] = p2;
    }
}

extern "C" __global__ void moe_down_mb_nvfp4(
    const uint8_t *down_weights,
    const float *down_scales,
    const __fp16 *hidden_in,
    const uint32_t *sorted_slot,
    const float *sorted_wt,
    const uint32_t *tile_exp,
    const uint32_t *tile_start,
    const uint32_t *tile_len,
    const uint32_t *n_tiles_ptr,
    uint32_t m_tokens,
    uint32_t n_in,
    uint32_t n_out,
    uint32_t top_k,
    uint64_t exp_byte_stride,
    float *down_slots_out,
    const float *conv_w,
    float *conv_state,
    float *conv_snap,
    uint64_t snap_stride_floats,
    const float *residual,
    float *out,
    float *tap_dst,
    uint32_t *moe_sync
) {
    __shared__ uint32_t s_last;

    uint32_t nt = n_tiles_ptr[0];
    uint32_t tile_idx = blockIdx.x;
    if (tile_idx >= nt) {
        return;
    }
    uint32_t t_start = tile_start[tile_idx];
    uint32_t t_len = tile_len[tile_idx];
    uint32_t e = tile_exp[tile_idx];
    float sc = (down_scales != nullptr) ? down_scales[e] : 1.0f;
    uint32_t r_start = blockIdx.y * 256u;
    uint32_t r_end = (r_start + 256u < n_out) ? (r_start + 256u) : n_out;
    uint32_t nb = n_in >> 6;
    uint64_t row_bytes = (uint64_t)nb * 36ull;
    const uint8_t *exp_base = down_weights + (uint64_t)e * exp_byte_stride;

    switch (t_len) {
        case 1u: moe_dn_nvfp4_rows<1>(exp_base, hidden_in, sorted_slot, sorted_wt, t_start, r_start, r_end, n_in, n_out, nb, row_bytes, sc, down_slots_out); break;
        case 2u: moe_dn_nvfp4_rows<2>(exp_base, hidden_in, sorted_slot, sorted_wt, t_start, r_start, r_end, n_in, n_out, nb, row_bytes, sc, down_slots_out); break;
        case 3u: moe_dn_nvfp4_rows<3>(exp_base, hidden_in, sorted_slot, sorted_wt, t_start, r_start, r_end, n_in, n_out, nb, row_bytes, sc, down_slots_out); break;
        case 4u: moe_dn_nvfp4_rows<4>(exp_base, hidden_in, sorted_slot, sorted_wt, t_start, r_start, r_end, n_in, n_out, nb, row_bytes, sc, down_slots_out); break;
        case 5u: moe_dn_nvfp4_rows<5>(exp_base, hidden_in, sorted_slot, sorted_wt, t_start, r_start, r_end, n_in, n_out, nb, row_bytes, sc, down_slots_out); break;
        case 6u: moe_dn_nvfp4_rows<6>(exp_base, hidden_in, sorted_slot, sorted_wt, t_start, r_start, r_end, n_in, n_out, nb, row_bytes, sc, down_slots_out); break;
        default:
            for (uint32_t c_off = 0u; c_off < t_len; c_off += 4u) {
                uint32_t rem = t_len - c_off;
                if (rem >= 4u) { moe_dn_nvfp4_rows<4>(exp_base, hidden_in, sorted_slot, sorted_wt, t_start + c_off, r_start, r_end, n_in, n_out, nb, row_bytes, sc, down_slots_out); }
                else if (rem == 3u) { moe_dn_nvfp4_rows<3>(exp_base, hidden_in, sorted_slot, sorted_wt, t_start + c_off, r_start, r_end, n_in, n_out, nb, row_bytes, sc, down_slots_out); }
                else if (rem == 2u) { moe_dn_nvfp4_rows<2>(exp_base, hidden_in, sorted_slot, sorted_wt, t_start + c_off, r_start, r_end, n_in, n_out, nb, row_bytes, sc, down_slots_out); }
                else { moe_dn_nvfp4_rows<1>(exp_base, hidden_in, sorted_slot, sorted_wt, t_start + c_off, r_start, r_end, n_in, n_out, nb, row_bytes, sc, down_slots_out); }
            }
            break;
    }

    moe_down_mb_postconv_tail(
        s_last, nt, r_start, r_end, down_slots_out, m_tokens, n_out, top_k,
        conv_w, conv_state, conv_snap, snap_stride_floats, residual, out, tap_dst, moe_sync
    );
}

template<int C>
__device__ __forceinline__ void moe_gu_q8_0_rows(
    const uint8_t *exp_base,
    const float *moe_in,
    const uint32_t *sorted_tok,
    uint32_t base_pos,
    uint32_t r_start,
    uint32_t r_end,
    uint32_t n_in,
    uint32_t d_ff,
    uint32_t nb,
    uint64_t row_bytes,
    float sc,
    float beta,
    float lb,
    __fp16 *hidden_out
) {
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t g = lane >> 2;
    uint32_t t = lane & 3u;

    const float4 *x_ptrs[C];
    #pragma unroll
    for (int m = 0; m < C; m++) {
        uint32_t tok = sorted_tok[base_pos + (uint32_t)m];
        x_ptrs[m] = (const float4 *)(moe_in + (uint64_t)tok * n_in);
    }

    for (uint32_t r = r_start + wid; r < r_end; r += 4u) {
        const uint8_t *wg = exp_base + (uint64_t)r * row_bytes;
        const uint8_t *wu = exp_base + (uint64_t)(r + d_ff) * row_bytes;
        float ag[C];
        float au[C];
        #pragma unroll
        for (int m = 0; m < C; m++) {
            ag[m] = 0.0f;
            au[m] = 0.0f;
        }
        for (uint32_t b = g; b < nb; b += 8u) {
            uint64_t boff = (uint64_t)b * 34ull;
            const uint8_t *bg = wg + boff;
            const uint8_t *bu = wu + boff;
            float dg = f16_bytes_to_f32(bg);
            float du = f16_bytes_to_f32(bu);
            uint32_t gq0, gq1, uq0, uq1;
            memcpy(&gq0, bg + 2u + t * 8u, 4);
            memcpy(&gq1, bg + 6u + t * 8u, 4);
            memcpy(&uq0, bu + 2u + t * 8u, 4);
            memcpy(&uq1, bu + 6u + t * 8u, 4);
            float gw0 = (float)(int8_t)(gq0 & 0xFFu), gw1 = (float)(int8_t)((gq0 >> 8) & 0xFFu);
            float gw2 = (float)(int8_t)((gq0 >> 16) & 0xFFu), gw3 = (float)(int8_t)((gq0 >> 24) & 0xFFu);
            float gw4 = (float)(int8_t)(gq1 & 0xFFu), gw5 = (float)(int8_t)((gq1 >> 8) & 0xFFu);
            float gw6 = (float)(int8_t)((gq1 >> 16) & 0xFFu), gw7 = (float)(int8_t)((gq1 >> 24) & 0xFFu);
            float uw0 = (float)(int8_t)(uq0 & 0xFFu), uw1 = (float)(int8_t)((uq0 >> 8) & 0xFFu);
            float uw2 = (float)(int8_t)((uq0 >> 16) & 0xFFu), uw3 = (float)(int8_t)((uq0 >> 24) & 0xFFu);
            float uw4 = (float)(int8_t)(uq1 & 0xFFu), uw5 = (float)(int8_t)((uq1 >> 8) & 0xFFu);
            float uw6 = (float)(int8_t)((uq1 >> 16) & 0xFFu), uw7 = (float)(int8_t)((uq1 >> 24) & 0xFFu);
            uint32_t xbase = (b << 3) + (t << 1);
            #pragma unroll
            for (int m = 0; m < C; m++) {
                float4 x0 = x_ptrs[m][xbase];
                float4 x1 = x_ptrs[m][xbase + 1u];
                float sg = fmaf(gw7, x1.w, fmaf(gw6, x1.z, fmaf(gw5, x1.y, fmaf(gw4, x1.x,
                           fmaf(gw3, x0.w, fmaf(gw2, x0.z, fmaf(gw1, x0.y, gw0 * x0.x)))))));
                float su = fmaf(uw7, x1.w, fmaf(uw6, x1.z, fmaf(uw5, x1.y, fmaf(uw4, x1.x,
                           fmaf(uw3, x0.w, fmaf(uw2, x0.z, fmaf(uw1, x0.y, uw0 * x0.x)))))));
                ag[m] = fmaf(dg, sg, ag[m]);
                au[m] = fmaf(du, su, au[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < C; m++) {
            float gv = warp_reduce_sum(ag[m]) * sc;
            float uv = warp_reduce_sum(au[m]) * sc;
            if (lane == 0u) {
                float act = (beta * tanhf(gv / beta)) * sigmoid_f32(gv);
                float lin = lb * tanhf(uv / lb);
                hidden_out[(uint64_t)(base_pos + (uint32_t)m) * d_ff + r] = (__fp16)(act * lin);
            }
        }
    }
}

extern "C" __global__ void moe_gate_up_situ_mb_q8_0(
    const uint8_t *gu_weights,
    const float *gu_scales,
    const float *moe_in,
    const uint32_t *sorted_tok,
    const uint32_t *tile_exp,
    const uint32_t *tile_start,
    const uint32_t *tile_len,
    const uint32_t *n_tiles_ptr,
    uint32_t n_in,
    uint32_t d_ff,
    uint64_t exp_byte_stride,
    float beta,
    float lb,
    __fp16 *hidden_out
) {
    uint32_t tile_idx = blockIdx.x;
    if (tile_idx >= n_tiles_ptr[0]) {
        return;
    }
    uint32_t t_start = tile_start[tile_idx];
    uint32_t t_len = tile_len[tile_idx];
    uint32_t e = tile_exp[tile_idx];
    float sc = (gu_scales != nullptr) ? gu_scales[e] : 1.0f;
    uint32_t r_start = blockIdx.y * 64u;
    uint32_t r_end = (r_start + 64u < d_ff) ? (r_start + 64u) : d_ff;
    uint32_t nb = n_in >> 5;
    uint64_t row_bytes = (uint64_t)nb * 34ull;
    const uint8_t *exp_base = gu_weights + (uint64_t)e * exp_byte_stride;

    switch (t_len) {
        case 1u: moe_gu_q8_0_rows<1>(exp_base, moe_in, sorted_tok, t_start, r_start, r_end, n_in, d_ff, nb, row_bytes, sc, beta, lb, hidden_out); return;
        case 2u: moe_gu_q8_0_rows<2>(exp_base, moe_in, sorted_tok, t_start, r_start, r_end, n_in, d_ff, nb, row_bytes, sc, beta, lb, hidden_out); return;
        case 3u: moe_gu_q8_0_rows<3>(exp_base, moe_in, sorted_tok, t_start, r_start, r_end, n_in, d_ff, nb, row_bytes, sc, beta, lb, hidden_out); return;
        case 4u: moe_gu_q8_0_rows<4>(exp_base, moe_in, sorted_tok, t_start, r_start, r_end, n_in, d_ff, nb, row_bytes, sc, beta, lb, hidden_out); return;
        case 5u: moe_gu_q8_0_rows<5>(exp_base, moe_in, sorted_tok, t_start, r_start, r_end, n_in, d_ff, nb, row_bytes, sc, beta, lb, hidden_out); return;
        case 6u: moe_gu_q8_0_rows<6>(exp_base, moe_in, sorted_tok, t_start, r_start, r_end, n_in, d_ff, nb, row_bytes, sc, beta, lb, hidden_out); return;
        default:
            for (uint32_t c_off = 0u; c_off < t_len; c_off += 4u) {
                uint32_t rem = t_len - c_off;
                if (rem >= 4u) { moe_gu_q8_0_rows<4>(exp_base, moe_in, sorted_tok, t_start + c_off, r_start, r_end, n_in, d_ff, nb, row_bytes, sc, beta, lb, hidden_out); }
                else if (rem == 3u) { moe_gu_q8_0_rows<3>(exp_base, moe_in, sorted_tok, t_start + c_off, r_start, r_end, n_in, d_ff, nb, row_bytes, sc, beta, lb, hidden_out); }
                else if (rem == 2u) { moe_gu_q8_0_rows<2>(exp_base, moe_in, sorted_tok, t_start + c_off, r_start, r_end, n_in, d_ff, nb, row_bytes, sc, beta, lb, hidden_out); }
                else { moe_gu_q8_0_rows<1>(exp_base, moe_in, sorted_tok, t_start + c_off, r_start, r_end, n_in, d_ff, nb, row_bytes, sc, beta, lb, hidden_out); }
            }
            return;
    }
}

template<int C>
__device__ __forceinline__ void moe_dn_q8_0_rows(
    const uint8_t *exp_base,
    const __fp16 *hidden_in,
    const uint32_t *sorted_slot,
    const float *sorted_wt,
    uint32_t base_pos,
    uint32_t r_start,
    uint32_t r_end,
    uint32_t n_in,
    uint32_t n_out,
    uint32_t nb,
    uint64_t row_bytes,
    float sc,
    float *down_slots_out
) {
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t g = lane >> 2;
    uint32_t t = lane & 3u;

    uint32_t slots[C];
    float wts[C];
    const __fp16 *h_ptrs[C];
    #pragma unroll
    for (int m = 0; m < C; m++) {
        slots[m] = sorted_slot[base_pos + (uint32_t)m];
        wts[m] = sorted_wt[base_pos + (uint32_t)m] * sc;
        h_ptrs[m] = hidden_in + (uint64_t)(base_pos + (uint32_t)m) * n_in;
    }

    for (uint32_t r = r_start + wid; r < r_end; r += 4u) {
        const uint8_t *w0 = exp_base + (uint64_t)r * row_bytes;
        float acc[C];
        #pragma unroll
        for (int m = 0; m < C; m++) {
            acc[m] = 0.0f;
        }
        for (uint32_t b = g; b < nb; b += 8u) {
            const uint8_t *bp = w0 + (uint64_t)b * 34ull;
            float d = f16_bytes_to_f32(bp);
            uint32_t q0, q1;
            memcpy(&q0, bp + 2u + t * 8u, 4);
            memcpy(&q1, bp + 6u + t * 8u, 4);
            float wv0 = (float)(int8_t)(q0 & 0xFFu), wv1 = (float)(int8_t)((q0 >> 8) & 0xFFu);
            float wv2 = (float)(int8_t)((q0 >> 16) & 0xFFu), wv3 = (float)(int8_t)((q0 >> 24) & 0xFFu);
            float wv4 = (float)(int8_t)(q1 & 0xFFu), wv5 = (float)(int8_t)((q1 >> 8) & 0xFFu);
            float wv6 = (float)(int8_t)((q1 >> 16) & 0xFFu), wv7 = (float)(int8_t)((q1 >> 24) & 0xFFu);
            uint32_t xoff = (b << 5) + (t << 3);
            #pragma unroll
            for (int m = 0; m < C; m++) {
                float4 x0 = load_f4_from_h4(h_ptrs[m] + xoff);
                float4 x1 = load_f4_from_h4(h_ptrs[m] + xoff + 4u);
                float s = fmaf(wv7, x1.w, fmaf(wv6, x1.z, fmaf(wv5, x1.y, fmaf(wv4, x1.x,
                          fmaf(wv3, x0.w, fmaf(wv2, x0.z, fmaf(wv1, x0.y, wv0 * x0.x)))))));
                acc[m] = fmaf(d, s, acc[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < C; m++) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0u) {
                down_slots_out[(uint64_t)slots[m] * n_out + r] = v * wts[m];
            }
        }
    }
}

extern "C" __global__ void moe_down_mb_q8_0(
    const uint8_t *down_weights,
    const float *down_scales,
    const __fp16 *hidden_in,
    const uint32_t *sorted_slot,
    const float *sorted_wt,
    const uint32_t *tile_exp,
    const uint32_t *tile_start,
    const uint32_t *tile_len,
    const uint32_t *n_tiles_ptr,
    uint32_t m_tokens,
    uint32_t n_in,
    uint32_t n_out,
    uint32_t top_k,
    uint64_t exp_byte_stride,
    float *down_slots_out,
    const float *conv_w,
    float *conv_state,
    float *conv_snap,
    uint64_t snap_stride_floats,
    const float *residual,
    float *out,
    float *tap_dst,
    uint32_t *moe_sync
) {
    __shared__ uint32_t s_last;

    uint32_t nt = n_tiles_ptr[0];
    uint32_t tile_idx = blockIdx.x;
    if (tile_idx >= nt) {
        return;
    }
    uint32_t t_start = tile_start[tile_idx];
    uint32_t t_len = tile_len[tile_idx];
    uint32_t e = tile_exp[tile_idx];
    float sc = (down_scales != nullptr) ? down_scales[e] : 1.0f;
    uint32_t r_start = blockIdx.y * 256u;
    uint32_t r_end = (r_start + 256u < n_out) ? (r_start + 256u) : n_out;
    uint32_t nb = n_in >> 5;
    uint64_t row_bytes = (uint64_t)nb * 34ull;
    const uint8_t *exp_base = down_weights + (uint64_t)e * exp_byte_stride;

    switch (t_len) {
        case 1u: moe_dn_q8_0_rows<1>(exp_base, hidden_in, sorted_slot, sorted_wt, t_start, r_start, r_end, n_in, n_out, nb, row_bytes, sc, down_slots_out); break;
        case 2u: moe_dn_q8_0_rows<2>(exp_base, hidden_in, sorted_slot, sorted_wt, t_start, r_start, r_end, n_in, n_out, nb, row_bytes, sc, down_slots_out); break;
        case 3u: moe_dn_q8_0_rows<3>(exp_base, hidden_in, sorted_slot, sorted_wt, t_start, r_start, r_end, n_in, n_out, nb, row_bytes, sc, down_slots_out); break;
        case 4u: moe_dn_q8_0_rows<4>(exp_base, hidden_in, sorted_slot, sorted_wt, t_start, r_start, r_end, n_in, n_out, nb, row_bytes, sc, down_slots_out); break;
        case 5u: moe_dn_q8_0_rows<5>(exp_base, hidden_in, sorted_slot, sorted_wt, t_start, r_start, r_end, n_in, n_out, nb, row_bytes, sc, down_slots_out); break;
        case 6u: moe_dn_q8_0_rows<6>(exp_base, hidden_in, sorted_slot, sorted_wt, t_start, r_start, r_end, n_in, n_out, nb, row_bytes, sc, down_slots_out); break;
        default:
            for (uint32_t c_off = 0u; c_off < t_len; c_off += 4u) {
                uint32_t rem = t_len - c_off;
                if (rem >= 4u) { moe_dn_q8_0_rows<4>(exp_base, hidden_in, sorted_slot, sorted_wt, t_start + c_off, r_start, r_end, n_in, n_out, nb, row_bytes, sc, down_slots_out); }
                else if (rem == 3u) { moe_dn_q8_0_rows<3>(exp_base, hidden_in, sorted_slot, sorted_wt, t_start + c_off, r_start, r_end, n_in, n_out, nb, row_bytes, sc, down_slots_out); }
                else if (rem == 2u) { moe_dn_q8_0_rows<2>(exp_base, hidden_in, sorted_slot, sorted_wt, t_start + c_off, r_start, r_end, n_in, n_out, nb, row_bytes, sc, down_slots_out); }
                else { moe_dn_q8_0_rows<1>(exp_base, hidden_in, sorted_slot, sorted_wt, t_start + c_off, r_start, r_end, n_in, n_out, nb, row_bytes, sc, down_slots_out); }
            }
            break;
    }

    moe_down_mb_postconv_tail(
        s_last, nt, r_start, r_end, down_slots_out, m_tokens, n_out, top_k,
        conv_w, conv_state, conv_snap, snap_stride_floats, residual, out, tap_dst, moe_sync
    );
}

template<int M>
__device__ __forceinline__ void gemm_q8_0_mb_f32_impl(
    const uint8_t *w,
    const float *x,
    uint32_t n_in,
    uint32_t n_out,
    float softcap,
    float *out
) {
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t nb = n_in >> 5;
    uint64_t row_bytes = (uint64_t)nb * 34ull;
    uint32_t g = lane >> 1;
    uint32_t h = lane & 1u;
    float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    if constexpr (M <= 4) {
        uint32_t step = gridDim.x * 8u;
        for (uint32_t r0 = (blockIdx.x * 4u + wid) * 2u; r0 < n_out; r0 += step) {
            uint32_t r1 = r0 + 1u;
            bool has_r1 = r1 < n_out;
            const uint8_t *w0 = w + (uint64_t)r0 * row_bytes;
            const uint8_t *w1 = has_r1 ? (w0 + row_bytes) : w0;
            float acc0[M];
            float acc1[M];
            #pragma unroll
            for (int m = 0; m < M; m++) {
                acc0[m] = 0.0f;
                acc1[m] = 0.0f;
            }
            for (uint32_t b = g; b < nb; b += 16u) {
                uint64_t boff = (uint64_t)b * 34ull;
                uint32_t xb = (b << 3) + (h << 2);
                q8_0_block_half_2r_mb<M>(w0 + boff, w1 + boff, has_r1, h, xb, x, n_in, acc0, acc1);
            }
            #pragma unroll
            for (int m = 0; m < M; m++) {
                float v0 = warp_reduce_sum(acc0[m]);
                float v1 = has_r1 ? warp_reduce_sum(acc1[m]) : 0.0f;
                if (lane == 0u) {
                    if (softcap > 0.0f) {
                        v0 = softcap * tanhf(v0 * inv_cap);
                        if (has_r1) { v1 = softcap * tanhf(v1 * inv_cap); }
                    }
                    out[(uint64_t)m * n_out + r0] = v0;
                    if (has_r1) {
                        out[(uint64_t)m * n_out + r1] = v1;
                    }
                }
            }
        }
    } else {
        uint32_t step = gridDim.x * 4u;
        for (uint32_t r0 = blockIdx.x * 4u + wid; r0 < n_out; r0 += step) {
            const uint8_t *w0 = w + (uint64_t)r0 * row_bytes;
            float acc0[M];
            #pragma unroll
            for (int m = 0; m < M; m++) {
                acc0[m] = 0.0f;
            }
            for (uint32_t b = g; b < nb; b += 16u) {
                uint64_t boff = (uint64_t)b * 34ull;
                uint32_t xb = (b << 3) + (h << 2);
                q8_0_block_half_1r_mb<M>(w0 + boff, h, xb, x, n_in, acc0);
            }
            #pragma unroll
            for (int m = 0; m < M; m++) {
                float v0 = warp_reduce_sum(acc0[m]);
                if (lane == 0u) {
                    if (softcap > 0.0f) {
                        v0 = softcap * tanhf(v0 * inv_cap);
                    }
                    out[(uint64_t)m * n_out + r0] = v0;
                }
            }
        }
    }
}

#define DEFINE_GEMM_Q8_MB(NAME, M_VAL) \
extern "C" __global__ void NAME(const uint8_t *w, const float *x, uint32_t m_tokens, uint32_t n_in, uint32_t n_out, float softcap, float *out) { \
    (void)m_tokens; \
    gemm_q8_0_mb_f32_impl<M_VAL>(w, x, n_in, n_out, softcap, out); \
}

DEFINE_GEMM_Q8_MB(gemm_q8_0_mb_f32_m2, 2)
DEFINE_GEMM_Q8_MB(gemm_q8_0_mb_f32_m3, 3)
DEFINE_GEMM_Q8_MB(gemm_q8_0_mb_f32_m4, 4)
DEFINE_GEMM_Q8_MB(gemm_q8_0_mb_f32_m5, 5)
DEFINE_GEMM_Q8_MB(gemm_q8_0_mb_f32_m6, 6)

extern "C" __global__ void gemm_q8_0_mb_f32(
    const uint8_t *w,
    const float *x,
    uint32_t m_tokens,
    uint32_t n_in,
    uint32_t n_out,
    float softcap,
    float *out
) {
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t nb = n_in >> 5;
    uint64_t row_bytes = (uint64_t)nb * 34ull;
    uint32_t g = lane >> 2;
    uint32_t t = lane & 3u;
    uint32_t step = gridDim.x * 4u;
    float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    for (uint32_t r = blockIdx.x * 4u + wid; r < n_out; r += step) {
        const uint8_t *wr = w + (uint64_t)r * row_bytes;
        float acc[8];
        #pragma unroll
        for (uint32_t m = 0u; m < 8u; m++) {
            acc[m] = 0.0f;
        }
        for (uint32_t b = g; b < nb; b += 8u) {
            const uint8_t *bp = wr + (uint64_t)b * 34ull;
            float d = f16_bytes_to_f32(bp);
            uint32_t q0, q1;
            memcpy(&q0, bp + 2u + t * 8u, 4);
            memcpy(&q1, bp + 6u + t * 8u, 4);
            float w0 = (float)(int8_t)(q0 & 0xFFu);
            float w1 = (float)(int8_t)((q0 >> 8) & 0xFFu);
            float w2 = (float)(int8_t)((q0 >> 16) & 0xFFu);
            float w3 = (float)(int8_t)((q0 >> 24) & 0xFFu);
            float w4 = (float)(int8_t)(q1 & 0xFFu);
            float w5 = (float)(int8_t)((q1 >> 8) & 0xFFu);
            float w6 = (float)(int8_t)((q1 >> 16) & 0xFFu);
            float w7 = (float)(int8_t)((q1 >> 24) & 0xFFu);
            uint32_t xbase = (b << 3) + (t << 1);
            for (uint32_t m = 0u; m < m_tokens; m++) {
                const float4 *xm4 = (const float4 *)(x + (uint64_t)m * n_in);
                float4 x0 = xm4[xbase];
                float4 x1 = xm4[xbase + 1u];
                float s = w0 * x0.x;
                s = fmaf(w1, x0.y, s);
                s = fmaf(w2, x0.z, s);
                s = fmaf(w3, x0.w, s);
                s = fmaf(w4, x1.x, s);
                s = fmaf(w5, x1.y, s);
                s = fmaf(w6, x1.z, s);
                s = fmaf(w7, x1.w, s);
                acc[m] = fmaf(d, s, acc[m]);
            }
        }
        for (uint32_t m = 0u; m < m_tokens; m++) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0u) {
                if (softcap > 0.0f) {
                    v = softcap * tanhf(v * inv_cap);
                }
                out[(uint64_t)m * n_out + r] = v;
            }
        }
    }
}

template<int M>
__device__ __forceinline__ void gemm_q8_0_argmax_mb_stage1_impl(
    const uint8_t *w,
    const float *x,
    uint32_t n_in,
    uint32_t n_out,
    float *block_vals,
    uint32_t *block_ids
) {
    __shared__ float wvals[M][4];
    __shared__ uint32_t wids[M][4];

    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t nb = n_in >> 5;
    uint64_t row_bytes = (uint64_t)nb * 34ull;
    uint32_t g = lane >> 1;
    uint32_t h = lane & 1u;

    float best_v[M];
    uint32_t best_id[M];
    #pragma unroll
    for (int m = 0; m < M; m++) {
        best_v[m] = -INFINITY;
        best_id[m] = 0xFFFFFFFFu;
    }

    if constexpr (M <= 4) {
        uint32_t step = gridDim.x * 8u;
        for (uint32_t r0 = (blockIdx.x * 4u + wid) * 2u; r0 < n_out; r0 += step) {
            uint32_t r1 = r0 + 1u;
            bool has_r1 = r1 < n_out;
            const uint8_t *w0 = w + (uint64_t)r0 * row_bytes;
            const uint8_t *w1 = has_r1 ? (w0 + row_bytes) : w0;
            float acc0[M];
            float acc1[M];
            #pragma unroll
            for (int m = 0; m < M; m++) {
                acc0[m] = 0.0f;
                acc1[m] = 0.0f;
            }
            for (uint32_t b = g; b < nb; b += 16u) {
                uint64_t boff = (uint64_t)b * 34ull;
                uint32_t xb = (b << 3) + (h << 2);
                q8_0_block_half_2r_mb<M>(w0 + boff, w1 + boff, has_r1, h, xb, x, n_in, acc0, acc1);
            }
            #pragma unroll
            for (int m = 0; m < M; m++) {
                float v0 = warp_reduce_sum(acc0[m]);
                float v1 = has_r1 ? warp_reduce_sum(acc1[m]) : 0.0f;
                if (lane == 0u) {
                    if (!isnan(v0) && (best_id[m] == 0xFFFFFFFFu || v0 > best_v[m] || (v0 == best_v[m] && r0 < best_id[m]))) {
                        best_v[m] = v0;
                        best_id[m] = r0;
                    }
                    if (has_r1 && !isnan(v1) && (best_id[m] == 0xFFFFFFFFu || v1 > best_v[m] || (v1 == best_v[m] && r1 < best_id[m]))) {
                        best_v[m] = v1;
                        best_id[m] = r1;
                    }
                }
            }
        }
    } else {
        uint32_t step = gridDim.x * 4u;
        for (uint32_t r0 = blockIdx.x * 4u + wid; r0 < n_out; r0 += step) {
            const uint8_t *w0 = w + (uint64_t)r0 * row_bytes;
            float acc0[M];
            #pragma unroll
            for (int m = 0; m < M; m++) {
                acc0[m] = 0.0f;
            }
            for (uint32_t b = g; b < nb; b += 16u) {
                uint64_t boff = (uint64_t)b * 34ull;
                uint32_t xb = (b << 3) + (h << 2);
                q8_0_block_half_1r_mb<M>(w0 + boff, h, xb, x, n_in, acc0);
            }
            #pragma unroll
            for (int m = 0; m < M; m++) {
                float v0 = warp_reduce_sum(acc0[m]);
                if (lane == 0u) {
                    if (!isnan(v0) && (best_id[m] == 0xFFFFFFFFu || v0 > best_v[m] || (v0 == best_v[m] && r0 < best_id[m]))) {
                        best_v[m] = v0;
                        best_id[m] = r0;
                    }
                }
            }
        }
    }

    if (lane == 0u) {
        #pragma unroll
        for (int m = 0; m < M; m++) {
            wvals[m][wid] = best_v[m];
            wids[m][wid] = best_id[m];
        }
    }
    __syncthreads();
    if (threadIdx.x < (uint32_t)M) {
        uint32_t m = threadIdx.x;
        float bv = wvals[m][0];
        uint32_t bi = wids[m][0];
        #pragma unroll
        for (uint32_t widx = 1u; widx < 4u; widx++) {
            float ov = wvals[m][widx];
            uint32_t oi = wids[m][widx];
            if (oi != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        block_vals[(uint64_t)m * gridDim.x + blockIdx.x] = bv;
        block_ids[(uint64_t)m * gridDim.x + blockIdx.x] = bi;
    }
}

#define DEFINE_ARGMAX_MB(NAME, M_VAL) \
extern "C" __global__ void NAME(const uint8_t *w, const float *x, uint32_t m_tokens, uint32_t n_in, uint32_t n_out, float *block_vals, uint32_t *block_ids) { \
    (void)m_tokens; \
    gemm_q8_0_argmax_mb_stage1_impl<M_VAL>(w, x, n_in, n_out, block_vals, block_ids); \
}

DEFINE_ARGMAX_MB(gemm_q8_0_argmax_mb_stage1_m2, 2)
DEFINE_ARGMAX_MB(gemm_q8_0_argmax_mb_stage1_m3, 3)
DEFINE_ARGMAX_MB(gemm_q8_0_argmax_mb_stage1_m4, 4)
DEFINE_ARGMAX_MB(gemm_q8_0_argmax_mb_stage1_m5, 5)
DEFINE_ARGMAX_MB(gemm_q8_0_argmax_mb_stage1_m6, 6)

extern "C" __global__ void gemm_q8_0_argmax_mb_stage1(
    const uint8_t *w,
    const float *x,
    uint32_t m_tokens,
    uint32_t n_in,
    uint32_t n_out,
    float *block_vals,
    uint32_t *block_ids
) {
    __shared__ float wvals[8][4];
    __shared__ uint32_t wids[8][4];

    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t nb = n_in >> 5;
    uint64_t row_bytes = (uint64_t)nb * 34ull;
    uint32_t g = lane >> 2;
    uint32_t t = lane & 3u;
    uint32_t step = gridDim.x * 4u;

    float best_v[8];
    uint32_t best_id[8];
    #pragma unroll
    for (uint32_t m = 0u; m < 8u; m++) {
        best_v[m] = -INFINITY;
        best_id[m] = 0xFFFFFFFFu;
    }

    for (uint32_t r = blockIdx.x * 4u + wid; r < n_out; r += step) {
        const uint8_t *wr = w + (uint64_t)r * row_bytes;
        float acc[8];
        #pragma unroll
        for (uint32_t m = 0u; m < 8u; m++) {
            acc[m] = 0.0f;
        }
        for (uint32_t b = g; b < nb; b += 8u) {
            const uint8_t *bp = wr + (uint64_t)b * 34ull;
            float d = f16_bytes_to_f32(bp);
            uint32_t q0, q1;
            memcpy(&q0, bp + 2u + t * 8u, 4);
            memcpy(&q1, bp + 6u + t * 8u, 4);
            float w0 = (float)(int8_t)(q0 & 0xFFu);
            float w1 = (float)(int8_t)((q0 >> 8) & 0xFFu);
            float w2 = (float)(int8_t)((q0 >> 16) & 0xFFu);
            float w3 = (float)(int8_t)((q0 >> 24) & 0xFFu);
            float w4 = (float)(int8_t)(q1 & 0xFFu);
            float w5 = (float)(int8_t)((q1 >> 8) & 0xFFu);
            float w6 = (float)(int8_t)((q1 >> 16) & 0xFFu);
            float w7 = (float)(int8_t)((q1 >> 24) & 0xFFu);
            uint32_t xbase = (b << 3) + (t << 1);
            for (uint32_t m = 0u; m < m_tokens; m++) {
                const float4 *xm4 = (const float4 *)(x + (uint64_t)m * n_in);
                float4 x0 = xm4[xbase];
                float4 x1 = xm4[xbase + 1u];
                float s = w0 * x0.x;
                s = fmaf(w1, x0.y, s);
                s = fmaf(w2, x0.z, s);
                s = fmaf(w3, x0.w, s);
                s = fmaf(w4, x1.x, s);
                s = fmaf(w5, x1.y, s);
                s = fmaf(w6, x1.z, s);
                s = fmaf(w7, x1.w, s);
                acc[m] = fmaf(d, s, acc[m]);
            }
        }
        for (uint32_t m = 0u; m < m_tokens; m++) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0u && !isnan(v) && (best_id[m] == 0xFFFFFFFFu || v > best_v[m] || (v == best_v[m] && r < best_id[m]))) {
                best_v[m] = v;
                best_id[m] = r;
            }
        }
    }

    if (lane == 0u) {
        for (uint32_t m = 0u; m < m_tokens; m++) {
            wvals[m][wid] = best_v[m];
            wids[m][wid] = best_id[m];
        }
    }
    __syncthreads();
    if (threadIdx.x < m_tokens) {
        uint32_t m = threadIdx.x;
        float bv = wvals[m][0];
        uint32_t bi = wids[m][0];
        for (uint32_t widx = 1u; widx < 4u; widx++) {
            float ov = wvals[m][widx];
            uint32_t oi = wids[m][widx];
            if (oi != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        block_vals[(uint64_t)m * gridDim.x + blockIdx.x] = bv;
        block_ids[(uint64_t)m * gridDim.x + blockIdx.x] = bi;
    }
}

extern "C" __global__ void argmax_mb_stage2(
    const float *block_vals,
    const uint32_t *block_ids,
    uint32_t n_blocks,
    uint32_t *out_ids
) {
    __shared__ float svals[256];
    __shared__ uint32_t sids[256];

    uint32_t m = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint64_t base = (uint64_t)m * n_blocks;
    if (tid < n_blocks) {
        svals[tid] = block_vals[base + tid];
        sids[tid] = block_ids[base + tid];
    } else {
        svals[tid] = -INFINITY;
        sids[tid] = 0xFFFFFFFFu;
    }
    __syncthreads();

    for (uint32_t s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            float bv = svals[tid + s];
            uint32_t bi = sids[tid + s];
            float av = svals[tid];
            uint32_t ai = sids[tid];
            if (bi != 0xFFFFFFFFu && (ai == 0xFFFFFFFFu || bv > av || (bv == av && bi < ai))) {
                svals[tid] = bv;
                sids[tid] = bi;
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        out_ids[m] = (sids[0] == 0xFFFFFFFFu) ? 0u : sids[0];
    }
}

extern "C" __global__ void quantize_bf16_to_q8_0(
    const uint16_t *src,
    uint8_t *dst,
    uint32_t n_rows,
    uint32_t n_in
) {
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t nb = n_in >> 5;
    uint64_t total_blocks = (uint64_t)n_rows * nb;
    uint64_t blk_idx = (uint64_t)blockIdx.x * 4ull + wid;
    if (blk_idx >= total_blocks) {
        return;
    }
    uint64_t in_off = blk_idx * 32ull + lane;
    float v = bf16_to_f32(src[in_off]);
    float amax = fabsf(v);
    amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));

    float d = amax / 127.0f;
    float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int32_t qi = __float2int_rn(v * inv_d);
    if (qi > 127) { qi = 127; }
    if (qi < -127) { qi = -127; }
    uint8_t *bp = dst + blk_idx * 34ull;
    if (lane == 0u) {
        __half dh = __float2half(d);
        memcpy(bp, &dh, 2);
    }
    bp[2u + lane] = (uint8_t)(int8_t)qi;
}

extern "C" __global__ void dspark_ctx_mix_norm(
    const float *taps_buf,
    uint32_t tap_stride_tokens,
    uint32_t tap_ring_offset,
    uint32_t tap_ring_cap,
    const float *mix_w,
    const float *norm_w,
    uint32_t pos0,
    uint32_t m_tokens,
    uint32_t d_model,
    float eps,
    float *out_f32,
    __fp16 *out_f16,
    uint32_t out_ring_cap
) {
    __shared__ float smem[8];
    uint32_t t = blockIdx.x;
    if (t >= m_tokens) {
        return;
    }
    uint32_t tid = threadIdx.x;
    uint32_t n4 = d_model >> 2;
    float m0 = mix_w[0];
    float m1 = mix_w[1];
    float m2 = mix_w[2];
    float m3 = mix_w[3];

    uint32_t src_slot = (tap_ring_cap > 0u) ? ((tap_ring_offset + t) % tap_ring_cap) : t;
    uint64_t plane_elems = (uint64_t)tap_stride_tokens * d_model;
    const float4 *t0 = (const float4 *)(taps_buf + (uint64_t)src_slot * d_model);
    const float4 *t1 = (const float4 *)(taps_buf + plane_elems + (uint64_t)src_slot * d_model);
    const float4 *t2 = (const float4 *)(taps_buf + 2ull * plane_elems + (uint64_t)src_slot * d_model);
    const float4 *t3 = (const float4 *)(taps_buf + 3ull * plane_elems + (uint64_t)src_slot * d_model);

    float sum_sq = 0.0f;
    float4 acc_r[3];
    #pragma unroll
    for (uint32_t k = 0u; k < 3u; k++) {
        uint32_t i = tid + k * 256u;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (i < n4) {
            float4 a0 = t0[i];
            float4 a1 = t1[i];
            float4 a2 = t2[i];
            float4 a3 = t3[i];
            v.x = fmaf(m0, a0.x, fmaf(m1, a1.x, fmaf(m2, a2.x, m3 * a3.x)));
            v.y = fmaf(m0, a0.y, fmaf(m1, a1.y, fmaf(m2, a2.y, m3 * a3.y)));
            v.z = fmaf(m0, a0.z, fmaf(m1, a1.z, fmaf(m2, a2.z, m3 * a3.z)));
            v.w = fmaf(m0, a0.w, fmaf(m1, a1.w, fmaf(m2, a2.w, m3 * a3.w)));
            sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
        }
        acc_r[k] = v;
    }
    float total_sq = block_reduce_sum_256(sum_sq, smem);
    float inv = rsqrtf(total_sq / (float)d_model + eps);
    const float4 *nw4 = (const float4 *)norm_w;
    uint32_t dst_slot = (out_ring_cap > 0u) ? ((pos0 + t) % out_ring_cap) : t;

    #pragma unroll
    for (uint32_t k = 0u; k < 3u; k++) {
        uint32_t i = tid + k * 256u;
        if (i < n4) {
            float4 v = acc_r[k];
            float4 nw = nw4[i];
            float4 r = make_float4(
                (v.x * inv) * nw.x,
                (v.y * inv) * nw.y,
                (v.z * inv) * nw.z,
                (v.w * inv) * nw.w
            );
            if (out_f32 != nullptr) {
                float4 *d4 = (float4 *)(out_f32 + (uint64_t)dst_slot * d_model);
                d4[i] = r;
            }
            if (out_f16 != nullptr) {
                store_f4_as_h4_base(out_f16 + (uint64_t)dst_slot * d_model + (i << 2), r);
            }
        }
    }
}

extern "C" __global__ void dspark_qk_norm_rope_kv_store(
    float *q_cur,
    float *k_cur,
    const float *v_cur,
    const float *q_norm_w,
    const float *k_norm_w,
    __half *k_cache,
    __half *v_cache,
    const uint32_t *draft_params,
    uint32_t pos0_arg,
    uint32_t full_pos0_arg,
    uint32_t m_tokens,
    uint32_t is_swa,
    uint32_t swa_cap,
    uint32_t n_head,
    uint32_t n_head_kv,
    uint32_t head_dim,
    float eps,
    float freq_base,
    uint32_t store_to_kv
) {
    __shared__ float smem[4];
    __shared__ float sh_head[128];

    uint32_t t = blockIdx.y;
    if (t >= m_tokens) {
        return;
    }
    uint32_t pos0 = (draft_params != nullptr) ? draft_params[1] : pos0_arg;
    uint32_t full_pos0 = (draft_params != nullptr) ? draft_params[2] : full_pos0_arg;
    uint32_t bid = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t pos = pos0 + t;
    uint32_t half_dim = head_dim >> 1;

    uint32_t q_blocks = (q_cur != nullptr) ? n_head : 0u;
    if (bid < q_blocks) {
        uint64_t base = (uint64_t)t * n_head * head_dim + (uint64_t)bid * head_dim;
        float val = (tid < head_dim) ? q_cur[base + tid] : 0.0f;
        float tsq = block_reduce_sum_128(val * val, smem);
        float inv = rsqrtf(tsq / (float)head_dim + eps);
        if (tid < head_dim) {
            sh_head[tid] = (val * inv) * q_norm_w[tid];
        }
        __syncthreads();
        if (tid < half_dim) {
            float exponent = -2.0f * (float)tid / (float)head_dim;
            float angle = (float)pos * powf(freq_base, exponent);
            float cs, sn;
            sincosf(angle, &sn, &cs);
            float x0 = sh_head[tid];
            float x1 = sh_head[tid + half_dim];
            q_cur[base + tid] = x0 * cs - x1 * sn;
            q_cur[base + tid + half_dim] = x0 * sn + x1 * cs;
        }
        return;
    }
    bid -= q_blocks;

    if (bid < n_head_kv) {
        uint64_t base = (uint64_t)t * n_head_kv * head_dim + (uint64_t)bid * head_dim;
        float val = (tid < head_dim) ? k_cur[base + tid] : 0.0f;
        float tsq = block_reduce_sum_128(val * val, smem);
        float inv = rsqrtf(tsq / (float)head_dim + eps);
        if (tid < head_dim) {
            sh_head[tid] = (val * inv) * k_norm_w[tid];
        }
        __syncthreads();
        if (tid < half_dim) {
            float exponent = -2.0f * (float)tid / (float)head_dim;
            float angle = (float)pos * powf(freq_base, exponent);
            float cs, sn;
            sincosf(angle, &sn, &cs);
            float x0 = sh_head[tid];
            float x1 = sh_head[tid + half_dim];
            float y0 = x0 * cs - x1 * sn;
            float y1 = x0 * sn + x1 * cs;
            if (store_to_kv != 0u) {
                uint32_t slot = (is_swa != 0u) ? (pos % swa_cap) : (full_pos0 + t);
                uint64_t dst = ((uint64_t)slot * n_head_kv + bid) * head_dim;
                k_cache[dst + tid] = __float2half(y0);
                k_cache[dst + tid + half_dim] = __float2half(y1);
                v_cache[dst + tid] = __float2half(v_cur[base + tid]);
                v_cache[dst + tid + half_dim] = __float2half(v_cur[base + tid + half_dim]);
            } else {
                k_cur[base + tid] = y0;
                k_cur[base + tid + half_dim] = y1;
            }
        }
    }
}

extern "C" __global__ void dspark_embed_block(
    const uint8_t *target_embd_q8,
    const float *tok_norm_w,
    const float *mask_embd,
    const uint32_t *draft_params,
    uint32_t anchor_id_arg,
    uint32_t m_blk,
    uint32_t d_model,
    float eps,
    float *out
) {
    __shared__ float smem[8];
    uint32_t t = blockIdx.x;
    if (t >= m_blk) {
        return;
    }
    uint32_t anchor_id = (draft_params != nullptr) ? draft_params[0] : anchor_id_arg;
    uint32_t tid = threadIdx.x;
    float *dst = out + (uint64_t)t * d_model;
    if (t == 0u) {
        uint32_t nb = d_model >> 5;
        uint64_t row_bytes = (uint64_t)nb * 34ull;
        const uint8_t *row = target_embd_q8 + (uint64_t)anchor_id * row_bytes;
        float sum_sq = 0.0f;
        for (uint32_t i = tid; i < d_model; i += 256u) {
            uint32_t b = i >> 5;
            uint32_t j = i & 31u;
            const uint8_t *bp = row + (uint64_t)b * 34ull;
            float d = f16_bytes_to_f32(bp);
            float v = (float)(int8_t)bp[2u + j] * d;
            dst[i] = v;
            sum_sq = fmaf(v, v, sum_sq);
        }
        float total_sq = block_reduce_sum_256(sum_sq, smem);
        float inv = rsqrtf(total_sq / (float)d_model + eps);
        for (uint32_t i = tid; i < d_model; i += 256u) {
            dst[i] = (dst[i] * inv) * tok_norm_w[i];
        }
        return;
    }
    uint32_t n4 = d_model >> 2;
    const float4 *src4 = (const float4 *)(mask_embd + (uint64_t)(t - 1u) * d_model);
    float4 *dst4 = (float4 *)dst;
    for (uint32_t i = tid; i < n4; i += 256u) {
        dst4[i] = src4[i];
    }
}

extern "C" __global__ __launch_bounds__(128, 2) void dspark_block_attn(
    const float *q_blk,
    const float *k_blk,
    const float *v_blk,
    const __half *k_cache,
    const __half *v_cache,
    const uint32_t *draft_params,
    uint32_t pos0_arg,
    uint32_t full_pos0_arg,
    uint32_t m_blk,
    uint32_t is_swa,
    uint32_t sliding_window,
    uint32_t swa_cap,
    uint32_t n_head,
    uint32_t n_head_kv,
    uint32_t head_dim,
    float *split_m,
    float *split_l,
    float *split_o,
    float *attn_o
) {
    __shared__ __fp16 sQ[16][136];
    __shared__ union {
        struct {
            union {
                __fp16 sK[16][136];
                __fp16 sVt[128][16];
            } kv[4];
            __fp16 sP[4][16][16];
        } run;
        struct {
            float m[4][2];
            float l[4][2];
            float o[4][2][128];
        } red;
    } smem;

    uint32_t kv_h = blockIdx.x;
    if (kv_h >= n_head_kv) {
        return;
    }
    uint32_t pos0 = (draft_params != nullptr) ? draft_params[1] : pos0_arg;
    uint32_t full_pos0 = (draft_params != nullptr) ? draft_params[2] : full_pos0_arg;
    uint32_t start_pos = (is_swa != 0u && pos0 >= sliding_window - 1u) ? (pos0 - (sliding_window - 1u)) : 0u;
    uint32_t n_cached = (is_swa != 0u) ? ((pos0 > start_pos) ? (pos0 - start_pos) : 0u) : full_pos0;
    uint32_t n_total = n_cached + m_blk;
    uint32_t max_splits = gridDim.y;
    uint32_t split_id = blockIdx.y;
    uint32_t n_splits = attn_num_splits(n_total, max_splits);
    if (split_id >= n_splits) {
        return;
    }

    uint32_t g_cnt = n_head / n_head_kv;
    uint32_t h0 = kv_h * g_cnt;
    uint32_t n_q = g_cnt * m_blk;
    uint32_t q_base = blockIdx.z * 16u;
    if (q_base >= n_q) {
        return;
    }

    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t lr = lane & 15u;
    uint32_t half_id = lane >> 4;
    uint32_t q_dim = n_head * head_dim;
    const float log2e = 1.4426950408889634f;
    float q_scale = rsqrtf((float)head_dim) * log2e;

    for (uint32_t idx = tid; idx < 16u * 32u; idx += 128u) {
        uint32_t ql = idx >> 5;
        uint32_t d4 = (idx & 31u) << 2;
        uint32_t qm = q_base + ql;
        if (qm < n_q) {
            uint32_t t = qm / g_cnt;
            uint32_t g = qm - t * g_cnt;
            float4 qv = *(const float4 *)(q_blk + (uint64_t)t * q_dim + (uint64_t)(h0 + g) * head_dim + d4);
            half2_v h0v = {(__fp16)(qv.x * q_scale), (__fp16)(qv.y * q_scale)};
            half2_v h1v = {(__fp16)(qv.z * q_scale), (__fp16)(qv.w * q_scale)};
            uint2 p;
            memcpy(&p.x, &h0v, 4);
            memcpy(&p.y, &h1v, 4);
            *(uint2 *)&sQ[ql][d4] = p;
        } else {
            *(uint2 *)&sQ[ql][d4] = make_uint2(0u, 0u);
        }
    }
    lds_barrier();

    float m_row[8];
    float l_row[8];
    float8_v o_frag[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        m_row[i] = -INFINITY;
        l_row[i] = 0.0f;
    }
    #pragma unroll
    for (int dt = 0; dt < 8; dt++) {
        o_frag[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    uint32_t chunk = (n_total + n_splits - 1u) / n_splits;
    uint32_t idx_start = split_id * chunk;
    uint32_t idx_end = idx_start + chunk;
    if (idx_end > n_total) {
        idx_end = n_total;
    }

    uint64_t kv_stride = (uint64_t)n_head_kv * head_dim;
    uint64_t head_base = (uint64_t)kv_h * head_dim;

    for (uint32_t tile_base = idx_start + wid * 16u; tile_base < idx_end; tile_base += 64u) {
        uint32_t tile_len = (idx_end - tile_base < 16u) ? (idx_end - tile_base) : 16u;

        #pragma unroll 1
        for (uint32_t j = 0u; j < 16u; j++) {
            if (j < tile_len) {
                uint32_t k_idx = tile_base + j;
                if (k_idx < n_cached) {
                    uint32_t slot = (is_swa != 0u) ? ((start_pos + k_idx) % swa_cap) : k_idx;
                    uint64_t kv_base = (uint64_t)slot * kv_stride + head_base + (uint64_t)lane * 4u;
                    *(uint2 *)&smem.run.kv[wid].sK[j][lane * 4u] = *(const uint2 *)(k_cache + kv_base);
                } else {
                    uint32_t bi = k_idx - n_cached;
                    uint64_t b_base = (uint64_t)bi * kv_stride + head_base + (uint64_t)lane * 4u;
                    float4 kf = *(const float4 *)(k_blk + b_base);
                    half2_v kh0 = {(__fp16)kf.x, (__fp16)kf.y};
                    half2_v kh1 = {(__fp16)kf.z, (__fp16)kf.w};
                    uint2 kp;
                    memcpy(&kp.x, &kh0, 4);
                    memcpy(&kp.y, &kh1, 4);
                    *(uint2 *)&smem.run.kv[wid].sK[j][lane * 4u] = kp;
                }
            } else {
                *(uint2 *)&smem.run.kv[wid].sK[j][lane * 4u] = make_uint2(0u, 0u);
            }
        }
        __builtin_amdgcn_wave_barrier();

        float8_v s_frag = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (uint32_t ds = 0u; ds < 128u; ds += 16u) {
            half16_v qf = load_half16_aligned(&sQ[lr][ds]);
            half16_v kf = load_half16_aligned(&smem.run.kv[wid].sK[lr][ds]);
            s_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf, kf, s_frag);
        }

        bool valid_key = (lr < tile_len);
        #pragma unroll 1
        for (int i = 0; i < 8; i++) {
            uint32_t local_m = (uint32_t)i * 2u + half_id;
            uint32_t qm = q_base + local_m;
            bool valid = (qm < n_q) && valid_key;
            float score = valid ? s_frag[i] : -INFINITY;
            float tile_max = halfwarp_reduce_max(score);
            float m_new = fmaxf(m_row[i], tile_max);
            float alpha = (l_row[i] > 0.0f && m_new > -INFINITY) ? exp2f(m_row[i] - m_new) : 0.0f;
            float pval = (valid && m_new > -INFINITY) ? exp2f(score - m_new) : 0.0f;
            float tile_sum = halfwarp_reduce_sum(pval);
            l_row[i] = l_row[i] * alpha + tile_sum;
            m_row[i] = m_new;
            #pragma unroll
            for (int dt = 0; dt < 8; dt++) {
                o_frag[dt][i] *= alpha;
            }
            smem.run.sP[wid][local_m][lr] = (__fp16)pval;
        }
        __builtin_amdgcn_wave_barrier();

        #pragma unroll 1
        for (uint32_t j = 0u; j < 16u; j++) {
            if (j < tile_len) {
                uint32_t k_idx = tile_base + j;
                if (k_idx < n_cached) {
                    uint32_t slot = (is_swa != 0u) ? ((start_pos + k_idx) % swa_cap) : k_idx;
                    uint64_t kv_base = (uint64_t)slot * kv_stride + head_base + (uint64_t)lane * 4u;
                    const __fp16 *vp = (const __fp16 *)(v_cache + kv_base);
                    smem.run.kv[wid].sVt[lane * 4u + 0u][j] = vp[0];
                    smem.run.kv[wid].sVt[lane * 4u + 1u][j] = vp[1];
                    smem.run.kv[wid].sVt[lane * 4u + 2u][j] = vp[2];
                    smem.run.kv[wid].sVt[lane * 4u + 3u][j] = vp[3];
                } else {
                    uint32_t bi = k_idx - n_cached;
                    uint64_t b_base = (uint64_t)bi * kv_stride + head_base + (uint64_t)lane * 4u;
                    float4 vf = *(const float4 *)(v_blk + b_base);
                    smem.run.kv[wid].sVt[lane * 4u + 0u][j] = (__fp16)vf.x;
                    smem.run.kv[wid].sVt[lane * 4u + 1u][j] = (__fp16)vf.y;
                    smem.run.kv[wid].sVt[lane * 4u + 2u][j] = (__fp16)vf.z;
                    smem.run.kv[wid].sVt[lane * 4u + 3u][j] = (__fp16)vf.w;
                }
            } else {
                smem.run.kv[wid].sVt[lane * 4u + 0u][j] = (__fp16)0.0f;
                smem.run.kv[wid].sVt[lane * 4u + 1u][j] = (__fp16)0.0f;
                smem.run.kv[wid].sVt[lane * 4u + 2u][j] = (__fp16)0.0f;
                smem.run.kv[wid].sVt[lane * 4u + 3u][j] = (__fp16)0.0f;
            }
        }
        __builtin_amdgcn_wave_barrier();

        half16_v pf = load_half16_aligned(&smem.run.sP[wid][lr][0]);
        #pragma unroll
        for (int dt = 0; dt < 8; dt++) {
            half16_v vf = load_half16_aligned(&smem.run.kv[wid].sVt[(uint32_t)dt * 16u + lr][0]);
            o_frag[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pf, vf, o_frag[dt]);
        }
        __builtin_amdgcn_wave_barrier();
    }

    lds_barrier();
    uint32_t d = tid;
    #pragma unroll 1
    for (int i = 0; i < 8; i++) {
        if (lr == 0u) {
            smem.red.m[wid][half_id] = m_row[i];
            smem.red.l[wid][half_id] = l_row[i];
        }
        #pragma unroll
        for (int dt = 0; dt < 8; dt++) {
            smem.red.o[wid][half_id][(uint32_t)dt * 16u + lr] = o_frag[dt][i];
        }
        lds_barrier();
        #pragma unroll
        for (uint32_t hi = 0u; hi < 2u; hi++) {
            uint32_t ql = (uint32_t)i * 2u + hi;
            uint32_t qm = q_base + ql;
            if (qm < n_q) {
                uint32_t t = qm / g_cnt;
                uint32_t g = qm - t * g_cnt;
                uint32_t h = h0 + g;
                if (n_splits == 1u) {
                    float m_max = -INFINITY;
                    #pragma unroll
                    for (uint32_t w = 0u; w < 4u; w++) {
                        if (smem.red.l[w][hi] > 0.0f && smem.red.m[w][hi] > m_max) {
                            m_max = smem.red.m[w][hi];
                        }
                    }
                    float denom = 0.0f;
                    float acc = 0.0f;
                    #pragma unroll
                    for (uint32_t w = 0u; w < 4u; w++) {
                        if (smem.red.l[w][hi] > 0.0f) {
                            float sc = exp2f(smem.red.m[w][hi] - m_max);
                            denom += smem.red.l[w][hi] * sc;
                            acc = fmaf(smem.red.o[w][hi][d], sc, acc);
                        }
                    }
                    attn_o[(uint64_t)t * q_dim + (uint64_t)h * head_dim + d] = (denom > 0.0f) ? (acc / denom) : 0.0f;
                } else {
                    float m_s = -INFINITY;
                    #pragma unroll
                    for (uint32_t w = 0u; w < 4u; w++) {
                        if (smem.red.l[w][hi] > 0.0f && smem.red.m[w][hi] > m_s) {
                            m_s = smem.red.m[w][hi];
                        }
                    }
                    float l_s = 0.0f;
                    float acc_s = 0.0f;
                    #pragma unroll
                    for (uint32_t w = 0u; w < 4u; w++) {
                        if (smem.red.l[w][hi] > 0.0f) {
                            float sc = exp2f(smem.red.m[w][hi] - m_s);
                            l_s += smem.red.l[w][hi] * sc;
                            acc_s = fmaf(smem.red.o[w][hi][d], sc, acc_s);
                        }
                    }
                    uint32_t s_slot = (t * n_head + h) * max_splits + split_id;
                    if (d == 0u) {
                        split_m[s_slot] = m_s;
                        split_l[s_slot] = l_s;
                    }
                    split_o[(uint64_t)s_slot * head_dim + d] = acc_s;
                }
            }
        }
        lds_barrier();
    }
}

extern "C" __global__ void dspark_block_attn_combine(
    const uint32_t *draft_params,
    uint32_t pos0_arg,
    uint32_t full_pos0_arg,
    uint32_t m_blk,
    uint32_t is_swa,
    uint32_t sliding_window,
    uint32_t max_splits,
    uint32_t n_head,
    uint32_t head_dim,
    const float *split_m,
    const float *split_l,
    const float *split_o,
    float *attn_o
) {
    uint32_t pos0 = (draft_params != nullptr) ? draft_params[1] : pos0_arg;
    uint32_t full_pos0 = (draft_params != nullptr) ? draft_params[2] : full_pos0_arg;
    uint32_t start_pos = (is_swa != 0u && pos0 >= sliding_window - 1u) ? (pos0 - (sliding_window - 1u)) : 0u;
    uint32_t n_cached = (is_swa != 0u) ? ((pos0 > start_pos) ? (pos0 - start_pos) : 0u) : full_pos0;
    uint32_t n_total = n_cached + m_blk;
    uint32_t n_splits = attn_num_splits(n_total, max_splits);
    if (n_splits <= 1u) {
        return;
    }
    uint32_t h = blockIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t d = threadIdx.x;
    if (h >= n_head || t >= m_blk || d >= head_dim) {
        return;
    }
    uint32_t base = (t * n_head + h) * max_splits;
    float m_max = -INFINITY;
    for (uint32_t s = 0u; s < n_splits; s++) {
        float ls = split_l[base + s];
        float ms = split_m[base + s];
        if (ls > 0.0f && ms > m_max) {
            m_max = ms;
        }
    }
    float denom = 0.0f;
    float acc = 0.0f;
    for (uint32_t s = 0u; s < n_splits; s++) {
        float ls = split_l[base + s];
        if (ls > 0.0f) {
            float sc = exp2f(split_m[base + s] - m_max);
            denom += ls * sc;
            acc = fmaf(split_o[(uint64_t)(base + s) * head_dim + d], sc, acc);
        }
    }
    attn_o[(uint64_t)t * n_head * head_dim + h * head_dim + d] = (denom > 0.0f) ? (acc / denom) : 0.0f;
}

extern "C" __global__ void dspark_add_residual_rmsnorm(
    float *x,
    const float *delta,
    const float *norm_w,
    uint32_t m_blk,
    uint32_t d_model,
    float eps,
    float *norm_out
) {
    __shared__ float smem[8];
    uint32_t t = blockIdx.x;
    if (t >= m_blk) {
        return;
    }
    uint32_t tid = threadIdx.x;
    uint32_t n4 = d_model >> 2;
    float4 *x4 = (float4 *)(x + (uint64_t)t * d_model);
    const float4 *d4 = (delta != nullptr) ? (const float4 *)(delta + (uint64_t)t * d_model) : nullptr;
    float sum_sq = 0.0f;
    for (uint32_t i = tid; i < n4; i += 256u) {
        float4 v = x4[i];
        if (d4 != nullptr) {
            float4 dv = d4[i];
            v.x += dv.x; v.y += dv.y; v.z += dv.z; v.w += dv.w;
            x4[i] = v;
        }
        sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
    }
    if (norm_w == nullptr || norm_out == nullptr) {
        return;
    }
    float total_sq = block_reduce_sum_256(sum_sq, smem);
    float inv = rsqrtf(total_sq / (float)d_model + eps);
    const float4 *nw4 = (const float4 *)norm_w;
    float4 *o4 = (float4 *)(norm_out + (uint64_t)t * d_model);
    for (uint32_t i = tid; i < n4; i += 256u) {
        float4 v = x4[i];
        float4 nw = nw4[i];
        o4[i] = make_float4((v.x * inv) * nw.x, (v.y * inv) * nw.y, (v.z * inv) * nw.z, (v.w * inv) * nw.w);
    }
}

extern "C" __global__ void dspark_swiglu_mul(
    const float *gate,
    const float *up,
    uint32_t n,
    float *out
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float g = gate[idx];
        out[idx] = (g * sigmoid_f32(g)) * up[idx];
    }
}

extern "C" __global__ void dspark_markov_rnn_step(
    const uint16_t *markov_w1_bf16,
    const uint16_t *joint_w_bf16,
    const float *joint_b,
    const float *hidden_i,
    const float *f_rnn_base,
    const uint32_t *draft_params,
    const uint32_t *prev_tok_ptr,
    const float *state_in,
    float *state_out,
    float *markov_out,
    uint32_t d_model,
    uint32_t rank
) {
    __shared__ float s_w1[256];
    __shared__ float s_st[256];

    const float *f_rnn = (draft_params != nullptr) ? (f_rnn_base + (uint64_t)draft_params[3] * d_model) : f_rnn_base;
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t r = blockIdx.x * 4u + wid;

    uint32_t prev_tok = *prev_tok_ptr;
    const uint16_t *w1_row = markov_w1_bf16 + (uint64_t)prev_tok * rank;
    for (uint32_t i = tid; i < rank; i += 128u) {
        s_w1[i] = bf16_to_f32(w1_row[i]);
        s_st[i] = state_in[i];
    }
    __syncthreads();

    if (r >= rank) {
        return;
    }

    uint32_t n_joint = 2u * rank + 2u * d_model;
    const uint16_t *w_g = joint_w_bf16 + (uint64_t)r * n_joint;
    const uint16_t *w_c = joint_w_bf16 + (uint64_t)(r + rank) * n_joint;
    const uint16_t *w_m = joint_w_bf16 + (uint64_t)(r + 2u * rank) * n_joint;

    float ag = 0.0f;
    float ac = 0.0f;
    float am = 0.0f;

    uint32_t r8 = rank >> 3;
    for (uint32_t i = lane; i < r8; i += 32u) {
        uint32_t base = i << 3;
        uint4 g0 = *(const uint4 *)(w_g + base);
        uint4 c0 = *(const uint4 *)(w_c + base);
        uint4 m0 = *(const uint4 *)(w_m + base);
        float4 sv0 = *(const float4 *)(s_st + base);
        float4 sv1 = *(const float4 *)(s_st + base + 4u);
        ag = fmaf(bf16_to_f32((uint16_t)(g0.x & 0xFFFFu)), sv0.x, ag);
        ag = fmaf(bf16_to_f32((uint16_t)(g0.x >> 16)), sv0.y, ag);
        ag = fmaf(bf16_to_f32((uint16_t)(g0.y & 0xFFFFu)), sv0.z, ag);
        ag = fmaf(bf16_to_f32((uint16_t)(g0.y >> 16)), sv0.w, ag);
        ag = fmaf(bf16_to_f32((uint16_t)(g0.z & 0xFFFFu)), sv1.x, ag);
        ag = fmaf(bf16_to_f32((uint16_t)(g0.z >> 16)), sv1.y, ag);
        ag = fmaf(bf16_to_f32((uint16_t)(g0.w & 0xFFFFu)), sv1.z, ag);
        ag = fmaf(bf16_to_f32((uint16_t)(g0.w >> 16)), sv1.w, ag);

        ac = fmaf(bf16_to_f32((uint16_t)(c0.x & 0xFFFFu)), sv0.x, ac);
        ac = fmaf(bf16_to_f32((uint16_t)(c0.x >> 16)), sv0.y, ac);
        ac = fmaf(bf16_to_f32((uint16_t)(c0.y & 0xFFFFu)), sv0.z, ac);
        ac = fmaf(bf16_to_f32((uint16_t)(c0.y >> 16)), sv0.w, ac);
        ac = fmaf(bf16_to_f32((uint16_t)(c0.z & 0xFFFFu)), sv1.x, ac);
        ac = fmaf(bf16_to_f32((uint16_t)(c0.z >> 16)), sv1.y, ac);
        ac = fmaf(bf16_to_f32((uint16_t)(c0.w & 0xFFFFu)), sv1.z, ac);
        ac = fmaf(bf16_to_f32((uint16_t)(c0.w >> 16)), sv1.w, ac);

        am = fmaf(bf16_to_f32((uint16_t)(m0.x & 0xFFFFu)), sv0.x, am);
        am = fmaf(bf16_to_f32((uint16_t)(m0.x >> 16)), sv0.y, am);
        am = fmaf(bf16_to_f32((uint16_t)(m0.y & 0xFFFFu)), sv0.z, am);
        am = fmaf(bf16_to_f32((uint16_t)(m0.y >> 16)), sv0.w, am);
        am = fmaf(bf16_to_f32((uint16_t)(m0.z & 0xFFFFu)), sv1.x, am);
        am = fmaf(bf16_to_f32((uint16_t)(m0.z >> 16)), sv1.y, am);
        am = fmaf(bf16_to_f32((uint16_t)(m0.w & 0xFFFFu)), sv1.z, am);
        am = fmaf(bf16_to_f32((uint16_t)(m0.w >> 16)), sv1.w, am);

        uint32_t off1 = rank + base;
        uint4 g1 = *(const uint4 *)(w_g + off1);
        uint4 c1 = *(const uint4 *)(w_c + off1);
        uint4 m1 = *(const uint4 *)(w_m + off1);
        float4 wv0 = *(const float4 *)(s_w1 + base);
        float4 wv1 = *(const float4 *)(s_w1 + base + 4u);
        ag = fmaf(bf16_to_f32((uint16_t)(g1.x & 0xFFFFu)), wv0.x, ag);
        ag = fmaf(bf16_to_f32((uint16_t)(g1.x >> 16)), wv0.y, ag);
        ag = fmaf(bf16_to_f32((uint16_t)(g1.y & 0xFFFFu)), wv0.z, ag);
        ag = fmaf(bf16_to_f32((uint16_t)(g1.y >> 16)), wv0.w, ag);
        ag = fmaf(bf16_to_f32((uint16_t)(g1.z & 0xFFFFu)), wv1.x, ag);
        ag = fmaf(bf16_to_f32((uint16_t)(g1.z >> 16)), wv1.y, ag);
        ag = fmaf(bf16_to_f32((uint16_t)(g1.w & 0xFFFFu)), wv1.z, ag);
        ag = fmaf(bf16_to_f32((uint16_t)(g1.w >> 16)), wv1.w, ag);

        ac = fmaf(bf16_to_f32((uint16_t)(c1.x & 0xFFFFu)), wv0.x, ac);
        ac = fmaf(bf16_to_f32((uint16_t)(c1.x >> 16)), wv0.y, ac);
        ac = fmaf(bf16_to_f32((uint16_t)(c1.y & 0xFFFFu)), wv0.z, ac);
        ac = fmaf(bf16_to_f32((uint16_t)(c1.y >> 16)), wv0.w, ac);
        ac = fmaf(bf16_to_f32((uint16_t)(c1.z & 0xFFFFu)), wv1.x, ac);
        ac = fmaf(bf16_to_f32((uint16_t)(c1.z >> 16)), wv1.y, ac);
        ac = fmaf(bf16_to_f32((uint16_t)(c1.w & 0xFFFFu)), wv1.z, ac);
        ac = fmaf(bf16_to_f32((uint16_t)(c1.w >> 16)), wv1.w, ac);

        am = fmaf(bf16_to_f32((uint16_t)(m1.x & 0xFFFFu)), wv0.x, am);
        am = fmaf(bf16_to_f32((uint16_t)(m1.x >> 16)), wv0.y, am);
        am = fmaf(bf16_to_f32((uint16_t)(m1.y & 0xFFFFu)), wv0.z, am);
        am = fmaf(bf16_to_f32((uint16_t)(m1.y >> 16)), wv0.w, am);
        am = fmaf(bf16_to_f32((uint16_t)(m1.z & 0xFFFFu)), wv1.x, am);
        am = fmaf(bf16_to_f32((uint16_t)(m1.z >> 16)), wv1.y, am);
        am = fmaf(bf16_to_f32((uint16_t)(m1.w & 0xFFFFu)), wv1.z, am);
        am = fmaf(bf16_to_f32((uint16_t)(m1.w >> 16)), wv1.w, am);
    }

    uint32_t d8 = d_model >> 3;
    uint32_t off_h = 2u * rank;
    uint32_t off_f = 2u * rank + d_model;
    const float4 *h4 = (const float4 *)hidden_i;
    const float4 *f4 = (const float4 *)f_rnn;
    for (uint32_t i = lane; i < d8; i += 32u) {
        uint32_t base = i << 3;
        float4 hv0 = h4[i * 2u];
        float4 hv1 = h4[i * 2u + 1u];
        uint4 gh = *(const uint4 *)(w_g + off_h + base);
        uint4 ch = *(const uint4 *)(w_c + off_h + base);
        uint4 mh = *(const uint4 *)(w_m + off_h + base);

        ag = fmaf(bf16_to_f32((uint16_t)(gh.x & 0xFFFFu)), hv0.x, ag);
        ag = fmaf(bf16_to_f32((uint16_t)(gh.x >> 16)), hv0.y, ag);
        ag = fmaf(bf16_to_f32((uint16_t)(gh.y & 0xFFFFu)), hv0.z, ag);
        ag = fmaf(bf16_to_f32((uint16_t)(gh.y >> 16)), hv0.w, ag);
        ag = fmaf(bf16_to_f32((uint16_t)(gh.z & 0xFFFFu)), hv1.x, ag);
        ag = fmaf(bf16_to_f32((uint16_t)(gh.z >> 16)), hv1.y, ag);
        ag = fmaf(bf16_to_f32((uint16_t)(gh.w & 0xFFFFu)), hv1.z, ag);
        ag = fmaf(bf16_to_f32((uint16_t)(gh.w >> 16)), hv1.w, ag);

        ac = fmaf(bf16_to_f32((uint16_t)(ch.x & 0xFFFFu)), hv0.x, ac);
        ac = fmaf(bf16_to_f32((uint16_t)(ch.x >> 16)), hv0.y, ac);
        ac = fmaf(bf16_to_f32((uint16_t)(ch.y & 0xFFFFu)), hv0.z, ac);
        ac = fmaf(bf16_to_f32((uint16_t)(ch.y >> 16)), hv0.w, ac);
        ac = fmaf(bf16_to_f32((uint16_t)(ch.z & 0xFFFFu)), hv1.x, ac);
        ac = fmaf(bf16_to_f32((uint16_t)(ch.z >> 16)), hv1.y, ac);
        ac = fmaf(bf16_to_f32((uint16_t)(ch.w & 0xFFFFu)), hv1.z, ac);
        ac = fmaf(bf16_to_f32((uint16_t)(ch.w >> 16)), hv1.w, ac);

        am = fmaf(bf16_to_f32((uint16_t)(mh.x & 0xFFFFu)), hv0.x, am);
        am = fmaf(bf16_to_f32((uint16_t)(mh.x >> 16)), hv0.y, am);
        am = fmaf(bf16_to_f32((uint16_t)(mh.y & 0xFFFFu)), hv0.z, am);
        am = fmaf(bf16_to_f32((uint16_t)(mh.y >> 16)), hv0.w, am);
        am = fmaf(bf16_to_f32((uint16_t)(mh.z & 0xFFFFu)), hv1.x, am);
        am = fmaf(bf16_to_f32((uint16_t)(mh.z >> 16)), hv1.y, am);
        am = fmaf(bf16_to_f32((uint16_t)(mh.w & 0xFFFFu)), hv1.z, am);
        am = fmaf(bf16_to_f32((uint16_t)(mh.w >> 16)), hv1.w, am);

        float4 fv0 = f4[i * 2u];
        float4 fv1 = f4[i * 2u + 1u];
        uint4 gf = *(const uint4 *)(w_g + off_f + base);
        uint4 cf = *(const uint4 *)(w_c + off_f + base);
        uint4 mf = *(const uint4 *)(w_m + off_f + base);

        ag = fmaf(bf16_to_f32((uint16_t)(gf.x & 0xFFFFu)), fv0.x, ag);
        ag = fmaf(bf16_to_f32((uint16_t)(gf.x >> 16)), fv0.y, ag);
        ag = fmaf(bf16_to_f32((uint16_t)(gf.y & 0xFFFFu)), fv0.z, ag);
        ag = fmaf(bf16_to_f32((uint16_t)(gf.y >> 16)), fv0.w, ag);
        ag = fmaf(bf16_to_f32((uint16_t)(gf.z & 0xFFFFu)), fv1.x, ag);
        ag = fmaf(bf16_to_f32((uint16_t)(gf.z >> 16)), fv1.y, ag);
        ag = fmaf(bf16_to_f32((uint16_t)(gf.w & 0xFFFFu)), fv1.z, ag);
        ag = fmaf(bf16_to_f32((uint16_t)(gf.w >> 16)), fv1.w, ag);

        ac = fmaf(bf16_to_f32((uint16_t)(cf.x & 0xFFFFu)), fv0.x, ac);
        ac = fmaf(bf16_to_f32((uint16_t)(cf.x >> 16)), fv0.y, ac);
        ac = fmaf(bf16_to_f32((uint16_t)(cf.y & 0xFFFFu)), fv0.z, ac);
        ac = fmaf(bf16_to_f32((uint16_t)(cf.y >> 16)), fv0.w, ac);
        ac = fmaf(bf16_to_f32((uint16_t)(cf.z & 0xFFFFu)), fv1.x, ac);
        ac = fmaf(bf16_to_f32((uint16_t)(cf.z >> 16)), fv1.y, ac);
        ac = fmaf(bf16_to_f32((uint16_t)(cf.w & 0xFFFFu)), fv1.z, ac);
        ac = fmaf(bf16_to_f32((uint16_t)(cf.w >> 16)), fv1.w, ac);

        am = fmaf(bf16_to_f32((uint16_t)(mf.x & 0xFFFFu)), fv0.x, am);
        am = fmaf(bf16_to_f32((uint16_t)(mf.x >> 16)), fv0.y, am);
        am = fmaf(bf16_to_f32((uint16_t)(mf.y & 0xFFFFu)), fv0.z, am);
        am = fmaf(bf16_to_f32((uint16_t)(mf.y >> 16)), fv0.w, am);
        am = fmaf(bf16_to_f32((uint16_t)(mf.z & 0xFFFFu)), fv1.x, am);
        am = fmaf(bf16_to_f32((uint16_t)(mf.z >> 16)), fv1.y, am);
        am = fmaf(bf16_to_f32((uint16_t)(mf.w & 0xFFFFu)), fv1.z, am);
        am = fmaf(bf16_to_f32((uint16_t)(mf.w >> 16)), fv1.w, am);
    }

    ag = warp_reduce_sum(ag);
    ac = warp_reduce_sum(ac);
    am = warp_reduce_sum(am);
    if (lane == 0u) {
        float gate = sigmoid_f32(ag + joint_b[r]);
        float cand = tanhf(ac + joint_b[r + rank]);
        float mk = tanhf(am + joint_b[r + 2u * rank]);
        state_out[r] = cand + gate * (s_st[r] - cand);
        markov_out[r] = mk;
    }
}

extern "C" __global__ void dspark_markov_bias_argmax_q8_0_stage1(
    const uint8_t *w2_q8,
    const float *w2_bias,
    const float *base_logits,
    const float *markov,
    uint32_t rank,
    uint32_t n_vocab,
    float *block_vals,
    uint32_t *block_ids
) {
    __shared__ float sm[256];
    __shared__ float wvals[4];
    __shared__ uint32_t wids[4];

    uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < rank; i += 128u) {
        sm[i] = markov[i];
    }
    __syncthreads();

    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t nb = rank >> 5;
    uint64_t row_bytes = (uint64_t)nb * 34ull;
    uint32_t g = lane >> 2;
    uint32_t t = lane & 3u;
    const float4 *m4 = (const float4 *)sm;

    float best_v = -INFINITY;
    uint32_t best_id = 0xFFFFFFFFu;
    uint32_t step = gridDim.x * 8u;

    for (uint32_t r0 = (blockIdx.x * 4u + wid) * 2u; r0 < n_vocab; r0 += step) {
        uint32_t r1 = r0 + 1u;
        bool has_r1 = r1 < n_vocab;
        const uint8_t *w0 = w2_q8 + (uint64_t)r0 * row_bytes;
        const uint8_t *w1 = has_r1 ? (w0 + row_bytes) : w0;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint32_t b = g; b < nb; b += 8u) {
            uint32_t xbase = (b << 3) + (t << 1);
            float4 xv0 = m4[xbase];
            float4 xv1 = m4[xbase + 1u];
            acc0 += q8_0_block_quarter(w0 + (uint64_t)b * 34ull, t, xv0, xv1);
            if (has_r1) {
                acc1 += q8_0_block_quarter(w1 + (uint64_t)b * 34ull, t, xv0, xv1);
            }
        }
        acc0 = warp_reduce_sum(acc0);
        if (has_r1) {
            acc1 = warp_reduce_sum(acc1);
        }
        if (lane == 0u) {
            float v0 = base_logits[r0] + acc0 + w2_bias[r0];
            if (!isnan(v0) && (best_id == 0xFFFFFFFFu || v0 > best_v || (v0 == best_v && r0 < best_id))) {
                best_v = v0;
                best_id = r0;
            }
            if (has_r1) {
                float v1 = base_logits[r1] + acc1 + w2_bias[r1];
                if (!isnan(v1) && (best_id == 0xFFFFFFFFu || v1 > best_v || (v1 == best_v && r1 < best_id))) {
                    best_v = v1;
                    best_id = r1;
                }
            }
        }
    }

    if (lane == 0u) {
        wvals[wid] = best_v;
        wids[wid] = best_id;
    }
    __syncthreads();
    if (tid == 0u) {
        float bv = wvals[0];
        uint32_t bi = wids[0];
        for (uint32_t widx = 1u; widx < 4u; widx++) {
            float ov = wvals[widx];
            uint32_t oi = wids[widx];
            if (oi != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        block_vals[blockIdx.x] = bv;
        block_ids[blockIdx.x] = bi;
    }
}

extern "C" __global__ void dspark_argmax_stage2_store(
    const float *block_vals,
    const uint32_t *block_ids,
    uint32_t n_blocks,
    uint32_t *out_slot,
    uint32_t *prev_tok_ptr
) {
    __shared__ float svals[256];
    __shared__ uint32_t sids[256];

    uint32_t tid = threadIdx.x;
    if (tid < n_blocks) {
        svals[tid] = block_vals[tid];
        sids[tid] = block_ids[tid];
    } else {
        svals[tid] = -INFINITY;
        sids[tid] = 0xFFFFFFFFu;
    }
    __syncthreads();

    for (uint32_t s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            float bv = svals[tid + s];
            uint32_t bi = sids[tid + s];
            float av = svals[tid];
            uint32_t ai = sids[tid];
            if (bi != 0xFFFFFFFFu && (ai == 0xFFFFFFFFu || bv > av || (bv == av && bi < ai))) {
                svals[tid] = bv;
                sids[tid] = bi;
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        uint32_t best = (sids[0] == 0xFFFFFFFFu) ? 0u : sids[0];
        *out_slot = best;
        *prev_tok_ptr = best;
    }
}

extern "C" __global__ void dspark_markov_bias_logits_q8_0(
    const uint8_t *w2_q8,
    const float *w2_bias,
    const float *base_logits,
    const float *markov,
    uint32_t rank,
    uint32_t n_vocab,
    float softcap,
    float *out_logits
) {
    __shared__ float sm[256];
    uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < rank; i += 128u) {
        sm[i] = markov[i];
    }
    __syncthreads();

    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t nb = rank >> 5;
    uint64_t row_bytes = (uint64_t)nb * 34ull;
    uint32_t g = lane >> 2;
    uint32_t t = lane & 3u;
    const float4 *m4 = (const float4 *)sm;
    float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    uint32_t step = gridDim.x * 8u;

    for (uint32_t r0 = (blockIdx.x * 4u + wid) * 2u; r0 < n_vocab; r0 += step) {
        uint32_t r1 = r0 + 1u;
        bool has_r1 = r1 < n_vocab;
        const uint8_t *w0 = w2_q8 + (uint64_t)r0 * row_bytes;
        const uint8_t *w1 = has_r1 ? (w0 + row_bytes) : w0;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint32_t b = g; b < nb; b += 8u) {
            uint32_t xbase = (b << 3) + (t << 1);
            float4 xv0 = m4[xbase];
            float4 xv1 = m4[xbase + 1u];
            acc0 += q8_0_block_quarter(w0 + (uint64_t)b * 34ull, t, xv0, xv1);
            if (has_r1) {
                acc1 += q8_0_block_quarter(w1 + (uint64_t)b * 34ull, t, xv0, xv1);
            }
        }
        acc0 = warp_reduce_sum(acc0);
        if (has_r1) {
            acc1 = warp_reduce_sum(acc1);
        }
        if (lane == 0u) {
            float v0 = base_logits[r0] + acc0 + w2_bias[r0];
            if (softcap > 0.0f) { v0 = softcap * tanhf(v0 * inv_cap); }
            out_logits[r0] = v0;
            if (has_r1) {
                float v1 = base_logits[r1] + acc1 + w2_bias[r1];
                if (softcap > 0.0f) { v1 = softcap * tanhf(v1 * inv_cap); }
                out_logits[r1] = v1;
            }
        }
    }
}

extern "C" __global__ void dspark_top64_stage1(
    const float *logits,
    uint32_t n_vocab,
    float *part_vals,
    uint32_t *part_ids
) {
    __shared__ float sv[3200];
    __shared__ float rval[128];
    __shared__ uint32_t ridx[128];

    uint32_t chunk = (n_vocab + gridDim.x - 1u) / gridDim.x;
    uint32_t start = blockIdx.x * chunk;
    uint32_t end = (start + chunk < n_vocab) ? (start + chunk) : n_vocab;
    uint32_t len = (start < end) ? (end - start) : 0u;
    uint32_t tid = threadIdx.x;

    for (uint32_t i = tid; i < len; i += 128u) {
        float v = logits[start + i];
        sv[i] = isnan(v) ? -INFINITY : v;
    }
    __syncthreads();

    uint32_t out_base = blockIdx.x * 64u;
    for (uint32_t k = 0u; k < 64u; k++) {
        float bv = -INFINITY;
        uint32_t bi = 0xFFFFFFFFu;
        for (uint32_t i = tid; i < len; i += 128u) {
            float v = sv[i];
            if (v > bv || (v == bv && i < bi)) {
                bv = v;
                bi = i;
            }
        }
        rval[tid] = bv;
        ridx[tid] = bi;
        __syncthreads();

        for (uint32_t s = 64u; s > 0u; s >>= 1) {
            if (tid < s) {
                float ov = rval[tid + s];
                uint32_t oi = ridx[tid + s];
                float av = rval[tid];
                uint32_t ai = ridx[tid];
                if (oi != 0xFFFFFFFFu && (ai == 0xFFFFFFFFu || ov > av || (ov == av && oi < ai))) {
                    rval[tid] = ov;
                    ridx[tid] = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0u) {
            uint32_t local_i = ridx[0];
            if (local_i != 0xFFFFFFFFu) {
                part_vals[out_base + k] = rval[0];
                part_ids[out_base + k] = start + local_i;
                sv[local_i] = -INFINITY;
            } else {
                part_vals[out_base + k] = -INFINITY;
                part_ids[out_base + k] = 0xFFFFFFFFu;
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void dspark_top64_sample_stage2(
    const float *part_vals,
    const uint32_t *part_ids,
    uint32_t total_cands,
    const uint32_t *draft_params,
    uint32_t step_idx,
    float inv_temp_arg,
    float uniform_u_arg,
    uint32_t *out_tok,
    uint32_t *prev_tok_ptr,
    uint32_t *out_cand_ids,
    float *out_cand_probs
) {
    __shared__ float sv[4096];
    __shared__ uint32_t si[4096];
    __shared__ float rval[256];
    __shared__ uint32_t rpos[256];
    __shared__ float top_v[64];
    __shared__ uint32_t top_i[64];

    float inv_temp = (draft_params != nullptr) ? __uint_as_float(draft_params[4]) : inv_temp_arg;
    float uniform_u = (draft_params != nullptr) ? __uint_as_float(draft_params[5u + step_idx]) : uniform_u_arg;
    uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < total_cands; i += 256u) {
        sv[i] = part_vals[i];
        si[i] = part_ids[i];
    }
    __syncthreads();

    for (uint32_t k = 0u; k < 64u; k++) {
        float bv = -INFINITY;
        uint32_t bp = 0xFFFFFFFFu;
        uint32_t bid = 0xFFFFFFFFu;
        for (uint32_t i = tid; i < total_cands; i += 256u) {
            float v = sv[i];
            uint32_t id = si[i];
            if (id != 0xFFFFFFFFu && (bp == 0xFFFFFFFFu || v > bv || (v == bv && id < bid))) {
                bv = v;
                bp = i;
                bid = id;
            }
        }
        rval[tid] = bv;
        rpos[tid] = bp;
        __syncthreads();

        for (uint32_t s = 128u; s > 0u; s >>= 1) {
            if (tid < s) {
                uint32_t op = rpos[tid + s];
                uint32_t ap = rpos[tid];
                float ov = rval[tid + s];
                float av = rval[tid];
                if (op != 0xFFFFFFFFu) {
                    if (ap == 0xFFFFFFFFu || ov > av || (ov == av && si[op] < si[ap])) {
                        rval[tid] = ov;
                        rpos[tid] = op;
                    }
                }
            }
            __syncthreads();
        }
        if (tid == 0u) {
            uint32_t best_p = rpos[0];
            if (best_p != 0xFFFFFFFFu) {
                top_v[k] = rval[0];
                top_i[k] = si[best_p];
                sv[best_p] = -INFINITY;
                si[best_p] = 0xFFFFFFFFu;
            } else {
                top_v[k] = -INFINITY;
                top_i[k] = 0u;
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        float max_v = top_v[0];
        float sum = 0.0f;
        float probs[64];
        for (uint32_t k = 0u; k < 64u; k++) {
            float e = (top_v[k] > -INFINITY) ? expf((top_v[k] - max_v) * inv_temp) : 0.0f;
            probs[k] = e;
            sum += e;
        }
        float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        float cum = 0.0f;
        uint32_t chosen = top_i[0];
        bool picked = false;
        for (uint32_t k = 0u; k < 64u; k++) {
            float p = probs[k] * inv_sum;
            out_cand_ids[k] = top_i[k];
            out_cand_probs[k] = p;
            cum += p;
            if (!picked && uniform_u < cum) {
                chosen = top_i[k];
                picked = true;
            }
        }
        *out_tok = chosen;
        *prev_tok_ptr = chosen;
    }
}

template<int M>
__device__ __forceinline__ void dspark_qkv_mb_q8_0_impl(
    const uint8_t *wq,
    const uint8_t *wk,
    const uint8_t *wv,
    const float *x,
    uint32_t n_in,
    uint32_t q_dim,
    uint32_t kv_dim,
    float *out_q,
    float *out_k,
    float *out_v
) {
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t gw = blockIdx.x * 4u + wid;
    uint32_t total_warps = gridDim.x * 4u;
    uint32_t nb = n_in >> 5;
    uint64_t row_bytes = (uint64_t)nb * 34ull;
    uint32_t g = lane >> 1;
    uint32_t h = lane & 1u;
    uint32_t total_q8 = q_dim + 2u * kv_dim;

    if constexpr (M <= 4) {
        uint32_t step = total_warps * 2u;
        for (uint32_t qr = gw * 2u; qr < total_q8; qr += step) {
            const uint8_t *w;
            float *out;
            uint32_t r0;
            uint32_t n_out;
            if (qr < q_dim) {
                w = wq; out = out_q; r0 = qr; n_out = q_dim;
            } else if (qr < q_dim + kv_dim) {
                w = wk; out = out_k; r0 = qr - q_dim; n_out = kv_dim;
            } else {
                w = wv; out = out_v; r0 = qr - q_dim - kv_dim; n_out = kv_dim;
            }
            uint32_t r1 = r0 + 1u;
            bool has_r1 = r1 < n_out;
            const uint8_t *w0 = w + (uint64_t)r0 * row_bytes;
            const uint8_t *w1 = has_r1 ? (w0 + row_bytes) : w0;
            float acc0[M];
            float acc1[M];
            #pragma unroll
            for (int m = 0; m < M; m++) {
                acc0[m] = 0.0f;
                acc1[m] = 0.0f;
            }
            for (uint32_t b = g; b < nb; b += 16u) {
                uint64_t boff = (uint64_t)b * 34ull;
                uint32_t xb = (b << 3) + (h << 2);
                q8_0_block_half_2r_mb<M>(w0 + boff, w1 + boff, has_r1, h, xb, x, n_in, acc0, acc1);
            }
            #pragma unroll
            for (int m = 0; m < M; m++) {
                float v0 = warp_reduce_sum(acc0[m]);
                float v1 = has_r1 ? warp_reduce_sum(acc1[m]) : 0.0f;
                if (lane == 0u) {
                    out[(uint64_t)m * n_out + r0] = v0;
                    if (has_r1) {
                        out[(uint64_t)m * n_out + r1] = v1;
                    }
                }
            }
        }
    } else {
        for (uint32_t qr = gw; qr < total_q8; qr += total_warps) {
            const uint8_t *w;
            float *out;
            uint32_t r0;
            uint32_t n_out;
            if (qr < q_dim) {
                w = wq; out = out_q; r0 = qr; n_out = q_dim;
            } else if (qr < q_dim + kv_dim) {
                w = wk; out = out_k; r0 = qr - q_dim; n_out = kv_dim;
            } else {
                w = wv; out = out_v; r0 = qr - q_dim - kv_dim; n_out = kv_dim;
            }
            const uint8_t *w0 = w + (uint64_t)r0 * row_bytes;
            float acc0[M];
            #pragma unroll
            for (int m = 0; m < M; m++) {
                acc0[m] = 0.0f;
            }
            for (uint32_t b = g; b < nb; b += 16u) {
                uint64_t boff = (uint64_t)b * 34ull;
                uint32_t xb = (b << 3) + (h << 2);
                q8_0_block_half_1r_mb<M>(w0 + boff, h, xb, x, n_in, acc0);
            }
            #pragma unroll
            for (int m = 0; m < M; m++) {
                float v0 = warp_reduce_sum(acc0[m]);
                if (lane == 0u) {
                    out[(uint64_t)m * n_out + r0] = v0;
                }
            }
        }
    }
}

#define DEFINE_DSPARK_QKV_MB(NAME, M_VAL) \
extern "C" __global__ void NAME( \
    const uint8_t *wq, const uint8_t *wk, const uint8_t *wv, const float *x, \
    uint32_t m_tokens, uint32_t n_in, uint32_t q_dim, uint32_t kv_dim, \
    float *out_q, float *out_k, float *out_v \
) { \
    (void)m_tokens; \
    dspark_qkv_mb_q8_0_impl<M_VAL>(wq, wk, wv, x, n_in, q_dim, kv_dim, out_q, out_k, out_v); \
}

DEFINE_DSPARK_QKV_MB(dspark_qkv_mb_q8_0_m2, 2)
DEFINE_DSPARK_QKV_MB(dspark_qkv_mb_q8_0_m3, 3)
DEFINE_DSPARK_QKV_MB(dspark_qkv_mb_q8_0_m4, 4)
DEFINE_DSPARK_QKV_MB(dspark_qkv_mb_q8_0_m5, 5)
DEFINE_DSPARK_QKV_MB(dspark_qkv_mb_q8_0_m6, 6)

template<int M>
__device__ __forceinline__ void dspark_ffn_gate_up_swiglu_mb_q8_0_impl(
    const uint8_t *w_gate,
    const uint8_t *w_up,
    const float *x,
    uint32_t n_in,
    uint32_t d_ff,
    float *out_act
) {
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t nb = n_in >> 5;
    uint64_t row_bytes = (uint64_t)nb * 34ull;
    uint32_t g = lane >> 1;
    uint32_t h = lane & 1u;
    uint32_t step = gridDim.x * 4u;

    for (uint32_t r = blockIdx.x * 4u + wid; r < d_ff; r += step) {
        const uint8_t *wg = w_gate + (uint64_t)r * row_bytes;
        const uint8_t *wu = w_up + (uint64_t)r * row_bytes;
        if constexpr (M <= 4) {
            float ag[M];
            float au[M];
            #pragma unroll
            for (int m = 0; m < M; m++) {
                ag[m] = 0.0f;
                au[m] = 0.0f;
            }
            for (uint32_t b = g; b < nb; b += 16u) {
                uint64_t boff = (uint64_t)b * 34ull;
                uint32_t xb = (b << 3) + (h << 2);
                q8_0_block_half_2r_mb<M>(wg + boff, wu + boff, true, h, xb, x, n_in, ag, au);
            }
            #pragma unroll
            for (int m = 0; m < M; m++) {
                float vg = warp_reduce_sum(ag[m]);
                float vu = warp_reduce_sum(au[m]);
                if (lane == 0u) {
                    out_act[(uint64_t)m * d_ff + r] = (vg * sigmoid_f32(vg)) * vu;
                }
            }
        } else {
            float ag[M];
            #pragma unroll
            for (int m = 0; m < M; m++) {
                ag[m] = 0.0f;
            }
            for (uint32_t b = g; b < nb; b += 16u) {
                uint64_t boff = (uint64_t)b * 34ull;
                uint32_t xb = (b << 3) + (h << 2);
                q8_0_block_half_1r_mb<M>(wg + boff, h, xb, x, n_in, ag);
            }
            float vg_arr[M];
            #pragma unroll
            for (int m = 0; m < M; m++) {
                vg_arr[m] = warp_reduce_sum(ag[m]);
                ag[m] = 0.0f;
            }
            for (uint32_t b = g; b < nb; b += 16u) {
                uint64_t boff = (uint64_t)b * 34ull;
                uint32_t xb = (b << 3) + (h << 2);
                q8_0_block_half_1r_mb<M>(wu + boff, h, xb, x, n_in, ag);
            }
            #pragma unroll
            for (int m = 0; m < M; m++) {
                float vu = warp_reduce_sum(ag[m]);
                if (lane == 0u) {
                    float vg = vg_arr[m];
                    out_act[(uint64_t)m * d_ff + r] = (vg * sigmoid_f32(vg)) * vu;
                }
            }
        }
    }
}

#define DEFINE_DSPARK_FFN_MB(NAME, M_VAL) \
extern "C" __global__ void NAME( \
    const uint8_t *w_gate, const uint8_t *w_up, const float *x, \
    uint32_t m_tokens, uint32_t n_in, uint32_t d_ff, float *out_act \
) { \
    (void)m_tokens; \
    dspark_ffn_gate_up_swiglu_mb_q8_0_impl<M_VAL>(w_gate, w_up, x, n_in, d_ff, out_act); \
}

DEFINE_DSPARK_FFN_MB(dspark_ffn_gate_up_swiglu_mb_q8_0_m2, 2)
DEFINE_DSPARK_FFN_MB(dspark_ffn_gate_up_swiglu_mb_q8_0_m3, 3)
DEFINE_DSPARK_FFN_MB(dspark_ffn_gate_up_swiglu_mb_q8_0_m4, 4)
DEFINE_DSPARK_FFN_MB(dspark_ffn_gate_up_swiglu_mb_q8_0_m5, 5)
DEFINE_DSPARK_FFN_MB(dspark_ffn_gate_up_swiglu_mb_q8_0_m6, 6)

__device__ __forceinline__ uint8_t f32_to_ue4m3(float x) {
    if (x <= 0.0f) {
        return 0u;
    }
    if (x >= 448.0f) {
        return 0x7Eu;
    }
    if (x < 0.015625f) {
        uint32_t m = (uint32_t)rintf(x * 512.0f);
        return (m > 7u) ? 8u : (uint8_t)m;
    }
    uint32_t bits = __float_as_uint(x);
    int32_t fexp = (int32_t)((bits >> 23) & 0xFFu) - 127;
    uint32_t ue_exp = (uint32_t)(fexp + 7);
    uint32_t fman = bits & 0x7FFFFFu;
    uint32_t rounded = (fman + 0x00080000u) >> 20;
    if (rounded >= 8u) {
        rounded = 0u;
        ue_exp += 1u;
    }
    uint32_t code = (ue_exp << 3) | rounded;
    if (code >= 0x7Fu) {
        code = 0x7Eu;
    }
    return (uint8_t)code;
}

__device__ __forceinline__ uint32_t quant_e2m1(float x, float *out_dq_mag) {
    uint32_t sign = (x < 0.0f) ? 8u : 0u;
    float a = fabsf(x);
    uint32_t mag;
    float dq;
    if (a < 0.25f) { mag = 0u; dq = 0.0f; }
    else if (a < 0.75f) { mag = 1u; dq = 0.5f; }
    else if (a < 1.25f) { mag = 2u; dq = 1.0f; }
    else if (a < 1.75f) { mag = 3u; dq = 1.5f; }
    else if (a < 2.5f) { mag = 4u; dq = 2.0f; }
    else if (a < 3.5f) { mag = 5u; dq = 3.0f; }
    else if (a < 5.0f) { mag = 6u; dq = 4.0f; }
    else { mag = 7u; dq = 6.0f; }
    *out_dq_mag = (sign != 0u) ? -dq : dq;
    return sign | mag;
}

__device__ __forceinline__ void quantize_nvfp4_subblock_4over6(
    float v,
    float row_scale,
    uint32_t j,
    uint8_t *dst_scale,
    uint8_t *dst_nibs
) {
    float sub_amax = halfwarp_reduce_max(fabsf(v));
    if (sub_amax <= 0.0f) {
        if (j == 0u) {
            *dst_scale = 0u;
        }
        if (j < 8u) {
            dst_nibs[j] = 0u;
        }
        return;
    }
    uint8_t raw6 = f32_to_ue4m3(sub_amax / (6.0f * row_scale));
    float dec6 = ue4m3_to_f32(raw6) * row_scale;
    float inv6 = (dec6 > 0.0f) ? (1.0f / dec6) : 0.0f;
    float dq6;
    uint32_t q6 = quant_e2m1(v * inv6, &dq6);
    float diff6 = v - dq6 * dec6;
    float err6 = halfwarp_reduce_sum(diff6 * diff6);

    uint8_t raw4 = f32_to_ue4m3(sub_amax / (4.0f * row_scale));
    float dec4 = ue4m3_to_f32(raw4) * row_scale;
    float inv4 = (dec4 > 0.0f) ? (1.0f / dec4) : 0.0f;
    float dq4;
    uint32_t q4 = quant_e2m1(v * inv4, &dq4);
    float diff4 = v - dq4 * dec4;
    float err4 = halfwarp_reduce_sum(diff4 * diff4);

    bool pick4 = (err4 < err6);
    uint8_t chosen_raw = pick4 ? raw4 : raw6;
    uint32_t chosen_q = pick4 ? q4 : q6;
    uint32_t hi_q = __shfl_xor(chosen_q, 8, 32);
    if (j == 0u) {
        *dst_scale = chosen_raw;
    }
    if (j < 8u) {
        dst_nibs[j] = (uint8_t)(chosen_q | (hi_q << 4));
    }
}

extern "C" __global__ void quantize_q8_0_to_nvfp4(
    const uint8_t *src_q8,
    uint8_t *dst_nvfp4,
    float *row_scales,
    uint32_t n_rows,
    uint32_t n_in
) {
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t r = blockIdx.x * 4u + wid;
    if (r >= n_rows) {
        return;
    }
    uint32_t nb32 = n_in >> 5;
    uint32_t nb64 = n_in >> 6;
    const uint8_t *row_q8 = src_q8 + (uint64_t)r * nb32 * 34ull;
    uint8_t *row_nv = dst_nvfp4 + (uint64_t)r * nb64 * 36ull;

    float amax = 0.0f;
    for (uint32_t b32 = 0u; b32 < nb32; b32++) {
        const uint8_t *bp = row_q8 + (uint64_t)b32 * 34ull;
        float d = f16_bytes_to_f32(bp);
        float v = (float)(int8_t)bp[2u + lane] * d;
        amax = fmaxf(amax, fabsf(v));
    }
    amax = warp_reduce_max(amax);
    float row_scale = fmaxf(amax / (4.0f * 448.0f), 1.0e-12f);
    if (lane == 0u) {
        row_scales[r] = row_scale;
    }

    uint32_t hw = lane >> 4;
    uint32_t j = lane & 15u;
    for (uint32_t b64 = 0u; b64 < nb64; b64++) {
        uint8_t *dst_b = row_nv + (uint64_t)b64 * 36ull;
        const uint8_t *bp0 = row_q8 + (uint64_t)(b64 * 2u) * 34ull;
        float d0 = f16_bytes_to_f32(bp0);
        float v0 = (float)(int8_t)bp0[2u + lane] * d0;
        quantize_nvfp4_subblock_4over6(v0, row_scale, j, dst_b + hw, dst_b + 4u + hw * 8u);

        const uint8_t *bp1 = row_q8 + (uint64_t)(b64 * 2u + 1u) * 34ull;
        float d1 = f16_bytes_to_f32(bp1);
        float v1 = (float)(int8_t)bp1[2u + lane] * d1;
        quantize_nvfp4_subblock_4over6(v1, row_scale, j, dst_b + 2u + hw, dst_b + 4u + (2u + hw) * 8u);
    }
}

extern "C" __global__ void quantize_bf16_to_nvfp4(
    const uint16_t *src_bf16,
    uint8_t *dst_nvfp4,
    float *row_scales,
    uint32_t n_rows,
    uint32_t n_in
) {
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t r = blockIdx.x * 4u + wid;
    if (r >= n_rows) {
        return;
    }
    uint32_t nb64 = n_in >> 6;
    const uint16_t *row_bf = src_bf16 + (uint64_t)r * n_in;
    uint8_t *row_nv = dst_nvfp4 + (uint64_t)r * nb64 * 36ull;

    float amax = 0.0f;
    for (uint32_t i = lane; i < n_in; i += 32u) {
        amax = fmaxf(amax, fabsf(bf16_to_f32(row_bf[i])));
    }
    amax = warp_reduce_max(amax);
    float row_scale = fmaxf(amax / (4.0f * 448.0f), 1.0e-12f);
    if (lane == 0u) {
        row_scales[r] = row_scale;
    }

    uint32_t hw = lane >> 4;
    uint32_t j = lane & 15u;
    for (uint32_t b64 = 0u; b64 < nb64; b64++) {
        uint8_t *dst_b = row_nv + (uint64_t)b64 * 36ull;
        uint32_t base = b64 << 6;
        float v0 = bf16_to_f32(row_bf[base + lane]);
        quantize_nvfp4_subblock_4over6(v0, row_scale, j, dst_b + hw, dst_b + 4u + hw * 8u);

        float v1 = bf16_to_f32(row_bf[base + 32u + lane]);
        quantize_nvfp4_subblock_4over6(v1, row_scale, j, dst_b + 2u + hw, dst_b + 4u + (2u + hw) * 8u);
    }
}

template<int M>
__device__ __forceinline__ void nvfp4_subblock_mb_1r(
    const uint8_t *bp,
    uint32_t s,
    uint32_t xbase,
    const __fp16 *x_f16,
    uint32_t n_in,
    float (&acc)[M]
) {
    float sc = ue4m3_to_f32(bp[s]);
    uint2 q;
    memcpy(&q, bp + 4u + s * 8u, 8);
    half2_v w0, w1, w2, w3, w4, w5, w6, w7;
    nvfp4_unpack_subblock_h2(q, w0, w1, w2, w3, w4, w5, w6, w7);
    #pragma unroll
    for (int m = 0; m < M; m++) {
        const half2_v *xm = (const half2_v *)(x_f16 + (uint64_t)m * n_in + xbase);
        float d = nvfp4_fdot2_8(w0, w1, w2, w3, w4, w5, w6, w7, xm);
        acc[m] = fmaf(sc, d, acc[m]);
    }
}

template<int M>
__device__ __forceinline__ void gemm_nvfp4_mb_f32_impl(
    const uint8_t *w,
    const float *row_scales,
    const __fp16 *x_f16,
    uint32_t n_in,
    uint32_t n_out,
    float *out
) {
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t nb64 = n_in >> 6;
    uint64_t row_bytes = (uint64_t)nb64 * 36ull;
    uint32_t g = lane >> 2;
    uint32_t s = lane & 3u;
    uint32_t step = gridDim.x * 4u;

    for (uint32_t r = blockIdx.x * 4u + wid; r < n_out; r += step) {
        const uint8_t *wr = w + (uint64_t)r * row_bytes;
        float acc[M];
        #pragma unroll
        for (int m = 0; m < M; m++) {
            acc[m] = 0.0f;
        }
        for (uint32_t b = g; b < nb64; b += 8u) {
            uint32_t xbase = (b << 6) + (s << 4);
            nvfp4_subblock_mb_1r<M>(wr + (uint64_t)b * 36ull, s, xbase, x_f16, n_in, acc);
        }
        float rs = row_scales[r];
        #pragma unroll
        for (int m = 0; m < M; m++) {
            float v = warp_reduce_sum(acc[m]) * rs;
            if (lane == 0u) {
                out[(uint64_t)m * n_out + r] = v;
            }
        }
    }
}

#define DEFINE_GEMM_NVFP4_MB(NAME, M_VAL) \
extern "C" __global__ void NAME(const uint8_t *w, const float *row_scales, const __fp16 *x_f16, uint32_t m_tokens, uint32_t n_in, uint32_t n_out, float *out) { \
    (void)m_tokens; \
    gemm_nvfp4_mb_f32_impl<M_VAL>(w, row_scales, x_f16, n_in, n_out, out); \
}

DEFINE_GEMM_NVFP4_MB(gemm_nvfp4_mb_f32_m1, 1)
DEFINE_GEMM_NVFP4_MB(gemm_nvfp4_mb_f32_m2, 2)
DEFINE_GEMM_NVFP4_MB(gemm_nvfp4_mb_f32_m3, 3)
DEFINE_GEMM_NVFP4_MB(gemm_nvfp4_mb_f32_m4, 4)
DEFINE_GEMM_NVFP4_MB(gemm_nvfp4_mb_f32_m5, 5)
DEFINE_GEMM_NVFP4_MB(gemm_nvfp4_mb_f32_m6, 6)

template<int M>
__device__ __forceinline__ void dspark_qkv_mb_nvfp4_impl(
    const uint8_t *wq,
    const float *sq,
    const uint8_t *wk,
    const float *sk,
    const uint8_t *wv,
    const float *sv,
    const __fp16 *x_f16,
    uint32_t n_in,
    uint32_t q_dim,
    uint32_t kv_dim,
    float *out_q,
    float *out_k,
    float *out_v
) {
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t gw = blockIdx.x * 4u + wid;
    uint32_t total_warps = gridDim.x * 4u;
    uint32_t nb64 = n_in >> 6;
    uint64_t row_bytes = (uint64_t)nb64 * 36ull;
    uint32_t g = lane >> 2;
    uint32_t s = lane & 3u;
    uint32_t total = q_dim + 2u * kv_dim;

    for (uint32_t qr = gw; qr < total; qr += total_warps) {
        const uint8_t *w;
        const float *sc_arr;
        float *out;
        uint32_t r;
        uint32_t n_out;
        if (qr < q_dim) {
            w = wq; sc_arr = sq; out = out_q; r = qr; n_out = q_dim;
        } else if (qr < q_dim + kv_dim) {
            w = wk; sc_arr = sk; out = out_k; r = qr - q_dim; n_out = kv_dim;
        } else {
            w = wv; sc_arr = sv; out = out_v; r = qr - q_dim - kv_dim; n_out = kv_dim;
        }
        const uint8_t *wr = w + (uint64_t)r * row_bytes;
        float acc[M];
        #pragma unroll
        for (int m = 0; m < M; m++) {
            acc[m] = 0.0f;
        }
        for (uint32_t b = g; b < nb64; b += 8u) {
            uint32_t xbase = (b << 6) + (s << 4);
            nvfp4_subblock_mb_1r<M>(wr + (uint64_t)b * 36ull, s, xbase, x_f16, n_in, acc);
        }
        float rs = sc_arr[r];
        #pragma unroll
        for (int m = 0; m < M; m++) {
            float v = warp_reduce_sum(acc[m]) * rs;
            if (lane == 0u) {
                out[(uint64_t)m * n_out + r] = v;
            }
        }
    }
}

#define DEFINE_DSPARK_QKV_NVFP4_MB(NAME, M_VAL) \
extern "C" __global__ void NAME( \
    const uint8_t *wq, const float *sq, const uint8_t *wk, const float *sk, const uint8_t *wv, const float *sv, \
    const __fp16 *x_f16, uint32_t m_tokens, uint32_t n_in, uint32_t q_dim, uint32_t kv_dim, \
    float *out_q, float *out_k, float *out_v \
) { \
    (void)m_tokens; \
    dspark_qkv_mb_nvfp4_impl<M_VAL>(wq, sq, wk, sk, wv, sv, x_f16, n_in, q_dim, kv_dim, out_q, out_k, out_v); \
}

DEFINE_DSPARK_QKV_NVFP4_MB(dspark_qkv_mb_nvfp4_m2, 2)
DEFINE_DSPARK_QKV_NVFP4_MB(dspark_qkv_mb_nvfp4_m3, 3)
DEFINE_DSPARK_QKV_NVFP4_MB(dspark_qkv_mb_nvfp4_m4, 4)
DEFINE_DSPARK_QKV_NVFP4_MB(dspark_qkv_mb_nvfp4_m5, 5)
DEFINE_DSPARK_QKV_NVFP4_MB(dspark_qkv_mb_nvfp4_m6, 6)

template<int M>
__device__ __forceinline__ void dspark_ffn_gate_up_swiglu_mb_nvfp4_impl(
    const uint8_t *w_gate,
    const float *s_gate,
    const uint8_t *w_up,
    const float *s_up,
    const __fp16 *x_f16,
    uint32_t n_in,
    uint32_t d_ff,
    float *out_act
) {
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t nb64 = n_in >> 6;
    uint64_t row_bytes = (uint64_t)nb64 * 36ull;
    uint32_t g = lane >> 2;
    uint32_t s = lane & 3u;
    uint32_t step = gridDim.x * 4u;

    for (uint32_t r = blockIdx.x * 4u + wid; r < d_ff; r += step) {
        const uint8_t *wg = w_gate + (uint64_t)r * row_bytes;
        const uint8_t *wu = w_up + (uint64_t)r * row_bytes;
        float ag[M];
        float au[M];
        #pragma unroll
        for (int m = 0; m < M; m++) {
            ag[m] = 0.0f;
            au[m] = 0.0f;
        }
        for (uint32_t b = g; b < nb64; b += 8u) {
            uint32_t xbase = (b << 6) + (s << 4);
            nvfp4_subblock_mb_1r<M>(wg + (uint64_t)b * 36ull, s, xbase, x_f16, n_in, ag);
            nvfp4_subblock_mb_1r<M>(wu + (uint64_t)b * 36ull, s, xbase, x_f16, n_in, au);
        }
        float rsg = s_gate[r];
        float rsu = s_up[r];
        #pragma unroll
        for (int m = 0; m < M; m++) {
            float vg = warp_reduce_sum(ag[m]) * rsg;
            float vu = warp_reduce_sum(au[m]) * rsu;
            if (lane == 0u) {
                out_act[(uint64_t)m * d_ff + r] = (vg * sigmoid_f32(vg)) * vu;
            }
        }
    }
}

#define DEFINE_DSPARK_FFN_NVFP4_MB(NAME, M_VAL) \
extern "C" __global__ void NAME( \
    const uint8_t *w_gate, const float *s_gate, const uint8_t *w_up, const float *s_up, \
    const __fp16 *x_f16, uint32_t m_tokens, uint32_t n_in, uint32_t d_ff, float *out_act \
) { \
    (void)m_tokens; \
    dspark_ffn_gate_up_swiglu_mb_nvfp4_impl<M_VAL>(w_gate, s_gate, w_up, s_up, x_f16, n_in, d_ff, out_act); \
}

DEFINE_DSPARK_FFN_NVFP4_MB(dspark_ffn_gate_up_swiglu_mb_nvfp4_m2, 2)
DEFINE_DSPARK_FFN_NVFP4_MB(dspark_ffn_gate_up_swiglu_mb_nvfp4_m3, 3)
DEFINE_DSPARK_FFN_NVFP4_MB(dspark_ffn_gate_up_swiglu_mb_nvfp4_m4, 4)
DEFINE_DSPARK_FFN_NVFP4_MB(dspark_ffn_gate_up_swiglu_mb_nvfp4_m5, 5)
DEFINE_DSPARK_FFN_NVFP4_MB(dspark_ffn_gate_up_swiglu_mb_nvfp4_m6, 6)

extern "C" __global__ void dspark_markov_bias_argmax_nvfp4_stage1(
    const uint8_t *w2_nvfp4,
    const float *w2_scales,
    const float *w2_bias,
    const float *base_logits,
    const float *markov,
    uint32_t rank,
    uint32_t n_vocab,
    float *block_vals,
    uint32_t *block_ids
) {
    __shared__ __fp16 sm[256];
    __shared__ float hvals[8];
    __shared__ uint32_t hids[8];

    uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < rank; i += 128u) {
        sm[i] = (__fp16)markov[i];
    }
    __syncthreads();

    uint32_t hw_id = tid >> 4;
    uint32_t lane16 = tid & 15u;
    uint32_t nb64 = rank >> 6;
    uint32_t n_sub = rank >> 4;
    uint64_t row_bytes = (uint64_t)nb64 * 36ull;
    uint32_t step = gridDim.x * 8u;

    float best_v = -INFINITY;
    uint32_t best_id = 0xFFFFFFFFu;

    for (uint32_t r = blockIdx.x * 8u + hw_id; r < n_vocab; r += step) {
        const uint8_t *wr = w2_nvfp4 + (uint64_t)r * row_bytes;
        float acc = 0.0f;
        for (uint32_t sub = lane16; sub < n_sub; sub += 16u) {
            uint32_t b = sub >> 2;
            uint32_t s = sub & 3u;
            const uint8_t *bp = wr + (uint64_t)b * 36ull;
            float sc = ue4m3_to_f32(bp[s]);
            uint2 q;
            memcpy(&q, bp + 4u + s * 8u, 8);
            half2_v w0, w1, w2, w3, w4, w5, w6, w7;
            nvfp4_unpack_subblock_h2(q, w0, w1, w2, w3, w4, w5, w6, w7);
            const half2_v *xm = (const half2_v *)(sm + (sub << 4));
            acc = fmaf(sc, nvfp4_fdot2_8(w0, w1, w2, w3, w4, w5, w6, w7, xm), acc);
        }
        acc = halfwarp_reduce_sum(acc);
        if (lane16 == 0u) {
            float v = base_logits[r] + acc * w2_scales[r] + w2_bias[r];
            if (!isnan(v) && (best_id == 0xFFFFFFFFu || v > best_v || (v == best_v && r < best_id))) {
                best_v = v;
                best_id = r;
            }
        }
    }

    if (lane16 == 0u) {
        hvals[hw_id] = best_v;
        hids[hw_id] = best_id;
    }
    __syncthreads();
    if (tid == 0u) {
        float bv = hvals[0];
        uint32_t bi = hids[0];
        for (uint32_t k = 1u; k < 8u; k++) {
            float ov = hvals[k];
            uint32_t oi = hids[k];
            if (oi != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        block_vals[blockIdx.x] = bv;
        block_ids[blockIdx.x] = bi;
    }
}

extern "C" __global__ void dspark_markov_bias_logits_nvfp4(
    const uint8_t *w2_nvfp4,
    const float *w2_scales,
    const float *w2_bias,
    const float *base_logits,
    const float *markov,
    uint32_t rank,
    uint32_t n_vocab,
    float softcap,
    float *out_logits
) {
    __shared__ __fp16 sm[256];
    uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < rank; i += 128u) {
        sm[i] = (__fp16)markov[i];
    }
    __syncthreads();

    uint32_t hw_id = tid >> 4;
    uint32_t lane16 = tid & 15u;
    uint32_t nb64 = rank >> 6;
    uint32_t n_sub = rank >> 4;
    uint64_t row_bytes = (uint64_t)nb64 * 36ull;
    float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    uint32_t step = gridDim.x * 8u;

    for (uint32_t r = blockIdx.x * 8u + hw_id; r < n_vocab; r += step) {
        const uint8_t *wr = w2_nvfp4 + (uint64_t)r * row_bytes;
        float acc = 0.0f;
        for (uint32_t sub = lane16; sub < n_sub; sub += 16u) {
            uint32_t b = sub >> 2;
            uint32_t s = sub & 3u;
            const uint8_t *bp = wr + (uint64_t)b * 36ull;
            float sc = ue4m3_to_f32(bp[s]);
            uint2 q;
            memcpy(&q, bp + 4u + s * 8u, 8);
            half2_v w0, w1, w2, w3, w4, w5, w6, w7;
            nvfp4_unpack_subblock_h2(q, w0, w1, w2, w3, w4, w5, w6, w7);
            const half2_v *xm = (const half2_v *)(sm + (sub << 4));
            acc = fmaf(sc, nvfp4_fdot2_8(w0, w1, w2, w3, w4, w5, w6, w7, xm), acc);
        }
        acc = halfwarp_reduce_sum(acc);
        if (lane16 == 0u) {
            float v = base_logits[r] + acc * w2_scales[r] + w2_bias[r];
            if (softcap > 0.0f) {
                v = softcap * tanhf(v * inv_cap);
            }
            out_logits[r] = v;
        }
    }
}

extern "C" __global__ void f32_to_bf16_vec(const float *src, uint16_t *dst, uint32_t n) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    uint32_t u = __float_as_uint(src[idx]);
    uint32_t rb = 0x7FFFu + ((u >> 16) & 1u);
    dst[idx] = (uint16_t)((u + rb) >> 16);
}

extern "C" __global__ void nll_from_logits_batch(
    const float *logits,
    const uint32_t *targets,
    uint32_t m,
    uint32_t vocab,
    float *out_nll
) {
    __shared__ float smem[8];
    uint32_t t = blockIdx.x;
    if (t >= m) {
        return;
    }
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    const float *row = logits + (uint64_t)t * vocab;

    float mx = -INFINITY;
    for (uint32_t i = tid; i < vocab; i += 256u) {
        mx = fmaxf(mx, row[i]);
    }
    mx = warp_reduce_max(mx);
    if (lane == 0u) {
        smem[wid] = mx;
    }
    __syncthreads();
    if (wid == 0u) {
        float m0 = (lane < 8u) ? smem[lane] : -INFINITY;
        m0 = fmaxf(m0, __shfl_xor(m0, 4, 32));
        m0 = fmaxf(m0, __shfl_xor(m0, 2, 32));
        m0 = fmaxf(m0, __shfl_xor(m0, 1, 32));
        if (lane == 0u) {
            smem[0] = m0;
        }
    }
    __syncthreads();
    float max_v = smem[0];

    float sum_e = 0.0f;
    for (uint32_t i = tid; i < vocab; i += 256u) {
        sum_e += expf(row[i] - max_v);
    }
    float total_e = block_reduce_sum_256(sum_e, smem);
    if (tid == 0u) {
        uint32_t tgt = targets[t];
        float tv = (tgt < vocab) ? row[tgt] : 0.0f;
        out_nll[t] = (max_v + logf(total_e)) - tv;
    }
}

__device__ __forceinline__ uint32_t philox_u32(uint32_t key0, uint32_t key1, uint32_t ctr0, uint32_t ctr1) {
    uint32_t c0 = ctr0;
    uint32_t c1 = ctr1;
    uint32_t c2 = 0u;
    uint32_t c3 = 0u;
    uint32_t k0 = key0;
    uint32_t k1 = key1;
    #pragma unroll
    for (int i = 0; i < 10; i++) {
        uint64_t p0 = 0xD2511F53ull * (uint64_t)c0;
        uint64_t p1 = 0xCD9E8D57ull * (uint64_t)c2;
        uint32_t hi0 = (uint32_t)(p0 >> 32);
        uint32_t lo0 = (uint32_t)p0;
        uint32_t hi1 = (uint32_t)(p1 >> 32);
        uint32_t lo1 = (uint32_t)p1;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return c0;
}

__device__ __forceinline__ float philox_gumbel(uint32_t key0, uint32_t key1, uint32_t ctr0, uint32_t ctr1) {
    uint32_t r = philox_u32(key0, key1, ctr0, ctr1);
    float e;
    if (r < 0x80000000u) {
        float v = ((float)r + 0.5f) * 2.3283064365386963e-10f;
        e = -log1pf(-v);
    } else {
        float u = ((float)(0xFFFFFFFFu - r) + 0.5f) * 2.3283064365386963e-10f;
        e = -logf(u);
    }
    return -logf(e);
}

__device__ __forceinline__ void warp_reduce_ml(float &m, float &l) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_xor(m, off, 32);
        float ol = __shfl_xor(l, off, 32);
        if (ol > 0.0f) {
            if (l <= 0.0f) {
                m = om;
                l = ol;
            } else if (om > m) {
                l = l * expf(m - om) + ol;
                m = om;
            } else {
                l += ol * expf(om - m);
            }
        }
    }
}

__device__ __forceinline__ void warp_reduce_argmax(float &k, uint32_t &id) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ok = __shfl_xor(k, off, 32);
        uint32_t oid = __shfl_xor(id, off, 32);
        if (oid != 0xFFFFFFFFu && (id == 0xFFFFFFFFu || ok > k || (ok == k && oid < id))) {
            k = ok;
            id = oid;
        }
    }
}

extern "C" __global__ void set_verify_params_from_draft(
    uint32_t *verify_params,
    uint32_t *token_ids_dst,
    uint32_t *key_pos,
    const uint32_t *draft_toks,
    uint32_t *stoch_params,
    uint32_t anchor_id,
    uint32_t pos0,
    uint32_t full_pos0,
    uint32_t m_tokens,
    uint32_t inv_temp_bits,
    uint32_t min_p_bits,
    uint32_t log_min_p_bits,
    uint32_t v_seed0,
    uint32_t v_seed1,
    uint32_t u0,
    uint32_t u1,
    uint32_t u2,
    uint32_t u3,
    uint32_t u4
) {
    if (threadIdx.x == 0u) {
        verify_params[0] = pos0;
        verify_params[1] = full_pos0;
        token_ids_dst[0] = anchor_id;
        if (key_pos != nullptr) {
            key_pos[full_pos0] = pos0;
        }
        for (uint32_t i = 1u; i < m_tokens && i < 8u; i++) {
            token_ids_dst[i] = draft_toks[i - 1u];
            if (key_pos != nullptr) {
                key_pos[full_pos0 + i] = pos0 + i;
            }
        }
        if (stoch_params != nullptr) {
            stoch_params[0] = inv_temp_bits;
            stoch_params[1] = min_p_bits;
            stoch_params[2] = log_min_p_bits;
            stoch_params[3] = v_seed0;
            stoch_params[4] = v_seed1;
            stoch_params[5] = u0;
            stoch_params[6] = u1;
            stoch_params[7] = u2;
            stoch_params[8] = u3;
            stoch_params[9] = u4;
        }
    }
}

extern "C" __global__ void verify_greedy_accept(
    const uint32_t *draft_toks,
    const uint32_t *target_argmax,
    uint32_t k,
    uint32_t *out_result
) {
    if (threadIdx.x == 0u) {
        uint32_t accepted = 0u;
        for (uint32_t j = 0u; j < k; j++) {
            uint32_t dt = draft_toks[j];
            uint32_t ta = target_argmax[j];
            if (ta == dt) {
                out_result[1u + j] = dt;
                accepted = j + 1u;
            } else {
                out_result[1u + j] = ta;
                out_result[0] = accepted;
                return;
            }
        }
        out_result[1u + k] = target_argmax[k];
        out_result[0] = k;
    }
}

extern "C" __global__ void dspark_markov_sample_gumbel_nvfp4(
    const uint8_t *w2_nvfp4,
    const float *w2_scales,
    const float *w2_bias,
    float *base_logits,
    const float *markov,
    uint32_t rank,
    uint32_t n_vocab,
    float softcap,
    const uint32_t *draft_params,
    uint32_t step_idx,
    float inv_temp_arg,
    uint32_t seed0_arg,
    uint32_t seed1_arg,
    float *part_m,
    float *part_l,
    float *part_keys,
    uint32_t *part_ids,
    uint32_t *done_cnt,
    float *out_max,
    float *out_z,
    uint32_t *out_tok,
    uint32_t *prev_tok_ptr
) {
    __shared__ __fp16 sm[256];
    __shared__ float hm[8];
    __shared__ float hl[8];
    __shared__ float hk[8];
    __shared__ uint32_t hi[8];
    __shared__ float wm[2];
    __shared__ float wl[2];
    __shared__ float wk[2];
    __shared__ uint32_t wi[2];
    __shared__ uint32_t s_last;

    uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < rank; i += 128u) {
        sm[i] = (__fp16)markov[i];
    }
    __syncthreads();

    float inv_temp = (draft_params != nullptr) ? __uint_as_float(draft_params[4]) : inv_temp_arg;
    uint32_t seed0 = (draft_params != nullptr) ? draft_params[5] : seed0_arg;
    uint32_t seed1 = (draft_params != nullptr) ? draft_params[6] : seed1_arg;

    uint32_t hw_id = tid >> 4;
    uint32_t lane16 = tid & 15u;
    uint32_t nb64 = rank >> 6;
    uint32_t n_sub = rank >> 4;
    uint64_t row_bytes = (uint64_t)nb64 * 36ull;
    float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    uint32_t step = gridDim.x * 8u;

    float m_hw = -INFINITY;
    float l_hw = 0.0f;
    float best_k = -INFINITY;
    uint32_t best_id = 0xFFFFFFFFu;

    for (uint32_t r = blockIdx.x * 8u + hw_id; r < n_vocab; r += step) {
        const uint8_t *wr = w2_nvfp4 + (uint64_t)r * row_bytes;
        float acc = 0.0f;
        for (uint32_t sub = lane16; sub < n_sub; sub += 16u) {
            uint32_t b = sub >> 2;
            uint32_t s = sub & 3u;
            const uint8_t *bp = wr + (uint64_t)b * 36ull;
            float sc = ue4m3_to_f32(bp[s]);
            uint2 q;
            memcpy(&q, bp + 4u + s * 8u, 8);
            half2_v w0, w1, w2, w3, w4, w5, w6, w7;
            nvfp4_unpack_subblock_h2(q, w0, w1, w2, w3, w4, w5, w6, w7);
            const half2_v *xm = (const half2_v *)(sm + (sub << 4));
            acc = fmaf(sc, nvfp4_fdot2_8(w0, w1, w2, w3, w4, w5, w6, w7, xm), acc);
        }
        acc = halfwarp_reduce_sum(acc);
        if (lane16 == 0u) {
            float v = base_logits[r] + acc * w2_scales[r] + w2_bias[r];
            if (softcap > 0.0f) {
                v = softcap * tanhf(v * inv_cap);
            }
            base_logits[r] = v;
            float sv = v * inv_temp;
            if (!isnan(sv)) {
                if (sv > m_hw) {
                    l_hw = (l_hw > 0.0f) ? (l_hw * expf(m_hw - sv) + 1.0f) : 1.0f;
                    m_hw = sv;
                } else {
                    l_hw += expf(sv - m_hw);
                }
                float key = sv + philox_gumbel(seed0, seed1, step_idx, r);
                if (best_id == 0xFFFFFFFFu || key > best_k || (key == best_k && r < best_id)) {
                    best_k = key;
                    best_id = r;
                }
            }
        }
    }

    if (lane16 == 0u) {
        hm[hw_id] = m_hw;
        hl[hw_id] = l_hw;
        hk[hw_id] = best_k;
        hi[hw_id] = best_id;
    }
    __syncthreads();

    if (tid == 0u) {
        float bm = hm[0];
        float bl = hl[0];
        float bk = hk[0];
        uint32_t bi = hi[0];
        for (uint32_t j = 1u; j < 8u; j++) {
            float om = hm[j];
            float ol = hl[j];
            if (ol > 0.0f) {
                if (bl <= 0.0f) {
                    bm = om;
                    bl = ol;
                } else if (om > bm) {
                    bl = bl * expf(bm - om) + ol;
                    bm = om;
                } else {
                    bl += ol * expf(om - bm);
                }
            }
            float ok = hk[j];
            uint32_t oi = hi[j];
            if (oi != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || ok > bk || (ok == bk && oi < bi))) {
                bk = ok;
                bi = oi;
            }
        }
        __hip_atomic_store(&part_m[blockIdx.x], bm, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(&part_l[blockIdx.x], bl, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(&part_keys[blockIdx.x], bk, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(&part_ids[blockIdx.x], bi, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __threadfence();
    __syncthreads();

    if (tid == 0u) {
        uint32_t done = __hip_atomic_fetch_add(done_cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_last = (done + 1u == gridDim.x) ? 1u : 0u;
    }
    __syncthreads();
    if (s_last == 0u) {
        return;
    }
    if (tid == 0u) {
        __hip_atomic_store(done_cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __threadfence();

    if (tid < 64u) {
        float m = (tid < gridDim.x) ? __hip_atomic_load(&part_m[tid], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) : -INFINITY;
        float l = (tid < gridDim.x) ? __hip_atomic_load(&part_l[tid], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) : 0.0f;
        float k = (tid < gridDim.x) ? __hip_atomic_load(&part_keys[tid], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) : -INFINITY;
        uint32_t id = (tid < gridDim.x) ? __hip_atomic_load(&part_ids[tid], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) : 0xFFFFFFFFu;
        warp_reduce_ml(m, l);
        warp_reduce_argmax(k, id);
        if ((tid & 31u) == 0u) {
            uint32_t w = tid >> 5;
            wm[w] = m;
            wl[w] = l;
            wk[w] = k;
            wi[w] = id;
        }
    }
    __syncthreads();

    if (tid == 0u) {
        float m = wm[0];
        float l = wl[0];
        float om = wm[1];
        float ol = wl[1];
        if (ol > 0.0f) {
            if (l <= 0.0f) {
                m = om;
                l = ol;
            } else if (om > m) {
                l = l * expf(m - om) + ol;
                m = om;
            } else {
                l += ol * expf(om - m);
            }
        }
        float bk = wk[0];
        uint32_t bi = wi[0];
        if (wi[1] != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || wk[1] > bk || (wk[1] == bk && wi[1] < bi))) {
            bi = wi[1];
        }
        uint32_t chosen = (bi == 0xFFFFFFFFu) ? 0u : bi;
        *out_max = m;
        *out_z = l;
        *out_tok = chosen;
        *prev_tok_ptr = chosen;
    }
}

extern "C" __global__ void dspark_markov_sample_gumbel_q8_0(
    const uint8_t *w2_q8,
    const float *w2_bias,
    float *base_logits,
    const float *markov,
    uint32_t rank,
    uint32_t n_vocab,
    float softcap,
    const uint32_t *draft_params,
    uint32_t step_idx,
    float inv_temp_arg,
    uint32_t seed0_arg,
    uint32_t seed1_arg,
    float *part_m,
    float *part_l,
    float *part_keys,
    uint32_t *part_ids,
    uint32_t *done_cnt,
    float *out_max,
    float *out_z,
    uint32_t *out_tok,
    uint32_t *prev_tok_ptr
) {
    __shared__ float sm[256];
    __shared__ float hm[4];
    __shared__ float hl[4];
    __shared__ float hk[4];
    __shared__ uint32_t hi[4];
    __shared__ float wm[2];
    __shared__ float wl[2];
    __shared__ float wk[2];
    __shared__ uint32_t wi[2];
    __shared__ uint32_t s_last;

    uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < rank; i += 128u) {
        sm[i] = markov[i];
    }
    __syncthreads();

    float inv_temp = (draft_params != nullptr) ? __uint_as_float(draft_params[4]) : inv_temp_arg;
    uint32_t seed0 = (draft_params != nullptr) ? draft_params[5] : seed0_arg;
    uint32_t seed1 = (draft_params != nullptr) ? draft_params[6] : seed1_arg;

    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t nb = rank >> 5;
    uint64_t row_bytes = (uint64_t)nb * 34ull;
    uint32_t g = lane >> 2;
    uint32_t t = lane & 3u;
    const float4 *m4 = (const float4 *)sm;
    float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    uint32_t step = gridDim.x * 8u;

    float m_w = -INFINITY;
    float l_w = 0.0f;
    float best_k = -INFINITY;
    uint32_t best_id = 0xFFFFFFFFu;

    for (uint32_t r0 = (blockIdx.x * 4u + wid) * 2u; r0 < n_vocab; r0 += step) {
        uint32_t r1 = r0 + 1u;
        bool has_r1 = r1 < n_vocab;
        const uint8_t *w0 = w2_q8 + (uint64_t)r0 * row_bytes;
        const uint8_t *w1 = has_r1 ? (w0 + row_bytes) : w0;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint32_t b = g; b < nb; b += 8u) {
            uint32_t xbase = (b << 3) + (t << 1);
            float4 xv0 = m4[xbase];
            float4 xv1 = m4[xbase + 1u];
            acc0 += q8_0_block_quarter(w0 + (uint64_t)b * 34ull, t, xv0, xv1);
            if (has_r1) {
                acc1 += q8_0_block_quarter(w1 + (uint64_t)b * 34ull, t, xv0, xv1);
            }
        }
        acc0 = warp_reduce_sum(acc0);
        if (has_r1) {
            acc1 = warp_reduce_sum(acc1);
        }
        if (lane == 0u) {
            float v0 = base_logits[r0] + acc0 + w2_bias[r0];
            if (softcap > 0.0f) { v0 = softcap * tanhf(v0 * inv_cap); }
            base_logits[r0] = v0;
            float sv0 = v0 * inv_temp;
            if (!isnan(sv0)) {
                if (sv0 > m_w) {
                    l_w = (l_w > 0.0f) ? (l_w * expf(m_w - sv0) + 1.0f) : 1.0f;
                    m_w = sv0;
                } else {
                    l_w += expf(sv0 - m_w);
                }
                float key0 = sv0 + philox_gumbel(seed0, seed1, step_idx, r0);
                if (best_id == 0xFFFFFFFFu || key0 > best_k || (key0 == best_k && r0 < best_id)) {
                    best_k = key0;
                    best_id = r0;
                }
            }
            if (has_r1) {
                float v1 = base_logits[r1] + acc1 + w2_bias[r1];
                if (softcap > 0.0f) { v1 = softcap * tanhf(v1 * inv_cap); }
                base_logits[r1] = v1;
                float sv1 = v1 * inv_temp;
                if (!isnan(sv1)) {
                    if (sv1 > m_w) {
                        l_w = (l_w > 0.0f) ? (l_w * expf(m_w - sv1) + 1.0f) : 1.0f;
                        m_w = sv1;
                    } else {
                        l_w += expf(sv1 - m_w);
                    }
                    float key1 = sv1 + philox_gumbel(seed0, seed1, step_idx, r1);
                    if (best_id == 0xFFFFFFFFu || key1 > best_k || (key1 == best_k && r1 < best_id)) {
                        best_k = key1;
                        best_id = r1;
                    }
                }
            }
        }
    }

    if (lane == 0u) {
        hm[wid] = m_w;
        hl[wid] = l_w;
        hk[wid] = best_k;
        hi[wid] = best_id;
    }
    __syncthreads();

    if (tid == 0u) {
        float bm = hm[0];
        float bl = hl[0];
        float bk = hk[0];
        uint32_t bi = hi[0];
        for (uint32_t j = 1u; j < 4u; j++) {
            float om = hm[j];
            float ol = hl[j];
            if (ol > 0.0f) {
                if (bl <= 0.0f) {
                    bm = om;
                    bl = ol;
                } else if (om > bm) {
                    bl = bl * expf(bm - om) + ol;
                    bm = om;
                } else {
                    bl += ol * expf(om - bm);
                }
            }
            float ok = hk[j];
            uint32_t oi = hi[j];
            if (oi != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || ok > bk || (ok == bk && oi < bi))) {
                bk = ok;
                bi = oi;
            }
        }
        __hip_atomic_store(&part_m[blockIdx.x], bm, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(&part_l[blockIdx.x], bl, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(&part_keys[blockIdx.x], bk, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(&part_ids[blockIdx.x], bi, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __threadfence();
    __syncthreads();

    if (tid == 0u) {
        uint32_t done = __hip_atomic_fetch_add(done_cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_last = (done + 1u == gridDim.x) ? 1u : 0u;
    }
    __syncthreads();
    if (s_last == 0u) {
        return;
    }
    if (tid == 0u) {
        __hip_atomic_store(done_cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __threadfence();

    if (tid < 64u) {
        float m = (tid < gridDim.x) ? __hip_atomic_load(&part_m[tid], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) : -INFINITY;
        float l = (tid < gridDim.x) ? __hip_atomic_load(&part_l[tid], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) : 0.0f;
        float k = (tid < gridDim.x) ? __hip_atomic_load(&part_keys[tid], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) : -INFINITY;
        uint32_t id = (tid < gridDim.x) ? __hip_atomic_load(&part_ids[tid], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) : 0xFFFFFFFFu;
        warp_reduce_ml(m, l);
        warp_reduce_argmax(k, id);
        if ((tid & 31u) == 0u) {
            uint32_t w = tid >> 5;
            wm[w] = m;
            wl[w] = l;
            wk[w] = k;
            wi[w] = id;
        }
    }
    __syncthreads();

    if (tid == 0u) {
        float m = wm[0];
        float l = wl[0];
        float om = wm[1];
        float ol = wl[1];
        if (ol > 0.0f) {
            if (l <= 0.0f) {
                m = om;
                l = ol;
            } else if (om > m) {
                l = l * expf(m - om) + ol;
                m = om;
            } else {
                l += ol * expf(om - m);
            }
        }
        float bk = wk[0];
        uint32_t bi = wi[0];
        if (wi[1] != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || wk[1] > bk || (wk[1] == bk && wi[1] < bi))) {
            bi = wi[1];
        }
        uint32_t chosen = (bi == 0xFFFFFFFFu) ? 0u : bi;
        *out_max = m;
        *out_z = l;
        *out_tok = chosen;
        *prev_tok_ptr = chosen;
    }
}

extern "C" __global__ void verify_row_max(
    const float *v_logits,
    const uint32_t *stoch_params,
    uint32_t b_rows,
    uint32_t n_vocab,
    float *part_m,
    uint32_t *verify_sync,
    float *target_max
) {
    __shared__ float wm[4];
    __shared__ uint32_t s_last;

    uint32_t m_idx = blockIdx.y;
    if (m_idx >= b_rows) {
        return;
    }
    float inv_temp = __uint_as_float(stoch_params[0]);
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    const float *row = v_logits + (uint64_t)m_idx * n_vocab;

    float mx = -INFINITY;
    for (uint32_t r = blockIdx.x * 128u + tid; r < n_vocab; r += gridDim.x * 128u) {
        float sv = row[r] * inv_temp;
        if (!isnan(sv) && sv > mx) {
            mx = sv;
        }
    }
    mx = warp_reduce_max(mx);
    if (lane == 0u) {
        wm[wid] = mx;
    }
    __syncthreads();
    if (tid == 0u) {
        float bm = fmaxf(fmaxf(wm[0], wm[1]), fmaxf(wm[2], wm[3]));
        __hip_atomic_store(&part_m[m_idx * 64u + blockIdx.x], bm, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __threadfence();
    __syncthreads();

    if (tid == 0u) {
        uint32_t done = __hip_atomic_fetch_add(&verify_sync[16u + m_idx], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_last = (done + 1u == gridDim.x) ? 1u : 0u;
    }
    __syncthreads();
    if (s_last == 0u) {
        return;
    }
    if (tid == 0u) {
        __hip_atomic_store(&verify_sync[16u + m_idx], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __threadfence();

    if (tid < 64u) {
        float v = (tid < gridDim.x) ? __hip_atomic_load(&part_m[m_idx * 64u + tid], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) : -INFINITY;
        v = warp_reduce_max(v);
        if (lane == 0u) {
            wm[wid] = v;
        }
    }
    __syncthreads();
    if (tid == 0u) {
        target_max[m_idx] = fmaxf(wm[0], wm[1]);
    }
}

extern "C" __global__ void verify_softmax_accept(
    const float *v_logits,
    const float *q_logits,
    const uint32_t *draft_toks,
    const float *draft_max,
    const float *draft_z,
    const uint32_t *stoch_params,
    uint32_t b_rows,
    uint32_t n_vocab,
    uint32_t has_pre_max,
    float *part_m,
    float *part_l,
    uint32_t *verify_sync,
    float *target_max,
    float *target_z,
    uint32_t *out_result
) {
    __shared__ float wm[4];
    __shared__ float wl[4];
    __shared__ uint32_t s_last;

    uint32_t m_idx = blockIdx.y;
    if (m_idx >= b_rows) {
        return;
    }
    float inv_temp = __uint_as_float(stoch_params[0]);
    float min_p = __uint_as_float(stoch_params[1]);
    float log_min_p = __uint_as_float(stoch_params[2]);
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    const float *row = v_logits + (uint64_t)m_idx * n_vocab;

    float m_t = -INFINITY;
    float l_t = 0.0f;
    if (has_pre_max != 0u && min_p > 0.0f) {
        float m_row = target_max[m_idx];
        float thr = m_row + log_min_p;
        m_t = m_row;
        for (uint32_t r = blockIdx.x * 128u + tid; r < n_vocab; r += gridDim.x * 128u) {
            float sv = row[r] * inv_temp;
            if (!isnan(sv) && sv >= thr) {
                l_t += expf(sv - m_row);
            }
        }
        l_t = warp_reduce_sum(l_t);
        if (lane == 0u) {
            wm[wid] = m_row;
            wl[wid] = l_t;
        }
        __syncthreads();
        if (tid == 0u) {
            float bl = wl[0] + wl[1] + wl[2] + wl[3];
            __hip_atomic_store(&part_m[m_idx * 64u + blockIdx.x], m_row, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&part_l[m_idx * 64u + blockIdx.x], bl, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    } else {
        for (uint32_t r = blockIdx.x * 128u + tid; r < n_vocab; r += gridDim.x * 128u) {
            float sv = row[r] * inv_temp;
            if (!isnan(sv)) {
                if (sv > m_t) {
                    l_t = (l_t > 0.0f) ? (l_t * expf(m_t - sv) + 1.0f) : 1.0f;
                    m_t = sv;
                } else {
                    l_t += expf(sv - m_t);
                }
            }
        }
        warp_reduce_ml(m_t, l_t);
        if (lane == 0u) {
            wm[wid] = m_t;
            wl[wid] = l_t;
        }
        __syncthreads();
        if (tid == 0u) {
            float bm = wm[0];
            float bl = wl[0];
            for (uint32_t j = 1u; j < 4u; j++) {
                float om = wm[j];
                float ol = wl[j];
                if (ol > 0.0f) {
                    if (bl <= 0.0f) {
                        bm = om;
                        bl = ol;
                    } else if (om > bm) {
                        bl = bl * expf(bm - om) + ol;
                        bm = om;
                    } else {
                        bl += ol * expf(om - bm);
                    }
                }
            }
            __hip_atomic_store(&part_m[m_idx * 64u + blockIdx.x], bm, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&part_l[m_idx * 64u + blockIdx.x], bl, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __threadfence();
    __syncthreads();

    if (tid == 0u) {
        uint32_t done = __hip_atomic_fetch_add(&verify_sync[m_idx], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_last = (done + 1u == gridDim.x) ? 1u : 0u;
    }
    __syncthreads();
    if (s_last == 0u) {
        return;
    }
    if (tid == 0u) {
        __hip_atomic_store(&verify_sync[m_idx], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __threadfence();

    if (tid < 64u) {
        float m = (tid < gridDim.x) ? __hip_atomic_load(&part_m[m_idx * 64u + tid], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) : -INFINITY;
        float l = (tid < gridDim.x) ? __hip_atomic_load(&part_l[m_idx * 64u + tid], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) : 0.0f;
        warp_reduce_ml(m, l);
        if (lane == 0u) {
            wm[wid] = m;
            wl[wid] = l;
        }
    }
    __syncthreads();

    if (tid == 0u) {
        float m = wm[0];
        float l = wl[0];
        float om = wm[1];
        float ol = wl[1];
        if (ol > 0.0f) {
            if (l <= 0.0f) {
                m = om;
                l = ol;
            } else if (om > m) {
                l = l * expf(m - om) + ol;
                m = om;
            } else {
                l += ol * expf(om - m);
            }
        }
        __hip_atomic_store(&target_max[m_idx], m, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(&target_z[m_idx], l, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __threadfence();

    if (tid == 0u) {
        uint32_t rdone = __hip_atomic_fetch_add(&verify_sync[8], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (rdone + 1u == b_rows) {
            __hip_atomic_store(&verify_sync[8], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __threadfence();
            uint32_t k = b_rows - 1u;
            uint32_t accepted = 0u;
            for (uint32_t j = 0u; j < k; j++) {
                uint32_t x = draft_toks[j];
                float mv_p = __hip_atomic_load(&target_max[j], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                float zp = __hip_atomic_load(&target_z[j], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                float sv_p = v_logits[(uint64_t)j * n_vocab + x] * inv_temp;
                float p_x = 0.0f;
                if (zp > 0.0f && !isnan(sv_p)) {
                    if (min_p <= 0.0f || sv_p >= mv_p + log_min_p) {
                        p_x = expf(sv_p - mv_p) / zp;
                    }
                }
                float mv_q = draft_max[j];
                float zq = draft_z[j];
                float sv_q = q_logits[(uint64_t)j * n_vocab + x] * inv_temp;
                float q_x = (zq > 0.0f && !isnan(sv_q)) ? (expf(sv_q - mv_q) / zq) : 0.0f;
                float u = __uint_as_float(stoch_params[5u + j]);
                bool ok = (q_x > 0.0f) && (p_x >= q_x || u * q_x < p_x);
                if (ok) {
                    out_result[1u + j] = x;
                    accepted = j + 1u;
                } else {
                    break;
                }
            }
            out_result[0] = accepted;
        }
    }
}

extern "C" __global__ void verify_sample_residual_or_bonus(
    const float *v_logits,
    const float *q_logits,
    const float *target_max,
    const float *target_z,
    const float *draft_max,
    const float *draft_z,
    const uint32_t *stoch_params,
    uint32_t k,
    uint32_t n_vocab,
    float *part_keys,
    uint32_t *part_ids,
    float *fb_keys,
    uint32_t *fb_ids,
    uint32_t *verify_sync,
    uint32_t *out_result
) {
    __shared__ float wk[4];
    __shared__ uint32_t wi[4];
    __shared__ float fwk[4];
    __shared__ uint32_t fwi[4];
    __shared__ uint32_t s_last;

    uint32_t m_rej = out_result[0];
    float inv_temp = __uint_as_float(stoch_params[0]);
    float min_p = __uint_as_float(stoch_params[1]);
    float log_min_p = __uint_as_float(stoch_params[2]);
    uint32_t seed0 = stoch_params[3];
    uint32_t seed1 = stoch_params[4];

    float mv_p = target_max[m_rej];
    float zp = target_z[m_rej];
    float inv_zp = (zp > 0.0f) ? (1.0f / zp) : 0.0f;
    float thr = (min_p > 0.0f) ? (mv_p + log_min_p) : -INFINITY;

    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    const float *p_row = v_logits + (uint64_t)m_rej * n_vocab;

    float best_k = -INFINITY;
    uint32_t best_id = 0xFFFFFFFFu;
    float fb_k = -INFINITY;
    uint32_t fb_id = 0xFFFFFFFFu;

    if (m_rej < k) {
        float mv_q = draft_max[m_rej];
        float zq = draft_z[m_rej];
        float inv_zq = (zq > 0.0f) ? (1.0f / zq) : 0.0f;
        const float *q_row = q_logits + (uint64_t)m_rej * n_vocab;
        for (uint32_t r = blockIdx.x * 128u + tid; r < n_vocab; r += gridDim.x * 128u) {
            float sv_p = p_row[r] * inv_temp;
            bool p_ok = (zp > 0.0f) && !isnan(sv_p) && (min_p <= 0.0f || sv_p >= thr);
            float p_r = p_ok ? (expf(sv_p - mv_p) * inv_zp) : 0.0f;
            float sv_q = q_row[r] * inv_temp;
            float q_r = (zq > 0.0f && !isnan(sv_q)) ? (expf(sv_q - mv_q) * inv_zq) : 0.0f;
            float rv = p_r - q_r;
            if (p_ok || rv > 0.0f) {
                float g = philox_gumbel(seed0, seed1, m_rej, r);
                if (rv > 0.0f) {
                    float key = logf(rv) + g;
                    if (best_id == 0xFFFFFFFFu || key > best_k || (key == best_k && r < best_id)) {
                        best_k = key;
                        best_id = r;
                    }
                }
                if (p_ok) {
                    float fkey = sv_p + g;
                    if (fb_id == 0xFFFFFFFFu || fkey > fb_k || (fkey == fb_k && r < fb_id)) {
                        fb_k = fkey;
                        fb_id = r;
                    }
                }
            }
        }
    } else {
        for (uint32_t r = blockIdx.x * 128u + tid; r < n_vocab; r += gridDim.x * 128u) {
            float sv_p = p_row[r] * inv_temp;
            if (!isnan(sv_p) && (min_p <= 0.0f || sv_p >= thr)) {
                float key = sv_p + philox_gumbel(seed0, seed1, m_rej, r);
                if (best_id == 0xFFFFFFFFu || key > best_k || (key == best_k && r < best_id)) {
                    best_k = key;
                    best_id = r;
                }
            }
        }
    }

    warp_reduce_argmax(best_k, best_id);
    warp_reduce_argmax(fb_k, fb_id);
    if (lane == 0u) {
        wk[wid] = best_k;
        wi[wid] = best_id;
        fwk[wid] = fb_k;
        fwi[wid] = fb_id;
    }
    __syncthreads();

    if (tid == 0u) {
        float bk = wk[0];
        uint32_t bi = wi[0];
        float fk = fwk[0];
        uint32_t fi = fwi[0];
        for (uint32_t j = 1u; j < 4u; j++) {
            if (wi[j] != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || wk[j] > bk || (wk[j] == bk && wi[j] < bi))) {
                bk = wk[j];
                bi = wi[j];
            }
            if (fwi[j] != 0xFFFFFFFFu && (fi == 0xFFFFFFFFu || fwk[j] > fk || (fwk[j] == fk && fwi[j] < fi))) {
                fk = fwk[j];
                fi = fwi[j];
            }
        }
        __hip_atomic_store(&part_keys[blockIdx.x], bk, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(&part_ids[blockIdx.x], bi, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(&fb_keys[blockIdx.x], fk, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(&fb_ids[blockIdx.x], fi, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __threadfence();
    __syncthreads();

    if (tid == 0u) {
        uint32_t done = __hip_atomic_fetch_add(&verify_sync[9], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_last = (done + 1u == gridDim.x) ? 1u : 0u;
    }
    __syncthreads();
    if (s_last == 0u) {
        return;
    }
    if (tid == 0u) {
        __hip_atomic_store(&verify_sync[9], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __threadfence();

    if (tid < 64u) {
        float k1 = (tid < gridDim.x) ? __hip_atomic_load(&part_keys[tid], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) : -INFINITY;
        uint32_t i1 = (tid < gridDim.x) ? __hip_atomic_load(&part_ids[tid], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) : 0xFFFFFFFFu;
        float k2 = (tid < gridDim.x) ? __hip_atomic_load(&fb_keys[tid], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) : -INFINITY;
        uint32_t i2 = (tid < gridDim.x) ? __hip_atomic_load(&fb_ids[tid], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) : 0xFFFFFFFFu;
        warp_reduce_argmax(k1, i1);
        warp_reduce_argmax(k2, i2);
        if (lane == 0u) {
            wk[wid] = k1;
            wi[wid] = i1;
            fwk[wid] = k2;
            fwi[wid] = i2;
        }
    }
    __syncthreads();

    if (tid == 0u) {
        float bk = wk[0];
        uint32_t bi = wi[0];
        if (wi[1] != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || wk[1] > bk || (wk[1] == bk && wi[1] < bi))) {
            bi = wi[1];
        }
        if (bi == 0xFFFFFFFFu) {
            float fk = fwk[0];
            uint32_t fi = fwi[0];
            if (fwi[1] != 0xFFFFFFFFu && (fi == 0xFFFFFFFFu || fwk[1] > fk || (fwk[1] == fk && fwi[1] < fi))) {
                fi = fwi[1];
            }
            bi = (fi == 0xFFFFFFFFu) ? 0u : fi;
        }
        out_result[1u + m_rej] = bi;
    }
}
