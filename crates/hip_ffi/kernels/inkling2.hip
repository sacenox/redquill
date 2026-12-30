#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef __fp16 half2_v __attribute__((ext_vector_type(2)));
typedef __fp16 half8_v __attribute__((ext_vector_type(8)));
typedef __fp16 half16_v __attribute__((ext_vector_type(16)));
typedef float float8_v __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float ue4m3_to_f32(uint8_t raw) {
    uint32_t u = (uint32_t)(raw & 0x7Fu);
    uint32_t exp = u >> 3;
    uint32_t man = u & 0x7u;
    float f = (exp == 0u)
        ? ((float)man * 0.001953125f)
        : __uint_as_float(((exp + 120u) << 23) | (man << 20));
    return (u == 0x7Fu) ? 0.0f : f;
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
    uint32_t token_id,
    uint32_t pos,
    float full_tau
) {
    if (threadIdx.x == 0u) {
        params[0] = token_id;
        params[1] = pos;
        params[2] = __float_as_uint(full_tau);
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
    float *out,
    float *copy_cur_dst,
    const float *post_norm_w,
    uint32_t replicate_3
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
        float4 *dst4 = (float4 *)out;
        float out_sum_sq = 0.0f;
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
            if (post_norm_w != nullptr) {
                out_sum_sq = fmaf(acc.x, acc.x, fmaf(acc.y, acc.y, fmaf(acc.z, acc.z, fmaf(acc.w, acc.w, out_sum_sq))));
            }
        }
        if (post_norm_w != nullptr) {
            float total_out_sq = block_reduce_sum_256(out_sum_sq, smem[0][0]);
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

    float4 *dst0 = (float4 *)out;
    float4 *dst1 = dst0 + n4;
    float4 *dst2 = dst0 + 2u * n4;
    float4 *dst3 = dst0 + 3u * n4;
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
    float *out,
    float *copy_cur_dst,
    const float *post_norm_w,
    uint32_t replicate_3
) {
    attn_res_mix_core(blocks, m, cur, queries, n_queries, d_model, eps, out, copy_cur_dst, post_norm_w, replicate_3);
}

extern "C" __global__ void attn_res_mix_pair_f32(
    const float *blocks0,
    uint32_t m0,
    const float *cur0,
    const float *queries0,
    uint32_t n_queries0,
    float *out0,
    const float *blocks1,
    uint32_t m1,
    const float *cur1,
    const float *queries1,
    uint32_t n_queries1,
    float *out1,
    float *copy_cur_dst1,
    uint32_t replicate_3_1,
    uint32_t d_model,
    float eps
) {
    if (blockIdx.x == 0u) {
        attn_res_mix_core(blocks0, m0, cur0, queries0, n_queries0, d_model, eps, out0, nullptr, nullptr, 0u);
    } else {
        attn_res_mix_core(blocks1, m1, cur1, queries1, n_queries1, d_model, eps, out1, copy_cur_dst1, nullptr, replicate_3_1);
    }
}

extern "C" __global__ void loop_ctrl_down_fused_3_f32(
    const float *cur3,
    const float *msg3,
    const float *w0,
    const float *w1,
    const float *w2,
    uint32_t d_model,
    uint32_t gate_rank,
    float eps,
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
    const float *w = (c == 0u) ? w0 : ((c == 1u) ? w1 : w2);
    uint32_t n_in = 2u * d_model;
    const float4 *wc4 = (const float4 *)(w + (uint64_t)row * n_in);
    const float4 *wm4 = wc4 + n4;

    float sq0 = 0.0f;
    float sq1 = 0.0f;
    float ac0 = 0.0f;
    float ac1 = 0.0f;
    for (uint32_t i = lane; i < n4; i += 32u) {
        float4 cv = c4[i];
        float4 mv = m4[i];
        float4 wcv = wc4[i];
        float4 wmv = wm4[i];
        sq0 = fmaf(cv.x, cv.x, fmaf(cv.y, cv.y, fmaf(cv.z, cv.z, fmaf(cv.w, cv.w, sq0))));
        sq1 = fmaf(mv.x, mv.x, fmaf(mv.y, mv.y, fmaf(mv.z, mv.z, fmaf(mv.w, mv.w, sq1))));
        ac0 = fmaf(wcv.x, cv.x, fmaf(wcv.y, cv.y, fmaf(wcv.z, cv.z, fmaf(wcv.w, cv.w, ac0))));
        ac1 = fmaf(wmv.x, mv.x, fmaf(wmv.y, mv.y, fmaf(wmv.z, mv.z, fmaf(wmv.w, mv.w, ac1))));
    }
    sq0 = warp_reduce_sum(sq0);
    sq1 = warp_reduce_sum(sq1);
    ac0 = warp_reduce_sum(ac0);
    ac1 = warp_reduce_sum(ac1);
    if (lane == 0u) {
        float ic = rsqrtf(sq0 / (float)d_model + eps);
        float im = rsqrtf(sq1 / (float)d_model + eps);
        h3[(uint64_t)c * gate_rank + row] = ac0 * ic + ac1 * im;
    }
}

extern "C" __global__ void loop_ctrl_down_fused_1_f32(
    const float *cur,
    const float *msg,
    const float *w,
    uint32_t d_model,
    uint32_t gate_rank,
    float eps,
    float *h
) {
    uint32_t row = blockIdx.x * 2u + (threadIdx.x >> 5);
    uint32_t lane = threadIdx.x & 31u;
    if (row >= gate_rank) {
        return;
    }
    uint32_t n4 = d_model >> 2;
    const float4 *c4 = (const float4 *)cur;
    const float4 *m4 = (const float4 *)msg;
    uint32_t n_in = 2u * d_model;
    const float4 *wc4 = (const float4 *)(w + (uint64_t)row * n_in);
    const float4 *wm4 = wc4 + n4;

    float sq0 = 0.0f;
    float sq1 = 0.0f;
    float ac0 = 0.0f;
    float ac1 = 0.0f;
    for (uint32_t i = lane; i < n4; i += 32u) {
        float4 cv = c4[i];
        float4 mv = m4[i];
        float4 wcv = wc4[i];
        float4 wmv = wm4[i];
        sq0 = fmaf(cv.x, cv.x, fmaf(cv.y, cv.y, fmaf(cv.z, cv.z, fmaf(cv.w, cv.w, sq0))));
        sq1 = fmaf(mv.x, mv.x, fmaf(mv.y, mv.y, fmaf(mv.z, mv.z, fmaf(mv.w, mv.w, sq1))));
        ac0 = fmaf(wcv.x, cv.x, fmaf(wcv.y, cv.y, fmaf(wcv.z, cv.z, fmaf(wcv.w, cv.w, ac0))));
        ac1 = fmaf(wmv.x, mv.x, fmaf(wmv.y, mv.y, fmaf(wmv.z, mv.z, fmaf(wmv.w, mv.w, ac1))));
    }
    sq0 = warp_reduce_sum(sq0);
    sq1 = warp_reduce_sum(sq1);
    ac0 = warp_reduce_sum(ac0);
    ac1 = warp_reduce_sum(ac1);
    if (lane == 0u) {
        float ic = rsqrtf(sq0 / (float)d_model + eps);
        float im = rsqrtf(sq1 / (float)d_model + eps);
        h[row] = ac0 * ic + ac1 * im;
    }
}

extern "C" __global__ void loop_ctrl_apply_3_f32(
    float *cur3,
    const float *msg3,
    const float *wg0,
    const float *wg1,
    const float *wg2,
    const float *wf0,
    const float *wf1,
    const float *wf2,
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
    const float *w_gain = (c == 0u) ? wg0 : ((c == 1u) ? wg1 : wg2);
    const float *w_forget = (c == 0u) ? wf0 : ((c == 1u) ? wf1 : wf2);
    float *cur = cur3 + (uint64_t)c * d_model;
    const float *msg = msg3 + (uint64_t)c * d_model;
    const float4 *h4 = (const float4 *)(h3 + (uint64_t)c * gate_rank);
    uint32_t n4 = gate_rank >> 2;
    uint32_t step = gridDim.x * 8u;
    float my_sq = 0.0f;

    for (uint32_t row = blockIdx.x * 8u + hw; row < d_model; row += step) {
        const float4 *wg4 = (const float4 *)(w_gain + (uint64_t)row * gate_rank);
        const float4 *wf4 = (const float4 *)(w_forget + (uint64_t)row * gate_rank);
        float g = 0.0f;
        float f = 0.0f;
        for (uint32_t i = lane16; i < n4; i += 16u) {
            float4 hv = h4[i];
            float4 gv = wg4[i];
            float4 fv = wf4[i];
            g = fmaf(gv.x, hv.x, fmaf(gv.y, hv.y, fmaf(gv.z, hv.z, fmaf(gv.w, hv.w, g))));
            f = fmaf(fv.x, hv.x, fmaf(fv.y, hv.y, fmaf(fv.z, hv.z, fmaf(fv.w, hv.w, f))));
        }
        g += __shfl_xor(g, 8, 32);
        g += __shfl_xor(g, 4, 32);
        g += __shfl_xor(g, 2, 32);
        g += __shfl_xor(g, 1, 32);
        f += __shfl_xor(f, 8, 32);
        f += __shfl_xor(f, 4, 32);
        f += __shfl_xor(f, 2, 32);
        f += __shfl_xor(f, 1, 32);
        if (lane16 == 0u) {
            float cv = cur[row];
            float nv = (cv - tanhf(f) * cv) + tanhf(g) * msg[row];
            cur[row] = nv;
            my_sq = fmaf(nv, nv, my_sq);
        }
    }
    if (lane16 == 0u) {
        s_sq[hw] = my_sq;
    }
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

extern "C" __global__ void loop_ctrl_apply_f32(
    float *cur,
    const float *msg,
    const float *w_gain,
    const float *w_forget,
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

    for (uint32_t row = blockIdx.x * 8u + hw; row < d_model; row += step) {
        const float4 *wg4 = (const float4 *)(w_gain + (uint64_t)row * gate_rank);
        const float4 *wf4 = (const float4 *)(w_forget + (uint64_t)row * gate_rank);
        float g = 0.0f;
        float f = 0.0f;
        for (uint32_t i = lane16; i < n4; i += 16u) {
            float4 hv = h4[i];
            float4 gv = wg4[i];
            float4 fv = wf4[i];
            g = fmaf(gv.x, hv.x, fmaf(gv.y, hv.y, fmaf(gv.z, hv.z, fmaf(gv.w, hv.w, g))));
            f = fmaf(fv.x, hv.x, fmaf(fv.y, hv.y, fmaf(fv.z, hv.z, fmaf(fv.w, hv.w, f))));
        }
        g += __shfl_xor(g, 8, 32);
        g += __shfl_xor(g, 4, 32);
        g += __shfl_xor(g, 2, 32);
        g += __shfl_xor(g, 1, 32);
        f += __shfl_xor(f, 8, 32);
        f += __shfl_xor(f, 4, 32);
        f += __shfl_xor(f, 2, 32);
        f += __shfl_xor(f, 1, 32);
        if (lane16 == 0u) {
            float cv = cur[row];
            float nv = (cv - tanhf(f) * cv) + tanhf(g) * msg[row];
            cur[row] = nv;
            my_sq = fmaf(nv, nv, my_sq);
        }
    }
    if (lane16 == 0u) {
        s_sq[hw] = my_sq;
    }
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
    uint32_t *block_ids
) {
    __shared__ float wvals[4];
    __shared__ uint32_t wids[4];
    const float4 *x4 = (const float4 *)x;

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
            float4 xv0 = x4[xbase];
            float4 xv1 = x4[xbase + 1u];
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
        block_vals[blockIdx.x] = bv;
        block_ids[blockIdx.x] = bi;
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
    float *out
) {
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
                block_dst[r0] = sa0;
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
                    block_dst[r1] = sa1;
                    out[r1] = y1;
                } else {
                    out[r1] = sa1 + y1;
                }
            }
        }
    }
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
    uint32_t g = lane >> 2;
    uint32_t t = lane & 3u;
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
        for (uint32_t b = g; b < nb; b += 8u) {
            uint32_t xbase = (b << 3) + (t << 1);
            float4 xv0 = x4[xbase];
            float4 xv1 = x4[xbase + 1u];
            uint64_t boff = (uint64_t)b * 34ull;
            acc0 += q8_0_block_quarter(w0 + boff, t, xv0, xv1);
            if (has_r1) {
                acc1 += q8_0_block_quarter(w1 + boff, t, xv0, xv1);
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
    __half *k_cache,
    __half *v_cache,
    const uint32_t *step_params,
    uint32_t is_swa,
    uint32_t swa_cap,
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
    uint32_t kv_slot_idx = (is_swa != 0u) ? (pos % swa_cap) : pos;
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
        if (tid < head_dim) {
            uint64_t dst = ((uint64_t)kv_slot_idx * n_head_kv + bid) * head_dim + tid;
            k_cache[dst] = __float2half(val * factor);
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
        if (tid < head_dim) {
            uint64_t dst = ((uint64_t)kv_slot_idx * n_head_kv + bid) * head_dim + tid;
            v_cache[dst] = __float2half(val * inv);
        }
        return;
    }
}

extern "C" __global__ void relbias_sink_attn_gate(
    const float *q_cur,
    const float *r_cur,
    const float *sinks,
    const float *rel_bias,
    const __half *k_cache,
    const __half *v_cache,
    const float *gate_vec,
    const uint32_t *step_params,
    uint32_t is_swa,
    uint32_t sliding_window,
    uint32_t swa_cap,
    uint32_t rel_extent,
    uint32_t n_head,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t d_rel,
    float *attn_o
) {
    __shared__ float smem_r[3][16];
    __shared__ float smem_m[3][16];
    __shared__ float smem_l[3][16];
    __shared__ float smem_o[3][16][128];

    bool grouped3 = (gridDim.x == n_head_kv && n_head == 3u * n_head_kv);
    uint32_t h0 = grouped3 ? (blockIdx.x * 3u) : blockIdx.x;
    if (h0 >= n_head) {
        return;
    }
    uint32_t g_cnt = grouped3 ? 3u : 1u;
    uint32_t kv_h = grouped3 ? blockIdx.x : (h0 / (n_head / n_head_kv));
    uint32_t pos = step_params[1];
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;

    if (tid < g_cnt * d_rel) {
        uint32_t g = tid / d_rel;
        uint32_t d = tid - g * d_rel;
        smem_r[g][d] = r_cur[(h0 + g) * d_rel + d];
    }
    __syncthreads();

    const float log2e = 1.4426950408889634f;
    float inv_sqrt_dh = rsqrtf((float)head_dim);
    float4 qv0 = ((const float4 *)(q_cur + h0 * head_dim))[lane];
    float q00 = qv0.x * inv_sqrt_dh, q01 = qv0.y * inv_sqrt_dh, q02 = qv0.z * inv_sqrt_dh, q03 = qv0.w * inv_sqrt_dh;
    float q10 = 0.0f, q11 = 0.0f, q12 = 0.0f, q13 = 0.0f;
    float q20 = 0.0f, q21 = 0.0f, q22 = 0.0f, q23 = 0.0f;
    if (grouped3) {
        float4 qv1 = ((const float4 *)(q_cur + (h0 + 1u) * head_dim))[lane];
        q10 = qv1.x * inv_sqrt_dh; q11 = qv1.y * inv_sqrt_dh; q12 = qv1.z * inv_sqrt_dh; q13 = qv1.w * inv_sqrt_dh;
        float4 qv2 = ((const float4 *)(q_cur + (h0 + 2u) * head_dim))[lane];
        q20 = qv2.x * inv_sqrt_dh; q21 = qv2.y * inv_sqrt_dh; q22 = qv2.z * inv_sqrt_dh; q23 = qv2.w * inv_sqrt_dh;
    }

    uint32_t start_pos = (is_swa != 0u && pos >= sliding_window) ? (pos + 1u - sliding_window) : 0u;
    uint32_t n_attend = pos - start_pos + 1u;

    float m0 = -INFINITY, l0 = 0.0f, o00 = 0.0f, o01 = 0.0f, o02 = 0.0f, o03 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f, o10 = 0.0f, o11 = 0.0f, o12 = 0.0f, o13 = 0.0f;
    float m2 = -INFINITY, l2 = 0.0f, o20 = 0.0f, o21 = 0.0f, o22 = 0.0f, o23 = 0.0f;

    uint64_t kv_stride = (uint64_t)n_head_kv * head_dim;

    for (uint32_t idx = wid; idx < n_attend; idx += 16u) {
        uint32_t p = start_pos + idx;
        uint32_t slot = (is_swa != 0u) ? (p % swa_cap) : p;
        uint32_t dist = pos - p;

        uint64_t kv_base = (uint64_t)slot * kv_stride + (uint64_t)kv_h * head_dim + (uint64_t)lane * 4u;
        uint2 kpack = *(const uint2 *)(k_cache + kv_base);
        __half2 kh0, kh1;
        memcpy(&kh0, &kpack.x, 4);
        memcpy(&kh1, &kpack.y, 4);
        float2 kf0 = __half22float2(kh0);
        float2 kf1 = __half22float2(kh1);

        uint2 vpack = *(const uint2 *)(v_cache + kv_base);
        __half2 vh0, vh1;
        memcpy(&vh0, &vpack.x, 4);
        memcpy(&vh1, &vpack.y, 4);
        float2 vf0 = __half22float2(vh0);
        float2 vf1 = __half22float2(vh1);

        float rb_val = (dist < rel_extent && lane < d_rel) ? rel_bias[(uint64_t)dist * d_rel + lane] : 0.0f;

        float qk0 = warp_reduce_sum(fmaf(q00, kf0.x, fmaf(q01, kf0.y, fmaf(q02, kf1.x, q03 * kf1.y))));
        float b0 = (dist < rel_extent) ? warp_reduce_sum((lane < d_rel) ? (smem_r[0][lane] * rb_val) : 0.0f) : 0.0f;
        float s0 = qk0 + b0;
        float mn0 = (s0 > m0) ? s0 : m0;
        float al0 = (l0 > 0.0f) ? exp2f((m0 - mn0) * log2e) : 0.0f;
        float bt0 = exp2f((s0 - mn0) * log2e);
        l0 = l0 * al0 + bt0;
        o00 = fmaf(o00, al0, bt0 * vf0.x);
        o01 = fmaf(o01, al0, bt0 * vf0.y);
        o02 = fmaf(o02, al0, bt0 * vf1.x);
        o03 = fmaf(o03, al0, bt0 * vf1.y);
        m0 = mn0;

        if (grouped3) {
            float qk1 = warp_reduce_sum(fmaf(q10, kf0.x, fmaf(q11, kf0.y, fmaf(q12, kf1.x, q13 * kf1.y))));
            float b1 = (dist < rel_extent) ? warp_reduce_sum((lane < d_rel) ? (smem_r[1][lane] * rb_val) : 0.0f) : 0.0f;
            float s1 = qk1 + b1;
            float mn1 = (s1 > m1) ? s1 : m1;
            float al1 = (l1 > 0.0f) ? exp2f((m1 - mn1) * log2e) : 0.0f;
            float bt1 = exp2f((s1 - mn1) * log2e);
            l1 = l1 * al1 + bt1;
            o10 = fmaf(o10, al1, bt1 * vf0.x);
            o11 = fmaf(o11, al1, bt1 * vf0.y);
            o12 = fmaf(o12, al1, bt1 * vf1.x);
            o13 = fmaf(o13, al1, bt1 * vf1.y);
            m1 = mn1;

            float qk2 = warp_reduce_sum(fmaf(q20, kf0.x, fmaf(q21, kf0.y, fmaf(q22, kf1.x, q23 * kf1.y))));
            float b2 = (dist < rel_extent) ? warp_reduce_sum((lane < d_rel) ? (smem_r[2][lane] * rb_val) : 0.0f) : 0.0f;
            float s2 = qk2 + b2;
            float mn2 = (s2 > m2) ? s2 : m2;
            float al2 = (l2 > 0.0f) ? exp2f((m2 - mn2) * log2e) : 0.0f;
            float bt2 = exp2f((s2 - mn2) * log2e);
            l2 = l2 * al2 + bt2;
            o20 = fmaf(o20, al2, bt2 * vf0.x);
            o21 = fmaf(o21, al2, bt2 * vf0.y);
            o22 = fmaf(o22, al2, bt2 * vf1.x);
            o23 = fmaf(o23, al2, bt2 * vf1.y);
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

    uint32_t g = tid >> 7;
    uint32_t d = tid & 127u;
    if (g < g_cnt) {
        uint32_t h = h0 + g;
        float sink = sinks[h];
        float m_max = sink;
        for (uint32_t w = 0u; w < 16u; w++) {
            if (smem_l[g][w] > 0.0f && smem_m[g][w] > m_max) {
                m_max = smem_m[g][w];
            }
        }
        float denom = expf(sink - m_max);
        float acc = 0.0f;
        for (uint32_t w = 0u; w < 16u; w++) {
            if (smem_l[g][w] > 0.0f) {
                float sc = expf(smem_m[g][w] - m_max);
                denom += smem_l[g][w] * sc;
                acc = fmaf(smem_o[g][w][d], sc, acc);
            }
        }
        uint32_t out_idx = h * head_dim + d;
        attn_o[out_idx] = (acc / denom) * sigmoid_f32(gate_vec[out_idx]);
    }
}

extern "C" __global__ void moe_router_top8_f32(
    const float *w,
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
        const float4 *wr = (const float4 *)(w + (uint64_t)r * n_in);
        float acc = 0.0f;
        for (uint32_t i = tid; i < n4; i += 64u) {
            float4 xv = x4[i];
            float4 wv = wr[i];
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
        uint32_t c = __hip_atomic_fetch_add(done_cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_last = (c + 1u == gridDim.x) ? 1u : 0u;
    }
    __syncthreads();
    if (s_last == 0u || wid != 0u) {
        return;
    }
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

__device__ __forceinline__ float halfwarp_reduce_sum(float v) {
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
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
    float *out
) {
    uint32_t grp = threadIdx.x >> 2;
    uint32_t lane4 = threadIdx.x & 3u;
    uint32_t r = blockIdx.x * 32u + grp;
    if (r >= n_out) {
        return;
    }

    uint32_t nb = n_in >> 6;
    uint64_t row_bytes = (uint64_t)nb * 36ull;
    uint32_t blk = lane4 >> 1;
    uint32_t half_b = lane4 & 1u;
    uint32_t sub0 = half_b * 2u;
    const __fp16 *hin = (const __fp16 *)hidden_in;
    const float4 *cw4 = (const float4 *)conv_w;

    float total = 0.0f;
    for (uint32_t k = 0u; k < top_k; k++) {
        uint32_t e = sel_ids[k];
        float sc = (down_scales != nullptr) ? down_scales[e] : 1.0f;
        float wk = sel_weights[k] * sc;
        const uint8_t *exp_base = down_weights + (uint64_t)e * exp_byte_stride;
        const uint8_t *w0 = exp_base + (uint64_t)r * row_bytes;
        const half2_v *x2 = (const half2_v *)(hin + (uint64_t)k * n_in);

        float acc = 0.0f;
        for (uint32_t b = blk; b < nb; b += 2u) {
            const uint8_t *b0 = w0 + (uint64_t)b * 36ull;
            uint16_t d2;
            memcpy(&d2, b0 + sub0, 2);
            uint4 q;
            memcpy(&q, b0 + 4u + half_b * 16u, 16);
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

    total += __shfl_xor(total, 2, 32);
    total += __shfl_xor(total, 1, 32);
    if (lane4 == 0u) {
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
    const float4 *x4 = (const float4 *)moe_in;
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t nb = n_in >> 5;
    uint64_t row_bytes = (uint64_t)nb * 34ull;
    uint32_t g = lane >> 2;
    uint32_t t = lane & 3u;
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
        for (uint32_t b = g; b < nb; b += 8u) {
            uint32_t xbase = (b << 3) + (t << 1);
            float4 xv0 = x4[xbase];
            float4 xv1 = x4[xbase + 1u];
            acc_g += q8_0_block_quarter(wg + (uint64_t)b * 34ull, t, xv0, xv1);
            acc_u += q8_0_block_quarter(wu + (uint64_t)b * 34ull, t, xv0, xv1);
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
    float *out
) {
    uint32_t hw = threadIdx.x >> 4;
    uint32_t lane16 = threadIdx.x & 15u;
    uint32_t r = blockIdx.x * 8u + hw;
    if (r >= n_out) {
        return;
    }

    uint32_t nb = n_in >> 5;
    uint64_t row_bytes = (uint64_t)nb * 34ull;
    uint32_t g = lane16 >> 2;
    uint32_t t = lane16 & 3u;

    float total = 0.0f;

    for (uint32_t k = 0u; k < top_k; k++) {
        uint32_t e = sel_ids[k];
        float sc = (down_scales != nullptr) ? down_scales[e] : 1.0f;
        float wk = sel_weights[k] * sc;
        const uint8_t *exp_base = down_weights + (uint64_t)e * exp_byte_stride;
        const uint8_t *w0 = exp_base + (uint64_t)r * row_bytes;
        const float4 *x4 = (const float4 *)(hidden_in + (uint64_t)k * n_in);

        float acc = 0.0f;
        for (uint32_t b = g; b < nb; b += 4u) {
            uint32_t xbase = (b << 3) + (t << 1);
            float4 xv0 = x4[xbase];
            float4 xv1 = x4[xbase + 1u];
            acc += q8_0_block_quarter(w0 + (uint64_t)b * 34ull, t, xv0, xv1);
        }
        total = fmaf(acc, wk, total);
    }

    total = halfwarp_reduce_sum(total);
    if (lane16 == 0u) {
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
    float *out0,
    float *out1,
    float *out2
) {
    __shared__ float smem[8];
    uint32_t t = blockIdx.x;
    uint32_t c = blockIdx.y;
    if (t >= m_tokens) {
        return;
    }
    uint32_t tid = threadIdx.x;
    uint32_t n4 = n >> 2;
    const float *xb = (c == 0u) ? x0 : ((c == 1u) ? x1 : x2);
    const float *wb = (c == 0u) ? w0 : ((c == 1u) ? w1 : w2);
    float *ob = (c == 0u) ? out0 : ((c == 1u) ? out1 : out2);
    const float4 *x4 = (const float4 *)(xb + (uint64_t)t * n);
    const float4 *w4 = (const float4 *)wb;
    float4 *o4 = (float4 *)(ob + (uint64_t)t * n);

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

extern "C" __global__ void attn_res_mix_batch(
    const float *blocks,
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
    __shared__ float smem[5][8];
    __shared__ float inv_rms[16];
    __shared__ float scores[4][16];
    __shared__ float w_eff[4][16];

    uint32_t t = (only_last != 0u) ? (m_tokens - 1u) : blockIdx.x;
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
        const float4 *src4 = (const float4 *)((s < m_blocks) ? (blocks + (uint64_t)(m_blocks - 1u - s) * block_stride + tok_off) : (cur + tok_off));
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
            smem[0][wid] = sum_sq;
            smem[1][wid] = d0;
            if (n_queries > 1u) { smem[2][wid] = d1; }
            if (n_queries > 2u) { smem[3][wid] = d2; }
            if (n_queries > 3u) { smem[4][wid] = d3; }
        }
        __syncthreads();
        if (wid == 0u) {
            float tsq = (lane < 8u) ? smem[0][lane] : 0.0f;
            tsq += __shfl_xor(tsq, 4, 32);
            tsq += __shfl_xor(tsq, 2, 32);
            tsq += __shfl_xor(tsq, 1, 32);
            float inv = rsqrtf(tsq / (float)d_model + eps);
            float td0 = (lane < 8u) ? smem[1][lane] : 0.0f;
            td0 += __shfl_xor(td0, 4, 32);
            td0 += __shfl_xor(td0, 2, 32);
            td0 += __shfl_xor(td0, 1, 32);
            if (lane == 0u) {
                inv_rms[s] = inv;
                scores[0][s] = (td0 * inv) * inv_sqrt_d;
            }
            if (n_queries > 1u) {
                float td1 = (lane < 8u) ? smem[2][lane] : 0.0f;
                td1 += __shfl_xor(td1, 4, 32);
                td1 += __shfl_xor(td1, 2, 32);
                td1 += __shfl_xor(td1, 1, 32);
                if (lane == 0u) { scores[1][s] = (td1 * inv) * inv_sqrt_d; }
            }
            if (n_queries > 2u) {
                float td2 = (lane < 8u) ? smem[3][lane] : 0.0f;
                td2 += __shfl_xor(td2, 4, 32);
                td2 += __shfl_xor(td2, 2, 32);
                td2 += __shfl_xor(td2, 1, 32);
                if (lane == 0u) { scores[2][s] = (td2 * inv) * inv_sqrt_d; }
            }
            if (n_queries > 3u) {
                float td3 = (lane < 8u) ? smem[4][lane] : 0.0f;
                td3 += __shfl_xor(td3, 4, 32);
                td3 += __shfl_xor(td3, 2, 32);
                td3 += __shfl_xor(td3, 1, 32);
                if (lane == 0u) { scores[3][s] = (td3 * inv) * inv_sqrt_d; }
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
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
    __syncthreads();

    uint64_t out_tok_off = (only_last != 0u) ? 0ull : tok_off;
    uint64_t out_q_stride = (only_last != 0u) ? (uint64_t)d_model : block_stride;
    uint64_t out_q_stride4 = out_q_stride >> 2;

    for (uint32_t q = 0u; q < n_queries; q++) {
        float4 *dst4 = (float4 *)(out + (uint64_t)q * out_q_stride + out_tok_off);
        float out_sum_sq = 0.0f;
        for (uint32_t i = tid; i < n4; i += 256u) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint32_t s = 0u; s < n_states; s++) {
                const float4 *src4 = (const float4 *)((s < m_blocks) ? (blocks + (uint64_t)(m_blocks - 1u - s) * block_stride + tok_off) : (cur + tok_off));
                float4 v = src4[i];
                float w = w_eff[q][s];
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
            float total_out_sq = block_reduce_sum_256(out_sum_sq, smem[0]);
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
    }
}

__device__ __forceinline__ void store_f4_as_h4_base(__fp16 *dst, float4 v) {
    half2_v h0 = {(__fp16)v.x, (__fp16)v.y};
    half2_v h1 = {(__fp16)v.z, (__fp16)v.w};
    uint2 p;
    memcpy(&p.x, &h0, 4);
    memcpy(&p.y, &h1, 4);
    *(uint2 *)dst = p;
}

extern "C" __global__ void rmsnorm_inv_pair_batch(
    const float *a,
    const float *b,
    uint32_t m_tokens,
    uint32_t d_model,
    float eps,
    float *inv_out
) {
    __shared__ float smem[8];
    uint32_t t = blockIdx.x;
    uint32_t half = blockIdx.y;
    if (t >= m_tokens) {
        return;
    }
    uint32_t tid = threadIdx.x;
    uint32_t n4 = d_model >> 2;
    const float4 *src4 = (const float4 *)(((half == 0u) ? a : b) + (uint64_t)t * d_model);

    float sum_sq = 0.0f;
    for (uint32_t i = tid; i < n4; i += 256u) {
        float4 v = src4[i];
        sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
    }
    float total_sq = block_reduce_sum_256(sum_sq, smem);
    if (tid == 0u) {
        inv_out[half * m_tokens + t] = rsqrtf(total_sq / (float)d_model + eps);
    }
}

extern "C" __global__ void loop_ctrl_down_batch(
    const float *w,
    const float *a,
    const float *b,
    const float *inv_ab,
    uint32_t M,
    uint32_t N,
    uint32_t d_model,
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

    uint32_t m0 = blockIdx.y * 32u;
    uint32_t n0 = blockIdx.x * 32u;
    uint32_t m_tile = (m0 + 32u <= M) ? 32u : (M - m0);
    uint32_t m_pad16 = (m_tile + 15u) & ~15u;
    bool do_m = wm < m_tile;

    uint32_t K = 2u * d_model;
    float8_v acc_a = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float8_v acc_b = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t k0 = 0u; k0 < d_model; k0 += 64u) {
        for (uint32_t idx = tid; idx < m_pad16 * 16u; idx += 128u) {
            uint32_t r = idx >> 4;
            uint32_t c4 = (idx & 15u) << 2;
            if (r < m_tile && k0 + c4 < d_model) {
                store_f4_as_h4_base(&sA[r][c4], *(const float4 *)(a + (uint64_t)(m0 + r) * d_model + k0 + c4));
            } else {
                *(uint2 *)&sA[r][c4] = make_uint2(0u, 0u);
            }
        }
        for (uint32_t idx = tid; idx < 32u * 16u; idx += 128u) {
            uint32_t r = idx >> 4;
            uint32_t c4 = (idx & 15u) << 2;
            uint32_t gn = n0 + r;
            if (gn < N && k0 + c4 < d_model) {
                store_f4_as_h4_base(&sB[r][c4], *(const float4 *)(w + (uint64_t)gn * K + k0 + c4));
            } else {
                *(uint2 *)&sB[r][c4] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        if (do_m) {
            #pragma unroll
            for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
                acc_a = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                    load_half16_aligned(&sA[wm + lr][ks]),
                    load_half16_aligned(&sB[wn + lr][ks]),
                    acc_a
                );
            }
        }
        __syncthreads();
    }

    for (uint32_t k0 = 0u; k0 < d_model; k0 += 64u) {
        for (uint32_t idx = tid; idx < m_pad16 * 16u; idx += 128u) {
            uint32_t r = idx >> 4;
            uint32_t c4 = (idx & 15u) << 2;
            if (r < m_tile && k0 + c4 < d_model) {
                store_f4_as_h4_base(&sA[r][c4], *(const float4 *)(b + (uint64_t)(m0 + r) * d_model + k0 + c4));
            } else {
                *(uint2 *)&sA[r][c4] = make_uint2(0u, 0u);
            }
        }
        for (uint32_t idx = tid; idx < 32u * 16u; idx += 128u) {
            uint32_t r = idx >> 4;
            uint32_t c4 = (idx & 15u) << 2;
            uint32_t gn = n0 + r;
            if (gn < N && k0 + c4 < d_model) {
                store_f4_as_h4_base(&sB[r][c4], *(const float4 *)(w + (uint64_t)gn * K + d_model + k0 + c4));
            } else {
                *(uint2 *)&sB[r][c4] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        if (do_m) {
            #pragma unroll
            for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
                acc_b = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                    load_half16_aligned(&sA[wm + lr][ks]),
                    load_half16_aligned(&sB[wn + lr][ks]),
                    acc_b
                );
            }
        }
        __syncthreads();
    }

    uint32_t half_id = lane >> 4;
    uint32_t c = n0 + wn + lr;
    if (c < N) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            uint32_t r = m0 + wm + (uint32_t)i * 2u + half_id;
            if (r < M) {
                out[(uint64_t)r * N + c] = acc_a[i] * inv_ab[r] + acc_b[i] * inv_ab[M + r];
            }
        }
    }
}

extern "C" __global__ void cast_f32_to_f16(const float *src, __fp16 *dst, uint32_t n) {
    uint32_t i4 = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t idx = i4 << 2;
    if (idx < n) {
        float4 v = *(const float4 *)(src + idx);
        store_f4_as_h4_base(dst + idx, v);
    }
}

extern "C" __global__ void gemm_f32_batch(
    const float *w,
    const float *x,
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

    uint32_t m0 = blockIdx.y * 32u;
    uint32_t n0 = blockIdx.x * 32u;
    uint32_t m_tile = (m0 + 32u <= M) ? 32u : (M - m0);
    uint32_t m_pad16 = (m_tile + 15u) & ~15u;
    bool do_m = wm < m_tile;

    float8_v acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t k0 = 0u; k0 < K; k0 += 64u) {
        for (uint32_t idx = tid; idx < m_pad16 * 16u; idx += 128u) {
            uint32_t r = idx >> 4;
            uint32_t c4 = (idx & 15u) << 2;
            if (r < m_tile && k0 + c4 < K) {
                float4 v = *(const float4 *)(x + (uint64_t)(m0 + r) * K + k0 + c4);
                store_f4_as_h4_base(&sA[r][c4], v);
            } else {
                *(uint2 *)&sA[r][c4] = make_uint2(0u, 0u);
            }
        }
        for (uint32_t idx = tid; idx < 32u * 16u; idx += 128u) {
            uint32_t r = idx >> 4;
            uint32_t c4 = (idx & 15u) << 2;
            uint32_t gn = n0 + r;
            if (gn < N && k0 + c4 < K) {
                float4 v = *(const float4 *)(w + (uint64_t)gn * K + k0 + c4);
                store_f4_as_h4_base(&sB[r][c4], v);
            } else {
                *(uint2 *)&sB[r][c4] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        if (do_m) {
            #pragma unroll
            for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
                half16_v a = load_half16_aligned(&sA[wm + lr][ks]);
                half16_v b = load_half16_aligned(&sB[wn + lr][ks]);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
            }
        }
        __syncthreads();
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

extern "C" __global__ void gemm_bf16_batch(
    const uint16_t *w,
    const float *x,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float *out
) {
    __shared__ float sA[32][17];
    __shared__ float sB[32][17];

    uint32_t tid = threadIdx.x;
    uint32_t ty = tid >> 3;
    uint32_t tx = tid & 7u;
    uint32_t m0 = blockIdx.y * 32u;
    uint32_t n0 = blockIdx.x * 32u;

    float acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            acc[i][j] = 0.0f;
        }
    }

    for (uint32_t k0 = 0u; k0 < K; k0 += 16u) {
        for (uint32_t idx = tid; idx < 32u * 4u; idx += 128u) {
            uint32_t r = idx >> 2;
            uint32_t c4 = (idx & 3u) << 2;
            uint32_t gm = m0 + r;
            if (gm < M && k0 + c4 < K) {
                float4 v = *(const float4 *)(x + (uint64_t)gm * K + k0 + c4);
                sA[r][c4 + 0u] = v.x;
                sA[r][c4 + 1u] = v.y;
                sA[r][c4 + 2u] = v.z;
                sA[r][c4 + 3u] = v.w;
            } else {
                sA[r][c4 + 0u] = 0.0f;
                sA[r][c4 + 1u] = 0.0f;
                sA[r][c4 + 2u] = 0.0f;
                sA[r][c4 + 3u] = 0.0f;
            }
            uint32_t gn = n0 + r;
            if (gn < N && k0 + c4 < K) {
                uint2 p = *(const uint2 *)(w + (uint64_t)gn * K + k0 + c4);
                sB[r][c4 + 0u] = bf16_to_f32((uint16_t)(p.x & 0xFFFFu));
                sB[r][c4 + 1u] = bf16_to_f32((uint16_t)(p.x >> 16));
                sB[r][c4 + 2u] = bf16_to_f32((uint16_t)(p.y & 0xFFFFu));
                sB[r][c4 + 3u] = bf16_to_f32((uint16_t)(p.y >> 16));
            } else {
                sB[r][c4 + 0u] = 0.0f;
                sB[r][c4 + 1u] = 0.0f;
                sB[r][c4 + 2u] = 0.0f;
                sB[r][c4 + 3u] = 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t k = 0u; k < 16u; k++) {
            float a0 = sA[ty * 2u + 0u][k];
            float a1 = sA[ty * 2u + 1u][k];
            float b0 = sB[tx * 4u + 0u][k];
            float b1 = sB[tx * 4u + 1u][k];
            float b2 = sB[tx * 4u + 2u][k];
            float b3 = sB[tx * 4u + 3u][k];
            acc[0][0] = fmaf(a0, b0, acc[0][0]);
            acc[0][1] = fmaf(a0, b1, acc[0][1]);
            acc[0][2] = fmaf(a0, b2, acc[0][2]);
            acc[0][3] = fmaf(a0, b3, acc[0][3]);
            acc[1][0] = fmaf(a1, b0, acc[1][0]);
            acc[1][1] = fmaf(a1, b1, acc[1][1]);
            acc[1][2] = fmaf(a1, b2, acc[1][2]);
            acc[1][3] = fmaf(a1, b3, acc[1][3]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t i = 0u; i < 2u; i++) {
        uint32_t gm = m0 + ty * 2u + i;
        if (gm < M) {
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; j++) {
                uint32_t gn = n0 + tx * 4u + j;
                if (gn < N) {
                    out[(uint64_t)gm * N + gn] = acc[i][j];
                }
            }
        }
    }
}

extern "C" __global__ void loop_ctrl_apply_batch(
    float *cur,
    const float *msg,
    const float *w_gain,
    const float *w_forget,
    const float *h,
    uint32_t M,
    uint32_t gate_rank,
    uint32_t d_model
) {
    __shared__ __fp16 sH[64][72];
    __shared__ __fp16 sW[64][72];

    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t wm = (wid >> 1) * 32u;
    uint32_t wn = (wid & 1u) * 32u;
    uint32_t lr = lane & 15u;

    uint32_t m0 = blockIdx.y * 64u;
    uint32_t n0 = blockIdx.x * 64u;
    uint32_t m_tile = (m0 + 64u <= M) ? 64u : (M - m0);
    uint32_t m_pad16 = (m_tile + 15u) & ~15u;
    bool do_m0 = wm < m_tile;
    bool do_m1 = (wm + 16u) < m_tile;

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
            uint32_t c4 = (idx & 15u) << 2;
            uint32_t gn = n0 + r;
            if (gn < d_model && k0 + c4 < gate_rank) {
                float4 gv = *(const float4 *)(w_gain + (uint64_t)gn * gate_rank + k0 + c4);
                store_f4_as_h4_base(&sW[r][c4], gv);
            } else {
                *(uint2 *)&sW[r][c4] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        if (do_m0) {
            #pragma unroll
            for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
                half16_v h0 = load_half16_aligned(&sH[wm + lr][ks]);
                half16_v w0 = load_half16_aligned(&sW[wn + lr][ks]);
                half16_v w1 = load_half16_aligned(&sW[wn + 16u + lr][ks]);
                ga[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(h0, w0, ga[0][0]);
                ga[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(h0, w1, ga[0][1]);
                if (do_m1) {
                    half16_v h1 = load_half16_aligned(&sH[wm + 16u + lr][ks]);
                    ga[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(h1, w0, ga[1][0]);
                    ga[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(h1, w1, ga[1][1]);
                }
            }
        }
        __syncthreads();

        for (uint32_t idx = tid; idx < 64u * 16u; idx += 128u) {
            uint32_t r = idx >> 4;
            uint32_t c4 = (idx & 15u) << 2;
            uint32_t gn = n0 + r;
            if (gn < d_model && k0 + c4 < gate_rank) {
                float4 fv = *(const float4 *)(w_forget + (uint64_t)gn * gate_rank + k0 + c4);
                store_f4_as_h4_base(&sW[r][c4], fv);
            } else {
                *(uint2 *)&sW[r][c4] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        if (do_m0) {
            #pragma unroll
            for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
                half16_v h0 = load_half16_aligned(&sH[wm + lr][ks]);
                half16_v w0 = load_half16_aligned(&sW[wn + lr][ks]);
                half16_v w1 = load_half16_aligned(&sW[wn + 16u + lr][ks]);
                fa[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(h0, w0, fa[0][0]);
                fa[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(h0, w1, fa[0][1]);
                if (do_m1) {
                    half16_v h1 = load_half16_aligned(&sH[wm + 16u + lr][ks]);
                    fa[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(h1, w0, fa[1][0]);
                    fa[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(h1, w1, fa[1][1]);
                }
            }
        }
        __syncthreads();
    }

    uint32_t half_id = lane >> 4;
    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
        #pragma unroll
        for (int ni = 0; ni < 2; ni++) {
            uint32_t gn = n0 + wn + ni * 16u + lr;
            if (gn < d_model) {
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    uint32_t gm = m0 + wm + mi * 16u + i * 2u + half_id;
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

extern "C" __global__ void gemm_q8_0_wmma_128(
    const uint8_t *w,
    const float *x,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float *out
) {
    __shared__ __fp16 sA[128][40];
    __shared__ __fp16 sB[128][40];

    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t wm = (wid >> 1) * 32u;
    uint32_t wn = (wid & 1u) * 64u;
    uint32_t lr = lane & 15u;

    uint32_t m0 = blockIdx.y * 128u;
    uint32_t n0 = blockIdx.x * 128u;
    uint32_t m_tile = (m0 + 128u <= M) ? 128u : (M - m0);
    uint32_t m_pad16 = (m_tile + 15u) & ~15u;
    uint32_t nb = K >> 5;
    uint64_t row_bytes = (uint64_t)nb * 34ull;

    float8_v acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            acc[i][j] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    bool do_m0 = wm < m_tile;
    bool do_m1 = (wm + 16u) < m_tile;

    uint32_t br0 = tid >> 2;
    uint32_t br1 = br0 + 64u;
    uint32_t q8 = tid & 3u;
    uint32_t q_off = q8 << 3;
    bool v0 = (n0 + br0) < N;
    bool v1 = (n0 + br1) < N;
    const uint8_t *pw0 = w + (uint64_t)(n0 + br0) * row_bytes;
    const uint8_t *pw1 = w + (uint64_t)(n0 + br1) * row_bytes;

    __fp16 dh0, dh1;
    uint32_t q00, q01, q10, q11;
    load_q8_quarter_regs(pw0, q_off, v0, dh0, q00, q01);
    load_q8_quarter_regs(pw1, q_off, v1, dh1, q10, q11);

    for (uint32_t b = 0u; b < nb; b++) {
        uint32_t k0 = b << 5;
        for (uint32_t idx = tid; idx < m_pad16 * 8u; idx += 256u) {
            uint32_t r = idx >> 3;
            uint32_t c4 = (idx & 7u) << 2;
            if (r < m_tile) {
                float4 v = *(const float4 *)(x + (uint64_t)(m0 + r) * K + k0 + c4);
                store_f4_as_h4_base(&sA[r][c4], v);
            } else {
                *(uint2 *)&sA[r][c4] = make_uint2(0u, 0u);
            }
        }
        unpack_q8_quarter_h8(&sB[br0][q_off], dh0, q00, q01);
        unpack_q8_quarter_h8(&sB[br1][q_off], dh1, q10, q11);
        __syncthreads();

        if (b + 1u < nb) {
            uint64_t next_off = (uint64_t)(b + 1u) * 34ull;
            load_q8_quarter_regs(pw0 + next_off, q_off, v0, dh0, q00, q01);
            load_q8_quarter_regs(pw1 + next_off, q_off, v1, dh1, q10, q11);
        }

        if (do_m0) {
            #pragma unroll
            for (uint32_t ks = 0u; ks < 32u; ks += 16u) {
                half16_v a0 = load_half16_aligned(&sA[wm + lr][ks]);
                half16_v b0 = load_half16_aligned(&sB[wn + lr][ks]);
                half16_v b1 = load_half16_aligned(&sB[wn + 16u + lr][ks]);
                half16_v b2 = load_half16_aligned(&sB[wn + 32u + lr][ks]);
                half16_v b3 = load_half16_aligned(&sB[wn + 48u + lr][ks]);
                acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[0][0]);
                acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, acc[0][1]);
                acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b2, acc[0][2]);
                acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b3, acc[0][3]);
                if (do_m1) {
                    half16_v a1 = load_half16_aligned(&sA[wm + 16u + lr][ks]);
                    acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, acc[1][0]);
                    acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[1][1]);
                    acc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b2, acc[1][2]);
                    acc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b3, acc[1][3]);
                }
            }
        }
        __syncthreads();
    }

    uint32_t half_id = lane >> 4;
    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {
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

extern "C" __global__ void gemm_q8_0_wmma(
    const uint8_t *w,
    const float *x,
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

    uint32_t m0 = blockIdx.y * 64u;
    uint32_t n0 = blockIdx.x * 64u;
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
        for (uint32_t idx = tid; idx < m_pad16 * 16u; idx += 128u) {
            uint32_t r = idx >> 4;
            uint32_t c4 = (idx & 15u) << 2;
            if (r < m_tile && c4 < k_lim) {
                float4 v = *(const float4 *)(x + (uint64_t)(m0 + r) * K + k0 + c4);
                half2_v h0 = {(__fp16)v.x, (__fp16)v.y};
                half2_v h1 = {(__fp16)v.z, (__fp16)v.w};
                uint2 p;
                memcpy(&p.x, &h0, 4);
                memcpy(&p.y, &h1, 4);
                *(uint2 *)&sA[r][c4] = p;
            } else {
                *(uint2 *)&sA[r][c4] = make_uint2(0u, 0u);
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
                memcpy(&dh, bp, 2);
                half2_v dh2 = {dh, dh};
                uint32_t q_off = (ql & 3u) << 3;
                uint32_t q0, q1;
                memcpy(&q0, bp + 2u + q_off, 4);
                memcpy(&q1, bp + 6u + q_off, 4);
                half2_v v0 = i8x2_to_h2_scaled((int8_t)(q0 & 0xFFu), (int8_t)((q0 >> 8) & 0xFFu), dh2);
                half2_v v1 = i8x2_to_h2_scaled((int8_t)((q0 >> 16) & 0xFFu), (int8_t)((q0 >> 24) & 0xFFu), dh2);
                half2_v v2 = i8x2_to_h2_scaled((int8_t)(q1 & 0xFFu), (int8_t)((q1 >> 8) & 0xFFu), dh2);
                half2_v v3 = i8x2_to_h2_scaled((int8_t)((q1 >> 16) & 0xFFu), (int8_t)((q1 >> 24) & 0xFFu), dh2);
                uint4 pack;
                memcpy(&pack.x, &v0, 4);
                memcpy(&pack.y, &v1, 4);
                memcpy(&pack.z, &v2, 4);
                memcpy(&pack.w, &v3, 4);
                *(uint4 *)&sB[r][c8] = pack;
            } else {
                *(uint4 *)&sB[r][c8] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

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
        __syncthreads();
    }

    uint32_t half_id = lane >> 4;
    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
        #pragma unroll
        for (int ni = 0; ni < 2; ni++) {
            uint32_t c = n0 + wn + ni * 16u + lr;
            if (c < N) {
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    uint32_t r = m0 + wm + mi * 16u + i * 2u + half_id;
                    if (r < M) {
                        out[(uint64_t)r * N + c] = acc[mi][ni][i];
                    }
                }
            }
        }
    }
}

extern "C" __global__ void qk_conv_clip_vnorm_kv_store_batch(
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
    __half *k_cache,
    __half *v_cache,
    uint32_t pos0,
    uint32_t m_tokens,
    uint32_t is_swa,
    uint32_t swa_cap,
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
    __shared__ float smem[4];
    uint32_t bid = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t q_dim = n_head * head_dim;
    uint32_t kv_dim = n_head_kv * head_dim;
    uint32_t rel_dim = n_head * d_rel;

    if (bid < n_head) {
        uint32_t hbase = bid * head_dim;
        float clip_w = (tid < head_dim) ? q_clip[hbase + tid] : 0.0f;
        for (uint32_t t = 0u; t < m_tokens; t++) {
            uint32_t pos = pos0 + t;
            float ratio = (float)(pos + 1u) / log_scale_floor;
            float tau = (is_swa != 0u || ratio <= 1.0f) ? 1.0f : (1.0f + log_scale_alpha * logf(ratio));
            uint64_t off = (uint64_t)t * q_dim + hbase + tid;
            float val = (tid < head_dim) ? (q_cur[off] * clip_w) : 0.0f;
            float total_sq = block_reduce_sum_128(val * val, smem);
            float norm = sqrtf(total_sq);
            float factor = (norm > qk_clip_thr) ? (qk_clip_thr / norm) : 1.0f;
            if (tid < head_dim) {
                q_cur[off] = (val * factor) * tau;
            }
        }
        return;
    }
    bid -= n_head;

    if (bid < n_head_kv) {
        uint32_t c = bid * head_dim + tid;
        float p0 = 0.0f;
        float p1 = 0.0f;
        float p2 = 0.0f;
        float4 wv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tid < head_dim) {
            uint32_t s = c * 3u;
            p0 = k_conv_state[s];
            p1 = k_conv_state[s + 1u];
            p2 = k_conv_state[s + 2u];
            wv = ((const float4 *)k_conv_w)[c];
        }
        for (uint32_t t = 0u; t < m_tokens; t++) {
            float val = 0.0f;
            if (tid < head_dim) {
                float p3 = k_raw[(uint64_t)t * kv_dim + c];
                float sv = fmaf(p0, wv.x, fmaf(p1, wv.y, fmaf(p2, wv.z, p3 * wv.w)));
                if (k_dyn != nullptr) {
                    float4 dv = ((const float4 *)k_dyn)[(uint64_t)t * n_head_kv + bid];
                    float dynv = fmaf(p3, dv.x, fmaf(p2, dv.y, fmaf(p1, dv.z, p0 * dv.w)));
                    val = (p3 + sv + dynv) * (1.0f / 3.0f);
                } else {
                    val = (p3 + sv) * 0.44721359549995793f;
                }
                p0 = p1;
                p1 = p2;
                p2 = p3;
            }
            float total_sq = block_reduce_sum_128(val * val, smem);
            float norm = sqrtf(total_sq);
            float factor = (norm > qk_clip_thr) ? (qk_clip_thr / norm) : 1.0f;
            if (tid < head_dim) {
                uint32_t pos = pos0 + t;
                uint32_t slot = (is_swa != 0u) ? (pos % swa_cap) : pos;
                uint64_t dst = ((uint64_t)slot * n_head_kv + bid) * head_dim + tid;
                k_cache[dst] = __float2half(val * factor);
            }
        }
        if (tid < head_dim) {
            uint32_t s = c * 3u;
            k_conv_state[s] = p0;
            k_conv_state[s + 1u] = p1;
            k_conv_state[s + 2u] = p2;
        }
        return;
    }
    bid -= n_head_kv;

    if (bid < n_head_kv) {
        uint32_t c = bid * head_dim + tid;
        float p0 = 0.0f;
        float p1 = 0.0f;
        float p2 = 0.0f;
        float4 wv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tid < head_dim) {
            uint32_t s = c * 3u;
            p0 = v_conv_state[s];
            p1 = v_conv_state[s + 1u];
            p2 = v_conv_state[s + 2u];
            wv = ((const float4 *)v_conv_w)[c];
        }
        for (uint32_t t = 0u; t < m_tokens; t++) {
            float val = 0.0f;
            if (tid < head_dim) {
                float p3 = v_raw[(uint64_t)t * kv_dim + c];
                float sv = fmaf(p0, wv.x, fmaf(p1, wv.y, fmaf(p2, wv.z, p3 * wv.w)));
                if (v_dyn != nullptr) {
                    float4 dv = ((const float4 *)v_dyn)[(uint64_t)t * n_head_kv + bid];
                    float dynv = fmaf(p3, dv.x, fmaf(p2, dv.y, fmaf(p1, dv.z, p0 * dv.w)));
                    val = (p3 + sv + dynv) * (1.0f / 3.0f);
                } else {
                    val = (p3 + sv) * 0.44721359549995793f;
                }
                p0 = p1;
                p1 = p2;
                p2 = p3;
            }
            float total_sq = block_reduce_sum_128(val * val, smem);
            float inv = rsqrtf(total_sq / (float)head_dim + eps);
            if (tid < head_dim) {
                uint32_t pos = pos0 + t;
                uint32_t slot = (is_swa != 0u) ? (pos % swa_cap) : pos;
                uint64_t dst = ((uint64_t)slot * n_head_kv + bid) * head_dim + tid;
                v_cache[dst] = __float2half(val * inv);
            }
        }
        if (tid < head_dim) {
            uint32_t s = c * 3u;
            v_conv_state[s] = p0;
            v_conv_state[s + 1u] = p1;
            v_conv_state[s + 2u] = p2;
        }
        return;
    }
    bid -= n_head_kv;

    if (bid < n_head && tid < 32u) {
        uint32_t rbase = bid * d_rel;
        float clip_w = (tid < d_rel) ? rel_clip[rbase + tid] : 0.0f;
        for (uint32_t t = 0u; t < m_tokens; t++) {
            uint32_t pos = pos0 + t;
            float ratio = (float)(pos + 1u) / log_scale_floor;
            float tau = (is_swa != 0u || ratio <= 1.0f) ? 1.0f : (1.0f + log_scale_alpha * logf(ratio));
            uint64_t off = (uint64_t)t * rel_dim + rbase + tid;
            float val = (tid < d_rel) ? (r_cur[off] * clip_w) : 0.0f;
            float total_sq = warp_reduce_sum(val * val);
            float norm = sqrtf(total_sq);
            float factor = (norm > rel_clip_thr) ? (rel_clip_thr / norm) : 1.0f;
            if (tid < d_rel) {
                r_cur[off] = (val * factor) * tau;
            }
        }
    }
}

extern "C" __global__ void relbias_sink_attn_gate_batch(
    const float *q_cur,
    const float *r_cur,
    const float *sinks,
    const float *rel_bias,
    const __half *k_cache,
    const __half *v_cache,
    const float *gate_vec,
    uint32_t pos0,
    uint32_t m_tokens,
    uint32_t is_swa,
    uint32_t sliding_window,
    uint32_t swa_cap,
    uint32_t rel_extent,
    uint32_t n_head,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t d_rel,
    float *attn_o
) {
    __shared__ __fp16 sQ[32][136];
    __shared__ float sR[32][16];
    __shared__ __fp16 sK[16][136];
    __shared__ __fp16 sVt[128][24];
    __shared__ __fp16 sP[4][16][24];

    uint32_t h = blockIdx.x;
    if (h >= n_head) {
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
    uint32_t group = n_head / n_head_kv;
    uint32_t kv_h = h / group;
    uint32_t q_dim = n_head * head_dim;
    uint32_t rel_dim = n_head * d_rel;
    float inv_sqrt_dh = rsqrtf((float)head_dim);

    for (uint32_t idx = tid; idx < 32u * 32u; idx += 128u) {
        uint32_t qm = idx >> 5;
        uint32_t d4 = (idx & 31u) << 2;
        uint32_t t = t_base + qm;
        if (t < m_tokens) {
            float4 qv = *(const float4 *)(q_cur + (uint64_t)t * q_dim + (uint64_t)h * head_dim + d4);
            half2_v h0 = {(__fp16)(qv.x * inv_sqrt_dh), (__fp16)(qv.y * inv_sqrt_dh)};
            half2_v h1 = {(__fp16)(qv.z * inv_sqrt_dh), (__fp16)(qv.w * inv_sqrt_dh)};
            uint2 p;
            memcpy(&p.x, &h0, 4);
            memcpy(&p.y, &h1, 4);
            *(uint2 *)&sQ[qm][d4] = p;
        } else {
            *(uint2 *)&sQ[qm][d4] = make_uint2(0u, 0u);
        }
    }
    if (tid < 32u * 4u) {
        uint32_t qm = tid >> 2;
        uint32_t c4 = (tid & 3u) << 2;
        uint32_t t = t_base + qm;
        if (t < m_tokens) {
            float4 rv = *(const float4 *)(r_cur + (uint64_t)t * rel_dim + (uint64_t)h * d_rel + c4);
            *(float4 *)&sR[qm][c4] = rv;
        } else {
            *(float4 *)&sR[qm][c4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    __syncthreads();

    uint32_t wm = (wid >> 1) * 16u;
    uint32_t wd = (wid & 1u) * 64u;
    float m_row[8];
    float l_row[8];
    float8_v o_frag[4];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint32_t qm = wm + (uint32_t)i * 2u + half_id;
        uint32_t t = t_base + qm;
        m_row[i] = (t < m_tokens) ? sinks[(uint64_t)t * n_head + h] : 0.0f;
        l_row[i] = 1.0f;
    }
    #pragma unroll
    for (int dt = 0; dt < 4; dt++) {
        o_frag[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    uint32_t t_last = (t_base + 31u < m_tokens) ? (t_base + 31u) : (m_tokens - 1u);
    uint32_t p_first = pos0 + t_base;
    uint32_t blk_start = (is_swa != 0u && p_first >= sliding_window) ? (p_first + 1u - sliding_window) : 0u;
    uint32_t blk_end = pos0 + t_last;
    uint64_t kv_stride = (uint64_t)n_head_kv * head_dim;

    for (uint32_t p0 = blk_start; p0 <= blk_end; p0 += 16u) {
        for (uint32_t idx = tid; idx < 16u * 32u; idx += 128u) {
            uint32_t j = idx >> 5;
            uint32_t l = idx & 31u;
            uint32_t p = p0 + j;
            if (p <= blk_end) {
                uint32_t slot = (is_swa != 0u) ? (p % swa_cap) : p;
                uint64_t kv_base = (uint64_t)slot * kv_stride + (uint64_t)kv_h * head_dim + (uint64_t)l * 4u;
                uint2 kp = *(const uint2 *)(k_cache + kv_base);
                *(uint2 *)&sK[j][l * 4u] = kp;
                const __fp16 *vp = (const __fp16 *)(v_cache + kv_base);
                sVt[l * 4u + 0u][j] = vp[0];
                sVt[l * 4u + 1u][j] = vp[1];
                sVt[l * 4u + 2u][j] = vp[2];
                sVt[l * 4u + 3u][j] = vp[3];
            } else {
                *(uint2 *)&sK[j][l * 4u] = make_uint2(0u, 0u);
                sVt[l * 4u + 0u][j] = (__fp16)0.0f;
                sVt[l * 4u + 1u][j] = (__fp16)0.0f;
                sVt[l * 4u + 2u][j] = (__fp16)0.0f;
                sVt[l * 4u + 3u][j] = (__fp16)0.0f;
            }
        }
        __syncthreads();

        if (t_base + wm < m_tokens && p0 <= pos0 + t_base + wm + 15u) {
            float8_v s_frag = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (uint32_t ds = 0u; ds < 128u; ds += 16u) {
                half16_v qf = load_half16_aligned(&sQ[wm + lr][ds]);
                half16_v kf = load_half16_aligned(&sK[lr][ds]);
                s_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf, kf, s_frag);
            }

            uint32_t p = p0 + lr;
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                uint32_t local_m = (uint32_t)i * 2u + half_id;
                uint32_t qm = wm + local_m;
                uint32_t t = t_base + qm;
                uint32_t my_pos = pos0 + t;
                uint32_t my_start = (is_swa != 0u && my_pos >= sliding_window) ? (my_pos + 1u - sliding_window) : 0u;
                bool valid = (t < m_tokens) && (p <= my_pos) && (p >= my_start);
                float score = -INFINITY;
                if (valid) {
                    uint32_t dist = my_pos - p;
                    float bias = 0.0f;
                    if (dist < rel_extent) {
                        const float4 *rb4 = (const float4 *)(rel_bias + (uint64_t)dist * d_rel);
                        const float4 *rr4 = (const float4 *)sR[qm];
                        float4 b0 = rb4[0]; float4 r0 = rr4[0];
                        float4 b1 = rb4[1]; float4 r1 = rr4[1];
                        float4 b2 = rb4[2]; float4 r2 = rr4[2];
                        float4 b3 = rb4[3]; float4 r3 = rr4[3];
                        bias = fmaf(r0.x, b0.x, fmaf(r0.y, b0.y, fmaf(r0.z, b0.z, fmaf(r0.w, b0.w, bias))));
                        bias = fmaf(r1.x, b1.x, fmaf(r1.y, b1.y, fmaf(r1.z, b1.z, fmaf(r1.w, b1.w, bias))));
                        bias = fmaf(r2.x, b2.x, fmaf(r2.y, b2.y, fmaf(r2.z, b2.z, fmaf(r2.w, b2.w, bias))));
                        bias = fmaf(r3.x, b3.x, fmaf(r3.y, b3.y, fmaf(r3.z, b3.z, fmaf(r3.w, b3.w, bias))));
                    }
                    score = s_frag[i] + bias;
                }
                float tile_max = halfwarp_reduce_max(score);
                float m_new = fmaxf(m_row[i], tile_max);
                float alpha = __expf(m_row[i] - m_new);
                float pval = valid ? __expf(score - m_new) : 0.0f;
                float tile_sum = halfwarp_reduce_sum(pval);
                l_row[i] = l_row[i] * alpha + tile_sum;
                m_row[i] = m_new;
                #pragma unroll
                for (int dt = 0; dt < 4; dt++) {
                    o_frag[dt][i] *= alpha;
                }
                sP[wid][local_m][lr] = (__fp16)pval;
            }
            __builtin_amdgcn_wave_barrier();

            half16_v pf = load_half16_aligned(&sP[wid][lr][0]);
            #pragma unroll
            for (int dt = 0; dt < 4; dt++) {
                half16_v vf = load_half16_aligned(&sVt[wd + (uint32_t)dt * 16u + lr][0]);
                o_frag[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pf, vf, o_frag[dt]);
            }
        }
        __syncthreads();
    }

    if (t_base + wm < m_tokens) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            uint32_t local_m = (uint32_t)i * 2u + half_id;
            uint32_t t = t_base + wm + local_m;
            if (t < m_tokens) {
                float inv_l = 1.0f / l_row[i];
                uint64_t out_base = (uint64_t)t * q_dim + (uint64_t)h * head_dim + wd;
                #pragma unroll
                for (int dt = 0; dt < 4; dt++) {
                    uint64_t off = out_base + (uint32_t)dt * 16u + lr;
                    attn_o[off] = (o_frag[dt][i] * inv_l) * sigmoid_f32(gate_vec[off]);
                }
            }
        }
    }
}

extern "C" __global__ void shortconv_post_batch(
    const float *raw,
    uint32_t m_tokens,
    uint32_t d_model,
    const float *conv_w,
    float *conv_state,
    const float *inp_sa,
    float *block_dst,
    float *out
) {
    uint32_t c = blockIdx.x * 64u + threadIdx.x;
    if (c >= d_model) {
        return;
    }
    uint32_t s = c * 3u;
    float p0 = conv_state[s];
    float p1 = conv_state[s + 1u];
    float p2 = conv_state[s + 2u];
    float4 wv = ((const float4 *)conv_w)[c];
    for (uint32_t t = 0u; t < m_tokens; t++) {
        uint64_t off = (uint64_t)t * d_model + c;
        float p3 = raw[off];
        float y = (p3 + fmaf(p0, wv.x, fmaf(p1, wv.y, fmaf(p2, wv.z, p3 * wv.w)))) * 0.44721359549995793f;
        p0 = p1;
        p1 = p2;
        p2 = p3;
        float sa = inp_sa[off];
        if (block_dst != nullptr) {
            block_dst[off] = sa;
            out[off] = y;
        } else {
            out[off] = sa + y;
        }
    }
    conv_state[s] = p0;
    conv_state[s + 1u] = p1;
    conv_state[s + 2u] = p2;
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
    uint32_t *sorted_tok,
    uint32_t *sorted_slot,
    float *sorted_wt,
    uint32_t *tile_exp,
    uint32_t *tile_start,
    uint32_t *tile_len,
    uint32_t *n_tiles_out
) {
    __shared__ uint32_t s_counts[128];
    __shared__ uint32_t s_cursor[128];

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
            for (uint32_t s = 0u; s < cnt; s += 64u) {
                uint32_t len = (cnt - s < 64u) ? (cnt - s) : 64u;
                tile_exp[nt] = e;
                tile_start[nt] = off + s;
                tile_len[nt] = len;
                nt++;
            }
            off += cnt;
        }
        *n_tiles_out = nt;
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

__device__ __forceinline__ __fp16 ue4m3_to_f16(uint8_t raw) {
    uint32_t u = (uint32_t)(raw & 0x7Fu);
    uint16_t bits;
    if (u == 0x7Fu) {
        bits = 0u;
    } else if (u < 8u) {
        uint32_t p = __builtin_amdgcn_perm(0x23222120u, 0x1E1C1800u, u << 8);
        bits = (uint16_t)(p & 0xFF00u);
    } else {
        bits = (uint16_t)((u + 64u) << 7);
    }
    __fp16 h;
    memcpy(&h, &bits, 2);
    return h;
}

__device__ __forceinline__ uint32_t e2m1_pair_to_h2_scaled(uint32_t n0, uint32_t n1, half2_v dh2) {
    uint32_t sel = ((n0 & 7u) << 8) | ((n1 & 7u) << 24);
    uint32_t mag = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, sel);
    uint32_t bits = mag | ((n0 & 8u) << 12) | ((n1 & 8u) << 28);
    half2_v h;
    memcpy(&h, &bits, 4);
    h = h * dh2;
    uint32_t out;
    memcpy(&out, &h, 4);
    return out;
}

__device__ __forceinline__ void unpack_nvfp4_regs_h16(__fp16 *dst, uint8_t d_raw, uint32_t q0, uint32_t q1) {
    __fp16 dh = ue4m3_to_f16(d_raw);
    half2_v dh2 = {dh, dh};
    uint4 lo;
    lo.x = e2m1_pair_to_h2_scaled(q0, q0 >> 8, dh2);
    lo.y = e2m1_pair_to_h2_scaled(q0 >> 16, q0 >> 24, dh2);
    lo.z = e2m1_pair_to_h2_scaled(q1, q1 >> 8, dh2);
    lo.w = e2m1_pair_to_h2_scaled(q1 >> 16, q1 >> 24, dh2);
    uint4 hi;
    hi.x = e2m1_pair_to_h2_scaled(q0 >> 4, q0 >> 12, dh2);
    hi.y = e2m1_pair_to_h2_scaled(q0 >> 20, q0 >> 28, dh2);
    hi.z = e2m1_pair_to_h2_scaled(q1 >> 4, q1 >> 12, dh2);
    hi.w = e2m1_pair_to_h2_scaled(q1 >> 20, q1 >> 28, dh2);
    *(uint4 *)dst = lo;
    *(uint4 *)(dst + 8u) = hi;
}

__device__ __forceinline__ void load_nvfp4_sub_regs(
    const uint8_t *bp,
    uint32_t sub,
    bool valid,
    uint8_t &d_raw,
    uint32_t &q0,
    uint32_t &q1
) {
    if (valid) {
        d_raw = bp[sub];
        const uint32_t *qp = (const uint32_t *)(bp + 4u + sub * 8u);
        q0 = qp[0];
        q1 = qp[1];
    } else {
        d_raw = 0u;
        q0 = 0u;
        q1 = 0u;
    }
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
    uint32_t n_in,
    uint32_t d_ff,
    uint64_t exp_byte_stride,
    float beta,
    float lb,
    __fp16 *hidden_out
) {
    uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= *n_tiles_ptr) {
        return;
    }

    __shared__ uint32_t s_tok[64];
    __shared__ __fp16 sA[64][72];
    __shared__ __fp16 sB[64][72];

    uint32_t tid = threadIdx.x;
    uint32_t t_start = tile_start[tile_idx];
    uint32_t t_len = tile_len[tile_idx];
    if (tid < t_len) {
        s_tok[tid] = sorted_tok[t_start + tid];
    }
    __syncthreads();

    uint32_t e = tile_exp[tile_idx];
    float sc = (gu_scales != nullptr) ? gu_scales[e] : 1.0f;
    uint32_t r_base = blockIdx.x * 64u;
    uint32_t nb = n_in >> 6;
    uint64_t row_bytes = (uint64_t)nb * 36ull;
    const uint8_t *exp_base = gu_weights + (uint64_t)e * exp_byte_stride;

    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t wn = wid * 16u;
    uint32_t lr = lane & 15u;

    float8_v acc_g[4];
    float8_v acc_u[4];
    #pragma unroll
    for (int m = 0; m < 4; m++) {
        acc_g[m] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        acc_u[m] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    uint32_t m_chunks = (t_len + 15u) >> 4;
    uint32_t t_len_pad16 = m_chunks << 4;

    uint32_t br0 = tid >> 2;
    uint32_t br1 = br0 + 32u;
    uint32_t sub = tid & 3u;
    uint32_t cs = sub << 4;
    bool v_r0 = (r_base + br0) < d_ff;
    bool v_r1 = (r_base + br1) < d_ff;
    const uint8_t *pg0 = exp_base + (uint64_t)(r_base + br0) * row_bytes;
    const uint8_t *pg1 = exp_base + (uint64_t)(r_base + br1) * row_bytes;
    const uint8_t *pu0 = pg0 + (uint64_t)d_ff * row_bytes;
    const uint8_t *pu1 = pg1 + (uint64_t)d_ff * row_bytes;

    uint8_t d0, d1;
    uint32_t q00, q01, q10, q11;
    load_nvfp4_sub_regs(pg0, sub, v_r0, d0, q00, q01);
    load_nvfp4_sub_regs(pg1, sub, v_r1, d1, q10, q11);

    for (uint32_t b = 0u; b < nb; b++) {
        uint32_t k0 = b << 6;
        for (uint32_t idx = tid; idx < t_len_pad16 * 8u; idx += 128u) {
            uint32_t r = idx >> 3;
            uint32_t c8 = (idx & 7u) << 3;
            if (r < t_len) {
                uint32_t tok = s_tok[r];
                *(uint4 *)&sA[r][c8] = *(const uint4 *)(moe_in + (uint64_t)tok * n_in + k0 + c8);
            } else {
                *(uint4 *)&sA[r][c8] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        unpack_nvfp4_regs_h16(&sB[br0][cs], d0, q00, q01);
        unpack_nvfp4_regs_h16(&sB[br1][cs], d1, q10, q11);
        __syncthreads();

        uint64_t boff = (uint64_t)b * 36ull;
        load_nvfp4_sub_regs(pu0 + boff, sub, v_r0, d0, q00, q01);
        load_nvfp4_sub_regs(pu1 + boff, sub, v_r1, d1, q10, q11);

        #pragma unroll
        for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
            half16_v bg = load_half16_aligned(&sB[wn + lr][ks]);
            half16_v a0 = load_half16_aligned(&sA[lr][ks]);
            acc_g[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg, acc_g[0]);
            if (m_chunks > 1u) {
                half16_v a1 = load_half16_aligned(&sA[16u + lr][ks]);
                acc_g[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bg, acc_g[1]);
                if (m_chunks > 2u) {
                    half16_v a2 = load_half16_aligned(&sA[32u + lr][ks]);
                    acc_g[2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a2, bg, acc_g[2]);
                    if (m_chunks > 3u) {
                        half16_v a3 = load_half16_aligned(&sA[48u + lr][ks]);
                        acc_g[3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a3, bg, acc_g[3]);
                    }
                }
            }
        }
        __syncthreads();

        unpack_nvfp4_regs_h16(&sB[br0][cs], d0, q00, q01);
        unpack_nvfp4_regs_h16(&sB[br1][cs], d1, q10, q11);
        __syncthreads();

        if (b + 1u < nb) {
            uint64_t next_off = (uint64_t)(b + 1u) * 36ull;
            load_nvfp4_sub_regs(pg0 + next_off, sub, v_r0, d0, q00, q01);
            load_nvfp4_sub_regs(pg1 + next_off, sub, v_r1, d1, q10, q11);
        }

        #pragma unroll
        for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
            half16_v bu = load_half16_aligned(&sB[wn + lr][ks]);
            half16_v a0 = load_half16_aligned(&sA[lr][ks]);
            acc_u[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu, acc_u[0]);
            if (m_chunks > 1u) {
                half16_v a1 = load_half16_aligned(&sA[16u + lr][ks]);
                acc_u[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bu, acc_u[1]);
                if (m_chunks > 2u) {
                    half16_v a2 = load_half16_aligned(&sA[32u + lr][ks]);
                    acc_u[2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a2, bu, acc_u[2]);
                    if (m_chunks > 3u) {
                        half16_v a3 = load_half16_aligned(&sA[48u + lr][ks]);
                        acc_u[3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a3, bu, acc_u[3]);
                    }
                }
            }
        }
        __syncthreads();
    }

    uint32_t half_id = lane >> 4;
    uint32_t c = r_base + wn + lr;
    if (c < d_ff) {
        #pragma unroll
        for (uint32_t m = 0u; m < 4u; m++) {
            if (m < m_chunks) {
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    uint32_t r = m * 16u + (uint32_t)i * 2u + half_id;
                    if (r < t_len) {
                        float gv = acc_g[m][i] * sc;
                        float uv = acc_u[m][i] * sc;
                        float act = (beta * tanhf(gv / beta)) * sigmoid_f32(gv);
                        float lin = lb * tanhf(uv / lb);
                        hidden_out[(uint64_t)(t_start + r) * d_ff + c] = (__fp16)(act * lin);
                    }
                }
            }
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
    uint32_t n_in,
    uint32_t n_out,
    uint64_t exp_byte_stride,
    __fp16 *down_slots_out
) {
    uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= *n_tiles_ptr) {
        return;
    }

    __shared__ uint32_t s_slot[64];
    __shared__ float s_wt[64];
    __shared__ __fp16 sA[64][72];
    __shared__ __fp16 sB[64][72];

    uint32_t tid = threadIdx.x;
    uint32_t t_start = tile_start[tile_idx];
    uint32_t t_len = tile_len[tile_idx];
    uint32_t e = tile_exp[tile_idx];
    float sc = (down_scales != nullptr) ? down_scales[e] : 1.0f;
    if (tid < t_len) {
        s_slot[tid] = sorted_slot[t_start + tid];
        s_wt[tid] = sorted_wt[t_start + tid] * sc;
    }
    __syncthreads();

    uint32_t n0 = blockIdx.x * 128u;
    uint32_t nb = n_in >> 6;
    uint64_t row_bytes = (uint64_t)nb * 36ull;
    const uint8_t *exp_base = down_weights + (uint64_t)e * exp_byte_stride;

    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t wn = wid * 16u;
    uint32_t lr = lane & 15u;

    float8_v acc0[4];
    float8_v acc1[4];
    #pragma unroll
    for (int m = 0; m < 4; m++) {
        acc0[m] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        acc1[m] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    uint32_t m_chunks = (t_len + 15u) >> 4;
    uint32_t t_len_pad16 = m_chunks << 4;

    uint32_t br0 = tid >> 2;
    uint32_t br1 = br0 + 32u;
    uint32_t sub = tid & 3u;
    uint32_t cs = sub << 4;
    bool va0 = (n0 + br0) < n_out;
    bool va1 = (n0 + br1) < n_out;
    bool vb0 = (n0 + 64u + br0) < n_out;
    bool vb1 = (n0 + 64u + br1) < n_out;
    const uint8_t *pa0 = exp_base + (uint64_t)(n0 + br0) * row_bytes;
    const uint8_t *pa1 = exp_base + (uint64_t)(n0 + br1) * row_bytes;
    const uint8_t *pb0 = pa0 + 64ull * row_bytes;
    const uint8_t *pb1 = pa1 + 64ull * row_bytes;

    uint8_t d0, d1;
    uint32_t q00, q01, q10, q11;
    load_nvfp4_sub_regs(pa0, sub, va0, d0, q00, q01);
    load_nvfp4_sub_regs(pa1, sub, va1, d1, q10, q11);

    for (uint32_t b = 0u; b < nb; b++) {
        uint32_t k0 = b << 6;
        for (uint32_t idx = tid; idx < t_len_pad16 * 8u; idx += 128u) {
            uint32_t r = idx >> 3;
            uint32_t c8 = (idx & 7u) << 3;
            if (r < t_len) {
                *(uint4 *)&sA[r][c8] = *(const uint4 *)(hidden_in + (uint64_t)(t_start + r) * n_in + k0 + c8);
            } else {
                *(uint4 *)&sA[r][c8] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        unpack_nvfp4_regs_h16(&sB[br0][cs], d0, q00, q01);
        unpack_nvfp4_regs_h16(&sB[br1][cs], d1, q10, q11);
        __syncthreads();

        uint64_t boff = (uint64_t)b * 36ull;
        load_nvfp4_sub_regs(pb0 + boff, sub, vb0, d0, q00, q01);
        load_nvfp4_sub_regs(pb1 + boff, sub, vb1, d1, q10, q11);

        #pragma unroll
        for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
            half16_v bf = load_half16_aligned(&sB[wn + lr][ks]);
            half16_v a0 = load_half16_aligned(&sA[lr][ks]);
            acc0[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bf, acc0[0]);
            if (m_chunks > 1u) {
                half16_v a1 = load_half16_aligned(&sA[16u + lr][ks]);
                acc0[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bf, acc0[1]);
                if (m_chunks > 2u) {
                    half16_v a2 = load_half16_aligned(&sA[32u + lr][ks]);
                    acc0[2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a2, bf, acc0[2]);
                    if (m_chunks > 3u) {
                        half16_v a3 = load_half16_aligned(&sA[48u + lr][ks]);
                        acc0[3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a3, bf, acc0[3]);
                    }
                }
            }
        }
        __syncthreads();

        unpack_nvfp4_regs_h16(&sB[br0][cs], d0, q00, q01);
        unpack_nvfp4_regs_h16(&sB[br1][cs], d1, q10, q11);
        __syncthreads();

        if (b + 1u < nb) {
            uint64_t next_off = (uint64_t)(b + 1u) * 36ull;
            load_nvfp4_sub_regs(pa0 + next_off, sub, va0, d0, q00, q01);
            load_nvfp4_sub_regs(pa1 + next_off, sub, va1, d1, q10, q11);
        }

        #pragma unroll
        for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
            half16_v bf = load_half16_aligned(&sB[wn + lr][ks]);
            half16_v a0 = load_half16_aligned(&sA[lr][ks]);
            acc1[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bf, acc1[0]);
            if (m_chunks > 1u) {
                half16_v a1 = load_half16_aligned(&sA[16u + lr][ks]);
                acc1[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bf, acc1[1]);
                if (m_chunks > 2u) {
                    half16_v a2 = load_half16_aligned(&sA[32u + lr][ks]);
                    acc1[2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a2, bf, acc1[2]);
                    if (m_chunks > 3u) {
                        half16_v a3 = load_half16_aligned(&sA[48u + lr][ks]);
                        acc1[3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a3, bf, acc1[3]);
                    }
                }
            }
        }
        __syncthreads();
    }

    uint32_t half_id = lane >> 4;
    uint32_t c0 = n0 + wn + lr;
    uint32_t c1 = c0 + 64u;
    #pragma unroll
    for (uint32_t m = 0u; m < 4u; m++) {
        if (m < m_chunks) {
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                uint32_t lr_m = m * 16u + (uint32_t)i * 2u + half_id;
                if (lr_m < t_len) {
                    uint64_t slot_base = (uint64_t)s_slot[lr_m] * n_out;
                    float wsc = s_wt[lr_m];
                    if (c0 < n_out) {
                        down_slots_out[slot_base + c0] = (__fp16)(acc0[m][i] * wsc);
                    }
                    if (c1 < n_out) {
                        down_slots_out[slot_base + c1] = (__fp16)(acc1[m][i] * wsc);
                    }
                }
            }
        }
    }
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
    uint32_t n_in,
    uint32_t d_ff,
    uint64_t exp_byte_stride,
    float beta,
    float lb,
    __fp16 *hidden_out
) {
    uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= *n_tiles_ptr) {
        return;
    }

    __shared__ uint32_t s_tok[64];
    __shared__ __fp16 sA[64][72];
    __shared__ __fp16 sB[64][72];

    uint32_t tid = threadIdx.x;
    uint32_t t_start = tile_start[tile_idx];
    uint32_t t_len = tile_len[tile_idx];
    if (tid < t_len) {
        s_tok[tid] = sorted_tok[t_start + tid];
    }
    __syncthreads();

    uint32_t e = tile_exp[tile_idx];
    float sc = (gu_scales != nullptr) ? gu_scales[e] : 1.0f;
    uint32_t r_base = blockIdx.x * 64u;
    uint32_t nb = n_in >> 5;
    uint64_t row_bytes = (uint64_t)nb * 34ull;
    const uint8_t *exp_base = gu_weights + (uint64_t)e * exp_byte_stride;

    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t wn = wid * 16u;
    uint32_t lr = lane & 15u;

    float8_v acc_g[4];
    float8_v acc_u[4];
    #pragma unroll
    for (int m = 0; m < 4; m++) {
        acc_g[m] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        acc_u[m] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    uint32_t m_chunks = (t_len + 15u) >> 4;
    uint32_t t_len_pad16 = m_chunks << 4;

    for (uint32_t b = 0u; b < nb; b += 2u) {
        uint32_t k0 = b << 5;
        bool has_b1 = (b + 1u) < nb;
        uint32_t k_lim = has_b1 ? 64u : 32u;
        for (uint32_t idx = tid; idx < t_len_pad16 * 8u; idx += 128u) {
            uint32_t r = idx >> 3;
            uint32_t c8 = (idx & 7u) << 3;
            if (r < t_len && c8 < k_lim) {
                uint32_t tok = s_tok[r];
                *(uint4 *)&sA[r][c8] = *(const uint4 *)(moe_in + (uint64_t)tok * n_in + k0 + c8);
            } else {
                *(uint4 *)&sA[r][c8] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        for (uint32_t idx = tid; idx < 64u * 8u; idx += 128u) {
            uint32_t r = idx >> 3;
            uint32_t ql = idx & 7u;
            uint32_t sub_b = b + (ql >> 2);
            uint32_t c8 = ql << 3;
            uint32_t g_row = r_base + r;
            if (g_row < d_ff && sub_b < nb) {
                const uint8_t *bp = exp_base + (uint64_t)g_row * row_bytes + (uint64_t)sub_b * 34ull;
                __fp16 dh;
                memcpy(&dh, bp, 2);
                half2_v dh2 = {dh, dh};
                uint32_t q_off = (ql & 3u) << 3;
                uint32_t q0, q1;
                memcpy(&q0, bp + 2u + q_off, 4);
                memcpy(&q1, bp + 6u + q_off, 4);
                half2_v v0 = i8x2_to_h2_scaled((int8_t)(q0 & 0xFFu), (int8_t)((q0 >> 8) & 0xFFu), dh2);
                half2_v v1 = i8x2_to_h2_scaled((int8_t)((q0 >> 16) & 0xFFu), (int8_t)((q0 >> 24) & 0xFFu), dh2);
                half2_v v2 = i8x2_to_h2_scaled((int8_t)(q1 & 0xFFu), (int8_t)((q1 >> 8) & 0xFFu), dh2);
                half2_v v3 = i8x2_to_h2_scaled((int8_t)((q1 >> 16) & 0xFFu), (int8_t)((q1 >> 24) & 0xFFu), dh2);
                uint4 pack;
                memcpy(&pack.x, &v0, 4);
                memcpy(&pack.y, &v1, 4);
                memcpy(&pack.z, &v2, 4);
                memcpy(&pack.w, &v3, 4);
                *(uint4 *)&sB[r][c8] = pack;
            } else {
                *(uint4 *)&sB[r][c8] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
            half16_v bg = load_half16_aligned(&sB[wn + lr][ks]);
            half16_v a0 = load_half16_aligned(&sA[lr][ks]);
            acc_g[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg, acc_g[0]);
            if (m_chunks > 1u) {
                half16_v a1 = load_half16_aligned(&sA[16u + lr][ks]);
                acc_g[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bg, acc_g[1]);
                if (m_chunks > 2u) {
                    half16_v a2 = load_half16_aligned(&sA[32u + lr][ks]);
                    acc_g[2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a2, bg, acc_g[2]);
                    if (m_chunks > 3u) {
                        half16_v a3 = load_half16_aligned(&sA[48u + lr][ks]);
                        acc_g[3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a3, bg, acc_g[3]);
                    }
                }
            }
        }
        __syncthreads();

        for (uint32_t idx = tid; idx < 64u * 8u; idx += 128u) {
            uint32_t r = idx >> 3;
            uint32_t ql = idx & 7u;
            uint32_t sub_b = b + (ql >> 2);
            uint32_t c8 = ql << 3;
            uint32_t g_row = r_base + r;
            if (g_row < d_ff && sub_b < nb) {
                const uint8_t *bp = exp_base + (uint64_t)(d_ff + g_row) * row_bytes + (uint64_t)sub_b * 34ull;
                __fp16 dh;
                memcpy(&dh, bp, 2);
                half2_v dh2 = {dh, dh};
                uint32_t q_off = (ql & 3u) << 3;
                uint32_t q0, q1;
                memcpy(&q0, bp + 2u + q_off, 4);
                memcpy(&q1, bp + 6u + q_off, 4);
                half2_v v0 = i8x2_to_h2_scaled((int8_t)(q0 & 0xFFu), (int8_t)((q0 >> 8) & 0xFFu), dh2);
                half2_v v1 = i8x2_to_h2_scaled((int8_t)((q0 >> 16) & 0xFFu), (int8_t)((q0 >> 24) & 0xFFu), dh2);
                half2_v v2 = i8x2_to_h2_scaled((int8_t)(q1 & 0xFFu), (int8_t)((q1 >> 8) & 0xFFu), dh2);
                half2_v v3 = i8x2_to_h2_scaled((int8_t)((q1 >> 16) & 0xFFu), (int8_t)((q1 >> 24) & 0xFFu), dh2);
                uint4 pack;
                memcpy(&pack.x, &v0, 4);
                memcpy(&pack.y, &v1, 4);
                memcpy(&pack.z, &v2, 4);
                memcpy(&pack.w, &v3, 4);
                *(uint4 *)&sB[r][c8] = pack;
            } else {
                *(uint4 *)&sB[r][c8] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
            half16_v bu = load_half16_aligned(&sB[wn + lr][ks]);
            half16_v a0 = load_half16_aligned(&sA[lr][ks]);
            acc_u[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu, acc_u[0]);
            if (m_chunks > 1u) {
                half16_v a1 = load_half16_aligned(&sA[16u + lr][ks]);
                acc_u[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bu, acc_u[1]);
                if (m_chunks > 2u) {
                    half16_v a2 = load_half16_aligned(&sA[32u + lr][ks]);
                    acc_u[2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a2, bu, acc_u[2]);
                    if (m_chunks > 3u) {
                        half16_v a3 = load_half16_aligned(&sA[48u + lr][ks]);
                        acc_u[3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a3, bu, acc_u[3]);
                    }
                }
            }
        }
        __syncthreads();
    }

    uint32_t half_id = lane >> 4;
    uint32_t c = r_base + wn + lr;
    if (c < d_ff) {
        #pragma unroll
        for (uint32_t m = 0u; m < 4u; m++) {
            if (m < m_chunks) {
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    uint32_t r = m * 16u + (uint32_t)i * 2u + half_id;
                    if (r < t_len) {
                        float gv = acc_g[m][i] * sc;
                        float uv = acc_u[m][i] * sc;
                        float act = (beta * tanhf(gv / beta)) * sigmoid_f32(gv);
                        float lin = lb * tanhf(uv / lb);
                        hidden_out[(uint64_t)(t_start + r) * d_ff + c] = (__fp16)(act * lin);
                    }
                }
            }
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
    uint32_t n_in,
    uint32_t n_out,
    uint64_t exp_byte_stride,
    __fp16 *down_slots_out
) {
    uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= *n_tiles_ptr) {
        return;
    }

    __shared__ uint32_t s_slot[64];
    __shared__ float s_wt[64];
    __shared__ __fp16 sA[64][72];
    __shared__ __fp16 sB[64][72];

    uint32_t tid = threadIdx.x;
    uint32_t t_start = tile_start[tile_idx];
    uint32_t t_len = tile_len[tile_idx];
    uint32_t e = tile_exp[tile_idx];
    float sc = (down_scales != nullptr) ? down_scales[e] : 1.0f;
    if (tid < t_len) {
        s_slot[tid] = sorted_slot[t_start + tid];
        s_wt[tid] = sorted_wt[t_start + tid] * sc;
    }
    __syncthreads();

    uint32_t n0 = blockIdx.x * 128u;
    uint32_t nb = n_in >> 5;
    uint64_t row_bytes = (uint64_t)nb * 34ull;
    const uint8_t *exp_base = down_weights + (uint64_t)e * exp_byte_stride;

    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t wn = wid * 16u;
    uint32_t lr = lane & 15u;

    float8_v acc0[4];
    float8_v acc1[4];
    #pragma unroll
    for (int m = 0; m < 4; m++) {
        acc0[m] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        acc1[m] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    uint32_t m_chunks = (t_len + 15u) >> 4;
    uint32_t t_len_pad16 = m_chunks << 4;

    for (uint32_t b = 0u; b < nb; b += 2u) {
        uint32_t k0 = b << 5;
        bool has_b1 = (b + 1u) < nb;
        uint32_t k_lim = has_b1 ? 64u : 32u;
        for (uint32_t idx = tid; idx < t_len_pad16 * 8u; idx += 128u) {
            uint32_t r = idx >> 3;
            uint32_t c8 = (idx & 7u) << 3;
            if (r < t_len && c8 < k_lim) {
                *(uint4 *)&sA[r][c8] = *(const uint4 *)(hidden_in + (uint64_t)(t_start + r) * n_in + k0 + c8);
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
            if (gn < n_out && sub_b < nb) {
                const uint8_t *bp = exp_base + (uint64_t)gn * row_bytes + (uint64_t)sub_b * 34ull;
                __fp16 dh;
                uint32_t q0, q1;
                load_q8_quarter_regs(bp, (ql & 3u) << 3, true, dh, q0, q1);
                unpack_q8_quarter_h8(&sB[r][c8], dh, q0, q1);
            } else {
                *(uint4 *)&sB[r][c8] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
            half16_v bf = load_half16_aligned(&sB[wn + lr][ks]);
            half16_v a0 = load_half16_aligned(&sA[lr][ks]);
            acc0[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bf, acc0[0]);
            if (m_chunks > 1u) {
                half16_v a1 = load_half16_aligned(&sA[16u + lr][ks]);
                acc0[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bf, acc0[1]);
                if (m_chunks > 2u) {
                    half16_v a2 = load_half16_aligned(&sA[32u + lr][ks]);
                    acc0[2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a2, bf, acc0[2]);
                    if (m_chunks > 3u) {
                        half16_v a3 = load_half16_aligned(&sA[48u + lr][ks]);
                        acc0[3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a3, bf, acc0[3]);
                    }
                }
            }
        }
        __syncthreads();

        for (uint32_t idx = tid; idx < 64u * 8u; idx += 128u) {
            uint32_t r = idx >> 3;
            uint32_t ql = idx & 7u;
            uint32_t sub_b = b + (ql >> 2);
            uint32_t c8 = ql << 3;
            uint32_t gn = n0 + 64u + r;
            if (gn < n_out && sub_b < nb) {
                const uint8_t *bp = exp_base + (uint64_t)gn * row_bytes + (uint64_t)sub_b * 34ull;
                __fp16 dh;
                uint32_t q0, q1;
                load_q8_quarter_regs(bp, (ql & 3u) << 3, true, dh, q0, q1);
                unpack_q8_quarter_h8(&sB[r][c8], dh, q0, q1);
            } else {
                *(uint4 *)&sB[r][c8] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
            half16_v bf = load_half16_aligned(&sB[wn + lr][ks]);
            half16_v a0 = load_half16_aligned(&sA[lr][ks]);
            acc1[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bf, acc1[0]);
            if (m_chunks > 1u) {
                half16_v a1 = load_half16_aligned(&sA[16u + lr][ks]);
                acc1[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bf, acc1[1]);
                if (m_chunks > 2u) {
                    half16_v a2 = load_half16_aligned(&sA[32u + lr][ks]);
                    acc1[2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a2, bf, acc1[2]);
                    if (m_chunks > 3u) {
                        half16_v a3 = load_half16_aligned(&sA[48u + lr][ks]);
                        acc1[3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a3, bf, acc1[3]);
                    }
                }
            }
        }
        __syncthreads();
    }

    uint32_t half_id = lane >> 4;
    uint32_t c0 = n0 + wn + lr;
    uint32_t c1 = c0 + 64u;
    #pragma unroll
    for (uint32_t m = 0u; m < 4u; m++) {
        if (m < m_chunks) {
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                uint32_t lr_m = m * 16u + (uint32_t)i * 2u + half_id;
                if (lr_m < t_len) {
                    uint64_t slot_base = (uint64_t)s_slot[lr_m] * n_out;
                    float wsc = s_wt[lr_m];
                    if (c0 < n_out) {
                        down_slots_out[slot_base + c0] = (__fp16)(acc0[m][i] * wsc);
                    }
                    if (c1 < n_out) {
                        down_slots_out[slot_base + c1] = (__fp16)(acc1[m][i] * wsc);
                    }
                }
            }
        }
    }
}

extern "C" __global__ void moe_reduce_postconv_batch(
    const __fp16 *down_slots,
    uint32_t m_tokens,
    uint32_t d_model,
    uint32_t top_k,
    const float *conv_w,
    float *conv_state,
    const float *residual,
    float *out
) {
    uint32_t c = blockIdx.x * 64u + threadIdx.x;
    if (c >= d_model) {
        return;
    }
    uint32_t s = c * 3u;
    float p0 = conv_state[s];
    float p1 = conv_state[s + 1u];
    float p2 = conv_state[s + 2u];
    float4 wv = ((const float4 *)conv_w)[c];
    uint64_t dm = (uint64_t)d_model;
    if (top_k == 8u) {
        uint32_t t = 0u;
        for (; t + 1u < m_tokens; t += 2u) {
            const __fp16 *p_a = down_slots + (uint64_t)t * 8ull * dm + c;
            const __fp16 *p_b = p_a + 8ull * dm;
            float a0 = (float)p_a[0ull * dm];
            float a1 = (float)p_a[1ull * dm];
            float a2 = (float)p_a[2ull * dm];
            float a3 = (float)p_a[3ull * dm];
            float a4 = (float)p_a[4ull * dm];
            float a5 = (float)p_a[5ull * dm];
            float a6 = (float)p_a[6ull * dm];
            float a7 = (float)p_a[7ull * dm];
            float b0 = (float)p_b[0ull * dm];
            float b1 = (float)p_b[1ull * dm];
            float b2 = (float)p_b[2ull * dm];
            float b3 = (float)p_b[3ull * dm];
            float b4 = (float)p_b[4ull * dm];
            float b5 = (float)p_b[5ull * dm];
            float b6 = (float)p_b[6ull * dm];
            float b7 = (float)p_b[7ull * dm];
            float acc_a = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
            float acc_b = ((b0 + b1) + (b2 + b3)) + ((b4 + b5) + (b6 + b7));
            uint64_t off_a = (uint64_t)t * dm + c;
            uint64_t off_b = off_a + dm;
            float ra = residual[off_a];
            float rb = residual[off_b];
            float ya = (acc_a + fmaf(p0, wv.x, fmaf(p1, wv.y, fmaf(p2, wv.z, acc_a * wv.w)))) * 0.44721359549995793f;
            p0 = p1;
            p1 = p2;
            p2 = acc_a;
            float yb = (acc_b + fmaf(p0, wv.x, fmaf(p1, wv.y, fmaf(p2, wv.z, acc_b * wv.w)))) * 0.44721359549995793f;
            p0 = p1;
            p1 = p2;
            p2 = acc_b;
            out[off_a] = ra + ya;
            out[off_b] = rb + yb;
        }
        if (t < m_tokens) {
            const __fp16 *p_a = down_slots + (uint64_t)t * 8ull * dm + c;
            float acc = (((float)p_a[0ull * dm] + (float)p_a[1ull * dm]) + ((float)p_a[2ull * dm] + (float)p_a[3ull * dm]))
                + (((float)p_a[4ull * dm] + (float)p_a[5ull * dm]) + ((float)p_a[6ull * dm] + (float)p_a[7ull * dm]));
            float y = (acc + fmaf(p0, wv.x, fmaf(p1, wv.y, fmaf(p2, wv.z, acc * wv.w)))) * 0.44721359549995793f;
            p0 = p1;
            p1 = p2;
            p2 = acc;
            uint64_t off = (uint64_t)t * dm + c;
            out[off] = residual[off] + y;
        }
    } else {
        for (uint32_t t = 0u; t < m_tokens; t++) {
            float acc = 0.0f;
            uint64_t slot_base = (uint64_t)t * top_k;
            for (uint32_t k = 0u; k < top_k; k++) {
                acc += (float)down_slots[(slot_base + k) * dm + c];
            }
            float y = (acc + fmaf(p0, wv.x, fmaf(p1, wv.y, fmaf(p2, wv.z, acc * wv.w)))) * 0.44721359549995793f;
            p0 = p1;
            p1 = p2;
            p2 = acc;
            uint64_t off = (uint64_t)t * dm + c;
            out[off] = residual[off] + y;
        }
    }
    conv_state[s] = p0;
    conv_state[s + 1u] = p1;
    conv_state[s + 2u] = p2;
}
