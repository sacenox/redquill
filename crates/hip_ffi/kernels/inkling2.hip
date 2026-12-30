#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

__device__ __forceinline__ float ue4m3_to_f32(uint8_t raw) {
    uint32_t u = (uint32_t)(raw & 0x7Fu);
    uint32_t exp = u >> 3;
    uint32_t man = u & 0x7u;
    float f = (exp == 0u)
        ? ((float)man * 0.001953125f)
        : __uint_as_float(((exp + 120u) << 23) | (man << 20));
    return (u == 0x7Fu) ? 0.0f : f;
}

__device__ __forceinline__ void init_e2m1_smem(float *lut) {
    if (threadIdx.x < 16u) {
        uint32_t nib = threadIdx.x;
        uint32_t mag = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
        float val = (float)mag * 0.5f;
        lut[nib] = (nib & 8u) ? -val : val;
    }
    __syncthreads();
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

extern "C" __global__ void embed_norm_q8_0(
    const uint8_t *embd_weight,
    const float *norm_weight,
    uint32_t token_id,
    uint32_t d_model,
    float eps,
    float *out
) {
    __shared__ float smem[8];
    uint32_t tid = threadIdx.x;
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
    float sum_sq = 0.0f;
    for (uint32_t i = tid; i < n; i += 256u) {
        float v = x[i];
        sum_sq = fmaf(v, v, sum_sq);
    }
    float total_sq = block_reduce_sum_256(sum_sq, smem);
    float inv = rsqrtf(total_sq / (float)n + eps);
    for (uint32_t i = tid; i < n; i += 256u) {
        out[i] = (x[i] * inv) * weight[i];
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
    const float *x = (blockIdx.x == 0u) ? x0 : ((blockIdx.x == 1u) ? x1 : x2);
    const float *w = (blockIdx.x == 0u) ? w0 : ((blockIdx.x == 1u) ? w1 : w2);
    float *out = (blockIdx.x == 0u) ? out0 : ((blockIdx.x == 1u) ? out1 : out2);
    float sum_sq = 0.0f;
    for (uint32_t i = tid; i < n; i += 256u) {
        float v = x[i];
        sum_sq = fmaf(v, v, sum_sq);
    }
    float total_sq = block_reduce_sum_256(sum_sq, smem);
    float inv = rsqrtf(total_sq / (float)n + eps);
    for (uint32_t i = tid; i < n; i += 256u) {
        out[i] = (x[i] * inv) * w[i];
    }
}

extern "C" __global__ void rmsnorm_pair_concat_f32(
    const float *a,
    const float *b,
    uint32_t d,
    float eps,
    float *out
) {
    __shared__ float smem[8];
    uint32_t tid = threadIdx.x;
    const float *src = (blockIdx.x == 0u) ? a : b;
    float *dst = out + (uint64_t)blockIdx.x * d;
    float sum_sq = 0.0f;
    for (uint32_t i = tid; i < d; i += 256u) {
        float v = src[i];
        sum_sq = fmaf(v, v, sum_sq);
    }
    float total_sq = block_reduce_sum_256(sum_sq, smem);
    float inv = rsqrtf(total_sq / (float)d + eps);
    for (uint32_t i = tid; i < d; i += 256u) {
        dst[i] = src[i] * inv;
    }
}

extern "C" __global__ void rmsnorm_pair_concat_3_f32(
    const float *cur3,
    const float *msg3,
    uint32_t d,
    float eps,
    float *out3
) {
    __shared__ float smem[8];
    uint32_t tid = threadIdx.x;
    uint32_t c = blockIdx.x >> 1;
    uint32_t half = blockIdx.x & 1u;
    const float *src = (half == 0u) ? (cur3 + (uint64_t)c * d) : (msg3 + (uint64_t)c * d);
    float *dst = out3 + (uint64_t)(c * 2u + half) * d;
    float sum_sq = 0.0f;
    for (uint32_t i = tid; i < d; i += 256u) {
        float v = src[i];
        sum_sq = fmaf(v, v, sum_sq);
    }
    float total_sq = block_reduce_sum_256(sum_sq, smem);
    float inv = rsqrtf(total_sq / (float)d + eps);
    for (uint32_t i = tid; i < d; i += 256u) {
        dst[i] = src[i] * inv;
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
    __shared__ float smem[8];
    __shared__ float inv_rms[16];
    __shared__ float scores[4][16];
    __shared__ float w_eff[4][16];

    uint32_t tid = threadIdx.x;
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

    for (uint32_t s = 0u; s < n_states; s++) {
        const float4 *src4 = (const float4 *)((s < m) ? (blocks + (uint64_t)(m - 1u - s) * d_model) : cur);
        float sum_sq = 0.0f;
        float d0 = 0.0f;
        float d1 = 0.0f;
        float d2 = 0.0f;
        float d3 = 0.0f;
        const float4 *q0 = (const float4 *)queries;
        const float4 *q1 = (n_queries > 1u) ? (const float4 *)(queries + (uint64_t)d_model) : q0;
        const float4 *q2 = (n_queries > 2u) ? (const float4 *)(queries + (uint64_t)2u * d_model) : q0;
        const float4 *q3 = (n_queries > 3u) ? (const float4 *)(queries + (uint64_t)3u * d_model) : q0;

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
        float total_sq = block_reduce_sum_256(sum_sq, smem);
        float inv = rsqrtf(total_sq / (float)d_model + eps);
        if (tid == 0u) {
            inv_rms[s] = inv;
        }
        float td0 = block_reduce_sum_256(d0, smem);
        if (tid == 0u) {
            scores[0][s] = (td0 * inv) * inv_sqrt_d;
        }
        if (n_queries > 1u) {
            float td1 = block_reduce_sum_256(d1, smem);
            if (tid == 0u) {
                scores[1][s] = (td1 * inv) * inv_sqrt_d;
            }
        }
        if (n_queries > 2u) {
            float td2 = block_reduce_sum_256(d2, smem);
            if (tid == 0u) {
                scores[2][s] = (td2 * inv) * inv_sqrt_d;
            }
        }
        if (n_queries > 3u) {
            float td3 = block_reduce_sum_256(d3, smem);
            if (tid == 0u) {
                scores[3][s] = (td3 * inv) * inv_sqrt_d;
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

    for (uint32_t q = 0u; q < n_queries; q++) {
        float4 *dst4 = (float4 *)(out + (uint64_t)q * d_model);
        float out_sum_sq = 0.0f;
        for (uint32_t i = tid; i < n4; i += 256u) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint32_t s = 0u; s < n_states; s++) {
                const float4 *src4 = (const float4 *)((s < m) ? (blocks + (uint64_t)(m - 1u - s) * d_model) : cur);
                float4 v = src4[i];
                float w = w_eff[q][s];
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
            float total_out_sq = block_reduce_sum_256(out_sum_sq, smem);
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
        __syncthreads();
    }
}

extern "C" __global__ void loop_ctrl_down_3_f32(
    const float *w0,
    const float *w1,
    const float *w2,
    const float *z3,
    uint32_t n_in,
    uint32_t gate_rank,
    float *h3
) {
    __shared__ float smem[4];
    uint32_t c = blockIdx.y;
    uint32_t row = blockIdx.x;
    if (row >= gate_rank) {
        return;
    }
    const float *w = (c == 0u) ? w0 : ((c == 1u) ? w1 : w2);
    const float *x = z3 + (uint64_t)c * n_in;
    float *out = h3 + (uint64_t)c * gate_rank;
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
    uint32_t gate_rank,
    uint32_t d_model
) {
    __shared__ float sh[256];
    uint32_t c = blockIdx.y;
    uint32_t tid = threadIdx.x;
    const float *h = h3 + (uint64_t)c * gate_rank;
    for (uint32_t i = tid; i < gate_rank; i += 256u) {
        sh[i] = h[i];
    }
    __syncthreads();

    uint32_t row = blockIdx.x * 64u + (tid >> 2);
    uint32_t sub = tid & 3u;
    if (row >= d_model) {
        return;
    }

    const float *w_gain = (c == 0u) ? wg0 : ((c == 1u) ? wg1 : wg2);
    const float *w_forget = (c == 0u) ? wf0 : ((c == 1u) ? wf1 : wf2);
    float *cur = cur3 + (uint64_t)c * d_model;
    const float *msg = msg3 + (uint64_t)c * d_model;

    const float4 *wg4 = (const float4 *)(w_gain + (uint64_t)row * gate_rank);
    const float4 *wf4 = (const float4 *)(w_forget + (uint64_t)row * gate_rank);
    const float4 *h4 = (const float4 *)sh;
    uint32_t n4 = gate_rank >> 2;
    float g_acc = 0.0f;
    float f_acc = 0.0f;
    for (uint32_t i = sub; i < n4; i += 4u) {
        float4 hv = h4[i];
        float4 gv = wg4[i];
        float4 fv = wf4[i];
        g_acc = fmaf(gv.x, hv.x, g_acc);
        g_acc = fmaf(gv.y, hv.y, g_acc);
        g_acc = fmaf(gv.z, hv.z, g_acc);
        g_acc = fmaf(gv.w, hv.w, g_acc);
        f_acc = fmaf(fv.x, hv.x, f_acc);
        f_acc = fmaf(fv.y, hv.y, f_acc);
        f_acc = fmaf(fv.z, hv.z, f_acc);
        f_acc = fmaf(fv.w, hv.w, f_acc);
    }

    g_acc += __shfl_xor(g_acc, 2, 32);
    g_acc += __shfl_xor(g_acc, 1, 32);
    f_acc += __shfl_xor(f_acc, 2, 32);
    f_acc += __shfl_xor(f_acc, 1, 32);

    if (sub == 0u) {
        float g = tanhf(g_acc);
        float f = tanhf(f_acc);
        float cv = cur[row];
        cur[row] = (cv - f * cv) + g * msg[row];
    }
}

extern "C" __global__ void loop_ctrl_apply_f32(
    float *cur,
    const float *msg,
    const float *w_gain,
    const float *w_forget,
    const float *h,
    uint32_t gate_rank,
    uint32_t d_model
) {
    __shared__ float sh[256];
    uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < gate_rank; i += 256u) {
        sh[i] = h[i];
    }
    __syncthreads();

    uint32_t row = blockIdx.x * 64u + (tid >> 2);
    uint32_t sub = tid & 3u;
    if (row >= d_model) {
        return;
    }

    const float *wg = w_gain + (uint64_t)row * gate_rank;
    const float *wf = w_forget + (uint64_t)row * gate_rank;
    float g_acc = 0.0f;
    float f_acc = 0.0f;
    uint32_t n4 = gate_rank >> 2;
    const float4 *wg4 = (const float4 *)wg;
    const float4 *wf4 = (const float4 *)wf;
    const float4 *h4 = (const float4 *)sh;
    for (uint32_t i = sub; i < n4; i += 4u) {
        float4 hv = h4[i];
        float4 gv = wg4[i];
        float4 fv = wf4[i];
        g_acc = fmaf(gv.x, hv.x, g_acc);
        g_acc = fmaf(gv.y, hv.y, g_acc);
        g_acc = fmaf(gv.z, hv.z, g_acc);
        g_acc = fmaf(gv.w, hv.w, g_acc);
        f_acc = fmaf(fv.x, hv.x, f_acc);
        f_acc = fmaf(fv.y, hv.y, f_acc);
        f_acc = fmaf(fv.z, hv.z, f_acc);
        f_acc = fmaf(fv.w, hv.w, f_acc);
    }

    g_acc += __shfl_xor(g_acc, 2, 32);
    g_acc += __shfl_xor(g_acc, 1, 32);
    f_acc += __shfl_xor(f_acc, 2, 32);
    f_acc += __shfl_xor(f_acc, 1, 32);

    if (sub == 0u) {
        float g = tanhf(g_acc);
        float f = tanhf(f_acc);
        float c = cur[row];
        cur[row] = (c - f * c) + g * msg[row];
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
    const float4 *x4 = (const float4 *)x;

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
        out[r0] = acc0;
        if (has_r1) {
            out[r1] = acc1;
        }
    }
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
    const float4 *x4 = (const float4 *)x;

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
        const float4 *cw4 = (const float4 *)conv_w;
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
    uint32_t bq = (q_dim + 7u) >> 3;
    uint32_t bkv = (kv_dim + 7u) >> 3;
    uint32_t brel = (rel_dim + 7u) >> 3;
    uint32_t bsink = (n_head + 3u) >> 2;
    uint32_t bdyn = (dyn_len + 3u) >> 2;
    uint32_t q8_end = 2u * bq + 2u * bkv + brel;
    uint32_t bx = blockIdx.x;

    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;

    if (bx >= q8_end) {
        uint32_t bf_bx = bx - q8_end;
        const uint16_t *bw;
        const float *x;
        float *out;
        uint32_t n_out;
        uint32_t local_bx;
        if (bf_bx < bsink) {
            bw = wsink; x = xq; out = out_sink; n_out = n_head; local_bx = bf_bx;
        } else if (bf_bx < bsink + bdyn) {
            bw = wk_dyn; x = xk; out = out_k_dyn; n_out = dyn_len; local_bx = bf_bx - bsink;
        } else {
            bw = wv_dyn; x = xv; out = out_v_dyn; n_out = dyn_len; local_bx = bf_bx - bsink - bdyn;
        }
        uint32_t row = local_bx * 4u + wid;
        if (row >= n_out) {
            return;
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
        return;
    }

    const uint8_t *w;
    const float *x;
    float *out;
    uint32_t n_out;
    uint32_t local_bx;

    if (bx < bq) {
        w = wq; x = xq; out = out_q; n_out = q_dim; local_bx = bx;
    } else if (bx < bq + bkv) {
        w = wk; x = xk; out = out_k; n_out = kv_dim; local_bx = bx - bq;
    } else if (bx < bq + 2u * bkv) {
        w = wv; x = xv; out = out_v; n_out = kv_dim; local_bx = bx - bq - bkv;
    } else if (bx < 2u * bq + 2u * bkv) {
        w = wgate; x = xq; out = out_gate; n_out = q_dim; local_bx = bx - bq - 2u * bkv;
    } else {
        w = wrel; x = xq; out = out_rel; n_out = rel_dim; local_bx = bx - 2u * bq - 2u * bkv;
    }

    uint32_t r0 = (local_bx * 4u + wid) * 2u;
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
    const float4 *x4 = (const float4 *)x;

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
        out[r0] = acc0;
        if (has_r1) {
            out[r1] = acc1;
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
    uint32_t n_head,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t d_rel,
    float qk_clip_thr,
    float rel_clip_thr,
    float eps,
    float tau,
    uint32_t kv_slot_idx
) {
    __shared__ float smem[4];
    uint32_t bid = blockIdx.x;
    uint32_t tid = threadIdx.x;

    if (bid < n_head) {
        uint32_t base = bid * head_dim;
        float val = (tid < head_dim) ? (q_cur[base + tid] * q_clip[base + tid]) : 0.0f;
        float total_sq = block_reduce_sum_128(val * val, smem);
        float norm = sqrtf(total_sq);
        float factor = (norm > qk_clip_thr) ? (qk_clip_thr / norm) : 1.0f;
        if (tid < head_dim) {
            q_cur[base + tid] = (val * factor) * tau;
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
    bid -= n_head_kv;

    if (bid < n_head && tid < 32u) {
        uint32_t base = bid * d_rel;
        float val = (tid < d_rel) ? (r_cur[base + tid] * rel_clip[base + tid]) : 0.0f;
        float total_sq = warp_reduce_sum(val * val);
        float norm = sqrtf(total_sq);
        float factor = (norm > rel_clip_thr) ? (rel_clip_thr / norm) : 1.0f;
        if (tid < d_rel) {
            r_cur[base + tid] = (val * factor) * tau;
        }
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
    uint32_t pos,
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
    __shared__ float smem_r[16];
    __shared__ float smem_m[4];
    __shared__ float smem_l[4];
    __shared__ float smem_o[4][128];

    uint32_t h = blockIdx.x;
    if (h >= n_head) {
        return;
    }
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t group = n_head / n_head_kv;
    uint32_t kv_h = h / group;

    if (tid < d_rel) {
        smem_r[tid] = r_cur[h * d_rel + tid];
    }
    __syncthreads();

    float inv_sqrt_dh = rsqrtf((float)head_dim);
    const float4 qv = ((const float4 *)(q_cur + h * head_dim))[lane];
    float q0 = qv.x * inv_sqrt_dh;
    float q1 = qv.y * inv_sqrt_dh;
    float q2 = qv.z * inv_sqrt_dh;
    float q3 = qv.w * inv_sqrt_dh;

    uint32_t start_pos = (is_swa != 0u && pos >= sliding_window) ? (pos + 1u - sliding_window) : 0u;
    uint32_t n_attend = pos - start_pos + 1u;

    float m = -INFINITY;
    float l_sum = 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;
    float o2 = 0.0f;
    float o3 = 0.0f;

    uint64_t kv_stride = (uint64_t)n_head_kv * head_dim;

    for (uint32_t idx = wid; idx < n_attend; idx += 4u) {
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

        float qk = fmaf(q0, kf0.x, fmaf(q1, kf0.y, fmaf(q2, kf1.x, q3 * kf1.y)));
        qk = warp_reduce_sum(qk);

        float bias = 0.0f;
        if (dist < rel_extent) {
            float rb = (lane < d_rel) ? (smem_r[lane] * rel_bias[(uint64_t)dist * d_rel + lane]) : 0.0f;
            bias = warp_reduce_sum(rb);
        }

        float s = qk + bias;
        float m_new = (s > m) ? s : m;
        float alpha = (l_sum > 0.0f) ? expf(m - m_new) : 0.0f;
        float beta = expf(s - m_new);
        l_sum = l_sum * alpha + beta;

        uint2 vpack = *(const uint2 *)(v_cache + kv_base);
        __half2 vh0, vh1;
        memcpy(&vh0, &vpack.x, 4);
        memcpy(&vh1, &vpack.y, 4);
        float2 vf0 = __half22float2(vh0);
        float2 vf1 = __half22float2(vh1);

        o0 = fmaf(o0, alpha, beta * vf0.x);
        o1 = fmaf(o1, alpha, beta * vf0.y);
        o2 = fmaf(o2, alpha, beta * vf1.x);
        o3 = fmaf(o3, alpha, beta * vf1.y);
        m = m_new;
    }

    if (lane == 0u) {
        smem_m[wid] = m;
        smem_l[wid] = l_sum;
    }
    smem_o[wid][lane * 4u + 0u] = o0;
    smem_o[wid][lane * 4u + 1u] = o1;
    smem_o[wid][lane * 4u + 2u] = o2;
    smem_o[wid][lane * 4u + 3u] = o3;
    __syncthreads();

    float sink = sinks[h];
    float m_max = sink;
    for (uint32_t w = 0u; w < 4u; w++) {
        if (smem_l[w] > 0.0f && smem_m[w] > m_max) {
            m_max = smem_m[w];
        }
    }
    float denom = expf(sink - m_max);
    float acc = 0.0f;
    for (uint32_t w = 0u; w < 4u; w++) {
        if (smem_l[w] > 0.0f) {
            float sc = expf(smem_m[w] - m_max);
            denom += smem_l[w] * sc;
            acc = fmaf(smem_o[w][tid], sc, acc);
        }
    }
    float out_val = acc / denom;
    uint32_t out_idx = h * head_dim + tid;
    attn_o[out_idx] = out_val * sigmoid_f32(gate_vec[out_idx]);
}

extern "C" __global__ void moe_select_top8(
    const float *router_logits,
    const float *exp_probs_b,
    uint32_t n_exp,
    uint32_t top_k,
    float route_scale,
    uint32_t *sel_ids,
    float *sel_weights
) {
    __shared__ float smem_val[4];
    __shared__ uint32_t smem_idx[4];
    __shared__ float smem_probs[128];
    __shared__ uint32_t out_ids[16];

    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;

    float my_sel = -INFINITY;
    if (tid < n_exp) {
        float p = sigmoid_f32(router_logits[tid]);
        smem_probs[tid] = p;
        my_sel = p + exp_probs_b[tid];
    }
    __syncthreads();

    for (uint32_t k = 0u; k < top_k; k++) {
        float v = my_sel;
        uint32_t idx = (tid < n_exp) ? tid : 0xFFFFFFFFu;
        for (uint32_t off = 16u; off > 0u; off >>= 1) {
            float ov = __shfl_xor(v, off, 32);
            uint32_t oidx = __shfl_xor(idx, off, 32);
            if (oidx != 0xFFFFFFFFu && (idx == 0xFFFFFFFFu || ov > v || (ov == v && oidx < idx))) {
                v = ov;
                idx = oidx;
            }
        }
        if (lane == 0u) {
            smem_val[wid] = v;
            smem_idx[wid] = idx;
        }
        __syncthreads();
        if (tid == 0u) {
            float bv = smem_val[0];
            uint32_t bi = smem_idx[0];
            for (uint32_t w = 1u; w < 4u; w++) {
                float ov = smem_val[w];
                uint32_t oi = smem_idx[w];
                if (oi != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || ov > bv || (ov == bv && oi < bi))) {
                    bv = ov;
                    bi = oi;
                }
            }
            out_ids[k] = bi;
            smem_idx[0] = bi;
        }
        __syncthreads();
        if (tid == smem_idx[0]) {
            my_sel = -INFINITY;
        }
    }

    if (tid == 0u) {
        float w_sum = 1.0e-20f;
        for (uint32_t k = 0u; k < top_k; k++) {
            uint32_t e = out_ids[k];
            sel_ids[k] = e;
            w_sum += smem_probs[e];
        }
        float scale = route_scale / w_sum;
        for (uint32_t k = 0u; k < top_k; k++) {
            sel_weights[k] = smem_probs[out_ids[k]] * scale;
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

__device__ __forceinline__ float nvfp4_subblock_dot_lut(
    uint8_t d_raw,
    uint2 q,
    float4 x0,
    float4 x1,
    float4 x2,
    float4 x3,
    const float *lut
) {
    float d = ue4m3_to_f32(d_raw);
    uint32_t q0 = q.x;
    uint32_t q1 = q.y;

    float s = lut[q0 & 0xFu] * x0.x;
    s = fmaf(lut[(q0 >> 4) & 0xFu], x2.x, s);
    s = fmaf(lut[(q0 >> 8) & 0xFu], x0.y, s);
    s = fmaf(lut[(q0 >> 12) & 0xFu], x2.y, s);
    s = fmaf(lut[(q0 >> 16) & 0xFu], x0.z, s);
    s = fmaf(lut[(q0 >> 20) & 0xFu], x2.z, s);
    s = fmaf(lut[(q0 >> 24) & 0xFu], x0.w, s);
    s = fmaf(lut[(q0 >> 28) & 0xFu], x2.w, s);

    s = fmaf(lut[q1 & 0xFu], x1.x, s);
    s = fmaf(lut[(q1 >> 4) & 0xFu], x3.x, s);
    s = fmaf(lut[(q1 >> 8) & 0xFu], x1.y, s);
    s = fmaf(lut[(q1 >> 12) & 0xFu], x3.y, s);
    s = fmaf(lut[(q1 >> 16) & 0xFu], x1.z, s);
    s = fmaf(lut[(q1 >> 20) & 0xFu], x3.z, s);
    s = fmaf(lut[(q1 >> 24) & 0xFu], x1.w, s);
    s = fmaf(lut[(q1 >> 28) & 0xFu], x3.w, s);

    return d * s;
}

extern "C" __global__ void moe_gate_up_situ_nvfp4(
    const uint8_t *gu_weights,
    const float *gu_scales,
    const float *moe_in,
    const uint32_t *sel_ids,
    uint32_t n_in,
    uint32_t d_ff,
    uint64_t exp_byte_stride,
    float beta,
    float lb,
    float *hidden_out
) {
    __shared__ float lut[16];
    init_e2m1_smem(lut);

    uint32_t hw = threadIdx.x >> 4;
    uint32_t lane16 = threadIdx.x & 15u;
    uint32_t r = blockIdx.x * 8u + hw;
    uint32_t k = blockIdx.y;
    if (r >= d_ff) {
        return;
    }

    uint32_t e = sel_ids[k];
    float sc = (gu_scales != nullptr) ? gu_scales[e] : 1.0f;

    uint32_t nb = n_in >> 6;
    uint64_t row_bytes = (uint64_t)nb * 36ull;
    const uint8_t *exp_base = gu_weights + (uint64_t)e * exp_byte_stride;
    const uint8_t *wg = exp_base + (uint64_t)r * row_bytes;
    const uint8_t *wu = exp_base + (uint64_t)(r + d_ff) * row_bytes;

    uint32_t blk = lane16 >> 2;
    uint32_t sub = lane16 & 3u;
    const float4 *x4 = (const float4 *)moe_in;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint32_t b = blk; b < nb; b += 4u) {
        uint64_t boff = (uint64_t)b * 36ull;
        const uint8_t *bg = wg + boff;
        const uint8_t *bu = wu + boff;
        uint8_t dg = bg[sub];
        uint8_t du = bu[sub];
        uint2 qg, qu;
        memcpy(&qg, bg + 4u + sub * 8u, 8);
        memcpy(&qu, bu + 4u + sub * 8u, 8);
        uint32_t xbase = (b << 4) + (sub << 2);
        float4 x0 = x4[xbase];
        float4 x1 = x4[xbase + 1u];
        float4 x2 = x4[xbase + 2u];
        float4 x3 = x4[xbase + 3u];
        acc_g += nvfp4_subblock_dot_lut(dg, qg, x0, x1, x2, x3, lut);
        acc_u += nvfp4_subblock_dot_lut(du, qu, x0, x1, x2, x3, lut);
    }

    acc_g = halfwarp_reduce_sum(acc_g) * sc;
    acc_u = halfwarp_reduce_sum(acc_u) * sc;

    if (lane16 == 0u) {
        float act = (beta * tanhf(acc_g / beta)) * sigmoid_f32(acc_g);
        float lin = lb * tanhf(acc_u / lb);
        hidden_out[(uint64_t)k * d_ff + r] = act * lin;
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
    __shared__ float lut[16];
    init_e2m1_smem(lut);

    uint32_t hw = threadIdx.x >> 4;
    uint32_t lane16 = threadIdx.x & 15u;
    uint32_t r0 = (blockIdx.x * 8u + hw) * 2u;
    if (r0 >= n_out) {
        return;
    }
    uint32_t r1 = r0 + 1u;
    bool has_r1 = r1 < n_out;

    uint32_t nb = n_in >> 6;
    uint64_t row_bytes = (uint64_t)nb * 36ull;
    uint32_t blk = lane16 >> 2;
    uint32_t sub = lane16 & 3u;

    float total0 = 0.0f;
    float total1 = 0.0f;

    for (uint32_t k = 0u; k < top_k; k++) {
        uint32_t e = sel_ids[k];
        float sc = (down_scales != nullptr) ? down_scales[e] : 1.0f;
        float wk = sel_weights[k] * sc;
        const uint8_t *exp_base = down_weights + (uint64_t)e * exp_byte_stride;
        const uint8_t *w0 = exp_base + (uint64_t)r0 * row_bytes;
        const uint8_t *w1 = has_r1 ? (w0 + row_bytes) : w0;
        const float4 *x4 = (const float4 *)(hidden_in + (uint64_t)k * n_in);

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint32_t b = blk; b < nb; b += 4u) {
            uint64_t boff = (uint64_t)b * 36ull;
            const uint8_t *b0 = w0 + boff;
            const uint8_t *b1 = w1 + boff;
            uint8_t d0 = b0[sub];
            uint8_t d1 = b1[sub];
            uint2 q0, q1;
            memcpy(&q0, b0 + 4u + sub * 8u, 8);
            memcpy(&q1, b1 + 4u + sub * 8u, 8);
            uint32_t xbase = (b << 4) + (sub << 2);
            float4 x0 = x4[xbase];
            float4 x1 = x4[xbase + 1u];
            float4 x2 = x4[xbase + 2u];
            float4 x3 = x4[xbase + 3u];
            acc0 += nvfp4_subblock_dot_lut(d0, q0, x0, x1, x2, x3, lut);
            acc1 += nvfp4_subblock_dot_lut(d1, q1, x0, x1, x2, x3, lut);
        }
        total0 = fmaf(acc0, wk, total0);
        total1 = fmaf(acc1, wk, total1);
    }

    total0 = halfwarp_reduce_sum(total0);
    total1 = halfwarp_reduce_sum(total1);
    if (lane16 == 0u) {
        const float4 *cw4 = (const float4 *)conv_w;
        uint32_t s0 = r0 * 3u;
        float p0 = conv_state[s0];
        float p1 = conv_state[s0 + 1u];
        float p2 = conv_state[s0 + 2u];
        conv_state[s0] = p1;
        conv_state[s0 + 1u] = p2;
        conv_state[s0 + 2u] = total0;
        float4 wv0 = cw4[r0];
        float y0 = (total0 + fmaf(p0, wv0.x, fmaf(p1, wv0.y, fmaf(p2, wv0.z, total0 * wv0.w)))) * 0.44721359549995793f;
        out[r0] = residual[r0] + y0;
        if (has_r1) {
            uint32_t s1 = r1 * 3u;
            float q0 = conv_state[s1];
            float q1 = conv_state[s1 + 1u];
            float q2 = conv_state[s1 + 2u];
            conv_state[s1] = q1;
            conv_state[s1 + 1u] = q2;
            conv_state[s1 + 2u] = total1;
            float4 wv1 = cw4[r1];
            float y1 = (total1 + fmaf(q0, wv1.x, fmaf(q1, wv1.y, fmaf(q2, wv1.z, total1 * wv1.w)))) * 0.44721359549995793f;
            out[r1] = residual[r1] + y1;
        }
    }
}

extern "C" __global__ void moe_gate_up_situ_q8_0(
    const uint8_t *gu_weights,
    const float *gu_scales,
    const float *moe_in,
    const uint32_t *sel_ids,
    uint32_t n_in,
    uint32_t d_ff,
    uint64_t exp_byte_stride,
    float beta,
    float lb,
    float *hidden_out
) {
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t r = blockIdx.x * 4u + wid;
    uint32_t k = blockIdx.y;
    if (r >= d_ff) {
        return;
    }

    uint32_t e = sel_ids[k];
    float sc = (gu_scales != nullptr) ? gu_scales[e] : 1.0f;

    uint32_t nb = n_in >> 5;
    uint64_t row_bytes = (uint64_t)nb * 34ull;
    const uint8_t *exp_base = gu_weights + (uint64_t)e * exp_byte_stride;
    const uint8_t *wg = exp_base + (uint64_t)r * row_bytes;
    const uint8_t *wu = exp_base + (uint64_t)(r + d_ff) * row_bytes;

    uint32_t g = lane >> 2;
    uint32_t t = lane & 3u;
    const float4 *x4 = (const float4 *)moe_in;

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
        hidden_out[(uint64_t)k * d_ff + r] = act * lin;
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
    uint32_t r0 = (blockIdx.x * 8u + hw) * 2u;
    if (r0 >= n_out) {
        return;
    }
    uint32_t r1 = r0 + 1u;
    bool has_r1 = r1 < n_out;

    uint32_t nb = n_in >> 5;
    uint64_t row_bytes = (uint64_t)nb * 34ull;
    uint32_t g = lane16 >> 2;
    uint32_t t = lane16 & 3u;

    float total0 = 0.0f;
    float total1 = 0.0f;

    for (uint32_t k = 0u; k < top_k; k++) {
        uint32_t e = sel_ids[k];
        float sc = (down_scales != nullptr) ? down_scales[e] : 1.0f;
        float wk = sel_weights[k] * sc;
        const uint8_t *exp_base = down_weights + (uint64_t)e * exp_byte_stride;
        const uint8_t *w0 = exp_base + (uint64_t)r0 * row_bytes;
        const uint8_t *w1 = has_r1 ? (w0 + row_bytes) : w0;
        const float4 *x4 = (const float4 *)(hidden_in + (uint64_t)k * n_in);

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint32_t b = g; b < nb; b += 4u) {
            uint32_t xbase = (b << 3) + (t << 1);
            float4 xv0 = x4[xbase];
            float4 xv1 = x4[xbase + 1u];
            acc0 += q8_0_block_quarter(w0 + (uint64_t)b * 34ull, t, xv0, xv1);
            if (has_r1) {
                acc1 += q8_0_block_quarter(w1 + (uint64_t)b * 34ull, t, xv0, xv1);
            }
        }
        total0 = fmaf(acc0, wk, total0);
        if (has_r1) {
            total1 = fmaf(acc1, wk, total1);
        }
    }

    total0 = halfwarp_reduce_sum(total0);
    if (has_r1) {
        total1 = halfwarp_reduce_sum(total1);
    }
    if (lane16 == 0u) {
        const float4 *cw4 = (const float4 *)conv_w;
        uint32_t s0 = r0 * 3u;
        float p0 = conv_state[s0];
        float p1 = conv_state[s0 + 1u];
        float p2 = conv_state[s0 + 2u];
        conv_state[s0] = p1;
        conv_state[s0 + 1u] = p2;
        conv_state[s0 + 2u] = total0;
        float4 wv0 = cw4[r0];
        float y0 = (total0 + fmaf(p0, wv0.x, fmaf(p1, wv0.y, fmaf(p2, wv0.z, total0 * wv0.w)))) * 0.44721359549995793f;
        out[r0] = residual[r0] + y0;
        if (has_r1) {
            uint32_t s1 = r1 * 3u;
            float q0 = conv_state[s1];
            float q1 = conv_state[s1 + 1u];
            float q2 = conv_state[s1 + 2u];
            conv_state[s1] = q1;
            conv_state[s1 + 1u] = q2;
            conv_state[s1 + 2u] = total1;
            float4 wv1 = cw4[r1];
            float y1 = (total1 + fmaf(q0, wv1.x, fmaf(q1, wv1.y, fmaf(q2, wv1.z, total1 * wv1.w)))) * 0.44721359549995793f;
            out[r1] = residual[r1] + y1;
        }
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
