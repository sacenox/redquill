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
    __shared__ float smem[5][8];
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
    uint32_t gate_rank,
    uint32_t d_model
) {
    uint32_t c = blockIdx.y;
    uint32_t hw = threadIdx.x >> 4;
    uint32_t lane16 = threadIdx.x & 15u;
    uint32_t row = blockIdx.x * 8u + hw;
    if (row >= d_model) {
        return;
    }
    const float *w_gain = (c == 0u) ? wg0 : ((c == 1u) ? wg1 : wg2);
    const float *w_forget = (c == 0u) ? wf0 : ((c == 1u) ? wf1 : wf2);
    float *cur = cur3 + (uint64_t)c * d_model;
    const float *msg = msg3 + (uint64_t)c * d_model;
    const float4 *h4 = (const float4 *)(h3 + (uint64_t)c * gate_rank);
    const float4 *wg4 = (const float4 *)(w_gain + (uint64_t)row * gate_rank);
    const float4 *wf4 = (const float4 *)(w_forget + (uint64_t)row * gate_rank);
    uint32_t n4 = gate_rank >> 2;
    float g_acc = 0.0f;
    float f_acc = 0.0f;
    for (uint32_t i = lane16; i < n4; i += 16u) {
        float4 hv = h4[i];
        float4 gv = wg4[i];
        float4 fv = wf4[i];
        g_acc = fmaf(gv.x, hv.x, fmaf(gv.y, hv.y, fmaf(gv.z, hv.z, fmaf(gv.w, hv.w, g_acc))));
        f_acc = fmaf(fv.x, hv.x, fmaf(fv.y, hv.y, fmaf(fv.z, hv.z, fmaf(fv.w, hv.w, f_acc))));
    }
    g_acc += __shfl_xor(g_acc, 8, 32);
    g_acc += __shfl_xor(g_acc, 4, 32);
    g_acc += __shfl_xor(g_acc, 2, 32);
    g_acc += __shfl_xor(g_acc, 1, 32);
    f_acc += __shfl_xor(f_acc, 8, 32);
    f_acc += __shfl_xor(f_acc, 4, 32);
    f_acc += __shfl_xor(f_acc, 2, 32);
    f_acc += __shfl_xor(f_acc, 1, 32);
    if (lane16 == 0u) {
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
    uint32_t hw = threadIdx.x >> 4;
    uint32_t lane16 = threadIdx.x & 15u;
    uint32_t row = blockIdx.x * 8u + hw;
    if (row >= d_model) {
        return;
    }
    const float4 *h4 = (const float4 *)h;
    const float4 *wg4 = (const float4 *)(w_gain + (uint64_t)row * gate_rank);
    const float4 *wf4 = (const float4 *)(w_forget + (uint64_t)row * gate_rank);
    uint32_t n4 = gate_rank >> 2;
    float g_acc = 0.0f;
    float f_acc = 0.0f;
    for (uint32_t i = lane16; i < n4; i += 16u) {
        float4 hv = h4[i];
        float4 gv = wg4[i];
        float4 fv = wf4[i];
        g_acc = fmaf(gv.x, hv.x, fmaf(gv.y, hv.y, fmaf(gv.z, hv.z, fmaf(gv.w, hv.w, g_acc))));
        f_acc = fmaf(fv.x, hv.x, fmaf(fv.y, hv.y, fmaf(fv.z, hv.z, fmaf(fv.w, hv.w, f_acc))));
    }
    g_acc += __shfl_xor(g_acc, 8, 32);
    g_acc += __shfl_xor(g_acc, 4, 32);
    g_acc += __shfl_xor(g_acc, 2, 32);
    g_acc += __shfl_xor(g_acc, 1, 32);
    f_acc += __shfl_xor(f_acc, 8, 32);
    f_acc += __shfl_xor(f_acc, 4, 32);
    f_acc += __shfl_xor(f_acc, 2, 32);
    f_acc += __shfl_xor(f_acc, 1, 32);
    if (lane16 == 0u) {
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
    __shared__ float sx[2304];
    __shared__ float wvals[4];
    __shared__ uint32_t wids[4];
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
        block_vals[blockIdx.x] = bv;
        block_ids[blockIdx.x] = bi;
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
    __shared__ float smem_r[16];
    __shared__ float smem_m[4];
    __shared__ float smem_l[4];
    __shared__ float smem_o[4][128];

    uint32_t h = blockIdx.x;
    if (h >= n_head) {
        return;
    }
    uint32_t pos = step_params[1];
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
    __shared__ uint32_t s_last;
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t n4 = n_in >> 2;
    const float4 *x4 = (const float4 *)x;

    uint32_t r = blockIdx.x * 2u + wid;
    if (r < n_exp) {
        const float4 *wr = (const float4 *)(w + (uint64_t)r * n_in);
        float acc = 0.0f;
        for (uint32_t i = lane; i < n4; i += 32u) {
            float4 xv = x4[i];
            float4 wv = wr[i];
            acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0u) {
            __hip_atomic_store(&router_logits[r], acc, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __syncthreads();
    if (tid == 0u) {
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
    uint32_t top_k,
    uint64_t exp_byte_stride,
    float beta,
    float lb,
    float *hidden_out
) {
    __shared__ float lut[16];
    __shared__ float sx[2304];
    init_e2m1_smem(lut);
    const float4 *x4g = (const float4 *)moe_in;
    float4 *sx4 = (float4 *)sx;
    uint32_t n4 = n_in >> 2;
    for (uint32_t i = threadIdx.x; i < n4; i += 128u) {
        sx4[i] = x4g[i];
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
            float4 x0 = sx4[xbase];
            float4 x1 = sx4[xbase + 1u];
            float4 x2 = sx4[xbase + 2u];
            float4 x3 = sx4[xbase + 3u];
            acc_g += nvfp4_subblock_dot_lut(dg, qg, x0, x1, x2, x3, lut);
            acc_u += nvfp4_subblock_dot_lut(du, qu, x0, x1, x2, x3, lut);
        }

        acc_g = halfwarp_reduce_sum(acc_g) * sc;
        acc_u = halfwarp_reduce_sum(acc_u) * sc;

        if (lane16 == 0u) {
            float act = (beta * tanhf(acc_g / beta)) * sigmoid_f32(acc_g);
            float lin = lb * tanhf(acc_u / lb);
            hidden_out[idx] = act * lin;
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
    __shared__ float lut[16];
    init_e2m1_smem(lut);

    uint32_t hw = threadIdx.x >> 4;
    uint32_t lane16 = threadIdx.x & 15u;
    uint32_t r = blockIdx.x * 8u + hw;
    if (r >= n_out) {
        return;
    }

    uint32_t nb = n_in >> 6;
    uint64_t row_bytes = (uint64_t)nb * 36ull;
    uint32_t blk = lane16 >> 2;
    uint32_t sub = lane16 & 3u;

    float total = 0.0f;

    for (uint32_t k = 0u; k < top_k; k++) {
        uint32_t e = sel_ids[k];
        float sc = (down_scales != nullptr) ? down_scales[e] : 1.0f;
        float wk = sel_weights[k] * sc;
        const uint8_t *exp_base = down_weights + (uint64_t)e * exp_byte_stride;
        const uint8_t *w0 = exp_base + (uint64_t)r * row_bytes;
        const float4 *x4 = (const float4 *)(hidden_in + (uint64_t)k * n_in);

        float acc = 0.0f;
        for (uint32_t b = blk; b < nb; b += 4u) {
            uint64_t boff = (uint64_t)b * 36ull;
            const uint8_t *b0 = w0 + boff;
            uint8_t d0 = b0[sub];
            uint2 q0;
            memcpy(&q0, b0 + 4u + sub * 8u, 8);
            uint32_t xbase = (b << 4) + (sub << 2);
            float4 x0 = x4[xbase];
            float4 x1 = x4[xbase + 1u];
            float4 x2 = x4[xbase + 2u];
            float4 x3 = x4[xbase + 3u];
            acc += nvfp4_subblock_dot_lut(d0, q0, x0, x1, x2, x3, lut);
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
            float4 xv0 = sx4[xbase];
            float4 xv1 = sx4[xbase + 1u];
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


typedef __fp16 half8_v __attribute__((ext_vector_type(8)));
typedef __fp16 half16_v __attribute__((ext_vector_type(16)));
typedef float float8_v __attribute__((ext_vector_type(8)));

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

extern "C" __global__ void rmsnorm_pair_concat_batch(
    const float *a,
    const float *b,
    uint32_t m_tokens,
    uint32_t d_model,
    float eps,
    float *out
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
    float4 *dst4 = (float4 *)(out + (uint64_t)t * (2u * d_model) + (uint64_t)half * d_model);

    float sum_sq = 0.0f;
    for (uint32_t i = tid; i < n4; i += 256u) {
        float4 v = src4[i];
        sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
    }
    float total_sq = block_reduce_sum_256(sum_sq, smem);
    float inv = rsqrtf(total_sq / (float)d_model + eps);
    for (uint32_t i = tid; i < n4; i += 256u) {
        float4 v = src4[i];
        dst4[i] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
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
                float4 v = *(const float4 *)(w + (uint64_t)gn * K + k0 + c4);
                sB[r][c4 + 0u] = v.x;
                sB[r][c4 + 1u] = v.y;
                sB[r][c4 + 2u] = v.z;
                sB[r][c4 + 3u] = v.w;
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
    __shared__ float sH[32][65];
    __shared__ float sG[32][65];
    __shared__ float sF[32][65];

    uint32_t tid = threadIdx.x;
    uint32_t ty = tid >> 3;
    uint32_t tx = tid & 7u;
    uint32_t m0 = blockIdx.y * 32u;
    uint32_t n0 = blockIdx.x * 32u;
    uint32_t gr4 = gate_rank >> 2;

    for (uint32_t idx = tid; idx < 32u * gr4; idx += 128u) {
        uint32_t r = idx / gr4;
        uint32_t c4 = (idx - r * gr4) << 2;
        uint32_t gm = m0 + r;
        if (gm < M) {
            float4 hv = *(const float4 *)(h + (uint64_t)gm * gate_rank + c4);
            sH[r][c4 + 0u] = hv.x;
            sH[r][c4 + 1u] = hv.y;
            sH[r][c4 + 2u] = hv.z;
            sH[r][c4 + 3u] = hv.w;
        } else {
            sH[r][c4 + 0u] = 0.0f;
            sH[r][c4 + 1u] = 0.0f;
            sH[r][c4 + 2u] = 0.0f;
            sH[r][c4 + 3u] = 0.0f;
        }
        uint32_t gn = n0 + r;
        if (gn < d_model) {
            float4 gv = *(const float4 *)(w_gain + (uint64_t)gn * gate_rank + c4);
            float4 fv = *(const float4 *)(w_forget + (uint64_t)gn * gate_rank + c4);
            sG[r][c4 + 0u] = gv.x;
            sG[r][c4 + 1u] = gv.y;
            sG[r][c4 + 2u] = gv.z;
            sG[r][c4 + 3u] = gv.w;
            sF[r][c4 + 0u] = fv.x;
            sF[r][c4 + 1u] = fv.y;
            sF[r][c4 + 2u] = fv.z;
            sF[r][c4 + 3u] = fv.w;
        } else {
            sG[r][c4 + 0u] = 0.0f;
            sG[r][c4 + 1u] = 0.0f;
            sG[r][c4 + 2u] = 0.0f;
            sG[r][c4 + 3u] = 0.0f;
            sF[r][c4 + 0u] = 0.0f;
            sF[r][c4 + 1u] = 0.0f;
            sF[r][c4 + 2u] = 0.0f;
            sF[r][c4 + 3u] = 0.0f;
        }
    }
    __syncthreads();

    float ga[2][4];
    float fa[2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            ga[i][j] = 0.0f;
            fa[i][j] = 0.0f;
        }
    }

    for (uint32_t k = 0u; k < gate_rank; k++) {
        float h0 = sH[ty * 2u + 0u][k];
        float h1 = sH[ty * 2u + 1u][k];
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; j++) {
            float gv = sG[tx * 4u + j][k];
            float fv = sF[tx * 4u + j][k];
            ga[0][j] = fmaf(h0, gv, ga[0][j]);
            ga[1][j] = fmaf(h1, gv, ga[1][j]);
            fa[0][j] = fmaf(h0, fv, fa[0][j]);
            fa[1][j] = fmaf(h1, fv, fa[1][j]);
        }
    }

    #pragma unroll
    for (uint32_t i = 0u; i < 2u; i++) {
        uint32_t gm = m0 + ty * 2u + i;
        if (gm < M) {
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; j++) {
                uint32_t gn = n0 + tx * 4u + j;
                if (gn < d_model) {
                    uint64_t off = (uint64_t)gm * d_model + gn;
                    float g = tanhf(ga[i][j]);
                    float f = tanhf(fa[i][j]);
                    float cv = cur[off];
                    cur[off] = (cv - f * cv) + g * msg[off];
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
    __shared__ __fp16 sAh[64][40];
    __shared__ __fp16 sAl[64][40];
    __shared__ __fp16 sB[64][40];
    __shared__ float sD[64];

    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t wm = (wid >> 1) * 32u;
    uint32_t wn = (wid & 1u) * 32u;

    uint32_t m0 = blockIdx.y * 64u;
    uint32_t n0 = blockIdx.x * 64u;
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

    for (uint32_t b = 0u; b < nb; b++) {
        uint32_t k0 = b << 5;
        if (tid < 64u) {
            uint32_t gn = n0 + tid;
            sD[tid] = (gn < N) ? f16_bytes_to_f32(w + (uint64_t)gn * row_bytes + (uint64_t)b * 34ull) : 0.0f;
        }
        for (uint32_t idx = tid; idx < 64u * 8u; idx += 128u) {
            uint32_t r = idx >> 3;
            uint32_t c4 = (idx & 7u) << 2;
            uint32_t gm = m0 + r;
            if (gm < M) {
                float4 v = *(const float4 *)(x + (uint64_t)gm * K + k0 + c4);
                __fp16 h0 = (__fp16)v.x;
                __fp16 h1 = (__fp16)v.y;
                __fp16 h2 = (__fp16)v.z;
                __fp16 h3 = (__fp16)v.w;
                sAh[r][c4 + 0u] = h0;
                sAh[r][c4 + 1u] = h1;
                sAh[r][c4 + 2u] = h2;
                sAh[r][c4 + 3u] = h3;
                sAl[r][c4 + 0u] = (__fp16)(v.x - (float)h0);
                sAl[r][c4 + 1u] = (__fp16)(v.y - (float)h1);
                sAl[r][c4 + 2u] = (__fp16)(v.z - (float)h2);
                sAl[r][c4 + 3u] = (__fp16)(v.w - (float)h3);
            } else {
                sAh[r][c4 + 0u] = (__fp16)0.0f;
                sAh[r][c4 + 1u] = (__fp16)0.0f;
                sAh[r][c4 + 2u] = (__fp16)0.0f;
                sAh[r][c4 + 3u] = (__fp16)0.0f;
                sAl[r][c4 + 0u] = (__fp16)0.0f;
                sAl[r][c4 + 1u] = (__fp16)0.0f;
                sAl[r][c4 + 2u] = (__fp16)0.0f;
                sAl[r][c4 + 3u] = (__fp16)0.0f;
            }
            uint32_t gn = n0 + r;
            if (gn < N) {
                const uint8_t *bp = w + (uint64_t)gn * row_bytes + (uint64_t)b * 34ull;
                uint32_t q4;
                memcpy(&q4, bp + 2u + c4, 4);
                sB[r][c4 + 0u] = (__fp16)(int8_t)(q4 & 0xFFu);
                sB[r][c4 + 1u] = (__fp16)(int8_t)((q4 >> 8) & 0xFFu);
                sB[r][c4 + 2u] = (__fp16)(int8_t)((q4 >> 16) & 0xFFu);
                sB[r][c4 + 3u] = (__fp16)(int8_t)((q4 >> 24) & 0xFFu);
            } else {
                sB[r][c4 + 0u] = (__fp16)0.0f;
                sB[r][c4 + 1u] = (__fp16)0.0f;
                sB[r][c4 + 2u] = (__fp16)0.0f;
                sB[r][c4 + 3u] = (__fp16)0.0f;
            }
        }
        __syncthreads();

        float8_v blk[2][2];
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                blk[i][j] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            }
        }
        #pragma unroll
        for (uint32_t ks = 0u; ks < 32u; ks += 16u) {
            half16_v ah0 = load_half16_aligned(&sAh[wm + lr][ks]);
            half16_v ah1 = load_half16_aligned(&sAh[wm + 16u + lr][ks]);
            half16_v al0 = load_half16_aligned(&sAl[wm + lr][ks]);
            half16_v al1 = load_half16_aligned(&sAl[wm + 16u + lr][ks]);
            half16_v b0 = load_half16_aligned(&sB[wn + lr][ks]);
            half16_v b1 = load_half16_aligned(&sB[wn + 16u + lr][ks]);
            blk[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah0, b0, blk[0][0]);
            blk[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(al0, b0, blk[0][0]);
            blk[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah0, b1, blk[0][1]);
            blk[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(al0, b1, blk[0][1]);
            blk[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah1, b0, blk[1][0]);
            blk[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(al1, b0, blk[1][0]);
            blk[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah1, b1, blk[1][1]);
            blk[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(al1, b1, blk[1][1]);
        }
        float d0 = sD[wn + lr];
        float d1 = sD[wn + 16u + lr];
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            acc[0][0][i] = fmaf(blk[0][0][i], d0, acc[0][0][i]);
            acc[0][1][i] = fmaf(blk[0][1][i], d1, acc[0][1][i]);
            acc[1][0][i] = fmaf(blk[1][0][i], d0, acc[1][0][i]);
            acc[1][1][i] = fmaf(blk[1][1][i], d1, acc[1][1][i]);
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
    __shared__ __fp16 sQ[64][128];
    __shared__ float sR[64][16];
    __shared__ __fp16 sK[16][128];
    __shared__ __fp16 sVt[128][16];
    __shared__ __fp16 sP[4][16][16];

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
    float inv_sqrt_dh = rsqrtf((float)head_dim);

    for (uint32_t idx = tid; idx < 64u * 32u; idx += 128u) {
        uint32_t qm = idx >> 5;
        uint32_t d4 = (idx & 31u) << 2;
        uint32_t t = t_base + qm;
        if (t < m_tokens) {
            float4 qv = *(const float4 *)(q_cur + (uint64_t)t * q_dim + (uint64_t)h * head_dim + d4);
            sQ[qm][d4 + 0u] = (__fp16)(qv.x * inv_sqrt_dh);
            sQ[qm][d4 + 1u] = (__fp16)(qv.y * inv_sqrt_dh);
            sQ[qm][d4 + 2u] = (__fp16)(qv.z * inv_sqrt_dh);
            sQ[qm][d4 + 3u] = (__fp16)(qv.w * inv_sqrt_dh);
        } else {
            sQ[qm][d4 + 0u] = (__fp16)0.0f;
            sQ[qm][d4 + 1u] = (__fp16)0.0f;
            sQ[qm][d4 + 2u] = (__fp16)0.0f;
            sQ[qm][d4 + 3u] = (__fp16)0.0f;
        }
    }
    for (uint32_t idx = tid; idx < 64u * 4u; idx += 128u) {
        uint32_t qm = idx >> 2;
        uint32_t c4 = (idx & 3u) << 2;
        uint32_t t = t_base + qm;
        if (t < m_tokens) {
            float4 rv = *(const float4 *)(r_cur + (uint64_t)t * rel_dim + (uint64_t)h * d_rel + c4);
            sR[qm][c4 + 0u] = rv.x;
            sR[qm][c4 + 1u] = rv.y;
            sR[qm][c4 + 2u] = rv.z;
            sR[qm][c4 + 3u] = rv.w;
        } else {
            sR[qm][c4 + 0u] = 0.0f;
            sR[qm][c4 + 1u] = 0.0f;
            sR[qm][c4 + 2u] = 0.0f;
            sR[qm][c4 + 3u] = 0.0f;
        }
    }
    __syncthreads();

    uint32_t wm = wid * 16u;
    float m_row[8];
    float l_row[8];
    float8_v o_frag[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint32_t qm = wm + (uint32_t)i * 2u + half_id;
        uint32_t t = t_base + qm;
        m_row[i] = (t < m_tokens) ? sinks[(uint64_t)t * n_head + h] : 0.0f;
        l_row[i] = 1.0f;
        o_frag[i] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    uint32_t t_last = (t_base + 63u < m_tokens) ? (t_base + 63u) : (m_tokens - 1u);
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
                for (int dt = 0; dt < 8; dt++) {
                    o_frag[dt][i] *= alpha;
                }
                sP[wid][local_m][lr] = (__fp16)pval;
            }
            __builtin_amdgcn_wave_barrier();

            half16_v pf = load_half16_aligned(&sP[wid][lr][0]);
            #pragma unroll
            for (int dt = 0; dt < 8; dt++) {
                half16_v vf = load_half16_aligned(&sVt[dt * 16u + lr][0]);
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
                uint64_t out_base = (uint64_t)t * q_dim + (uint64_t)h * head_dim;
                #pragma unroll
                for (int dt = 0; dt < 8; dt++) {
                    uint32_t d = (uint32_t)dt * 16u + lr;
                    uint64_t off = out_base + d;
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

typedef __fp16 half2_v __attribute__((ext_vector_type(2)));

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

__device__ __forceinline__ void store_f4_as_h4(__fp16 *dst, float4 v) {
    half2_v h0 = {(__fp16)v.x, (__fp16)v.y};
    half2_v h1 = {(__fp16)v.z, (__fp16)v.w};
    uint2 p;
    memcpy(&p.x, &h0, 4);
    memcpy(&p.y, &h1, 4);
    *(uint2 *)dst = p;
}

__device__ __forceinline__ void unpack_nvfp4_subblock_h16(__fp16 *dst, const uint8_t *bp, uint32_t sub) {
    __fp16 dh = (__fp16)ue4m3_to_f32(bp[sub]);
    half2_v dh2 = {dh, dh};
    uint2 q;
    memcpy(&q, bp + 4u + sub * 8u, 8);
    uint32_t q0 = q.x;
    uint32_t q1 = q.y;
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

extern "C" __global__ void moe_gate_up_situ_batch_nvfp4(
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
    float *hidden_out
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
    uint32_t r_base = blockIdx.x * 32u;
    uint32_t nb = n_in >> 6;
    uint64_t row_bytes = (uint64_t)nb * 36ull;
    const uint8_t *exp_base = gu_weights + (uint64_t)e * exp_byte_stride;

    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t wm = (wid >> 1) * 32u;
    uint32_t wn = (wid & 1u) * 16u;
    uint32_t lr = lane & 15u;

    float8_v acc_g0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float8_v acc_g1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float8_v acc_u0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float8_v acc_u1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    uint32_t t_len_pad16 = (t_len + 15u) & ~15u;
    bool do_a0 = wm < t_len;
    bool do_a1 = (wm + 16u) < t_len;

    for (uint32_t b = 0u; b < nb; b++) {
        uint32_t k0 = b << 6;
        for (uint32_t idx = tid; idx < t_len_pad16 * 16u; idx += 128u) {
            uint32_t r = idx >> 4;
            uint32_t c4 = (idx & 15u) << 2;
            if (r < t_len) {
                uint32_t tok = s_tok[r];
                float4 v = *(const float4 *)(moe_in + (uint64_t)tok * n_in + k0 + c4);
                store_f4_as_h4(&sA[r][c4], v);
            } else {
                *(uint2 *)&sA[r][c4] = make_uint2(0u, 0u);
            }
        }
        for (uint32_t idx = tid; idx < 64u * 4u; idx += 128u) {
            uint32_t r = idx >> 2;
            uint32_t sub = idx & 3u;
            uint32_t cs = sub << 4;
            uint32_t local_row = r & 31u;
            uint32_t g_row = r_base + local_row;
            if (g_row < d_ff) {
                uint32_t mat_row = (r < 32u) ? g_row : (d_ff + g_row);
                const uint8_t *bp = exp_base + (uint64_t)mat_row * row_bytes + (uint64_t)b * 36ull;
                unpack_nvfp4_subblock_h16(&sB[r][cs], bp, sub);
            } else {
                *(uint4 *)&sB[r][cs] = make_uint4(0u, 0u, 0u, 0u);
                *(uint4 *)&sB[r][cs + 8u] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (do_a0) {
            #pragma unroll
            for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
                half16_v a0 = load_half16_aligned(&sA[wm + lr][ks]);
                half16_v bg = load_half16_aligned(&sB[wn + lr][ks]);
                half16_v bu = load_half16_aligned(&sB[32u + wn + lr][ks]);
                acc_g0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg, acc_g0);
                acc_u0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu, acc_u0);
                if (do_a1) {
                    half16_v a1 = load_half16_aligned(&sA[wm + 16u + lr][ks]);
                    acc_g1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bg, acc_g1);
                    acc_u1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bu, acc_u1);
                }
            }
        }
        __syncthreads();
    }

    uint32_t half_id = lane >> 4;
    uint32_t c = r_base + wn + lr;
    if (c < d_ff) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            uint32_t r0 = wm + (uint32_t)i * 2u + half_id;
            if (r0 < t_len) {
                float gv = acc_g0[i] * sc;
                float uv = acc_u0[i] * sc;
                float act = (beta * tanhf(gv / beta)) * sigmoid_f32(gv);
                float lin = lb * tanhf(uv / lb);
                hidden_out[(uint64_t)(t_start + r0) * d_ff + c] = act * lin;
            }
            uint32_t r1 = wm + 16u + (uint32_t)i * 2u + half_id;
            if (r1 < t_len) {
                float gv = acc_g1[i] * sc;
                float uv = acc_u1[i] * sc;
                float act = (beta * tanhf(gv / beta)) * sigmoid_f32(gv);
                float lin = lb * tanhf(uv / lb);
                hidden_out[(uint64_t)(t_start + r1) * d_ff + c] = act * lin;
            }
        }
    }
}

extern "C" __global__ void moe_down_batch_nvfp4(
    const uint8_t *down_weights,
    const float *down_scales,
    const float *hidden_in,
    const uint32_t *sorted_slot,
    const float *sorted_wt,
    const uint32_t *tile_exp,
    const uint32_t *tile_start,
    const uint32_t *tile_len,
    const uint32_t *n_tiles_ptr,
    uint32_t n_in,
    uint32_t n_out,
    uint64_t exp_byte_stride,
    float *down_slots_out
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

    uint32_t n0 = blockIdx.x * 64u;
    uint32_t nb = n_in >> 6;
    uint64_t row_bytes = (uint64_t)nb * 36ull;
    const uint8_t *exp_base = down_weights + (uint64_t)e * exp_byte_stride;

    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t wm = (wid >> 1) * 32u;
    uint32_t wn = (wid & 1u) * 32u;
    uint32_t lr = lane & 15u;

    float8_v acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            acc[i][j] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    uint32_t t_len_pad16 = (t_len + 15u) & ~15u;
    bool do_a0 = wm < t_len;
    bool do_a1 = (wm + 16u) < t_len;

    for (uint32_t b = 0u; b < nb; b++) {
        uint32_t k0 = b << 6;
        for (uint32_t idx = tid; idx < t_len_pad16 * 16u; idx += 128u) {
            uint32_t r = idx >> 4;
            uint32_t c4 = (idx & 15u) << 2;
            if (r < t_len) {
                float4 v = *(const float4 *)(hidden_in + (uint64_t)(t_start + r) * n_in + k0 + c4);
                store_f4_as_h4(&sA[r][c4], v);
            } else {
                *(uint2 *)&sA[r][c4] = make_uint2(0u, 0u);
            }
        }
        for (uint32_t idx = tid; idx < 64u * 4u; idx += 128u) {
            uint32_t r = idx >> 2;
            uint32_t sub = idx & 3u;
            uint32_t cs = sub << 4;
            uint32_t gn = n0 + r;
            if (gn < n_out) {
                const uint8_t *bp = exp_base + (uint64_t)gn * row_bytes + (uint64_t)b * 36ull;
                unpack_nvfp4_subblock_h16(&sB[r][cs], bp, sub);
            } else {
                *(uint4 *)&sB[r][cs] = make_uint4(0u, 0u, 0u, 0u);
                *(uint4 *)&sB[r][cs + 8u] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (do_a0) {
            #pragma unroll
            for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
                half16_v a0 = load_half16_aligned(&sA[wm + lr][ks]);
                half16_v b0 = load_half16_aligned(&sB[wn + lr][ks]);
                half16_v b1 = load_half16_aligned(&sB[wn + 16u + lr][ks]);
                acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[0][0]);
                acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, acc[0][1]);
                if (do_a1) {
                    half16_v a1 = load_half16_aligned(&sA[wm + 16u + lr][ks]);
                    acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, acc[1][0]);
                    acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[1][1]);
                }
            }
        }
        __syncthreads();
    }

    uint32_t half_id = lane >> 4;
    uint32_t c0 = n0 + wn + lr;
    uint32_t c1 = c0 + 16u;
    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            uint32_t lr_m = wm + (uint32_t)mi * 16u + (uint32_t)i * 2u + half_id;
            if (lr_m < t_len) {
                uint64_t slot_base = (uint64_t)s_slot[lr_m] * n_out;
                float wsc = s_wt[lr_m];
                if (c0 < n_out) {
                    down_slots_out[slot_base + c0] = acc[mi][0][i] * wsc;
                }
                if (c1 < n_out) {
                    down_slots_out[slot_base + c1] = acc[mi][1][i] * wsc;
                }
            }
        }
    }
}

extern "C" __global__ void moe_gate_up_situ_batch_q8_0(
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
    float *hidden_out
) {
    uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= *n_tiles_ptr) {
        return;
    }

    __shared__ uint32_t s_tok[64];
    __shared__ __fp16 sA[64][40];
    __shared__ __fp16 sB[64][40];
    __shared__ float sD[64];

    uint32_t tid = threadIdx.x;
    uint32_t t_start = tile_start[tile_idx];
    uint32_t t_len = tile_len[tile_idx];
    if (tid < t_len) {
        s_tok[tid] = sorted_tok[t_start + tid];
    }
    __syncthreads();

    uint32_t e = tile_exp[tile_idx];
    float sc = (gu_scales != nullptr) ? gu_scales[e] : 1.0f;
    uint32_t r_base = blockIdx.x * 32u;
    uint32_t nb = n_in >> 5;
    uint64_t row_bytes = (uint64_t)nb * 34ull;
    const uint8_t *exp_base = gu_weights + (uint64_t)e * exp_byte_stride;

    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t wm = (wid >> 1) * 32u;
    uint32_t wn = (wid & 1u) * 16u;
    uint32_t lr = lane & 15u;

    float8_v acc_g0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float8_v acc_g1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float8_v acc_u0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float8_v acc_u1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    bool do_a0 = wm < t_len;
    bool do_a1 = (wm + 16u) < t_len;

    for (uint32_t b = 0u; b < nb; b++) {
        uint32_t k0 = b << 5;
        if (tid < 64u) {
            uint32_t g_row = r_base + (tid & 31u);
            if (g_row < d_ff) {
                uint32_t mat_row = (tid < 32u) ? g_row : (d_ff + g_row);
                sD[tid] = f16_bytes_to_f32(exp_base + (uint64_t)mat_row * row_bytes + (uint64_t)b * 34ull);
            } else {
                sD[tid] = 0.0f;
            }
        }
        for (uint32_t idx = tid; idx < 64u * 8u; idx += 128u) {
            uint32_t r = idx >> 3;
            uint32_t c4 = (idx & 7u) << 2;
            if (r < t_len) {
                uint32_t tok = s_tok[r];
                float4 v = *(const float4 *)(moe_in + (uint64_t)tok * n_in + k0 + c4);
                store_f4_as_h4(&sA[r][c4], v);
            } else {
                *(uint2 *)&sA[r][c4] = make_uint2(0u, 0u);
            }
            uint32_t g_row = r_base + (r & 31u);
            if (g_row < d_ff) {
                uint32_t mat_row = (r < 32u) ? g_row : (d_ff + g_row);
                const uint8_t *bp = exp_base + (uint64_t)mat_row * row_bytes + (uint64_t)b * 34ull;
                uint32_t q4;
                memcpy(&q4, bp + 2u + c4, 4);
                sB[r][c4 + 0u] = (__fp16)(int8_t)(q4 & 0xFFu);
                sB[r][c4 + 1u] = (__fp16)(int8_t)((q4 >> 8) & 0xFFu);
                sB[r][c4 + 2u] = (__fp16)(int8_t)((q4 >> 16) & 0xFFu);
                sB[r][c4 + 3u] = (__fp16)(int8_t)((q4 >> 24) & 0xFFu);
            } else {
                *(uint2 *)&sB[r][c4] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        if (do_a0) {
            float8_v bg0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float8_v bg1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float8_v bu0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float8_v bu1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (uint32_t ks = 0u; ks < 32u; ks += 16u) {
                half16_v a0 = load_half16_aligned(&sA[wm + lr][ks]);
                half16_v bg = load_half16_aligned(&sB[wn + lr][ks]);
                half16_v bu = load_half16_aligned(&sB[32u + wn + lr][ks]);
                bg0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg, bg0);
                bu0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu, bu0);
                if (do_a1) {
                    half16_v a1 = load_half16_aligned(&sA[wm + 16u + lr][ks]);
                    bg1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bg, bg1);
                    bu1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bu, bu1);
                }
            }
            float dg = sD[wn + lr];
            float du = sD[32u + wn + lr];
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                acc_g0[i] = fmaf(bg0[i], dg, acc_g0[i]);
                acc_u0[i] = fmaf(bu0[i], du, acc_u0[i]);
                if (do_a1) {
                    acc_g1[i] = fmaf(bg1[i], dg, acc_g1[i]);
                    acc_u1[i] = fmaf(bu1[i], du, acc_u1[i]);
                }
            }
        }
        __syncthreads();
    }

    uint32_t half_id = lane >> 4;
    uint32_t c = r_base + wn + lr;
    if (c < d_ff) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            uint32_t r0 = wm + (uint32_t)i * 2u + half_id;
            if (r0 < t_len) {
                float gv = acc_g0[i] * sc;
                float uv = acc_u0[i] * sc;
                float act = (beta * tanhf(gv / beta)) * sigmoid_f32(gv);
                float lin = lb * tanhf(uv / lb);
                hidden_out[(uint64_t)(t_start + r0) * d_ff + c] = act * lin;
            }
            uint32_t r1 = wm + 16u + (uint32_t)i * 2u + half_id;
            if (r1 < t_len) {
                float gv = acc_g1[i] * sc;
                float uv = acc_u1[i] * sc;
                float act = (beta * tanhf(gv / beta)) * sigmoid_f32(gv);
                float lin = lb * tanhf(uv / lb);
                hidden_out[(uint64_t)(t_start + r1) * d_ff + c] = act * lin;
            }
        }
    }
}

extern "C" __global__ void moe_down_batch_q8_0(
    const uint8_t *down_weights,
    const float *down_scales,
    const float *hidden_in,
    const uint32_t *sorted_slot,
    const float *sorted_wt,
    const uint32_t *tile_exp,
    const uint32_t *tile_start,
    const uint32_t *tile_len,
    const uint32_t *n_tiles_ptr,
    uint32_t n_in,
    uint32_t n_out,
    uint64_t exp_byte_stride,
    float *down_slots_out
) {
    uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= *n_tiles_ptr) {
        return;
    }

    __shared__ uint32_t s_slot[64];
    __shared__ float s_wt[64];
    __shared__ __fp16 sA[64][40];
    __shared__ __fp16 sB[64][40];
    __shared__ float sD[64];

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

    uint32_t n0 = blockIdx.x * 64u;
    uint32_t nb = n_in >> 5;
    uint64_t row_bytes = (uint64_t)nb * 34ull;
    const uint8_t *exp_base = down_weights + (uint64_t)e * exp_byte_stride;

    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t wm = (wid >> 1) * 32u;
    uint32_t wn = (wid & 1u) * 32u;
    uint32_t lr = lane & 15u;

    float8_v acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            acc[i][j] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    bool do_a0 = wm < t_len;
    bool do_a1 = (wm + 16u) < t_len;

    for (uint32_t b = 0u; b < nb; b++) {
        uint32_t k0 = b << 5;
        if (tid < 64u) {
            uint32_t gn = n0 + tid;
            sD[tid] = (gn < n_out) ? f16_bytes_to_f32(exp_base + (uint64_t)gn * row_bytes + (uint64_t)b * 34ull) : 0.0f;
        }
        for (uint32_t idx = tid; idx < 64u * 8u; idx += 128u) {
            uint32_t r = idx >> 3;
            uint32_t c4 = (idx & 7u) << 2;
            if (r < t_len) {
                float4 v = *(const float4 *)(hidden_in + (uint64_t)(t_start + r) * n_in + k0 + c4);
                store_f4_as_h4(&sA[r][c4], v);
            } else {
                *(uint2 *)&sA[r][c4] = make_uint2(0u, 0u);
            }
            uint32_t gn = n0 + r;
            if (gn < n_out) {
                const uint8_t *bp = exp_base + (uint64_t)gn * row_bytes + (uint64_t)b * 34ull;
                uint32_t q4;
                memcpy(&q4, bp + 2u + c4, 4);
                sB[r][c4 + 0u] = (__fp16)(int8_t)(q4 & 0xFFu);
                sB[r][c4 + 1u] = (__fp16)(int8_t)((q4 >> 8) & 0xFFu);
                sB[r][c4 + 2u] = (__fp16)(int8_t)((q4 >> 16) & 0xFFu);
                sB[r][c4 + 3u] = (__fp16)(int8_t)((q4 >> 24) & 0xFFu);
            } else {
                *(uint2 *)&sB[r][c4] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        if (do_a0) {
            float8_v blk[2][2];
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                #pragma unroll
                for (int j = 0; j < 2; j++) {
                    blk[i][j] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                }
            }
            #pragma unroll
            for (uint32_t ks = 0u; ks < 32u; ks += 16u) {
                half16_v a0 = load_half16_aligned(&sA[wm + lr][ks]);
                half16_v b0 = load_half16_aligned(&sB[wn + lr][ks]);
                half16_v b1 = load_half16_aligned(&sB[wn + 16u + lr][ks]);
                blk[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, blk[0][0]);
                blk[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, blk[0][1]);
                if (do_a1) {
                    half16_v a1 = load_half16_aligned(&sA[wm + 16u + lr][ks]);
                    blk[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, blk[1][0]);
                    blk[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, blk[1][1]);
                }
            }
            float d0 = sD[wn + lr];
            float d1 = sD[wn + 16u + lr];
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                acc[0][0][i] = fmaf(blk[0][0][i], d0, acc[0][0][i]);
                acc[0][1][i] = fmaf(blk[0][1][i], d1, acc[0][1][i]);
                if (do_a1) {
                    acc[1][0][i] = fmaf(blk[1][0][i], d0, acc[1][0][i]);
                    acc[1][1][i] = fmaf(blk[1][1][i], d1, acc[1][1][i]);
                }
            }
        }
        __syncthreads();
    }

    uint32_t half_id = lane >> 4;
    uint32_t c0 = n0 + wn + lr;
    uint32_t c1 = c0 + 16u;
    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            uint32_t lr_m = wm + (uint32_t)mi * 16u + (uint32_t)i * 2u + half_id;
            if (lr_m < t_len) {
                uint64_t slot_base = (uint64_t)s_slot[lr_m] * n_out;
                float wsc = s_wt[lr_m];
                if (c0 < n_out) {
                    down_slots_out[slot_base + c0] = acc[mi][0][i] * wsc;
                }
                if (c1 < n_out) {
                    down_slots_out[slot_base + c1] = acc[mi][1][i] * wsc;
                }
            }
        }
    }
}

extern "C" __global__ void moe_reduce_postconv_batch(
    const float *down_slots,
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
    for (uint32_t t = 0u; t < m_tokens; t++) {
        float acc = 0.0f;
        uint64_t slot_base = (uint64_t)t * top_k;
        for (uint32_t k = 0u; k < top_k; k++) {
            acc += down_slots[(slot_base + k) * d_model + c];
        }
        float y = (acc + fmaf(p0, wv.x, fmaf(p1, wv.y, fmaf(p2, wv.z, acc * wv.w)))) * 0.44721359549995793f;
        p0 = p1;
        p1 = p2;
        p2 = acc;
        uint64_t off = (uint64_t)t * d_model + c;
        out[off] = residual[off] + y;
    }
    conv_state[s] = p0;
    conv_state[s + 1u] = p1;
    conv_state[s + 2u] = p2;
}
