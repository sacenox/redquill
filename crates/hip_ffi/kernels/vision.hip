#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef short bf16_16_v __attribute__((ext_vector_type(16)));
typedef __fp16 half16_v __attribute__((ext_vector_type(16)));
typedef float float8_v __attribute__((ext_vector_type(8)));

__device__ __forceinline__ void lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

__device__ __forceinline__ __fp16 f32_to_f16_clamped(float f) {
    float c = fminf(fmaxf(f, -65504.0f), 65504.0f);
    return (__fp16)c;
}

__device__ __forceinline__ float gelu_erf_f32(float x) {
    if (x < -5.5f) {
        return 0.5f * x * erfcf(-x * 0.7071067811865475f);
    }
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}

__device__ __forceinline__ bf16_16_v load_bf16_16_aligned(const uint16_t *p) {
    bf16_16_v v;
    memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ half16_v load_half16_aligned(const __fp16 *p) {
    half16_v v;
    memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float halfwarp_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 8, 16));
    v = fmaxf(v, __shfl_xor(v, 4, 16));
    v = fmaxf(v, __shfl_xor(v, 2, 16));
    v = fmaxf(v, __shfl_xor(v, 1, 16));
    return v;
}

__device__ __forceinline__ float halfwarp_reduce_sum(float v) {
    v += __shfl_xor(v, 8, 16);
    v += __shfl_xor(v, 4, 16);
    v += __shfl_xor(v, 2, 16);
    v += __shfl_xor(v, 1, 16);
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
    lds_barrier();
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
    lds_barrier();
    float res = smem[0];
    lds_barrier();
    return res;
}

extern "C" __global__ void vision_patch_conv2d_pos_cls(
    const float *pixels_chw,
    const float *patch_w,
    const float *pos_embd,
    const float *cls_embd,
    const float *cls_pos_embd,
    uint32_t width,
    uint32_t height,
    uint32_t patch_size,
    uint32_t base_side,
    uint32_t d_vit,
    float *out
) {
    extern __shared__ float sPatch[];
    uint32_t t = blockIdx.x;
    uint32_t tid = threadIdx.x;

    if (t == 0u) {
        for (uint32_t oc = tid; oc < d_vit; oc += 256u) {
            out[oc] = cls_embd[oc] + cls_pos_embd[oc];
        }
        return;
    }

    uint32_t patch_w_cnt = width / patch_size;
    uint32_t patch_h_cnt = height / patch_size;
    uint32_t p = t - 1u;
    uint32_t px = p % patch_w_cnt;
    uint32_t py = p / patch_w_cnt;
    uint32_t pp = patch_size * patch_size;
    uint32_t kernel_len = 3u * pp;
    uint64_t plane = (uint64_t)width * (uint64_t)height;
    uint32_t x0_img = px * patch_size;
    uint32_t y0_img = py * patch_size;

    for (uint32_t idx = tid; idx < kernel_len; idx += 256u) {
        uint32_t c = idx / pp;
        uint32_t rem = idx - c * pp;
        uint32_t ky = rem / patch_size;
        uint32_t kx = rem - ky * patch_size;
        sPatch[idx] = pixels_chw[(uint64_t)c * plane + (uint64_t)(y0_img + ky) * width + (x0_img + kx)];
    }
    lds_barrier();

    float sf_x = (float)patch_w_cnt / (float)base_side;
    float sf_y = (float)patch_h_cnt / (float)base_side;
    int32_t max_idx = (int32_t)base_side - 1;

    float sx = ((float)px + 0.5f) / sf_x - 0.5f;
    int32_t ix0 = (int32_t)floorf(sx);
    int32_t ix1 = ix0 + 1;
    ix0 = (ix0 < 0) ? 0 : ((ix0 > max_idx) ? max_idx : ix0);
    ix1 = (ix1 < 0) ? 0 : ((ix1 > max_idx) ? max_idx : ix1);
    float dx = fminf(fmaxf(sx - (float)ix0, 0.0f), 1.0f);

    float sy = ((float)py + 0.5f) / sf_y - 0.5f;
    int32_t iy0 = (int32_t)floorf(sy);
    int32_t iy1 = iy0 + 1;
    iy0 = (iy0 < 0) ? 0 : ((iy0 > max_idx) ? max_idx : iy0);
    iy1 = (iy1 < 0) ? 0 : ((iy1 > max_idx) ? max_idx : iy1);
    float dy = fminf(fmaxf(sy - (float)iy0, 0.0f), 1.0f);

    float w00 = (1.0f - dx) * (1.0f - dy);
    float w10 = dx * (1.0f - dy);
    float w01 = (1.0f - dx) * dy;
    float w11 = dx * dy;

    uint64_t b00 = ((uint64_t)iy0 * base_side + (uint64_t)ix0) * d_vit;
    uint64_t b10 = ((uint64_t)iy0 * base_side + (uint64_t)ix1) * d_vit;
    uint64_t b01 = ((uint64_t)iy1 * base_side + (uint64_t)ix0) * d_vit;
    uint64_t b11 = ((uint64_t)iy1 * base_side + (uint64_t)ix1) * d_vit;

    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t k4_len = kernel_len >> 2;
    const float4 *sp4 = (const float4 *)sPatch;
    uint64_t out_row = (uint64_t)t * d_vit;

    for (uint32_t oc = wid; oc < d_vit; oc += 8u) {
        const float4 *pw4 = (const float4 *)(patch_w + (uint64_t)oc * kernel_len);
        float acc = 0.0f;
        for (uint32_t k = lane; k < k4_len; k += 32u) {
            float4 wv = pw4[k];
            float4 pv = sp4[k];
            acc = fmaf(wv.x, pv.x, fmaf(wv.y, pv.y, fmaf(wv.z, pv.z, fmaf(wv.w, pv.w, acc))));
        }
        for (uint32_t k = (k4_len << 2) + lane; k < kernel_len; k += 32u) {
            acc = fmaf(patch_w[(uint64_t)oc * kernel_len + k], sPatch[k], acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0u) {
            float pos_v = (patch_w_cnt == base_side && patch_h_cnt == base_side)
                ? pos_embd[(uint64_t)p * d_vit + oc]
                : (pos_embd[b00 + oc] * w00 + pos_embd[b10 + oc] * w10 + pos_embd[b01 + oc] * w01 + pos_embd[b11 + oc] * w11);
            out[out_row + oc] = acc + pos_v;
        }
    }
}

extern "C" __global__ void vision_layernorm(
    const float *x,
    const float *w,
    const float *b,
    uint32_t n_pos,
    uint32_t d_vit,
    float eps,
    float *out_f32,
    uint16_t *out_bf16
) {
    __shared__ float smem[8];
    uint32_t t = blockIdx.x;
    if (t >= n_pos) {
        return;
    }
    uint32_t tid = threadIdx.x;
    uint64_t off = (uint64_t)t * d_vit;

    float sum = 0.0f;
    for (uint32_t d = tid; d < d_vit; d += 256u) {
        sum += x[off + d];
    }
    float mean = block_reduce_sum_256(sum, smem) / (float)d_vit;

    float var_sum = 0.0f;
    for (uint32_t d = tid; d < d_vit; d += 256u) {
        float diff = x[off + d] - mean;
        var_sum = fmaf(diff, diff, var_sum);
    }
    float inv = rsqrtf(block_reduce_sum_256(var_sum, smem) / (float)d_vit + eps);

    for (uint32_t d = tid; d < d_vit; d += 256u) {
        float y = fmaf((x[off + d] - mean) * inv, w[d], b[d]);
        if (out_f32 != nullptr) {
            out_f32[off + d] = y;
        }
        if (out_bf16 != nullptr) {
            out_bf16[off + d] = f32_to_bf16_rn(y);
        }
    }
}

extern "C" __global__ void vision_gemm_bf16_wmma(
    const uint16_t *w,
    const uint16_t *x,
    const float *bias,
    const float *ls_w,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t apply_gelu,
    float *out_f32,
    uint16_t *out_bf16,
    float *residual_f32
) {
    __shared__ uint16_t sA[64][40];
    __shared__ uint16_t sB[64][40];

    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t wm = (wid >> 1) * 32u;
    uint32_t wn = (wid & 1u) * 32u;
    uint32_t lr = lane & 15u;
    uint32_t half_id = lane >> 4;

    uint32_t m0 = blockIdx.x * 64u;
    uint32_t n0 = blockIdx.y * 64u;

    float8_v acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            acc[i][j] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    for (uint32_t k0 = 0u; k0 < K; k0 += 32u) {
        #pragma unroll
        for (uint32_t step = 0u; step < 2u; step++) {
            uint32_t idx = step * 128u + tid;
            uint32_t r = idx >> 2;
            uint32_t c8 = (idx & 3u) << 3;
            uint32_t gm = m0 + r;
            if (gm < M && k0 + c8 < K) {
                *(uint4 *)&sA[r][c8] = *(const uint4 *)(x + (uint64_t)gm * K + k0 + c8);
            } else {
                *(uint4 *)&sA[r][c8] = make_uint4(0u, 0u, 0u, 0u);
            }
            uint32_t gn = n0 + r;
            if (gn < N && k0 + c8 < K) {
                *(uint4 *)&sB[r][c8] = *(const uint4 *)(w + (uint64_t)gn * K + k0 + c8);
            } else {
                *(uint4 *)&sB[r][c8] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        lds_barrier();

        #pragma unroll
        for (uint32_t ks = 0u; ks < 32u; ks += 16u) {
            bf16_16_v a0 = load_bf16_16_aligned(&sA[wm + lr][ks]);
            bf16_16_v a1 = load_bf16_16_aligned(&sA[wm + 16u + lr][ks]);
            bf16_16_v b0 = load_bf16_16_aligned(&sB[wn + lr][ks]);
            bf16_16_v b1 = load_bf16_16_aligned(&sB[wn + 16u + lr][ks]);
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b0, acc[0][0]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b1, acc[0][1]);
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b0, acc[1][0]);
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b1, acc[1][1]);
        }
        lds_barrier();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
        #pragma unroll
        for (int ni = 0; ni < 2; ni++) {
            uint32_t c = n0 + wn + (uint32_t)ni * 16u + lr;
            if (c < N) {
                float bv = (bias != nullptr) ? bias[c] : 0.0f;
                float lsv = (ls_w != nullptr) ? ls_w[c] : 1.0f;
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    uint32_t r = m0 + wm + (uint32_t)mi * 16u + (uint32_t)i * 2u + half_id;
                    if (r < M) {
                        float val = acc[mi][ni][i] + bv;
                        if (apply_gelu != 0u) {
                            val = gelu_erf_f32(val);
                        }
                        uint64_t idx = (uint64_t)r * N + c;
                        if (residual_f32 != nullptr) {
                            residual_f32[idx] = fmaf(val, lsv, residual_f32[idx]);
                        }
                        if (out_f32 != nullptr) {
                            out_f32[idx] = val;
                        }
                        if (out_bf16 != nullptr) {
                            out_bf16[idx] = f32_to_bf16_rn(val);
                        }
                    }
                }
            }
        }
    }
}

extern "C" __global__ void vision_rope_2d_qk(
    float *q,
    float *k,
    uint32_t n_pos,
    uint32_t patch_w,
    uint32_t n_heads,
    uint32_t head_dim,
    float theta
) {
    uint32_t t = blockIdx.x;
    if (t == 0u || t >= n_pos) {
        return;
    }
    uint32_t p = t - 1u;
    float pos_w = (float)((p % patch_w) + 1u);
    float pos_h = (float)((p / patch_w) + 1u);
    uint32_t half_dim = head_dim >> 1;
    uint32_t qdim = head_dim >> 2;
    uint32_t total_pairs = n_heads * qdim;
    uint32_t d_model = n_heads * head_dim;
    float log_theta = logf(theta);

    for (uint32_t idx = threadIdx.x; idx < total_pairs; idx += blockDim.x) {
        uint32_t h = idx / qdim;
        uint32_t pair = idx - h * qdim;
        float inv_freq = expf((-2.0f * (float)pair / (float)half_dim) * log_theta);
        float sw, cw, sh, ch;
        sincosf(pos_w * inv_freq, &sw, &cw);
        sincosf(pos_h * inv_freq, &sh, &ch);

        uint64_t base = (uint64_t)t * d_model + (uint64_t)h * head_dim;
        uint64_t i0 = base + (uint64_t)(pair << 1);
        float q0 = q[i0];
        float q1 = q[i0 + 1u];
        q[i0] = q0 * cw - q1 * sw;
        q[i0 + 1u] = q0 * sw + q1 * cw;

        float k0 = k[i0];
        float k1 = k[i0 + 1u];
        k[i0] = k0 * cw - k1 * sw;
        k[i0 + 1u] = k0 * sw + k1 * cw;

        uint64_t j0 = i0 + half_dim;
        float q2 = q[j0];
        float q3 = q[j0 + 1u];
        q[j0] = q2 * ch - q3 * sh;
        q[j0 + 1u] = q2 * sh + q3 * ch;

        float k2 = k[j0];
        float k3 = k[j0 + 1u];
        k[j0] = k2 * ch - k3 * sh;
        k[j0 + 1u] = k2 * sh + k3 * ch;
    }
}

extern "C" __global__ void vision_flash_attn_bidir_hd64(
    const float *q,
    const float *k,
    const float *v,
    uint32_t n_pos,
    uint32_t n_heads,
    uint16_t *out_bf16
) {
    __shared__ __fp16 sQ[64][72];
    __shared__ __fp16 sK[16][72];
    __shared__ __fp16 sVt[64][24];
    __shared__ __fp16 sP[4][16][24];

    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t lr = lane & 15u;
    uint32_t half_id = lane >> 4;
    uint32_t wm = wid * 16u;

    uint32_t t_base = blockIdx.x * 64u;
    uint32_t h = blockIdx.y;
    uint32_t d_model = n_heads * 64u;
    float scale = 0.125f;

    for (uint32_t idx = tid; idx < 64u * 16u; idx += 128u) {
        uint32_t r = idx >> 4;
        uint32_t c4 = (idx & 15u) << 2;
        uint32_t t = t_base + r;
        if (t < n_pos) {
            float4 qv = *(const float4 *)(q + (uint64_t)t * d_model + (uint64_t)h * 64u + c4);
            sQ[r][c4 + 0u] = f32_to_f16_clamped(qv.x * scale);
            sQ[r][c4 + 1u] = f32_to_f16_clamped(qv.y * scale);
            sQ[r][c4 + 2u] = f32_to_f16_clamped(qv.z * scale);
            sQ[r][c4 + 3u] = f32_to_f16_clamped(qv.w * scale);
        } else {
            sQ[r][c4 + 0u] = (__fp16)0.0f;
            sQ[r][c4 + 1u] = (__fp16)0.0f;
            sQ[r][c4 + 2u] = (__fp16)0.0f;
            sQ[r][c4 + 3u] = (__fp16)0.0f;
        }
    }
    lds_barrier();

    float m_row[8];
    float l_row[8];
    float8_v o_frag[4];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        m_row[i] = -INFINITY;
        l_row[i] = 0.0f;
    }
    #pragma unroll
    for (int dt = 0; dt < 4; dt++) {
        o_frag[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    for (uint32_t k0 = 0u; k0 < n_pos; k0 += 16u) {
        for (uint32_t idx = tid; idx < 16u * 16u; idx += 128u) {
            uint32_t j = idx >> 4;
            uint32_t c4 = (idx & 15u) << 2;
            uint32_t kt = k0 + j;
            if (kt < n_pos) {
                uint64_t off = (uint64_t)kt * d_model + (uint64_t)h * 64u + c4;
                float4 kv = *(const float4 *)(k + off);
                float4 vv = *(const float4 *)(v + off);
                sK[j][c4 + 0u] = f32_to_f16_clamped(kv.x);
                sK[j][c4 + 1u] = f32_to_f16_clamped(kv.y);
                sK[j][c4 + 2u] = f32_to_f16_clamped(kv.z);
                sK[j][c4 + 3u] = f32_to_f16_clamped(kv.w);
                sVt[c4 + 0u][j] = f32_to_f16_clamped(vv.x);
                sVt[c4 + 1u][j] = f32_to_f16_clamped(vv.y);
                sVt[c4 + 2u][j] = f32_to_f16_clamped(vv.z);
                sVt[c4 + 3u][j] = f32_to_f16_clamped(vv.w);
            } else {
                sK[j][c4 + 0u] = (__fp16)0.0f;
                sK[j][c4 + 1u] = (__fp16)0.0f;
                sK[j][c4 + 2u] = (__fp16)0.0f;
                sK[j][c4 + 3u] = (__fp16)0.0f;
                sVt[c4 + 0u][j] = (__fp16)0.0f;
                sVt[c4 + 1u][j] = (__fp16)0.0f;
                sVt[c4 + 2u][j] = (__fp16)0.0f;
                sVt[c4 + 3u][j] = (__fp16)0.0f;
            }
        }
        lds_barrier();

        if (t_base + wm < n_pos) {
            float8_v s_frag = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (uint32_t ds = 0u; ds < 64u; ds += 16u) {
                half16_v qf = load_half16_aligned(&sQ[wm + lr][ds]);
                half16_v kf = load_half16_aligned(&sK[lr][ds]);
                s_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf, kf, s_frag);
            }

            bool valid_k = (k0 + lr) < n_pos;
            #pragma unroll 1
            for (int i = 0; i < 8; i++) {
                uint32_t local_m = (uint32_t)i * 2u + half_id;
                float score = valid_k ? s_frag[i] : -INFINITY;
                float tile_max = halfwarp_reduce_max(score);
                float m_new = fmaxf(m_row[i], tile_max);
                float alpha = (m_row[i] == -INFINITY) ? 0.0f : expf(m_row[i] - m_new);
                float pval = valid_k ? expf(score - m_new) : 0.0f;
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
                half16_v vf = load_half16_aligned(&sVt[(uint32_t)dt * 16u + lr][0]);
                o_frag[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pf, vf, o_frag[dt]);
            }
        }
        lds_barrier();
    }

    if (t_base + wm < n_pos) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            uint32_t local_m = (uint32_t)i * 2u + half_id;
            uint32_t t = t_base + wm + local_m;
            if (t < n_pos) {
                float inv_l = 1.0f / l_row[i];
                uint64_t out_base = (uint64_t)t * d_model + (uint64_t)h * 64u;
                #pragma unroll
                for (int dt = 0; dt < 4; dt++) {
                    out_bf16[out_base + (uint32_t)dt * 16u + lr] = f32_to_bf16_rn(o_frag[dt][i] * inv_l);
                }
            }
        }
    }
}

extern "C" __global__ void vision_spatial_merge_2x2_to_bf16(
    const float *x_with_cls,
    uint32_t patch_w,
    uint32_t patch_h,
    uint32_t d_vit,
    uint16_t *out_bf16
) {
    uint32_t d = blockIdx.x * 256u + threadIdx.x;
    if (d >= d_vit) {
        return;
    }
    uint32_t nx = patch_w >> 1;
    uint32_t ny = patch_h >> 1;
    uint32_t m_idx = blockIdx.y;
    if (m_idx >= nx * ny) {
        return;
    }
    uint32_t mx = m_idx % nx;
    uint32_t my = m_idx / nx;

    uint64_t p00 = 1ull + (uint64_t)(2u * my) * patch_w + (uint64_t)(2u * mx);
    uint64_t p01 = p00 + 1ull;
    uint64_t p10 = 1ull + (uint64_t)(2u * my + 1u) * patch_w + (uint64_t)(2u * mx);
    uint64_t p11 = p10 + 1ull;

    uint64_t dst_base = (uint64_t)m_idx * (4ull * d_vit);
    out_bf16[dst_base + d] = f32_to_bf16_rn(x_with_cls[p00 * d_vit + d]);
    out_bf16[dst_base + d_vit + d] = f32_to_bf16_rn(x_with_cls[p01 * d_vit + d]);
    out_bf16[dst_base + 2ull * d_vit + d] = f32_to_bf16_rn(x_with_cls[p10 * d_vit + d]);
    out_bf16[dst_base + 3ull * d_vit + d] = f32_to_bf16_rn(x_with_cls[p11 * d_vit + d]);
}
