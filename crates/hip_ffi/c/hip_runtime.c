#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__has_include)
#if __has_include("inkling2_hsaco.inc")
#include "inkling2_hsaco.inc"
#define RQ_HAS_EMBEDDED_HSACO 1
#endif
#if __has_include("vision_hsaco.inc")
#include "vision_hsaco.inc"
#define RQ_HAS_EMBEDDED_VISION_HSACO 1
#endif
#endif
#ifndef RQ_HAS_EMBEDDED_HSACO
static const uint8_t g_embedded_hsaco[1] = {0};
static const size_t g_embedded_hsaco_len = 0;
#endif
#ifndef RQ_HAS_EMBEDDED_VISION_HSACO
static const uint8_t g_embedded_vision_hsaco[1] = {0};
static const size_t g_embedded_vision_hsaco_len = 0;
#endif

typedef void *rq_hip_stream_t;
typedef void *rq_hip_module_t;
typedef void *rq_hip_function_t;
typedef void *rq_hip_graph_t;
typedef void *rq_hip_graph_exec_t;

typedef int32_t (*rq_hip_set_device_fn)(int32_t);
typedef int32_t (*rq_hip_mem_get_info_fn)(size_t *, size_t *);
typedef int32_t (*rq_hip_malloc_fn)(void **, size_t);
typedef int32_t (*rq_hip_free_fn)(void *);
typedef int32_t (*rq_hip_memcpy_fn)(void *, const void *, size_t, int32_t);
typedef int32_t (*rq_hip_memcpy_async_fn)(void *, const void *, size_t, int32_t, rq_hip_stream_t);
typedef int32_t (*rq_hip_memset_async_fn)(void *, int32_t, size_t, rq_hip_stream_t);
typedef int32_t (*rq_hip_host_register_fn)(void *, size_t, uint32_t);
typedef int32_t (*rq_hip_host_unregister_fn)(void *);
typedef int32_t (*rq_hip_host_get_dev_ptr_fn)(void **, void *, uint32_t);
typedef int32_t (*rq_hip_stream_create_fn)(rq_hip_stream_t *);
typedef int32_t (*rq_hip_stream_sync_fn)(rq_hip_stream_t);
typedef int32_t (*rq_hip_stream_destroy_fn)(rq_hip_stream_t);
typedef int32_t (*rq_hip_module_load_data_fn)(rq_hip_module_t *, const void *);
typedef int32_t (*rq_hip_module_unload_fn)(rq_hip_module_t);
typedef int32_t (*rq_hip_module_get_fn_fn)(rq_hip_function_t *, rq_hip_module_t, const char *);
typedef int32_t (*rq_hip_module_launch_fn)(
    rq_hip_function_t,
    uint32_t, uint32_t, uint32_t,
    uint32_t, uint32_t, uint32_t,
    uint32_t, rq_hip_stream_t, void **, void **
);
typedef const char *(*rq_hip_get_error_string_fn)(int32_t);
typedef int32_t (*rq_hip_stream_begin_capture_fn)(rq_hip_stream_t, int32_t);
typedef int32_t (*rq_hip_stream_end_capture_fn)(rq_hip_stream_t, rq_hip_graph_t *);
typedef int32_t (*rq_hip_graph_instantiate_fn)(rq_hip_graph_exec_t *, rq_hip_graph_t, void *, char *, size_t);
typedef int32_t (*rq_hip_graph_launch_fn)(rq_hip_graph_exec_t, rq_hip_stream_t);
typedef int32_t (*rq_hip_graph_destroy_fn)(rq_hip_graph_t);
typedef int32_t (*rq_hip_graph_exec_destroy_fn)(rq_hip_graph_exec_t);

enum {
    RQ_RT_OK = 0,
    RQ_RT_UNAVAILABLE = 1,
    RQ_RT_ERROR = 2,
    RQ_HIP_MEMCPY_H2D = 1,
    RQ_HIP_MEMCPY_D2H = 2,
    RQ_HIP_MEMCPY_D2D = 3,
    RQ_HIP_HOST_REG_MAPPED = 2,
    RQ_DTYPE_F32 = 0,
    RQ_DTYPE_Q8_0 = 8,
    RQ_DTYPE_BF16 = 30,
    RQ_DTYPE_NVFP4 = 40
};

typedef struct {
    void *lib;
    rq_hip_set_device_fn set_device;
    rq_hip_mem_get_info_fn mem_get_info;
    rq_hip_malloc_fn malloc_fn;
    rq_hip_free_fn free_fn;
    rq_hip_memcpy_fn memcpy_fn;
    rq_hip_memcpy_async_fn memcpy_async;
    rq_hip_memset_async_fn memset_async;
    rq_hip_host_register_fn host_register;
    rq_hip_host_unregister_fn host_unregister;
    rq_hip_host_get_dev_ptr_fn host_get_dev_ptr;
    rq_hip_stream_create_fn stream_create;
    rq_hip_stream_sync_fn stream_sync;
    rq_hip_stream_destroy_fn stream_destroy;
    rq_hip_module_load_data_fn module_load_data;
    rq_hip_module_unload_fn module_unload;
    rq_hip_module_get_fn_fn module_get_fn;
    rq_hip_module_launch_fn module_launch;
    rq_hip_get_error_string_fn get_error_string;
    rq_hip_stream_begin_capture_fn stream_begin_capture;
    rq_hip_stream_end_capture_fn stream_end_capture;
    rq_hip_graph_instantiate_fn graph_instantiate;
    rq_hip_graph_launch_fn graph_launch;
    rq_hip_graph_destroy_fn graph_destroy;
    rq_hip_graph_exec_destroy_fn graph_exec_destroy;
} rq_hip_api_t;

static rq_hip_api_t g_api;
static int g_api_loaded = 0;

typedef struct {
    rq_hip_stream_t stream;
    rq_hip_module_t module;
    rq_hip_function_t fn_set_step_params;
    rq_hip_function_t fn_set_key_pos_batch;
    rq_hip_function_t fn_compact_full_kv_drop;
    rq_hip_function_t fn_compact_full_kv_drop_q8_0;
    rq_hip_function_t fn_store_tap_single;
    rq_hip_function_t fn_copy_f32;
    rq_hip_function_t fn_embed_norm_q8_0;
    rq_hip_function_t fn_rmsnorm_weighted_f32;
    rq_hip_function_t fn_rmsnorm_weighted_3_f32;
    rq_hip_function_t fn_attn_res_mix_f32;
    rq_hip_function_t fn_attn_res_mix_pair_f32;
    rq_hip_function_t fn_loop_ctrl_down_fused_1_f32;
    rq_hip_function_t fn_loop_ctrl_down_fused_1_bf16;
    rq_hip_function_t fn_loop_ctrl_down_fused_3_f32;
    rq_hip_function_t fn_loop_ctrl_down_fused_3_bf16;
    rq_hip_function_t fn_loop_ctrl_apply_f32;
    rq_hip_function_t fn_loop_ctrl_apply_bf16;
    rq_hip_function_t fn_loop_ctrl_apply_3_f32;
    rq_hip_function_t fn_loop_ctrl_apply_3_bf16;
    rq_hip_function_t fn_gemv_f32;
    rq_hip_function_t fn_gemv_bf16;
    rq_hip_function_t fn_gemv_q8_0;
    rq_hip_function_t fn_gemv_q8_0_argmax_stage1;
    rq_hip_function_t fn_gemv_q8_0_softcap_logits;
    rq_hip_function_t fn_gemv_q8_0_postconv;
    rq_hip_function_t fn_gemv_q8_0_qkvgr_bf16;
    rq_hip_function_t fn_qk_conv_clip_vnorm_kv_store;
    rq_hip_function_t fn_relbias_sink_attn_gate;
    rq_hip_function_t fn_relbias_sink_attn_gate_q8_0;
    rq_hip_function_t fn_relbias_sink_attn_combine;
    rq_hip_function_t fn_moe_router_top8_f32;
    rq_hip_function_t fn_moe_router_top8_bf16;
    rq_hip_function_t fn_moe_gate_up_situ_nvfp4;
    rq_hip_function_t fn_moe_down_accum_nvfp4;
    rq_hip_function_t fn_moe_gate_up_situ_q8_0;
    rq_hip_function_t fn_moe_down_accum_q8_0;
    rq_hip_function_t fn_softcap_argmax_stage1;
    rq_hip_function_t fn_argmax_stage2;
    rq_hip_function_t fn_embed_norm_q8_0_batch;
    rq_hip_function_t fn_rmsnorm_weighted_batch;
    rq_hip_function_t fn_attn_res_mix_batch;
    rq_hip_function_t fn_loop_ctrl_down_batch;
    rq_hip_function_t fn_loop_ctrl_down_batch_bf16;
    rq_hip_function_t fn_loop_ctrl_apply_batch;
    rq_hip_function_t fn_loop_ctrl_apply_batch_bf16;
    rq_hip_function_t fn_gemm_f32_batch;
    rq_hip_function_t fn_gemm_bf16_w_f16_x_batch;
    rq_hip_function_t fn_gemm_bf16_batch;
    rq_hip_function_t fn_gemm_q8_0_wmma;
    rq_hip_function_t fn_gemm_q8_0_wmma_128;
    rq_hip_function_t fn_gemm_q8_0_wmma_qkvgr_128;
    rq_hip_function_t fn_update_shortconv_state_batch;
    rq_hip_function_t fn_qk_conv_clip_vnorm_kv_store_batch;
    rq_hip_function_t fn_qk_conv_clip_vnorm_kv_store_mb;
    rq_hip_function_t fn_relbias_sink_attn_gate_batch;
    rq_hip_function_t fn_relbias_sink_attn_gate_batch_q8_0;
    rq_hip_function_t fn_relbias_sink_attn_gate_batch_gqa3;
    rq_hip_function_t fn_relbias_sink_attn_gate_batch_gqa3_q8_0;
    rq_hip_function_t fn_shortconv_post_batch;
    rq_hip_function_t fn_moe_select_top8_batch;
    rq_hip_function_t fn_moe_bucket_sort_tiles;
    rq_hip_function_t fn_moe_gate_up_situ_batch_nvfp4;
    rq_hip_function_t fn_moe_down_batch_nvfp4;
    rq_hip_function_t fn_moe_gate_up_situ_batch_q8_0;
    rq_hip_function_t fn_moe_down_batch_q8_0;
    rq_hip_function_t fn_moe_reduce_postconv_batch;
    rq_hip_function_t fn_moe_update_shortconv_state_batch;
    rq_hip_function_t fn_update_shortconv_state_batch_snap;
    rq_hip_function_t fn_moe_reduce_postconv_batch_snap;
    rq_hip_function_t fn_rmsnorm_weighted_mb_f32;
    rq_hip_function_t fn_attn_res_mix_mb_f32;
    rq_hip_function_t fn_attn_res_mix_pair_mb_f32;
    rq_hip_function_t fn_f32_to_f16_vec;
    rq_hip_function_t fn_moe_router_mb_f32;
    rq_hip_function_t fn_moe_router_mb_f32_m[5];
    rq_hip_function_t fn_moe_router_mb_bf16;
    rq_hip_function_t fn_moe_router_mb_bf16_m[5];
    rq_hip_function_t fn_gemm_q8_0_qkvgr_bf16_mb;
    rq_hip_function_t fn_gemm_q8_0_qkvgr_bf16_mb_m[5];
    rq_hip_function_t fn_gemm_q8_0_postconv_mb;
    rq_hip_function_t fn_gemm_q8_0_postconv_mb_m[5];
    rq_hip_function_t fn_loop_ctrl_down_mb;
    rq_hip_function_t fn_loop_ctrl_down_mb_m[5];
    rq_hip_function_t fn_loop_ctrl_down_mb_bf16;
    rq_hip_function_t fn_loop_ctrl_down_mb_bf16_m[5];
    rq_hip_function_t fn_loop_ctrl_apply_mb;
    rq_hip_function_t fn_loop_ctrl_apply_mb_m[5];
    rq_hip_function_t fn_loop_ctrl_apply_mb_bf16;
    rq_hip_function_t fn_loop_ctrl_apply_mb_bf16_m[5];
    rq_hip_function_t fn_f32_to_bf16_vec;
    rq_hip_function_t fn_nll_from_logits_batch;
    rq_hip_function_t fn_relbias_sink_attn_gate_mb;
    rq_hip_function_t fn_relbias_sink_attn_gate_mb_q8_0;
    rq_hip_function_t fn_relbias_sink_attn_mb_combine;
    rq_hip_function_t fn_moe_gate_up_situ_mb_nvfp4;
    rq_hip_function_t fn_moe_down_mb_nvfp4;
    rq_hip_function_t fn_moe_gate_up_situ_mb_q8_0;
    rq_hip_function_t fn_moe_down_mb_q8_0;
    rq_hip_function_t fn_gemm_q8_0_mb_f32;
    rq_hip_function_t fn_gemm_q8_0_mb_f32_m[5];
    rq_hip_function_t fn_gemm_q8_0_argmax_mb_stage1;
    rq_hip_function_t fn_gemm_q8_0_argmax_mb_stage1_m[5];
    rq_hip_function_t fn_argmax_mb_stage2;
    rq_hip_function_t fn_quantize_bf16_to_q8_0;
    rq_hip_function_t fn_dspark_ctx_mix_norm;
    rq_hip_function_t fn_dspark_qk_norm_rope_kv_store;
    rq_hip_function_t fn_dspark_embed_block;
    rq_hip_function_t fn_dspark_block_attn;
    rq_hip_function_t fn_dspark_block_attn_combine;
    rq_hip_function_t fn_dspark_add_residual_rmsnorm;
    rq_hip_function_t fn_dspark_swiglu_mul;
    rq_hip_function_t fn_dspark_markov_rnn_step;
    rq_hip_function_t fn_dspark_markov_bias_argmax_q8_0_stage1;
    rq_hip_function_t fn_dspark_argmax_stage2_store;
    rq_hip_function_t fn_dspark_markov_bias_logits_q8_0;
    rq_hip_function_t fn_dspark_top64_stage1;
    rq_hip_function_t fn_dspark_top64_sample_stage2;
    rq_hip_function_t fn_set_verify_params;
    rq_hip_function_t fn_set_draft_params;
    rq_hip_function_t fn_dspark_qkv_mb_q8_0_m[5];
    rq_hip_function_t fn_dspark_ffn_gate_up_swiglu_mb_q8_0_m[5];
    rq_hip_function_t fn_quantize_q8_0_to_nvfp4;
    rq_hip_function_t fn_quantize_bf16_to_nvfp4;
    rq_hip_function_t fn_gemm_nvfp4_mb_f32_m[6];
    rq_hip_function_t fn_dspark_qkv_mb_nvfp4_m[5];
    rq_hip_function_t fn_dspark_ffn_gate_up_swiglu_mb_nvfp4_m[5];
    rq_hip_function_t fn_dspark_markov_bias_argmax_nvfp4_stage1;
    rq_hip_function_t fn_dspark_markov_bias_logits_nvfp4;
    rq_hip_function_t fn_set_verify_params_from_draft;
    rq_hip_function_t fn_verify_greedy_accept;
    rq_hip_function_t fn_dspark_markov_sample_gumbel_nvfp4;
    rq_hip_function_t fn_dspark_markov_sample_gumbel_q8_0;
    rq_hip_function_t fn_verify_row_max;
    rq_hip_function_t fn_verify_softmax_accept;
    rq_hip_function_t fn_verify_sample_residual_or_bonus;
    rq_hip_module_t vision_module;
    rq_hip_function_t fn_vision_patch_conv2d_pos_cls;
    rq_hip_function_t fn_vision_layernorm;
    rq_hip_function_t fn_vision_gemm_bf16_wmma;
    rq_hip_function_t fn_vision_rope_2d_qk;
    rq_hip_function_t fn_vision_flash_attn_bidir_hd64;
    rq_hip_function_t fn_vision_spatial_merge_2x2_to_bf16;
} rq_hip_ctx_t;

static uint32_t rq_rt_copy_cstr(uint8_t *dst, size_t cap, const char *src) {
    if (dst == NULL || cap == 0 || src == NULL) {
        return 0;
    }
    size_t len = strlen(src);
    if (len > cap) {
        len = cap;
    }
    memcpy(dst, src, len);
    return (uint32_t)len;
}

static void rq_rt_set_hip_err(int32_t status, uint8_t *err_buf, size_t err_cap, uint32_t *out_err_len) {
    const char *msg = (g_api.get_error_string != NULL) ? g_api.get_error_string(status) : "HIP runtime error";
    *out_err_len = rq_rt_copy_cstr(err_buf, err_cap, msg != NULL ? msg : "HIP runtime error");
}

static int rq_rt_load_api(uint8_t *err_buf, size_t err_cap, uint32_t *out_err_len) {
    if (g_api_loaded) {
        return RQ_RT_OK;
    }
    void *h = dlopen("libamdhip64.so", RTLD_LAZY);
    if (h == NULL) {
        const char *msg = dlerror();
        *out_err_len = rq_rt_copy_cstr(err_buf, err_cap, msg != NULL ? msg : "dlopen(libamdhip64.so) failed");
        return RQ_RT_UNAVAILABLE;
    }
    memset(&g_api, 0, sizeof(g_api));
    g_api.lib = h;
    g_api.set_device = (rq_hip_set_device_fn)dlsym(h, "hipSetDevice");
    g_api.mem_get_info = (rq_hip_mem_get_info_fn)dlsym(h, "hipMemGetInfo");
    g_api.malloc_fn = (rq_hip_malloc_fn)dlsym(h, "hipMalloc");
    g_api.free_fn = (rq_hip_free_fn)dlsym(h, "hipFree");
    g_api.memcpy_fn = (rq_hip_memcpy_fn)dlsym(h, "hipMemcpy");
    g_api.memcpy_async = (rq_hip_memcpy_async_fn)dlsym(h, "hipMemcpyAsync");
    g_api.memset_async = (rq_hip_memset_async_fn)dlsym(h, "hipMemsetAsync");
    g_api.host_register = (rq_hip_host_register_fn)dlsym(h, "hipHostRegister");
    g_api.host_unregister = (rq_hip_host_unregister_fn)dlsym(h, "hipHostUnregister");
    g_api.host_get_dev_ptr = (rq_hip_host_get_dev_ptr_fn)dlsym(h, "hipHostGetDevicePointer");
    g_api.stream_create = (rq_hip_stream_create_fn)dlsym(h, "hipStreamCreate");
    g_api.stream_sync = (rq_hip_stream_sync_fn)dlsym(h, "hipStreamSynchronize");
    g_api.stream_destroy = (rq_hip_stream_destroy_fn)dlsym(h, "hipStreamDestroy");
    g_api.module_load_data = (rq_hip_module_load_data_fn)dlsym(h, "hipModuleLoadData");
    g_api.module_unload = (rq_hip_module_unload_fn)dlsym(h, "hipModuleUnload");
    g_api.module_get_fn = (rq_hip_module_get_fn_fn)dlsym(h, "hipModuleGetFunction");
    g_api.module_launch = (rq_hip_module_launch_fn)dlsym(h, "hipModuleLaunchKernel");
    g_api.get_error_string = (rq_hip_get_error_string_fn)dlsym(h, "hipGetErrorString");
    g_api.stream_begin_capture = (rq_hip_stream_begin_capture_fn)dlsym(h, "hipStreamBeginCapture");
    g_api.stream_end_capture = (rq_hip_stream_end_capture_fn)dlsym(h, "hipStreamEndCapture");
    g_api.graph_instantiate = (rq_hip_graph_instantiate_fn)dlsym(h, "hipGraphInstantiate");
    g_api.graph_launch = (rq_hip_graph_launch_fn)dlsym(h, "hipGraphLaunch");
    g_api.graph_destroy = (rq_hip_graph_destroy_fn)dlsym(h, "hipGraphDestroy");
    g_api.graph_exec_destroy = (rq_hip_graph_exec_destroy_fn)dlsym(h, "hipGraphExecDestroy");

    if (
        g_api.set_device == NULL || g_api.mem_get_info == NULL ||
        g_api.malloc_fn == NULL || g_api.free_fn == NULL ||
        g_api.memcpy_fn == NULL || g_api.memcpy_async == NULL ||
        g_api.memset_async == NULL || g_api.host_register == NULL ||
        g_api.host_unregister == NULL || g_api.host_get_dev_ptr == NULL ||
        g_api.stream_create == NULL || g_api.stream_sync == NULL ||
        g_api.stream_destroy == NULL || g_api.module_load_data == NULL ||
        g_api.module_unload == NULL || g_api.module_get_fn == NULL ||
        g_api.module_launch == NULL || g_api.get_error_string == NULL
    ) {
        dlclose(h);
        memset(&g_api, 0, sizeof(g_api));
        *out_err_len = rq_rt_copy_cstr(err_buf, err_cap, "missing required HIP runtime symbols in libamdhip64.so");
        return RQ_RT_UNAVAILABLE;
    }
    g_api_loaded = 1;
    return RQ_RT_OK;
}

static int32_t rq_load_fn(
    rq_hip_module_t mod,
    const char *name,
    rq_hip_function_t *out_fn,
    int32_t *out_status,
    uint8_t *err_buf,
    size_t err_cap,
    uint32_t *out_err_len
) {
    int32_t st = g_api.module_get_fn(out_fn, mod, name);
    if (st != 0) {
        *out_status = st;
        rq_rt_set_hip_err(st, err_buf, err_cap, out_err_len);
        return RQ_RT_ERROR;
    }
    return RQ_RT_OK;
}

int32_t rq_hip_ctx_create(
    int32_t device_idx,
    const uint8_t *hsaco,
    size_t hsaco_len,
    uint64_t *out_ctx,
    int32_t *out_status,
    uint8_t *err_buf,
    size_t err_cap,
    uint32_t *out_err_len
) {
    *out_ctx = 0;
    *out_status = 0;
    *out_err_len = 0;

    int rc = rq_rt_load_api(err_buf, err_cap, out_err_len);
    if (rc != RQ_RT_OK) {
        return rc;
    }
    const uint8_t *code_ptr = hsaco;
    size_t code_len = hsaco_len;
    if (code_len == 0) {
        code_ptr = g_embedded_hsaco;
        code_len = g_embedded_hsaco_len;
    }
    if (code_ptr == NULL || code_len == 0) {
        *out_err_len = rq_rt_copy_cstr(
            err_buf,
            err_cap,
            "no HSACO kernel image available; run ./scripts/build_kernels.sh before building or pass --hsaco PATH"
        );
        return RQ_RT_ERROR;
    }

    int32_t st = g_api.set_device(device_idx);
    if (st != 0) {
        *out_status = st;
        rq_rt_set_hip_err(st, err_buf, err_cap, out_err_len);
        return RQ_RT_ERROR;
    }

    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)calloc(1, sizeof(rq_hip_ctx_t));
    if (ctx == NULL) {
        *out_err_len = rq_rt_copy_cstr(err_buf, err_cap, "host allocation failed for HIP context");
        return RQ_RT_ERROR;
    }

    st = g_api.stream_create(&ctx->stream);
    if (st != 0) {
        *out_status = st;
        rq_rt_set_hip_err(st, err_buf, err_cap, out_err_len);
        free(ctx);
        return RQ_RT_ERROR;
    }

    st = g_api.module_load_data(&ctx->module, code_ptr);
    if (st != 0) {
        *out_status = st;
        rq_rt_set_hip_err(st, err_buf, err_cap, out_err_len);
        g_api.stream_destroy(ctx->stream);
        free(ctx);
        return RQ_RT_ERROR;
    }

    if (
        rq_load_fn(ctx->module, "set_step_params", &ctx->fn_set_step_params, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "set_key_pos_batch", &ctx->fn_set_key_pos_batch, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "compact_full_kv_drop", &ctx->fn_compact_full_kv_drop, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "compact_full_kv_drop_q8_0", &ctx->fn_compact_full_kv_drop_q8_0, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "store_tap_single", &ctx->fn_store_tap_single, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "copy_f32", &ctx->fn_copy_f32, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "embed_norm_q8_0", &ctx->fn_embed_norm_q8_0, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "rmsnorm_weighted_f32", &ctx->fn_rmsnorm_weighted_f32, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "rmsnorm_weighted_3_f32", &ctx->fn_rmsnorm_weighted_3_f32, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "attn_res_mix_f32", &ctx->fn_attn_res_mix_f32, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "attn_res_mix_pair_f32", &ctx->fn_attn_res_mix_pair_f32, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "loop_ctrl_down_fused_1_f32", &ctx->fn_loop_ctrl_down_fused_1_f32, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "loop_ctrl_down_fused_1_bf16", &ctx->fn_loop_ctrl_down_fused_1_bf16, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "loop_ctrl_down_fused_3_f32", &ctx->fn_loop_ctrl_down_fused_3_f32, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "loop_ctrl_down_fused_3_bf16", &ctx->fn_loop_ctrl_down_fused_3_bf16, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "loop_ctrl_apply_f32", &ctx->fn_loop_ctrl_apply_f32, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "loop_ctrl_apply_bf16", &ctx->fn_loop_ctrl_apply_bf16, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "loop_ctrl_apply_3_f32", &ctx->fn_loop_ctrl_apply_3_f32, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "loop_ctrl_apply_3_bf16", &ctx->fn_loop_ctrl_apply_3_bf16, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemv_f32", &ctx->fn_gemv_f32, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemv_bf16", &ctx->fn_gemv_bf16, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemv_q8_0", &ctx->fn_gemv_q8_0, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemv_q8_0_argmax_stage1", &ctx->fn_gemv_q8_0_argmax_stage1, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemv_q8_0_softcap_logits", &ctx->fn_gemv_q8_0_softcap_logits, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemv_q8_0_postconv", &ctx->fn_gemv_q8_0_postconv, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemv_q8_0_qkvgr_bf16", &ctx->fn_gemv_q8_0_qkvgr_bf16, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "qk_conv_clip_vnorm_kv_store", &ctx->fn_qk_conv_clip_vnorm_kv_store, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "relbias_sink_attn_gate", &ctx->fn_relbias_sink_attn_gate, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "relbias_sink_attn_gate_q8_0", &ctx->fn_relbias_sink_attn_gate_q8_0, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "relbias_sink_attn_combine", &ctx->fn_relbias_sink_attn_combine, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "moe_router_top8_f32", &ctx->fn_moe_router_top8_f32, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "moe_router_top8_bf16", &ctx->fn_moe_router_top8_bf16, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "moe_gate_up_situ_nvfp4", &ctx->fn_moe_gate_up_situ_nvfp4, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "moe_down_accum_nvfp4", &ctx->fn_moe_down_accum_nvfp4, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "moe_gate_up_situ_q8_0", &ctx->fn_moe_gate_up_situ_q8_0, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "moe_down_accum_q8_0", &ctx->fn_moe_down_accum_q8_0, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "softcap_argmax_stage1", &ctx->fn_softcap_argmax_stage1, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "argmax_stage2", &ctx->fn_argmax_stage2, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "embed_norm_q8_0_batch", &ctx->fn_embed_norm_q8_0_batch, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "rmsnorm_weighted_batch", &ctx->fn_rmsnorm_weighted_batch, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "attn_res_mix_batch", &ctx->fn_attn_res_mix_batch, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "loop_ctrl_down_batch", &ctx->fn_loop_ctrl_down_batch, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "loop_ctrl_down_batch_bf16", &ctx->fn_loop_ctrl_down_batch_bf16, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "loop_ctrl_apply_batch", &ctx->fn_loop_ctrl_apply_batch, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "loop_ctrl_apply_batch_bf16", &ctx->fn_loop_ctrl_apply_batch_bf16, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemm_f32_batch", &ctx->fn_gemm_f32_batch, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemm_bf16_w_f16_x_batch", &ctx->fn_gemm_bf16_w_f16_x_batch, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemm_bf16_batch", &ctx->fn_gemm_bf16_batch, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemm_q8_0_wmma", &ctx->fn_gemm_q8_0_wmma, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemm_q8_0_wmma_128", &ctx->fn_gemm_q8_0_wmma_128, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemm_q8_0_wmma_qkvgr_128", &ctx->fn_gemm_q8_0_wmma_qkvgr_128, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "update_shortconv_state_batch", &ctx->fn_update_shortconv_state_batch, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "qk_conv_clip_vnorm_kv_store_batch", &ctx->fn_qk_conv_clip_vnorm_kv_store_batch, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "qk_conv_clip_vnorm_kv_store_mb", &ctx->fn_qk_conv_clip_vnorm_kv_store_mb, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "relbias_sink_attn_gate_batch", &ctx->fn_relbias_sink_attn_gate_batch, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "relbias_sink_attn_gate_batch_q8_0", &ctx->fn_relbias_sink_attn_gate_batch_q8_0, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "relbias_sink_attn_gate_batch_gqa3", &ctx->fn_relbias_sink_attn_gate_batch_gqa3, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "relbias_sink_attn_gate_batch_gqa3_q8_0", &ctx->fn_relbias_sink_attn_gate_batch_gqa3_q8_0, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "shortconv_post_batch", &ctx->fn_shortconv_post_batch, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "moe_select_top8_batch", &ctx->fn_moe_select_top8_batch, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "moe_bucket_sort_tiles", &ctx->fn_moe_bucket_sort_tiles, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "moe_gate_up_situ_batch_nvfp4", &ctx->fn_moe_gate_up_situ_batch_nvfp4, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "moe_down_batch_nvfp4", &ctx->fn_moe_down_batch_nvfp4, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "moe_gate_up_situ_batch_q8_0", &ctx->fn_moe_gate_up_situ_batch_q8_0, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "moe_down_batch_q8_0", &ctx->fn_moe_down_batch_q8_0, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "moe_reduce_postconv_batch", &ctx->fn_moe_reduce_postconv_batch, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "moe_update_shortconv_state_batch", &ctx->fn_moe_update_shortconv_state_batch, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "update_shortconv_state_batch_snap", &ctx->fn_update_shortconv_state_batch_snap, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "moe_reduce_postconv_batch_snap", &ctx->fn_moe_reduce_postconv_batch_snap, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "rmsnorm_weighted_mb_f32", &ctx->fn_rmsnorm_weighted_mb_f32, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "attn_res_mix_mb_f32", &ctx->fn_attn_res_mix_mb_f32, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "attn_res_mix_pair_mb_f32", &ctx->fn_attn_res_mix_pair_mb_f32, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "f32_to_f16_vec", &ctx->fn_f32_to_f16_vec, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "moe_router_mb_f32", &ctx->fn_moe_router_mb_f32, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "moe_router_mb_f32_m2", &ctx->fn_moe_router_mb_f32_m[0], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "moe_router_mb_f32_m3", &ctx->fn_moe_router_mb_f32_m[1], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "moe_router_mb_f32_m4", &ctx->fn_moe_router_mb_f32_m[2], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "moe_router_mb_f32_m5", &ctx->fn_moe_router_mb_f32_m[3], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "moe_router_mb_f32_m6", &ctx->fn_moe_router_mb_f32_m[4], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "moe_router_mb_bf16", &ctx->fn_moe_router_mb_bf16, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "moe_router_mb_bf16_m2", &ctx->fn_moe_router_mb_bf16_m[0], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "moe_router_mb_bf16_m3", &ctx->fn_moe_router_mb_bf16_m[1], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "moe_router_mb_bf16_m4", &ctx->fn_moe_router_mb_bf16_m[2], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "moe_router_mb_bf16_m5", &ctx->fn_moe_router_mb_bf16_m[3], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "moe_router_mb_bf16_m6", &ctx->fn_moe_router_mb_bf16_m[4], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemm_q8_0_qkvgr_bf16_mb", &ctx->fn_gemm_q8_0_qkvgr_bf16_mb, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemm_q8_0_qkvgr_bf16_mb_m2", &ctx->fn_gemm_q8_0_qkvgr_bf16_mb_m[0], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemm_q8_0_qkvgr_bf16_mb_m3", &ctx->fn_gemm_q8_0_qkvgr_bf16_mb_m[1], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemm_q8_0_qkvgr_bf16_mb_m4", &ctx->fn_gemm_q8_0_qkvgr_bf16_mb_m[2], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemm_q8_0_qkvgr_bf16_mb_m5", &ctx->fn_gemm_q8_0_qkvgr_bf16_mb_m[3], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemm_q8_0_qkvgr_bf16_mb_m6", &ctx->fn_gemm_q8_0_qkvgr_bf16_mb_m[4], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemm_q8_0_postconv_mb", &ctx->fn_gemm_q8_0_postconv_mb, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemm_q8_0_postconv_mb_m2", &ctx->fn_gemm_q8_0_postconv_mb_m[0], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemm_q8_0_postconv_mb_m3", &ctx->fn_gemm_q8_0_postconv_mb_m[1], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemm_q8_0_postconv_mb_m4", &ctx->fn_gemm_q8_0_postconv_mb_m[2], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemm_q8_0_postconv_mb_m5", &ctx->fn_gemm_q8_0_postconv_mb_m[3], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemm_q8_0_postconv_mb_m6", &ctx->fn_gemm_q8_0_postconv_mb_m[4], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "loop_ctrl_down_mb", &ctx->fn_loop_ctrl_down_mb, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "loop_ctrl_down_mb_m2", &ctx->fn_loop_ctrl_down_mb_m[0], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "loop_ctrl_down_mb_m3", &ctx->fn_loop_ctrl_down_mb_m[1], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "loop_ctrl_down_mb_m4", &ctx->fn_loop_ctrl_down_mb_m[2], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "loop_ctrl_down_mb_m5", &ctx->fn_loop_ctrl_down_mb_m[3], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "loop_ctrl_down_mb_m6", &ctx->fn_loop_ctrl_down_mb_m[4], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "loop_ctrl_down_mb_bf16", &ctx->fn_loop_ctrl_down_mb_bf16, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "loop_ctrl_down_mb_bf16_m2", &ctx->fn_loop_ctrl_down_mb_bf16_m[0], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "loop_ctrl_down_mb_bf16_m3", &ctx->fn_loop_ctrl_down_mb_bf16_m[1], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "loop_ctrl_down_mb_bf16_m4", &ctx->fn_loop_ctrl_down_mb_bf16_m[2], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "loop_ctrl_down_mb_bf16_m5", &ctx->fn_loop_ctrl_down_mb_bf16_m[3], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "loop_ctrl_down_mb_bf16_m6", &ctx->fn_loop_ctrl_down_mb_bf16_m[4], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "loop_ctrl_apply_mb", &ctx->fn_loop_ctrl_apply_mb, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "loop_ctrl_apply_mb_m2", &ctx->fn_loop_ctrl_apply_mb_m[0], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "loop_ctrl_apply_mb_m3", &ctx->fn_loop_ctrl_apply_mb_m[1], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "loop_ctrl_apply_mb_m4", &ctx->fn_loop_ctrl_apply_mb_m[2], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "loop_ctrl_apply_mb_m5", &ctx->fn_loop_ctrl_apply_mb_m[3], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "loop_ctrl_apply_mb_m6", &ctx->fn_loop_ctrl_apply_mb_m[4], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "loop_ctrl_apply_mb_bf16", &ctx->fn_loop_ctrl_apply_mb_bf16, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "loop_ctrl_apply_mb_bf16_m2", &ctx->fn_loop_ctrl_apply_mb_bf16_m[0], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "loop_ctrl_apply_mb_bf16_m3", &ctx->fn_loop_ctrl_apply_mb_bf16_m[1], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "loop_ctrl_apply_mb_bf16_m4", &ctx->fn_loop_ctrl_apply_mb_bf16_m[2], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "loop_ctrl_apply_mb_bf16_m5", &ctx->fn_loop_ctrl_apply_mb_bf16_m[3], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "loop_ctrl_apply_mb_bf16_m6", &ctx->fn_loop_ctrl_apply_mb_bf16_m[4], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "f32_to_bf16_vec", &ctx->fn_f32_to_bf16_vec, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "nll_from_logits_batch", &ctx->fn_nll_from_logits_batch, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "relbias_sink_attn_gate_mb", &ctx->fn_relbias_sink_attn_gate_mb, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "relbias_sink_attn_gate_mb_q8_0", &ctx->fn_relbias_sink_attn_gate_mb_q8_0, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "relbias_sink_attn_mb_combine", &ctx->fn_relbias_sink_attn_mb_combine, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "moe_gate_up_situ_mb_nvfp4", &ctx->fn_moe_gate_up_situ_mb_nvfp4, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "moe_down_mb_nvfp4", &ctx->fn_moe_down_mb_nvfp4, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "moe_gate_up_situ_mb_q8_0", &ctx->fn_moe_gate_up_situ_mb_q8_0, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "moe_down_mb_q8_0", &ctx->fn_moe_down_mb_q8_0, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemm_q8_0_mb_f32", &ctx->fn_gemm_q8_0_mb_f32, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemm_q8_0_mb_f32_m2", &ctx->fn_gemm_q8_0_mb_f32_m[0], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemm_q8_0_mb_f32_m3", &ctx->fn_gemm_q8_0_mb_f32_m[1], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemm_q8_0_mb_f32_m4", &ctx->fn_gemm_q8_0_mb_f32_m[2], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemm_q8_0_mb_f32_m5", &ctx->fn_gemm_q8_0_mb_f32_m[3], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemm_q8_0_mb_f32_m6", &ctx->fn_gemm_q8_0_mb_f32_m[4], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemm_q8_0_argmax_mb_stage1", &ctx->fn_gemm_q8_0_argmax_mb_stage1, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemm_q8_0_argmax_mb_stage1_m2", &ctx->fn_gemm_q8_0_argmax_mb_stage1_m[0], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemm_q8_0_argmax_mb_stage1_m3", &ctx->fn_gemm_q8_0_argmax_mb_stage1_m[1], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemm_q8_0_argmax_mb_stage1_m4", &ctx->fn_gemm_q8_0_argmax_mb_stage1_m[2], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemm_q8_0_argmax_mb_stage1_m5", &ctx->fn_gemm_q8_0_argmax_mb_stage1_m[3], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemm_q8_0_argmax_mb_stage1_m6", &ctx->fn_gemm_q8_0_argmax_mb_stage1_m[4], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "argmax_mb_stage2", &ctx->fn_argmax_mb_stage2, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "quantize_bf16_to_q8_0", &ctx->fn_quantize_bf16_to_q8_0, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "dspark_ctx_mix_norm", &ctx->fn_dspark_ctx_mix_norm, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "dspark_qk_norm_rope_kv_store", &ctx->fn_dspark_qk_norm_rope_kv_store, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "dspark_embed_block", &ctx->fn_dspark_embed_block, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "dspark_block_attn", &ctx->fn_dspark_block_attn, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "dspark_block_attn_combine", &ctx->fn_dspark_block_attn_combine, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "dspark_add_residual_rmsnorm", &ctx->fn_dspark_add_residual_rmsnorm, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "dspark_swiglu_mul", &ctx->fn_dspark_swiglu_mul, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "dspark_markov_rnn_step", &ctx->fn_dspark_markov_rnn_step, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "dspark_markov_bias_argmax_q8_0_stage1", &ctx->fn_dspark_markov_bias_argmax_q8_0_stage1, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "dspark_argmax_stage2_store", &ctx->fn_dspark_argmax_stage2_store, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "dspark_markov_bias_logits_q8_0", &ctx->fn_dspark_markov_bias_logits_q8_0, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "dspark_top64_stage1", &ctx->fn_dspark_top64_stage1, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "dspark_top64_sample_stage2", &ctx->fn_dspark_top64_sample_stage2, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "set_verify_params", &ctx->fn_set_verify_params, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "set_draft_params", &ctx->fn_set_draft_params, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "dspark_qkv_mb_q8_0_m2", &ctx->fn_dspark_qkv_mb_q8_0_m[0], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "dspark_qkv_mb_q8_0_m3", &ctx->fn_dspark_qkv_mb_q8_0_m[1], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "dspark_qkv_mb_q8_0_m4", &ctx->fn_dspark_qkv_mb_q8_0_m[2], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "dspark_qkv_mb_q8_0_m5", &ctx->fn_dspark_qkv_mb_q8_0_m[3], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "dspark_qkv_mb_q8_0_m6", &ctx->fn_dspark_qkv_mb_q8_0_m[4], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "dspark_ffn_gate_up_swiglu_mb_q8_0_m2", &ctx->fn_dspark_ffn_gate_up_swiglu_mb_q8_0_m[0], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "dspark_ffn_gate_up_swiglu_mb_q8_0_m3", &ctx->fn_dspark_ffn_gate_up_swiglu_mb_q8_0_m[1], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "dspark_ffn_gate_up_swiglu_mb_q8_0_m4", &ctx->fn_dspark_ffn_gate_up_swiglu_mb_q8_0_m[2], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "dspark_ffn_gate_up_swiglu_mb_q8_0_m5", &ctx->fn_dspark_ffn_gate_up_swiglu_mb_q8_0_m[3], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "dspark_ffn_gate_up_swiglu_mb_q8_0_m6", &ctx->fn_dspark_ffn_gate_up_swiglu_mb_q8_0_m[4], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "quantize_q8_0_to_nvfp4", &ctx->fn_quantize_q8_0_to_nvfp4, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "quantize_bf16_to_nvfp4", &ctx->fn_quantize_bf16_to_nvfp4, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemm_nvfp4_mb_f32_m1", &ctx->fn_gemm_nvfp4_mb_f32_m[0], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemm_nvfp4_mb_f32_m2", &ctx->fn_gemm_nvfp4_mb_f32_m[1], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemm_nvfp4_mb_f32_m3", &ctx->fn_gemm_nvfp4_mb_f32_m[2], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemm_nvfp4_mb_f32_m4", &ctx->fn_gemm_nvfp4_mb_f32_m[3], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemm_nvfp4_mb_f32_m5", &ctx->fn_gemm_nvfp4_mb_f32_m[4], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "gemm_nvfp4_mb_f32_m6", &ctx->fn_gemm_nvfp4_mb_f32_m[5], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "dspark_qkv_mb_nvfp4_m2", &ctx->fn_dspark_qkv_mb_nvfp4_m[0], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "dspark_qkv_mb_nvfp4_m3", &ctx->fn_dspark_qkv_mb_nvfp4_m[1], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "dspark_qkv_mb_nvfp4_m4", &ctx->fn_dspark_qkv_mb_nvfp4_m[2], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "dspark_qkv_mb_nvfp4_m5", &ctx->fn_dspark_qkv_mb_nvfp4_m[3], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "dspark_qkv_mb_nvfp4_m6", &ctx->fn_dspark_qkv_mb_nvfp4_m[4], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "dspark_ffn_gate_up_swiglu_mb_nvfp4_m2", &ctx->fn_dspark_ffn_gate_up_swiglu_mb_nvfp4_m[0], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "dspark_ffn_gate_up_swiglu_mb_nvfp4_m3", &ctx->fn_dspark_ffn_gate_up_swiglu_mb_nvfp4_m[1], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "dspark_ffn_gate_up_swiglu_mb_nvfp4_m4", &ctx->fn_dspark_ffn_gate_up_swiglu_mb_nvfp4_m[2], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "dspark_ffn_gate_up_swiglu_mb_nvfp4_m5", &ctx->fn_dspark_ffn_gate_up_swiglu_mb_nvfp4_m[3], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "dspark_ffn_gate_up_swiglu_mb_nvfp4_m6", &ctx->fn_dspark_ffn_gate_up_swiglu_mb_nvfp4_m[4], out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "dspark_markov_bias_argmax_nvfp4_stage1", &ctx->fn_dspark_markov_bias_argmax_nvfp4_stage1, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "dspark_markov_bias_logits_nvfp4", &ctx->fn_dspark_markov_bias_logits_nvfp4, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "set_verify_params_from_draft", &ctx->fn_set_verify_params_from_draft, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "verify_greedy_accept", &ctx->fn_verify_greedy_accept, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "dspark_markov_sample_gumbel_nvfp4", &ctx->fn_dspark_markov_sample_gumbel_nvfp4, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "dspark_markov_sample_gumbel_q8_0", &ctx->fn_dspark_markov_sample_gumbel_q8_0, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "verify_row_max", &ctx->fn_verify_row_max, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "verify_softmax_accept", &ctx->fn_verify_softmax_accept, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(ctx->module, "verify_sample_residual_or_bonus", &ctx->fn_verify_sample_residual_or_bonus, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK
    ) {
        g_api.module_unload(ctx->module);
        g_api.stream_destroy(ctx->stream);
        free(ctx);
        return RQ_RT_ERROR;
    }

    *out_ctx = (uint64_t)(uintptr_t)ctx;
    return RQ_RT_OK;
}

int32_t rq_hip_ctx_create_vision(
    int32_t device_idx,
    uint64_t *out_ctx,
    int32_t *out_status,
    uint8_t *err_buf,
    size_t err_cap,
    uint32_t *out_err_len
) {
    *out_ctx = 0;
    *out_status = 0;
    *out_err_len = 0;

    int rc = rq_rt_load_api(err_buf, err_cap, out_err_len);
    if (rc != RQ_RT_OK) {
        return rc;
    }
    int32_t st = g_api.set_device(device_idx);
    if (st != 0) {
        *out_status = st;
        rq_rt_set_hip_err(st, err_buf, err_cap, out_err_len);
        return RQ_RT_ERROR;
    }
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)calloc(1, sizeof(rq_hip_ctx_t));
    if (ctx == NULL) {
        *out_err_len = rq_rt_copy_cstr(err_buf, err_cap, "out of host memory allocating HIP context");
        return RQ_RT_ERROR;
    }
    st = g_api.stream_create(&ctx->stream);
    if (st != 0) {
        free(ctx);
        *out_status = st;
        rq_rt_set_hip_err(st, err_buf, err_cap, out_err_len);
        return RQ_RT_ERROR;
    }
    *out_ctx = (uint64_t)(uintptr_t)ctx;
    return RQ_RT_OK;
}

void rq_hip_ctx_destroy(uint64_t ctx_handle) {
    if (ctx_handle == 0) {
        return;
    }
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    if (g_api_loaded) {
        if (ctx->stream != NULL) {
            g_api.stream_sync(ctx->stream);
            g_api.stream_destroy(ctx->stream);
        }
        if (ctx->vision_module != NULL) {
            g_api.module_unload(ctx->vision_module);
        }
        if (ctx->module != NULL) {
            g_api.module_unload(ctx->module);
        }
    }
    free(ctx);
}

int32_t rq_hip_mem_info(uint64_t *out_free, uint64_t *out_total) {
    *out_free = 0;
    *out_total = 0;
    if (!g_api_loaded) {
        return -1;
    }
    size_t f = 0;
    size_t t = 0;
    int32_t st = g_api.mem_get_info(&f, &t);
    if (st == 0) {
        *out_free = (uint64_t)f;
        *out_total = (uint64_t)t;
    }
    return st;
}

uint32_t rq_hip_err_str(int32_t status, uint8_t *err_buf, size_t err_cap) {
    if (!g_api_loaded || g_api.get_error_string == NULL) {
        return rq_rt_copy_cstr(err_buf, err_cap, "HIP runtime error");
    }
    const char *msg = g_api.get_error_string(status);
    return rq_rt_copy_cstr(err_buf, err_cap, msg != NULL ? msg : "HIP runtime error");
}

int32_t rq_hip_malloc(
    uint64_t size,
    uint64_t *out_ptr,
    int32_t *out_status,
    uint8_t *err_buf,
    size_t err_cap,
    uint32_t *out_err_len
) {
    *out_ptr = 0;
    *out_status = 0;
    *out_err_len = 0;
    if (!g_api_loaded) {
        *out_err_len = rq_rt_copy_cstr(err_buf, err_cap, "HIP runtime not initialized");
        return RQ_RT_UNAVAILABLE;
    }
    void *p = NULL;
    int32_t st = g_api.malloc_fn(&p, (size_t)size);
    if (st != 0) {
        *out_status = st;
        rq_rt_set_hip_err(st, err_buf, err_cap, out_err_len);
        return RQ_RT_ERROR;
    }
    *out_ptr = (uint64_t)(uintptr_t)p;
    return RQ_RT_OK;
}

int32_t rq_hip_free(uint64_t ptr) {
    if (!g_api_loaded || ptr == 0) {
        return 0;
    }
    return g_api.free_fn((void *)(uintptr_t)ptr);
}

int32_t rq_hip_memset_zero(uint64_t ctx_handle, uint64_t ptr, uint64_t size) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    return g_api.memset_async((void *)(uintptr_t)ptr, 0, (size_t)size, ctx->stream);
}

int32_t rq_hip_weights_register(
    const uint8_t *host_ptr,
    size_t size,
    uint64_t *out_dev_ptr,
    uint64_t *out_host_ptr,
    int32_t *out_status,
    uint8_t *err_buf,
    size_t err_cap,
    uint32_t *out_err_len
) {
    *out_dev_ptr = 0;
    *out_host_ptr = 0;
    *out_status = 0;
    *out_err_len = 0;
    if (!g_api_loaded) {
        *out_err_len = rq_rt_copy_cstr(err_buf, err_cap, "HIP runtime not initialized");
        return RQ_RT_UNAVAILABLE;
    }
    void *hp = (void *)(uintptr_t)host_ptr;
    int32_t st = g_api.host_register(hp, size, RQ_HIP_HOST_REG_MAPPED);
    if (st != 0) {
        *out_status = st;
        rq_rt_set_hip_err(st, err_buf, err_cap, out_err_len);
        return RQ_RT_ERROR;
    }
    void *dp = NULL;
    st = g_api.host_get_dev_ptr(&dp, hp, 0u);
    if (st != 0) {
        g_api.host_unregister(hp);
        *out_status = st;
        rq_rt_set_hip_err(st, err_buf, err_cap, out_err_len);
        return RQ_RT_ERROR;
    }
    *out_dev_ptr = (uint64_t)(uintptr_t)dp;
    *out_host_ptr = (uint64_t)(uintptr_t)hp;
    return RQ_RT_OK;
}

int32_t rq_hip_weights_unregister(uint64_t host_ptr) {
    if (!g_api_loaded || host_ptr == 0) {
        return 0;
    }
    return g_api.host_unregister((void *)(uintptr_t)host_ptr);
}

int32_t rq_hip_weights_upload(
    const uint8_t *host_ptr,
    size_t size,
    uint64_t *out_dev_ptr,
    int32_t *out_status,
    uint8_t *err_buf,
    size_t err_cap,
    uint32_t *out_err_len
) {
    *out_dev_ptr = 0;
    *out_status = 0;
    *out_err_len = 0;
    if (!g_api_loaded) {
        *out_err_len = rq_rt_copy_cstr(err_buf, err_cap, "HIP runtime not initialized");
        return RQ_RT_UNAVAILABLE;
    }
    void *dp = NULL;
    int32_t st = g_api.malloc_fn(&dp, size);
    if (st != 0) {
        *out_status = st;
        rq_rt_set_hip_err(st, err_buf, err_cap, out_err_len);
        return RQ_RT_ERROR;
    }
    size_t chunk = 256ull * 1024ull * 1024ull;
    for (size_t off = 0; off < size; off += chunk) {
        size_t len = (size - off < chunk) ? (size - off) : chunk;
        st = g_api.memcpy_fn((uint8_t *)dp + off, host_ptr + off, len, RQ_HIP_MEMCPY_H2D);
        if (st != 0) {
            g_api.free_fn(dp);
            *out_status = st;
            rq_rt_set_hip_err(st, err_buf, err_cap, out_err_len);
            return RQ_RT_ERROR;
        }
    }
    *out_dev_ptr = (uint64_t)(uintptr_t)dp;
    return RQ_RT_OK;
}

int32_t rq_hip_memcpy_h2d_bytes(uint64_t ctx_handle, uint64_t dst_dev_ptr, const uint8_t *src, size_t len) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    return g_api.memcpy_async((void *)(uintptr_t)dst_dev_ptr, src, len, RQ_HIP_MEMCPY_H2D, ctx->stream);
}

int32_t rq_hip_memcpy_h2d_u32(uint64_t ctx_handle, uint64_t dst_dev_ptr, const uint32_t *src, size_t count) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    return g_api.memcpy_async((void *)(uintptr_t)dst_dev_ptr, src, count * sizeof(uint32_t), RQ_HIP_MEMCPY_H2D, ctx->stream);
}

int32_t rq_hip_memcpy_h2d_f32(uint64_t ctx_handle, uint64_t dst_dev_ptr, const float *src, size_t count) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    return g_api.memcpy_async((void *)(uintptr_t)dst_dev_ptr, src, count * sizeof(float), RQ_HIP_MEMCPY_H2D, ctx->stream);
}

int32_t rq_hip_memcpy_d2h_u32(uint64_t ctx_handle, uint64_t src_dev_ptr, uint32_t *dst_val) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    int32_t st = g_api.memcpy_async(dst_val, (const void *)(uintptr_t)src_dev_ptr, sizeof(uint32_t), RQ_HIP_MEMCPY_D2H, ctx->stream);
    if (st != 0) {
        return st;
    }
    return g_api.stream_sync(ctx->stream);
}

int32_t rq_hip_memcpy_d2h_u32_slice(uint64_t ctx_handle, uint64_t src_dev_ptr, uint32_t *dst, size_t count) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    int32_t st = g_api.memcpy_async(dst, (const void *)(uintptr_t)src_dev_ptr, count * sizeof(uint32_t), RQ_HIP_MEMCPY_D2H, ctx->stream);
    if (st != 0) {
        return st;
    }
    return g_api.stream_sync(ctx->stream);
}

int32_t rq_hip_memcpy_d2h_f32(uint64_t ctx_handle, uint64_t src_dev_ptr, float *dst, size_t count) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    int32_t st = g_api.memcpy_async(dst, (const void *)(uintptr_t)src_dev_ptr, count * sizeof(float), RQ_HIP_MEMCPY_D2H, ctx->stream);
    if (st != 0) {
        return st;
    }
    return g_api.stream_sync(ctx->stream);
}

int32_t rq_hip_memcpy_d2d(uint64_t ctx_handle, uint64_t dst_dev_ptr, uint64_t src_dev_ptr, uint64_t size) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    return g_api.memcpy_async((void *)(uintptr_t)dst_dev_ptr, (const void *)(uintptr_t)src_dev_ptr, (size_t)size, RQ_HIP_MEMCPY_D2D, ctx->stream);
}

int32_t rq_hip_stream_sync(uint64_t ctx_handle) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    return g_api.stream_sync(ctx->stream);
}

int32_t rq_hip_graph_begin_capture(uint64_t ctx_handle) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    if (
        g_api.stream_begin_capture == NULL ||
        g_api.stream_end_capture == NULL ||
        g_api.graph_instantiate == NULL ||
        g_api.graph_launch == NULL ||
        g_api.graph_destroy == NULL ||
        g_api.graph_exec_destroy == NULL
    ) {
        return -1;
    }
    return g_api.stream_begin_capture(ctx->stream, 1);
}

int32_t rq_hip_graph_end_capture(uint64_t ctx_handle, uint64_t *out_exec) {
    *out_exec = 0;
    if (
        !g_api_loaded ||
        ctx_handle == 0 ||
        g_api.stream_end_capture == NULL ||
        g_api.graph_instantiate == NULL ||
        g_api.graph_destroy == NULL
    ) {
        return -1;
    }
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    rq_hip_graph_t graph = NULL;
    int32_t st = g_api.stream_end_capture(ctx->stream, &graph);
    if (st != 0) {
        return st;
    }
    rq_hip_graph_exec_t exec = NULL;
    st = g_api.graph_instantiate(&exec, graph, NULL, NULL, 0);
    g_api.graph_destroy(graph);
    if (st != 0) {
        return st;
    }
    *out_exec = (uint64_t)(uintptr_t)exec;
    return 0;
}

int32_t rq_hip_graph_launch(uint64_t ctx_handle, uint64_t graph_exec) {
    if (!g_api_loaded || ctx_handle == 0 || graph_exec == 0 || g_api.graph_launch == NULL) {
        return -1;
    }
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    return g_api.graph_launch((rq_hip_graph_exec_t)(uintptr_t)graph_exec, ctx->stream);
}

int32_t rq_hip_graph_destroy(uint64_t graph_exec) {
    if (!g_api_loaded || graph_exec == 0 || g_api.graph_exec_destroy == NULL) {
        return 0;
    }
    return g_api.graph_exec_destroy((rq_hip_graph_exec_t)(uintptr_t)graph_exec);
}

int32_t rq_hip_launch_set_step_params(
    uint64_t ctx_handle,
    uint64_t params_ptr,
    uint64_t key_pos_ptr,
    uint32_t token_id,
    uint32_t pos,
    uint32_t full_idx,
    float full_tau,
    uint32_t tap_slot
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_params = (void *)(uintptr_t)params_ptr;
    void *p_kp = (void *)(uintptr_t)key_pos_ptr;
    void *args[] = { &p_params, &p_kp, &token_id, &pos, &full_idx, &full_tau, &tap_slot };
    return g_api.module_launch(ctx->fn_set_step_params, 1u, 1u, 1u, 1u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_set_verify_params(
    uint64_t ctx_handle,
    uint64_t verify_params,
    uint64_t token_ids_dst,
    uint64_t key_pos,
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
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_vp = (void *)(uintptr_t)verify_params;
    void *p_ti = (void *)(uintptr_t)token_ids_dst;
    void *p_kp = (void *)(uintptr_t)key_pos;
    void *args[] = { &p_vp, &p_ti, &p_kp, &pos0, &full_pos0, &m_tokens, &t0, &t1, &t2, &t3, &t4, &t5 };
    return g_api.module_launch(ctx->fn_set_verify_params, 1u, 1u, 1u, 32u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_set_draft_params(
    uint64_t ctx_handle,
    uint64_t draft_params,
    uint64_t prev_tok_dev,
    uint64_t markov_state,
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
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_dp = (void *)(uintptr_t)draft_params;
    void *p_pt = (void *)(uintptr_t)prev_tok_dev;
    void *p_ms = (void *)(uintptr_t)markov_state;
    void *args[] = { &p_dp, &p_pt, &p_ms, &rank, &anchor_id, &pos0, &full_pos0, &f_rnn_slot, &inv_temp_bits, &u0, &u1, &u2, &u3, &u4 };
    return g_api.module_launch(ctx->fn_set_draft_params, 1u, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_set_key_pos_batch(
    uint64_t ctx_handle,
    uint64_t key_pos_ptr,
    uint32_t full_pos0,
    uint32_t logical_pos0,
    uint32_t m_tokens
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_kp = (void *)(uintptr_t)key_pos_ptr;
    void *args[] = { &p_kp, &full_pos0, &logical_pos0, &m_tokens };
    uint32_t gx = (m_tokens + 255u) / 256u;
    return g_api.module_launch(ctx->fn_set_key_pos_batch, gx, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_compact_full_kv_drop(
    uint64_t ctx_handle,
    uint64_t full_kv_base,
    uint64_t one_full_cache_bytes,
    uint32_t n_full_bufs,
    uint64_t key_pos_ptr,
    uint32_t start_idx,
    uint32_t end_idx,
    uint32_t tail_len,
    uint32_t row_u4
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_base = (void *)(uintptr_t)full_kv_base;
    void *p_kp = (void *)(uintptr_t)key_pos_ptr;
    void *args[] = { &p_base, &one_full_cache_bytes, &n_full_bufs, &p_kp, &start_idx, &end_idx, &tail_len, &row_u4 };
    uint32_t gx = (row_u4 + 63u) / 64u;
    uint32_t gy = n_full_bufs + 1u;
    return g_api.module_launch(ctx->fn_compact_full_kv_drop, gx, gy, 1u, 64u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_compact_full_kv_drop_q8_0(
    uint64_t ctx_handle,
    uint64_t full_kv_base,
    uint64_t one_full_cache_bytes,
    uint32_t n_full_bufs,
    uint64_t key_pos_ptr,
    uint32_t start_idx,
    uint32_t end_idx,
    uint32_t tail_len,
    uint32_t cap,
    uint32_t n_head_kv,
    uint32_t head_dim
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_base = (void *)(uintptr_t)full_kv_base;
    void *p_kp = (void *)(uintptr_t)key_pos_ptr;
    void *args[] = { &p_base, &one_full_cache_bytes, &n_full_bufs, &p_kp, &start_idx, &end_idx, &tail_len, &cap, &n_head_kv, &head_dim };
    uint32_t gy = n_full_bufs * n_head_kv + 1u;
    return g_api.module_launch(ctx->fn_compact_full_kv_drop_q8_0, 1u, gy, 1u, 64u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_store_tap_single(
    uint64_t ctx_handle,
    uint64_t src,
    uint64_t tap_ring,
    uint64_t step_params,
    uint32_t tap_idx,
    uint32_t ring_cap,
    uint32_t d_model
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_src = (void *)(uintptr_t)src;
    void *p_ring = (void *)(uintptr_t)tap_ring;
    void *p_sp = (void *)(uintptr_t)step_params;
    void *args[] = { &p_src, &p_ring, &p_sp, &tap_idx, &ring_cap, &d_model };
    uint32_t n4 = d_model >> 2;
    uint32_t gx = (n4 + 255u) / 256u;
    return g_api.module_launch(ctx->fn_store_tap_single, gx, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_copy_f32(uint64_t ctx_handle, uint64_t src, uint64_t dst, uint32_t n) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_src = (void *)(uintptr_t)src;
    void *p_dst = (void *)(uintptr_t)dst;
    void *args[] = { &p_src, &p_dst, &n };
    uint32_t gx = (n + 255u) / 256u;
    return g_api.module_launch(ctx->fn_copy_f32, gx, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_embed_norm_q8_0(
    uint64_t ctx_handle,
    uint64_t embd_w,
    uint64_t norm_w,
    uint64_t step_params,
    uint32_t d_model,
    float eps,
    uint64_t out
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_embd = (void *)(uintptr_t)embd_w;
    void *p_norm = (void *)(uintptr_t)norm_w;
    void *p_params = (void *)(uintptr_t)step_params;
    void *p_out = (void *)(uintptr_t)out;
    void *args[] = { &p_embd, &p_norm, &p_params, &d_model, &eps, &p_out };
    return g_api.module_launch(ctx->fn_embed_norm_q8_0, 1u, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_rmsnorm_weighted(
    uint64_t ctx_handle,
    uint64_t x,
    uint64_t w,
    uint32_t n,
    float eps,
    uint64_t out
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_x = (void *)(uintptr_t)x;
    void *p_w = (void *)(uintptr_t)w;
    void *p_out = (void *)(uintptr_t)out;
    void *args[] = { &p_x, &p_w, &n, &eps, &p_out };
    return g_api.module_launch(ctx->fn_rmsnorm_weighted_f32, 1u, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_rmsnorm_weighted_3(
    uint64_t ctx_handle,
    uint64_t x0,
    uint64_t x1,
    uint64_t x2,
    uint64_t w0,
    uint64_t w1,
    uint64_t w2,
    uint32_t n,
    float eps,
    uint64_t out0,
    uint64_t out1,
    uint64_t out2
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_x0 = (void *)(uintptr_t)x0;
    void *p_x1 = (void *)(uintptr_t)x1;
    void *p_x2 = (void *)(uintptr_t)x2;
    void *p_w0 = (void *)(uintptr_t)w0;
    void *p_w1 = (void *)(uintptr_t)w1;
    void *p_w2 = (void *)(uintptr_t)w2;
    void *p_o0 = (void *)(uintptr_t)out0;
    void *p_o1 = (void *)(uintptr_t)out1;
    void *p_o2 = (void *)(uintptr_t)out2;
    void *args[] = { &p_x0, &p_x1, &p_x2, &p_w0, &p_w1, &p_w2, &n, &eps, &p_o0, &p_o1, &p_o2 };
    return g_api.module_launch(ctx->fn_rmsnorm_weighted_3_f32, 3u, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_f32_to_bf16_vec(uint64_t ctx_handle, uint64_t src, uint64_t dst, uint32_t n) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_src = (void *)(uintptr_t)src;
    void *p_dst = (void *)(uintptr_t)dst;
    void *args[] = { &p_src, &p_dst, &n };
    uint32_t gx = (n + 255u) / 256u;
    return g_api.module_launch(ctx->fn_f32_to_bf16_vec, gx, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_nll_from_logits_batch(
    uint64_t ctx_handle,
    uint64_t logits,
    uint64_t targets,
    uint32_t m,
    uint32_t vocab,
    uint64_t out_nll
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_l = (void *)(uintptr_t)logits;
    void *p_t = (void *)(uintptr_t)targets;
    void *p_o = (void *)(uintptr_t)out_nll;
    void *args[] = { &p_l, &p_t, &m, &vocab, &p_o };
    return g_api.module_launch(ctx->fn_nll_from_logits_batch, m, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_loop_ctrl_1(
    uint64_t ctx_handle,
    uint64_t cur,
    uint64_t msg,
    uint64_t inv_cur,
    uint64_t inv_msg,
    uint64_t wd,
    uint64_t wg,
    uint64_t wf,
    uint64_t h,
    uint64_t norm_w,
    uint64_t norm_out,
    uint64_t norm_sync,
    uint32_t d_model,
    uint32_t gate_rank,
    float eps,
    uint32_t is_bf16
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_cur = (void *)(uintptr_t)cur;
    void *p_msg = (void *)(uintptr_t)msg;
    void *p_ic = (void *)(uintptr_t)inv_cur;
    void *p_im = (void *)(uintptr_t)inv_msg;
    void *p_wd = (void *)(uintptr_t)wd;
    void *p_h = (void *)(uintptr_t)h;
    void *args1[] = { &p_cur, &p_msg, &p_ic, &p_im, &p_wd, &d_model, &gate_rank, &eps, &p_h };
    uint32_t gx1 = (gate_rank + 1u) / 2u;
    rq_hip_function_t fn1 = (is_bf16 != 0u) ? ctx->fn_loop_ctrl_down_fused_1_bf16 : ctx->fn_loop_ctrl_down_fused_1_f32;
    int32_t st = g_api.module_launch(fn1, gx1, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args1, NULL);
    if (st != 0) {
        return st;
    }
    void *p_wg = (void *)(uintptr_t)wg;
    void *p_wf = (void *)(uintptr_t)wf;
    void *p_nw = (void *)(uintptr_t)norm_w;
    void *p_no = (void *)(uintptr_t)norm_out;
    void *p_ns = (void *)(uintptr_t)norm_sync;
    void *args2[] = { &p_cur, &p_msg, &p_wg, &p_wf, &p_h, &p_nw, &p_no, &p_ns, &gate_rank, &d_model, &eps };
    rq_hip_function_t fn2 = (is_bf16 != 0u) ? ctx->fn_loop_ctrl_apply_bf16 : ctx->fn_loop_ctrl_apply_f32;
    return g_api.module_launch(fn2, 48u, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args2, NULL);
}

int32_t rq_hip_launch_loop_ctrl_3(
    uint64_t ctx_handle,
    uint64_t cur3,
    uint64_t msg3,
    uint64_t inv_cur,
    uint64_t inv_msg,
    uint64_t wd0,
    uint64_t wd1,
    uint64_t wd2,
    uint64_t wg0,
    uint64_t wg1,
    uint64_t wg2,
    uint64_t wf0,
    uint64_t wf1,
    uint64_t wf2,
    uint64_t h3,
    uint64_t nw0,
    uint64_t nw1,
    uint64_t nw2,
    uint64_t out0,
    uint64_t out1,
    uint64_t out2,
    uint64_t norm_sync,
    uint32_t d_model,
    uint32_t gate_rank,
    float eps,
    uint32_t is_bf16
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_cur3 = (void *)(uintptr_t)cur3;
    void *p_msg3 = (void *)(uintptr_t)msg3;
    void *p_ic = (void *)(uintptr_t)inv_cur;
    void *p_im = (void *)(uintptr_t)inv_msg;
    void *p_wd0 = (void *)(uintptr_t)wd0;
    void *p_wd1 = (void *)(uintptr_t)wd1;
    void *p_wd2 = (void *)(uintptr_t)wd2;
    void *p_h3 = (void *)(uintptr_t)h3;
    void *args1[] = { &p_cur3, &p_msg3, &p_ic, &p_im, &p_wd0, &p_wd1, &p_wd2, &d_model, &gate_rank, &eps, &p_h3 };
    uint32_t gx1 = (gate_rank + 1u) / 2u;
    rq_hip_function_t fn1 = (is_bf16 != 0u) ? ctx->fn_loop_ctrl_down_fused_3_bf16 : ctx->fn_loop_ctrl_down_fused_3_f32;
    int32_t st = g_api.module_launch(fn1, gx1, 3u, 1u, 64u, 1u, 1u, 0u, ctx->stream, args1, NULL);
    if (st != 0) {
        return st;
    }
    void *p_wg0 = (void *)(uintptr_t)wg0;
    void *p_wg1 = (void *)(uintptr_t)wg1;
    void *p_wg2 = (void *)(uintptr_t)wg2;
    void *p_wf0 = (void *)(uintptr_t)wf0;
    void *p_wf1 = (void *)(uintptr_t)wf1;
    void *p_wf2 = (void *)(uintptr_t)wf2;
    void *p_nw0 = (void *)(uintptr_t)nw0;
    void *p_nw1 = (void *)(uintptr_t)nw1;
    void *p_nw2 = (void *)(uintptr_t)nw2;
    void *p_o0 = (void *)(uintptr_t)out0;
    void *p_o1 = (void *)(uintptr_t)out1;
    void *p_o2 = (void *)(uintptr_t)out2;
    void *p_ns = (void *)(uintptr_t)norm_sync;
    void *args2[] = {
        &p_cur3, &p_msg3, &p_wg0, &p_wg1, &p_wg2, &p_wf0, &p_wf1, &p_wf2, &p_h3,
        &p_nw0, &p_nw1, &p_nw2, &p_o0, &p_o1, &p_o2, &p_ns, &gate_rank, &d_model, &eps
    };
    rq_hip_function_t fn2 = (is_bf16 != 0u) ? ctx->fn_loop_ctrl_apply_3_bf16 : ctx->fn_loop_ctrl_apply_3_f32;
    return g_api.module_launch(fn2, 32u, 3u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args2, NULL);
}

int32_t rq_hip_launch_attn_res_mix(
    uint64_t ctx_handle,
    uint64_t blocks,
    uint32_t m,
    uint64_t cur,
    uint64_t queries,
    uint32_t n_queries,
    uint32_t d_model,
    float eps,
    uint64_t out,
    uint64_t copy_cur_dst,
    uint64_t post_norm_w,
    uint32_t replicate_3
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_blocks = (void *)(uintptr_t)blocks;
    void *p_cur = (void *)(uintptr_t)cur;
    void *p_queries = (void *)(uintptr_t)queries;
    void *p_out = (void *)(uintptr_t)out;
    void *p_null = NULL;
    void *p_copy = (void *)(uintptr_t)copy_cur_dst;
    void *p_norm = (void *)(uintptr_t)post_norm_w;
    void *args[] = {
        &p_blocks, &m, &p_cur, &p_queries, &n_queries, &d_model, &eps,
        &p_out, &p_null, &p_null, &p_copy, &p_norm, &p_null, &p_null, &replicate_3, &p_null
    };
    return g_api.module_launch(ctx->fn_attn_res_mix_f32, 1u, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_attn_res_mix_pair(
    uint64_t ctx_handle,
    uint64_t blocks0,
    uint32_t m0,
    uint64_t cur0,
    uint64_t queries0,
    uint32_t n_queries0,
    uint64_t out0,
    uint64_t blocks1,
    uint32_t m1,
    uint64_t cur1,
    uint64_t queries1,
    uint32_t n_queries1,
    uint64_t out1,
    uint64_t copy_cur_dst1,
    uint32_t replicate_3_1,
    uint32_t d_model,
    float eps
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_b0 = (void *)(uintptr_t)blocks0;
    void *p_c0 = (void *)(uintptr_t)cur0;
    void *p_q0 = (void *)(uintptr_t)queries0;
    void *p_o0 = (void *)(uintptr_t)out0;
    void *p_null = NULL;
    void *p_b1 = (void *)(uintptr_t)blocks1;
    void *p_c1 = (void *)(uintptr_t)cur1;
    void *p_q1 = (void *)(uintptr_t)queries1;
    void *p_o1 = (void *)(uintptr_t)out1;
    void *p_cp1 = (void *)(uintptr_t)copy_cur_dst1;
    void *args[] = {
        &p_b0, &m0, &p_c0, &p_q0, &n_queries0, &p_o0, &p_null,
        &p_b1, &m1, &p_c1, &p_q1, &n_queries1, &p_o1, &p_null, &p_cp1, &replicate_3_1,
        &d_model, &eps
    };
    return g_api.module_launch(ctx->fn_attn_res_mix_pair_f32, 2u, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_gemv_q8_0_argmax(
    uint64_t ctx_handle,
    uint64_t w,
    uint64_t x,
    uint32_t n_in,
    uint32_t n_out,
    uint64_t block_vals,
    uint64_t block_ids,
    uint64_t done_cnt,
    uint64_t out_id
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    uint32_t n_blocks = 64u;
    void *p_w = (void *)(uintptr_t)w;
    void *p_x = (void *)(uintptr_t)x;
    void *p_bv = (void *)(uintptr_t)block_vals;
    void *p_bi = (void *)(uintptr_t)block_ids;
    void *p_dc = (void *)(uintptr_t)done_cnt;
    void *p_out = (void *)(uintptr_t)out_id;
    void *args1[] = { &p_w, &p_x, &n_in, &n_out, &p_bv, &p_bi, &p_dc, &p_out };
    return g_api.module_launch(ctx->fn_gemv_q8_0_argmax_stage1, n_blocks, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args1, NULL);
}

int32_t rq_hip_launch_gemv_q8_0_softcap_logits(
    uint64_t ctx_handle,
    uint64_t w,
    uint64_t x,
    uint32_t n_in,
    uint32_t n_out,
    float cap,
    uint64_t out
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_w = (void *)(uintptr_t)w;
    void *p_x = (void *)(uintptr_t)x;
    void *p_out = (void *)(uintptr_t)out;
    void *args[] = { &p_w, &p_x, &n_in, &n_out, &cap, &p_out };
    return g_api.module_launch(ctx->fn_gemv_q8_0_softcap_logits, 64u, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_gemv(
    uint64_t ctx_handle,
    uint32_t dtype_id,
    uint64_t w,
    uint64_t x,
    uint32_t n_in,
    uint32_t n_out,
    uint64_t out
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_w = (void *)(uintptr_t)w;
    void *p_x = (void *)(uintptr_t)x;
    void *p_out = (void *)(uintptr_t)out;
    void *args[] = { &p_w, &p_x, &n_in, &n_out, &p_out };
    if (dtype_id == RQ_DTYPE_Q8_0) {
        uint32_t gx = (n_out + 7u) / 8u;
        return g_api.module_launch(ctx->fn_gemv_q8_0, gx, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args, NULL);
    }
    if (dtype_id == RQ_DTYPE_BF16) {
        uint32_t gx = (n_out + 3u) / 4u;
        return g_api.module_launch(ctx->fn_gemv_bf16, gx, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args, NULL);
    }
    if (dtype_id == RQ_DTYPE_F32) {
        return g_api.module_launch(ctx->fn_gemv_f32, n_out, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args, NULL);
    }
    return 1;
}

int32_t rq_hip_launch_gemv_q8_0_postconv(
    uint64_t ctx_handle,
    uint64_t w,
    uint64_t x,
    uint32_t n_in,
    uint32_t n_out,
    uint64_t conv_w,
    uint64_t conv_state,
    uint64_t inp_sa,
    uint64_t block_dst,
    uint64_t block_dup_stride_floats,
    uint32_t block_dup_count,
    uint64_t out,
    uint64_t mix_blocks,
    uint32_t mix_n_blocks,
    uint64_t mix_query,
    uint64_t mix_post_norm_w,
    uint64_t mix_out,
    uint64_t mix_inv_rms_out,
    uint64_t mix_sync,
    float eps
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_w = (void *)(uintptr_t)w;
    void *p_x = (void *)(uintptr_t)x;
    void *p_cw = (void *)(uintptr_t)conv_w;
    void *p_cs = (void *)(uintptr_t)conv_state;
    void *p_sa = (void *)(uintptr_t)inp_sa;
    void *p_bd = (void *)(uintptr_t)block_dst;
    void *p_out = (void *)(uintptr_t)out;
    void *p_mb = (void *)(uintptr_t)mix_blocks;
    void *p_mq = (void *)(uintptr_t)mix_query;
    void *p_mn = (void *)(uintptr_t)mix_post_norm_w;
    void *p_mo = (void *)(uintptr_t)mix_out;
    void *p_mi = (void *)(uintptr_t)mix_inv_rms_out;
    void *p_ms = (void *)(uintptr_t)mix_sync;
    void *args[] = {
        &p_w, &p_x, &n_in, &n_out, &p_cw, &p_cs, &p_sa, &p_bd, &block_dup_stride_floats, &block_dup_count, &p_out,
        &p_mb, &mix_n_blocks, &p_mq, &p_mn, &p_mo, &p_mi, &p_ms, &eps
    };
    uint32_t gx = 72u;
    return g_api.module_launch(ctx->fn_gemv_q8_0_postconv, gx, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_gemv_q8_0_qkvgr_bf16(
    uint64_t ctx_handle,
    uint64_t wq,
    uint64_t wk,
    uint64_t wv,
    uint64_t wgate,
    uint64_t wrel,
    uint64_t wsink,
    uint64_t wk_dyn,
    uint64_t wv_dyn,
    uint64_t xq,
    uint64_t xk,
    uint64_t xv,
    uint32_t n_in,
    uint32_t q_dim,
    uint32_t kv_dim,
    uint32_t rel_dim,
    uint32_t n_head,
    uint32_t dyn_len,
    uint64_t out_q,
    uint64_t out_k,
    uint64_t out_v,
    uint64_t out_gate,
    uint64_t out_rel,
    uint64_t out_sink,
    uint64_t out_k_dyn,
    uint64_t out_v_dyn
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_wq = (void *)(uintptr_t)wq;
    void *p_wk = (void *)(uintptr_t)wk;
    void *p_wv = (void *)(uintptr_t)wv;
    void *p_wg = (void *)(uintptr_t)wgate;
    void *p_wr = (void *)(uintptr_t)wrel;
    void *p_ws = (void *)(uintptr_t)wsink;
    void *p_wkd = (void *)(uintptr_t)wk_dyn;
    void *p_wvd = (void *)(uintptr_t)wv_dyn;
    void *p_xq = (void *)(uintptr_t)xq;
    void *p_xk = (void *)(uintptr_t)xk;
    void *p_xv = (void *)(uintptr_t)xv;
    void *p_oq = (void *)(uintptr_t)out_q;
    void *p_ok = (void *)(uintptr_t)out_k;
    void *p_ov = (void *)(uintptr_t)out_v;
    void *p_og = (void *)(uintptr_t)out_gate;
    void *p_or = (void *)(uintptr_t)out_rel;
    void *p_os = (void *)(uintptr_t)out_sink;
    void *p_okd = (void *)(uintptr_t)out_k_dyn;
    void *p_ovd = (void *)(uintptr_t)out_v_dyn;
    void *args[] = {
        &p_wq, &p_wk, &p_wv, &p_wg, &p_wr, &p_ws, &p_wkd, &p_wvd,
        &p_xq, &p_xk, &p_xv,
        &n_in, &q_dim, &kv_dim, &rel_dim, &n_head, &dyn_len,
        &p_oq, &p_ok, &p_ov, &p_og, &p_or, &p_os, &p_okd, &p_ovd
    };
    uint32_t gx = 64u;
    return g_api.module_launch(ctx->fn_gemv_q8_0_qkvgr_bf16, gx, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_qk_conv_clip_vnorm_kv_store(
    uint64_t ctx_handle,
    uint64_t q_cur,
    uint64_t k_raw,
    uint64_t v_raw,
    uint64_t r_cur,
    uint64_t k_conv_w,
    uint64_t v_conv_w,
    uint64_t k_conv_state,
    uint64_t v_conv_state,
    uint64_t k_dyn,
    uint64_t v_dyn,
    uint64_t q_clip,
    uint64_t rel_clip,
    uint64_t k_cache,
    uint64_t v_cache,
    uint64_t step_params,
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
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_q = (void *)(uintptr_t)q_cur;
    void *p_kr = (void *)(uintptr_t)k_raw;
    void *p_vr = (void *)(uintptr_t)v_raw;
    void *p_r = (void *)(uintptr_t)r_cur;
    void *p_kcw = (void *)(uintptr_t)k_conv_w;
    void *p_vcw = (void *)(uintptr_t)v_conv_w;
    void *p_kcs = (void *)(uintptr_t)k_conv_state;
    void *p_vcs = (void *)(uintptr_t)v_conv_state;
    void *p_kd = (void *)(uintptr_t)k_dyn;
    void *p_vd = (void *)(uintptr_t)v_dyn;
    void *p_qc = (void *)(uintptr_t)q_clip;
    void *p_rc = (void *)(uintptr_t)rel_clip;
    void *p_kc = (void *)(uintptr_t)k_cache;
    void *p_vc = (void *)(uintptr_t)v_cache;
    void *p_sp = (void *)(uintptr_t)step_params;
    void *args[] = {
        &p_q, &p_kr, &p_vr, &p_r,
        &p_kcw, &p_vcw, &p_kcs, &p_vcs, &p_kd, &p_vd,
        &p_qc, &p_rc, &p_kc, &p_vc,
        &p_sp, &is_swa, &swa_cap, &kv_is_q8,
        &n_head, &n_head_kv, &head_dim, &d_rel,
        &qk_clip_thr, &rel_clip_thr, &eps
    };
    uint32_t gx = n_head + n_head_kv + n_head_kv;
    return g_api.module_launch(ctx->fn_qk_conv_clip_vnorm_kv_store, gx, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_relbias_sink_attn_gate(
    uint64_t ctx_handle,
    uint64_t q_cur,
    uint64_t k_raw,
    uint64_t v_raw,
    uint64_t r_cur,
    uint64_t k_conv_w,
    uint64_t v_conv_w,
    uint64_t k_conv_state,
    uint64_t v_conv_state,
    uint64_t k_dyn,
    uint64_t v_dyn,
    uint64_t q_clip,
    uint64_t rel_clip,
    uint64_t sinks,
    uint64_t rel_bias,
    uint64_t k_cache,
    uint64_t v_cache,
    uint64_t gate_vec,
    uint64_t step_params,
    uint64_t key_pos,
    uint32_t is_swa,
    uint32_t sliding_window,
    uint32_t swa_cap,
    uint32_t kv_is_q8,
    uint32_t rel_extent,
    uint32_t n_head,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t d_rel,
    float qk_clip_thr,
    float rel_clip_thr,
    float eps,
    uint64_t split_m,
    uint64_t split_l,
    uint64_t split_o,
    uint64_t attn_sync,
    uint64_t attn_o
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    uint32_t fuse_qk = (n_head == 3u * n_head_kv && k_conv_w != 0ull) ? 1u : 0u;
    if (fuse_qk == 0u && k_conv_w != 0ull) {
        int32_t st_qk = rq_hip_launch_qk_conv_clip_vnorm_kv_store(
            ctx_handle, q_cur, k_raw, v_raw, r_cur, k_conv_w, v_conv_w,
            k_conv_state, v_conv_state, k_dyn, v_dyn, q_clip, rel_clip,
            k_cache, v_cache, step_params, is_swa, swa_cap, kv_is_q8,
            n_head, n_head_kv, head_dim, d_rel, qk_clip_thr, rel_clip_thr, eps
        );
        if (st_qk != 0) {
            return st_qk;
        }
    }
    void *p_q = (void *)(uintptr_t)q_cur;
    void *p_kr = (void *)(uintptr_t)k_raw;
    void *p_vr = (void *)(uintptr_t)v_raw;
    void *p_r = (void *)(uintptr_t)r_cur;
    void *p_kcw = (fuse_qk != 0u) ? (void *)(uintptr_t)k_conv_w : NULL;
    void *p_vcw = (fuse_qk != 0u) ? (void *)(uintptr_t)v_conv_w : NULL;
    void *p_kcs = (void *)(uintptr_t)k_conv_state;
    void *p_vcs = (void *)(uintptr_t)v_conv_state;
    void *p_kd = (void *)(uintptr_t)k_dyn;
    void *p_vd = (void *)(uintptr_t)v_dyn;
    void *p_qc = (void *)(uintptr_t)q_clip;
    void *p_rc = (void *)(uintptr_t)rel_clip;
    void *p_s = (void *)(uintptr_t)sinks;
    void *p_rb = (void *)(uintptr_t)rel_bias;
    void *p_kc = (void *)(uintptr_t)k_cache;
    void *p_vc = (void *)(uintptr_t)v_cache;
    void *p_g = (void *)(uintptr_t)gate_vec;
    void *p_sp = (void *)(uintptr_t)step_params;
    void *p_kp = (void *)(uintptr_t)key_pos;
    void *p_sm = (void *)(uintptr_t)split_m;
    void *p_sl = (void *)(uintptr_t)split_l;
    void *p_so = (void *)(uintptr_t)split_o;
    void *p_as = (void *)(uintptr_t)attn_sync;
    void *p_o = (void *)(uintptr_t)attn_o;
    void *args[] = {
        &p_q, &p_kr, &p_vr, &p_r, &p_kcw, &p_vcw, &p_kcs, &p_vcs, &p_kd, &p_vd,
        &p_qc, &p_rc, &p_s, &p_rb, &p_kc, &p_vc, &p_g,
        &p_sp, &p_kp, &is_swa, &sliding_window, &swa_cap, &rel_extent,
        &n_head, &n_head_kv, &head_dim, &d_rel, &qk_clip_thr, &rel_clip_thr, &eps,
        &p_sm, &p_sl, &p_so, &p_as, &p_o
    };
    uint32_t gx = (n_head == 3u * n_head_kv) ? n_head_kv : n_head;
    uint32_t max_splits = (is_swa != 0u) ? 2u : 8u;
    rq_hip_function_t fn = (kv_is_q8 != 0u) ? ctx->fn_relbias_sink_attn_gate_q8_0 : ctx->fn_relbias_sink_attn_gate;
    int32_t st = g_api.module_launch(fn, gx, max_splits, 1u, 256u, 1u, 1u, 0u, ctx->stream, args, NULL);
    if (st != 0 || attn_sync != 0ull) {
        return st;
    }
    void *cargs[] = {
        &p_s, &p_g, &p_sp, &is_swa, &sliding_window, &max_splits, &n_head, &head_dim,
        &p_sm, &p_sl, &p_so, &p_o
    };
    return g_api.module_launch(ctx->fn_relbias_sink_attn_combine, n_head, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, cargs, NULL);
}

int32_t rq_hip_launch_moe_router_top8(
    uint64_t ctx_handle,
    uint64_t router_w,
    uint64_t moe_in,
    uint64_t exp_probs_b,
    uint32_t n_in,
    uint32_t n_exp,
    uint32_t top_k,
    float route_scale,
    uint64_t router_logits,
    uint64_t done_cnt,
    uint64_t sel_ids,
    uint64_t sel_weights,
    uint32_t router_is_bf16
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_w = (void *)(uintptr_t)router_w;
    void *p_x = (void *)(uintptr_t)moe_in;
    void *p_ep = (void *)(uintptr_t)exp_probs_b;
    void *p_rl = (void *)(uintptr_t)router_logits;
    void *p_dc = (void *)(uintptr_t)done_cnt;
    void *p_ids = (void *)(uintptr_t)sel_ids;
    void *p_sw = (void *)(uintptr_t)sel_weights;
    void *args[] = { &p_w, &p_x, &p_ep, &n_in, &n_exp, &top_k, &route_scale, &p_rl, &p_dc, &p_ids, &p_sw };
    rq_hip_function_t fn = (router_is_bf16 != 0u) ? ctx->fn_moe_router_top8_bf16 : ctx->fn_moe_router_top8_f32;
    return g_api.module_launch(fn, n_exp, 1u, 1u, 64u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_moe_gate_up_situ(
    uint64_t ctx_handle,
    uint32_t dtype_id,
    uint64_t gu_weights,
    uint64_t gu_scales,
    uint64_t moe_in,
    uint64_t sel_ids,
    uint32_t n_in,
    uint32_t d_ff,
    uint32_t top_k,
    uint64_t exp_byte_stride,
    float beta,
    float lb,
    uint64_t hidden_out
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_w = (void *)(uintptr_t)gu_weights;
    void *p_sc = (void *)(uintptr_t)gu_scales;
    void *p_in = (void *)(uintptr_t)moe_in;
    void *p_ids = (void *)(uintptr_t)sel_ids;
    void *p_out = (void *)(uintptr_t)hidden_out;
    void *args[] = { &p_w, &p_sc, &p_in, &p_ids, &n_in, &d_ff, &top_k, &exp_byte_stride, &beta, &lb, &p_out };
    if (dtype_id == RQ_DTYPE_NVFP4) {
        return g_api.module_launch(ctx->fn_moe_gate_up_situ_nvfp4, 64u, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args, NULL);
    }
    if (dtype_id == RQ_DTYPE_Q8_0) {
        return g_api.module_launch(ctx->fn_moe_gate_up_situ_q8_0, 64u, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args, NULL);
    }
    return 1;
}

int32_t rq_hip_launch_moe_down_accum(
    uint64_t ctx_handle,
    uint32_t dtype_id,
    uint64_t down_weights,
    uint64_t down_scales,
    uint64_t hidden_in,
    uint64_t sel_ids,
    uint64_t sel_weights,
    uint32_t n_in,
    uint32_t n_out,
    uint32_t top_k,
    uint64_t exp_byte_stride,
    uint64_t conv_w,
    uint64_t conv_state,
    uint64_t residual,
    uint64_t out,
    uint64_t mix_blocks,
    uint32_t mix_n_blocks,
    uint64_t mix_cur,
    uint64_t mix_queries,
    uint32_t mix_n_queries,
    uint64_t mix_out0,
    uint64_t mix_out1,
    uint64_t mix_out2,
    uint64_t mix_copy_cur_dst,
    uint64_t mix_norm_w0,
    uint64_t mix_norm_w1,
    uint64_t mix_norm_w2,
    uint32_t mix_replicate_3,
    uint64_t mix_inv_rms_out,
    uint64_t bank_blocks,
    uint32_t bank_n_blocks,
    uint64_t bank_cur,
    uint64_t bank_queries,
    uint64_t bank_out,
    uint64_t bank_inv_rms_out,
    uint64_t mix_sync,
    float eps
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_w = (void *)(uintptr_t)down_weights;
    void *p_sc = (void *)(uintptr_t)down_scales;
    void *p_in = (void *)(uintptr_t)hidden_in;
    void *p_ids = (void *)(uintptr_t)sel_ids;
    void *p_sw = (void *)(uintptr_t)sel_weights;
    void *p_cw = (void *)(uintptr_t)conv_w;
    void *p_cs = (void *)(uintptr_t)conv_state;
    void *p_res = (void *)(uintptr_t)residual;
    void *p_out = (void *)(uintptr_t)out;
    void *p_mb = (void *)(uintptr_t)mix_blocks;
    void *p_mc = (void *)(uintptr_t)mix_cur;
    void *p_mq = (void *)(uintptr_t)mix_queries;
    void *p_mo0 = (void *)(uintptr_t)mix_out0;
    void *p_mo1 = (void *)(uintptr_t)mix_out1;
    void *p_mo2 = (void *)(uintptr_t)mix_out2;
    void *p_mcp = (void *)(uintptr_t)mix_copy_cur_dst;
    void *p_mn0 = (void *)(uintptr_t)mix_norm_w0;
    void *p_mn1 = (void *)(uintptr_t)mix_norm_w1;
    void *p_mn2 = (void *)(uintptr_t)mix_norm_w2;
    void *p_mi = (void *)(uintptr_t)mix_inv_rms_out;
    void *p_bb = (void *)(uintptr_t)bank_blocks;
    void *p_bc = (void *)(uintptr_t)bank_cur;
    void *p_bq = (void *)(uintptr_t)bank_queries;
    void *p_bo = (void *)(uintptr_t)bank_out;
    void *p_bi = (void *)(uintptr_t)bank_inv_rms_out;
    void *p_ms = (void *)(uintptr_t)mix_sync;
    void *args[] = {
        &p_w, &p_sc, &p_in, &p_ids, &p_sw, &n_in, &n_out, &top_k, &exp_byte_stride, &p_cw, &p_cs, &p_res, &p_out,
        &p_mb, &mix_n_blocks, &p_mc, &p_mq, &mix_n_queries, &p_mo0, &p_mo1, &p_mo2, &p_mcp,
        &p_mn0, &p_mn1, &p_mn2, &mix_replicate_3, &p_mi,
        &p_bb, &bank_n_blocks, &p_bc, &p_bq, &p_bo, &p_bi, &p_ms, &eps
    };
    if (dtype_id == RQ_DTYPE_NVFP4) {
        uint32_t gx = (n_out + 31u) / 32u;
        return g_api.module_launch(ctx->fn_moe_down_accum_nvfp4, gx, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args, NULL);
    }
    if (dtype_id == RQ_DTYPE_Q8_0) {
        uint32_t gx = (n_out + 7u) / 8u;
        return g_api.module_launch(ctx->fn_moe_down_accum_q8_0, gx, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args, NULL);
    }
    return 1;
}

int32_t rq_hip_launch_softcap_argmax(
    uint64_t ctx_handle,
    uint64_t logits,
    uint32_t n,
    float cap,
    uint64_t block_vals,
    uint64_t block_ids,
    uint64_t out_id
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    uint32_t n_blocks = 256u;
    void *p_l = (void *)(uintptr_t)logits;
    void *p_bv = (void *)(uintptr_t)block_vals;
    void *p_bi = (void *)(uintptr_t)block_ids;
    void *p_out = (void *)(uintptr_t)out_id;
    void *args1[] = { &p_l, &n, &cap, &p_bv, &p_bi };
    int32_t st = g_api.module_launch(ctx->fn_softcap_argmax_stage1, n_blocks, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args1, NULL);
    if (st != 0) {
        return st;
    }
    void *args2[] = { &p_bv, &p_bi, &n_blocks, &p_out };
    return g_api.module_launch(ctx->fn_argmax_stage2, 1u, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args2, NULL);
}

int32_t rq_hip_launch_embed_norm_q8_0_batch(
    uint64_t ctx_handle,
    uint64_t embd_w,
    uint64_t norm_w,
    uint64_t token_ids,
    uint32_t m_tokens,
    uint32_t d_model,
    float eps,
    uint64_t out
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_embd = (void *)(uintptr_t)embd_w;
    void *p_norm = (void *)(uintptr_t)norm_w;
    void *p_ids = (void *)(uintptr_t)token_ids;
    void *p_out = (void *)(uintptr_t)out;
    void *args[] = { &p_embd, &p_norm, &p_ids, &m_tokens, &d_model, &eps, &p_out };
    return g_api.module_launch(ctx->fn_embed_norm_q8_0_batch, m_tokens, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_rmsnorm_weighted_batch(
    uint64_t ctx_handle,
    uint64_t x0,
    uint64_t x1,
    uint64_t x2,
    uint64_t w0,
    uint64_t w1,
    uint64_t w2,
    uint32_t m_tokens,
    uint32_t n_streams,
    uint32_t n,
    float eps,
    uint64_t out0,
    uint64_t out1,
    uint64_t out2
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_x0 = (void *)(uintptr_t)x0;
    void *p_x1 = (void *)(uintptr_t)x1;
    void *p_x2 = (void *)(uintptr_t)x2;
    void *p_w0 = (void *)(uintptr_t)w0;
    void *p_w1 = (void *)(uintptr_t)w1;
    void *p_w2 = (void *)(uintptr_t)w2;
    void *p_o0 = (void *)(uintptr_t)out0;
    void *p_o1 = (void *)(uintptr_t)out1;
    void *p_o2 = (void *)(uintptr_t)out2;
    void *args[] = { &p_x0, &p_x1, &p_x2, &p_w0, &p_w1, &p_w2, &m_tokens, &n, &eps, &p_o0, &p_o1, &p_o2 };
    rq_hip_function_t fn = (m_tokens <= 8u) ? ctx->fn_rmsnorm_weighted_mb_f32 : ctx->fn_rmsnorm_weighted_batch;
    return g_api.module_launch(fn, m_tokens, n_streams, 1u, 192u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_attn_res_mix_batch(
    uint64_t ctx_handle,
    uint64_t blocks,
    uint32_t m_blocks,
    uint64_t cur,
    uint64_t queries,
    uint32_t n_queries,
    uint32_t m_tokens,
    uint32_t d_model,
    float eps,
    uint64_t out,
    uint64_t copy_cur_dst,
    uint64_t post_norm_w,
    uint32_t replicate_3,
    uint32_t only_last
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_b = (void *)(uintptr_t)blocks;
    void *p_c = (void *)(uintptr_t)cur;
    void *p_q = (void *)(uintptr_t)queries;
    void *p_o = (void *)(uintptr_t)out;
    void *p_cp = (void *)(uintptr_t)copy_cur_dst;
    void *p_nw = (void *)(uintptr_t)post_norm_w;
    void *p_null = NULL;
    uint32_t gx = (only_last == 1u) ? 1u : m_tokens;
    if (m_tokens <= 8u) {
        void *args_mb[] = {
            &p_b, &m_blocks, &p_c, &p_q, &n_queries, &m_tokens, &d_model, &eps,
            &p_o, &p_null, &p_null, &p_null, &p_cp, &p_nw, &p_null, &p_null, &replicate_3, &only_last
        };
        return g_api.module_launch(ctx->fn_attn_res_mix_mb_f32, gx, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args_mb, NULL);
    }
    void *args[] = {
        &p_b, &m_blocks, &p_c, &p_q, &n_queries, &m_tokens, &d_model, &eps,
        &p_o, &p_cp, &p_nw, &replicate_3, &only_last
    };
    return g_api.module_launch(ctx->fn_attn_res_mix_batch, gx, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_attn_res_mix_mb(
    uint64_t ctx_handle,
    uint64_t blocks,
    uint32_t m_blocks,
    uint64_t cur,
    uint64_t queries,
    uint32_t n_queries,
    uint32_t m_tokens,
    uint32_t d_model,
    float eps,
    uint64_t out,
    uint64_t out1,
    uint64_t out2,
    uint64_t out0_f16,
    uint64_t copy_cur_dst,
    uint64_t post_norm_w,
    uint64_t post_norm_w1,
    uint64_t post_norm_w2,
    uint32_t replicate_3,
    uint32_t only_last
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_b = (void *)(uintptr_t)blocks;
    void *p_c = (void *)(uintptr_t)cur;
    void *p_q = (void *)(uintptr_t)queries;
    void *p_o = (void *)(uintptr_t)out;
    void *p_o1 = (void *)(uintptr_t)out1;
    void *p_o2 = (void *)(uintptr_t)out2;
    void *p_of16 = (void *)(uintptr_t)out0_f16;
    void *p_cp = (void *)(uintptr_t)copy_cur_dst;
    void *p_nw = (void *)(uintptr_t)post_norm_w;
    void *p_nw1 = (void *)(uintptr_t)post_norm_w1;
    void *p_nw2 = (void *)(uintptr_t)post_norm_w2;
    void *args[] = {
        &p_b, &m_blocks, &p_c, &p_q, &n_queries, &m_tokens, &d_model, &eps,
        &p_o, &p_o1, &p_o2, &p_of16, &p_cp, &p_nw, &p_nw1, &p_nw2, &replicate_3, &only_last
    };
    uint32_t gx = (only_last == 1u) ? 1u : m_tokens;
    return g_api.module_launch(ctx->fn_attn_res_mix_mb_f32, gx, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_attn_res_mix_pair_mb(
    uint64_t ctx_handle,
    uint64_t blocks0,
    uint32_t m_blocks0,
    uint64_t cur0,
    uint64_t queries0,
    uint32_t n_queries0,
    uint64_t out0,
    uint64_t blocks1,
    uint32_t m_blocks1,
    uint64_t cur1,
    uint64_t queries1,
    uint32_t n_queries1,
    uint64_t out1,
    uint64_t copy_cur_dst1,
    uint32_t replicate_3_1,
    uint32_t m_tokens,
    uint32_t d_model,
    float eps
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_b0 = (void *)(uintptr_t)blocks0;
    void *p_c0 = (void *)(uintptr_t)cur0;
    void *p_q0 = (void *)(uintptr_t)queries0;
    void *p_o0 = (void *)(uintptr_t)out0;
    void *p_b1 = (void *)(uintptr_t)blocks1;
    void *p_c1 = (void *)(uintptr_t)cur1;
    void *p_q1 = (void *)(uintptr_t)queries1;
    void *p_o1 = (void *)(uintptr_t)out1;
    void *p_cp1 = (void *)(uintptr_t)copy_cur_dst1;
    void *args[] = {
        &p_b0, &m_blocks0, &p_c0, &p_q0, &n_queries0, &p_o0,
        &p_b1, &m_blocks1, &p_c1, &p_q1, &n_queries1, &p_o1, &p_cp1, &replicate_3_1,
        &m_tokens, &d_model, &eps
    };
    return g_api.module_launch(ctx->fn_attn_res_mix_pair_mb_f32, m_tokens, 2u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_loop_ctrl_batch(
    uint64_t ctx_handle,
    uint64_t cur,
    uint64_t msg,
    uint64_t wd0,
    uint64_t wd1,
    uint64_t wd2,
    uint64_t wg0,
    uint64_t wg1,
    uint64_t wg2,
    uint64_t wf0,
    uint64_t wf1,
    uint64_t wf2,
    uint64_t loop_h,
    uint64_t nw0,
    uint64_t nw1,
    uint64_t nw2,
    uint64_t out0,
    uint64_t out1,
    uint64_t out2,
    uint64_t out_f16,
    uint64_t norm_sync,
    uint32_t n_ctrls,
    uint32_t m_tokens,
    uint32_t d_model,
    uint32_t gate_rank,
    float eps,
    uint32_t is_bf16
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_cur = (void *)(uintptr_t)cur;
    void *p_msg = (void *)(uintptr_t)msg;
    void *p_wd0 = (void *)(uintptr_t)wd0;
    void *p_wd1 = (void *)(uintptr_t)wd1;
    void *p_wd2 = (void *)(uintptr_t)wd2;
    void *p_h = (void *)(uintptr_t)loop_h;
    void *p_wg0 = (void *)(uintptr_t)wg0;
    void *p_wg1 = (void *)(uintptr_t)wg1;
    void *p_wg2 = (void *)(uintptr_t)wg2;
    void *p_wf0 = (void *)(uintptr_t)wf0;
    void *p_wf1 = (void *)(uintptr_t)wf1;
    void *p_wf2 = (void *)(uintptr_t)wf2;
    if (m_tokens <= 8u) {
        void *args1[] = { &p_wd0, &p_wd1, &p_wd2, &p_cur, &p_msg, &m_tokens, &gate_rank, &d_model, &eps, &p_h };
        uint32_t gx1 = (gate_rank + 1u) / 2u;
        rq_hip_function_t fn1;
        if (is_bf16 != 0u) {
            fn1 = (m_tokens >= 2u && m_tokens <= 6u) ? ctx->fn_loop_ctrl_down_mb_bf16_m[m_tokens - 2u] : ctx->fn_loop_ctrl_down_mb_bf16;
        } else {
            fn1 = (m_tokens >= 2u && m_tokens <= 6u) ? ctx->fn_loop_ctrl_down_mb_m[m_tokens - 2u] : ctx->fn_loop_ctrl_down_mb;
        }
        int32_t st = g_api.module_launch(fn1, gx1, n_ctrls, 1u, 64u, 1u, 1u, 0u, ctx->stream, args1, NULL);
        if (st != 0) {
            return st;
        }
        void *p_nw0 = (void *)(uintptr_t)nw0;
        void *p_nw1 = (void *)(uintptr_t)nw1;
        void *p_nw2 = (void *)(uintptr_t)nw2;
        void *p_o0 = (void *)(uintptr_t)out0;
        void *p_o1 = (void *)(uintptr_t)out1;
        void *p_o2 = (void *)(uintptr_t)out2;
        void *p_of16 = (void *)(uintptr_t)out_f16;
        void *p_ns = (void *)(uintptr_t)norm_sync;
        void *args2[] = {
            &p_cur, &p_msg, &p_wg0, &p_wg1, &p_wg2, &p_wf0, &p_wf1, &p_wf2, &p_h,
            &p_nw0, &p_nw1, &p_nw2, &p_o0, &p_o1, &p_o2, &p_of16, &p_ns,
            &m_tokens, &gate_rank, &d_model, &eps
        };
        uint32_t gx2 = (norm_sync != 0ull && out0 != 0ull) ? 32u : ((d_model + 7u) / 8u);
        rq_hip_function_t fn2;
        if (is_bf16 != 0u) {
            fn2 = (m_tokens >= 2u && m_tokens <= 6u) ? ctx->fn_loop_ctrl_apply_mb_bf16_m[m_tokens - 2u] : ctx->fn_loop_ctrl_apply_mb_bf16;
        } else {
            fn2 = (m_tokens >= 2u && m_tokens <= 6u) ? ctx->fn_loop_ctrl_apply_mb_m[m_tokens - 2u] : ctx->fn_loop_ctrl_apply_mb;
        }
        return g_api.module_launch(fn2, gx2, n_ctrls, 1u, 128u, 1u, 1u, 0u, ctx->stream, args2, NULL);
    }
    void *args1[] = { &p_wd0, &p_wd1, &p_wd2, &p_cur, &p_msg, &m_tokens, &gate_rank, &d_model, &eps, &p_h };
    uint32_t gx1 = (is_bf16 != 0u) ? ((m_tokens + 31u) / 32u) : ((m_tokens + 63u) / 64u);
    uint32_t gy1 = (gate_rank + 63u) / 64u;
    rq_hip_function_t fn1 = (is_bf16 != 0u) ? ctx->fn_loop_ctrl_down_batch_bf16 : ctx->fn_loop_ctrl_down_batch;
    int32_t st = g_api.module_launch(fn1, gx1, gy1, n_ctrls, 128u, 1u, 1u, 0u, ctx->stream, args1, NULL);
    if (st != 0) {
        return st;
    }
    void *args2[] = { &p_cur, &p_msg, &p_wg0, &p_wg1, &p_wg2, &p_wf0, &p_wf1, &p_wf2, &p_h, &m_tokens, &gate_rank, &d_model };
    uint32_t gx2 = (m_tokens + 63u) / 64u;
    uint32_t gy2 = (d_model + 63u) / 64u;
    rq_hip_function_t fn2 = (is_bf16 != 0u) ? ctx->fn_loop_ctrl_apply_batch_bf16 : ctx->fn_loop_ctrl_apply_batch;
    return g_api.module_launch(fn2, gx2, gy2, n_ctrls, 128u, 1u, 1u, 0u, ctx->stream, args2, NULL);
}

int32_t rq_hip_launch_gemm_q8_0_qkvgr_batch(
    uint64_t ctx_handle,
    uint64_t wq,
    uint64_t wk,
    uint64_t wv,
    uint64_t wgate,
    uint64_t wrel,
    uint64_t xq,
    uint64_t xk,
    uint64_t xv,
    uint32_t m_tokens,
    uint32_t n_in,
    uint32_t q_dim,
    uint32_t kv_dim,
    uint32_t rel_dim,
    uint64_t out_q,
    uint64_t out_k,
    uint64_t out_v,
    uint64_t out_gate,
    uint64_t out_rel
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_wq = (void *)(uintptr_t)wq;
    void *p_wk = (void *)(uintptr_t)wk;
    void *p_wv = (void *)(uintptr_t)wv;
    void *p_wg = (void *)(uintptr_t)wgate;
    void *p_wr = (void *)(uintptr_t)wrel;
    void *p_xq = (void *)(uintptr_t)xq;
    void *p_xk = (void *)(uintptr_t)xk;
    void *p_xv = (void *)(uintptr_t)xv;
    void *p_oq = (void *)(uintptr_t)out_q;
    void *p_ok = (void *)(uintptr_t)out_k;
    void *p_ov = (void *)(uintptr_t)out_v;
    void *p_og = (void *)(uintptr_t)out_gate;
    void *p_or = (void *)(uintptr_t)out_rel;

    if (m_tokens > 64u) {
        void *args[] = {
            &p_wq, &p_wk, &p_wv, &p_wg, &p_wr,
            &p_xq, &p_xk, &p_xv,
            &m_tokens, &n_in, &q_dim, &kv_dim, &rel_dim,
            &p_oq, &p_ok, &p_ov, &p_og, &p_or
        };
        uint32_t total_n = 2u * q_dim + 2u * kv_dim + rel_dim;
        uint32_t gx = (m_tokens + 127u) / 128u;
        uint32_t gy = (total_n + 127u) / 128u;
        return g_api.module_launch(ctx->fn_gemm_q8_0_wmma_qkvgr_128, gx, gy, 1u, 512u, 1u, 1u, 0u, ctx->stream, args, NULL);
    }

    uint32_t gx = (m_tokens + 63u) / 64u;
    void *args_q[] = { &p_wq, &p_xq, &m_tokens, &q_dim, &n_in, &p_oq };
    int32_t st = g_api.module_launch(ctx->fn_gemm_q8_0_wmma, gx, (q_dim + 63u) / 64u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args_q, NULL);
    if (st != 0) { return st; }

    void *args_k[] = { &p_wk, &p_xk, &m_tokens, &kv_dim, &n_in, &p_ok };
    st = g_api.module_launch(ctx->fn_gemm_q8_0_wmma, gx, (kv_dim + 63u) / 64u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args_k, NULL);
    if (st != 0) { return st; }

    void *args_v[] = { &p_wv, &p_xv, &m_tokens, &kv_dim, &n_in, &p_ov };
    st = g_api.module_launch(ctx->fn_gemm_q8_0_wmma, gx, (kv_dim + 63u) / 64u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args_v, NULL);
    if (st != 0) { return st; }

    void *args_g[] = { &p_wg, &p_xq, &m_tokens, &q_dim, &n_in, &p_og };
    st = g_api.module_launch(ctx->fn_gemm_q8_0_wmma, gx, (q_dim + 63u) / 64u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args_g, NULL);
    if (st != 0) { return st; }

    void *args_r[] = { &p_wr, &p_xq, &m_tokens, &rel_dim, &n_in, &p_or };
    return g_api.module_launch(ctx->fn_gemm_q8_0_wmma, gx, (rel_dim + 63u) / 64u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args_r, NULL);
}

int32_t rq_hip_launch_gemm_batch(
    uint64_t ctx_handle,
    uint32_t dtype_id,
    uint64_t w,
    uint64_t x,
    uint32_t m_tokens,
    uint32_t n_out,
    uint32_t n_in,
    uint64_t out
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_w = (void *)(uintptr_t)w;
    void *p_x = (void *)(uintptr_t)x;
    void *p_out = (void *)(uintptr_t)out;
    void *args[] = { &p_w, &p_x, &m_tokens, &n_out, &n_in, &p_out };
    if (dtype_id == RQ_DTYPE_Q8_0) {
        if (m_tokens > 64u) {
            uint32_t gx = (m_tokens + 127u) / 128u;
            uint32_t gy = (n_out + 127u) / 128u;
            return g_api.module_launch(ctx->fn_gemm_q8_0_wmma_128, gx, gy, 1u, 512u, 1u, 1u, 0u, ctx->stream, args, NULL);
        }
        uint32_t gx = (m_tokens + 63u) / 64u;
        uint32_t gy = (n_out + 63u) / 64u;
        return g_api.module_launch(ctx->fn_gemm_q8_0_wmma, gx, gy, 1u, 128u, 1u, 1u, 0u, ctx->stream, args, NULL);
    }
    if (dtype_id == RQ_DTYPE_BF16) {
        uint32_t gx = (m_tokens + 15u) / 16u;
        uint32_t gy = (n_out + 31u) / 32u;
        return g_api.module_launch(ctx->fn_gemm_bf16_batch, gx, gy, 1u, 64u, 1u, 1u, 0u, ctx->stream, args, NULL);
    }
    if (dtype_id == RQ_DTYPE_F32) {
        uint32_t gx = (m_tokens + 31u) / 32u;
        uint32_t gy = (n_out + 31u) / 32u;
        return g_api.module_launch(ctx->fn_gemm_f32_batch, gx, gy, 1u, 128u, 1u, 1u, 0u, ctx->stream, args, NULL);
    }
    return 1;
}

int32_t rq_hip_launch_qk_conv_clip_vnorm_kv_store_batch(
    uint64_t ctx_handle,
    uint64_t q_cur,
    uint64_t k_raw,
    uint64_t v_raw,
    uint64_t r_cur,
    uint64_t k_conv_w,
    uint64_t v_conv_w,
    uint64_t k_conv_state,
    uint64_t v_conv_state,
    uint64_t k_conv_snap,
    uint64_t v_conv_snap,
    uint64_t snap_stride_floats,
    uint64_t k_dyn,
    uint64_t v_dyn,
    uint64_t q_clip,
    uint64_t rel_clip,
    uint64_t k_cache,
    uint64_t v_cache,
    uint64_t verify_params,
    uint32_t pos0,
    uint32_t full_pos0,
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
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_q = (void *)(uintptr_t)q_cur;
    void *p_kr = (void *)(uintptr_t)k_raw;
    void *p_vr = (void *)(uintptr_t)v_raw;
    void *p_r = (void *)(uintptr_t)r_cur;
    void *p_kcw = (void *)(uintptr_t)k_conv_w;
    void *p_vcw = (void *)(uintptr_t)v_conv_w;
    void *p_kcs = (void *)(uintptr_t)k_conv_state;
    void *p_vcs = (void *)(uintptr_t)v_conv_state;
    void *p_kd = (void *)(uintptr_t)k_dyn;
    void *p_vd = (void *)(uintptr_t)v_dyn;
    void *p_qc = (void *)(uintptr_t)q_clip;
    void *p_rc = (void *)(uintptr_t)rel_clip;
    void *p_kc = (void *)(uintptr_t)k_cache;
    void *p_vc = (void *)(uintptr_t)v_cache;
    void *p_vp = (void *)(uintptr_t)verify_params;
    void *args[] = {
        &p_q, &p_kr, &p_vr, &p_r,
        &p_kcw, &p_vcw, &p_kcs, &p_vcs, &p_kd, &p_vd,
        &p_qc, &p_rc, &p_kc, &p_vc, &p_vp,
        &pos0, &full_pos0, &m_tokens, &is_swa, &swa_cap, &kv_is_q8,
        &n_head, &n_head_kv, &head_dim, &d_rel,
        &qk_clip_thr, &rel_clip_thr, &eps, &log_scale_floor, &log_scale_alpha
    };
    uint32_t gx = 2u * n_head_kv + n_head;
    if (m_tokens <= 8u) {
        void *p_ksn = (void *)(uintptr_t)k_conv_snap;
        void *p_vsn = (void *)(uintptr_t)v_conv_snap;
        void *args_mb[] = {
            &p_q, &p_kr, &p_vr, &p_r,
            &p_kcw, &p_vcw, &p_kcs, &p_vcs, &p_ksn, &p_vsn, &snap_stride_floats,
            &p_kd, &p_vd, &p_qc, &p_rc, &p_kc, &p_vc, &p_vp,
            &pos0, &full_pos0, &m_tokens, &is_swa, &swa_cap, &kv_is_q8,
            &n_head, &n_head_kv, &head_dim, &d_rel,
            &qk_clip_thr, &rel_clip_thr, &eps, &log_scale_floor, &log_scale_alpha
        };
        return g_api.module_launch(ctx->fn_qk_conv_clip_vnorm_kv_store_mb, gx, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args_mb, NULL);
    }
    uint32_t gy = (m_tokens + 3u) / 4u;
    int32_t st = g_api.module_launch(ctx->fn_qk_conv_clip_vnorm_kv_store_batch, gx, gy, 1u, 128u, 1u, 1u, 0u, ctx->stream, args, NULL);
    if (st != 0) {
        return st;
    }
    uint32_t kv_dim = n_head_kv * head_dim;
    if (snap_stride_floats > 0ull && k_conv_snap != 0ull) {
        void *p_ksn = (void *)(uintptr_t)k_conv_snap;
        void *p_vsn = (void *)(uintptr_t)v_conv_snap;
        void *args_st[] = { &p_kr, &p_vr, &p_kcs, &p_vcs, &p_ksn, &p_vsn, &snap_stride_floats, &m_tokens, &kv_dim };
        return g_api.module_launch(ctx->fn_update_shortconv_state_batch_snap, (kv_dim + 63u) / 64u, 2u, 1u, 64u, 1u, 1u, 0u, ctx->stream, args_st, NULL);
    }
    void *args_st[] = { &p_kr, &p_vr, &p_kcs, &p_vcs, &m_tokens, &kv_dim };
    return g_api.module_launch(ctx->fn_update_shortconv_state_batch, (kv_dim + 63u) / 64u, 2u, 1u, 64u, 1u, 1u, 0u, ctx->stream, args_st, NULL);
}

int32_t rq_hip_launch_relbias_sink_attn_gate_batch(
    uint64_t ctx_handle,
    uint64_t q_cur,
    uint64_t r_cur,
    uint64_t sinks,
    uint64_t rel_bias,
    uint64_t k_cache,
    uint64_t v_cache,
    uint64_t gate_vec,
    uint64_t key_pos,
    uint64_t verify_params,
    uint32_t pos0,
    uint32_t full_pos0,
    uint32_t m_tokens,
    uint32_t is_swa,
    uint32_t sliding_window,
    uint32_t swa_cap,
    uint32_t kv_is_q8,
    uint32_t rel_extent,
    uint32_t n_head,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t d_rel,
    uint64_t split_m,
    uint64_t split_l,
    uint64_t split_o,
    uint64_t attn_sync,
    uint64_t attn_o
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_q = (void *)(uintptr_t)q_cur;
    void *p_r = (void *)(uintptr_t)r_cur;
    void *p_s = (void *)(uintptr_t)sinks;
    void *p_rb = (void *)(uintptr_t)rel_bias;
    void *p_kc = (void *)(uintptr_t)k_cache;
    void *p_vc = (void *)(uintptr_t)v_cache;
    void *p_g = (void *)(uintptr_t)gate_vec;
    void *p_kp = (void *)(uintptr_t)key_pos;
    void *p_vp = (void *)(uintptr_t)verify_params;
    void *p_sm = (void *)(uintptr_t)split_m;
    void *p_sl = (void *)(uintptr_t)split_l;
    void *p_so = (void *)(uintptr_t)split_o;
    void *p_as = (void *)(uintptr_t)attn_sync;
    void *p_o = (void *)(uintptr_t)attn_o;
    if (m_tokens <= 8u) {
        void *sargs[] = {
            &p_q, &p_r, &p_s, &p_rb, &p_kc, &p_vc, &p_g, &p_kp, &p_vp,
            &pos0, &full_pos0, &m_tokens, &is_swa, &sliding_window, &swa_cap, &rel_extent,
            &n_head, &n_head_kv, &head_dim, &d_rel, &p_sm, &p_sl, &p_so, &p_as, &p_o
        };
        uint32_t g_cnt = n_head / n_head_kv;
        uint32_t gz = (g_cnt * m_tokens + 15u) / 16u;
        uint32_t max_splits = (is_swa != 0u) ? 2u : 8u;
        rq_hip_function_t fn = (kv_is_q8 != 0u) ? ctx->fn_relbias_sink_attn_gate_mb_q8_0 : ctx->fn_relbias_sink_attn_gate_mb;
        int32_t st = g_api.module_launch(fn, n_head_kv, max_splits, gz, 128u, 1u, 1u, 0u, ctx->stream, sargs, NULL);
        if (st != 0 || attn_sync != 0ull) {
            return st;
        }
        void *cargs[] = {
            &p_s, &p_g, &p_vp, &pos0, &full_pos0, &m_tokens, &is_swa, &sliding_window, &max_splits,
            &n_head, &head_dim, &p_sm, &p_sl, &p_so, &p_o
        };
        return g_api.module_launch(ctx->fn_relbias_sink_attn_mb_combine, n_head, m_tokens, 1u, 128u, 1u, 1u, 0u, ctx->stream, cargs, NULL);
    }
    void *args[] = {
        &p_q, &p_r, &p_s, &p_rb, &p_kc, &p_vc, &p_g, &p_kp,
        &pos0, &full_pos0, &m_tokens, &is_swa, &sliding_window, &swa_cap, &rel_extent,
        &n_head, &n_head_kv, &head_dim, &d_rel, &p_o
    };
    if (n_head == 3u * n_head_kv) {
        uint32_t gy = (m_tokens + 31u) / 32u;
        rq_hip_function_t fn = (kv_is_q8 != 0u) ? ctx->fn_relbias_sink_attn_gate_batch_gqa3_q8_0 : ctx->fn_relbias_sink_attn_gate_batch_gqa3;
        return g_api.module_launch(fn, n_head_kv, gy, 1u, 192u, 1u, 1u, 0u, ctx->stream, args, NULL);
    }
    uint32_t gy = (m_tokens + 63u) / 64u;
    rq_hip_function_t fn = (kv_is_q8 != 0u) ? ctx->fn_relbias_sink_attn_gate_batch_q8_0 : ctx->fn_relbias_sink_attn_gate_batch;
    return g_api.module_launch(fn, n_head, gy, 1u, 128u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_shortconv_post_batch(
    uint64_t ctx_handle,
    uint64_t raw,
    uint32_t m_tokens,
    uint32_t d_model,
    uint64_t conv_w,
    uint64_t conv_state,
    uint64_t conv_snap,
    uint64_t snap_stride_floats,
    uint64_t inp_sa,
    uint64_t block_dst,
    uint64_t out
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_raw = (void *)(uintptr_t)raw;
    void *p_cw = (void *)(uintptr_t)conv_w;
    void *p_cs = (void *)(uintptr_t)conv_state;
    void *p_sa = (void *)(uintptr_t)inp_sa;
    void *p_bd = (void *)(uintptr_t)block_dst;
    void *p_o = (void *)(uintptr_t)out;
    void *args[] = { &p_raw, &m_tokens, &d_model, &p_cw, &p_cs, &p_sa, &p_bd, &p_o };
    uint32_t gx = (d_model + 63u) / 64u;
    uint32_t gy = (m_tokens + 31u) / 32u;
    int32_t st = g_api.module_launch(ctx->fn_shortconv_post_batch, gx, gy, 1u, 64u, 1u, 1u, 0u, ctx->stream, args, NULL);
    if (st != 0) {
        return st;
    }
    if (snap_stride_floats > 0ull && conv_snap != 0ull) {
        void *p_sn = (void *)(uintptr_t)conv_snap;
        void *args_st[] = { &p_raw, &p_raw, &p_cs, &p_cs, &p_sn, &p_sn, &snap_stride_floats, &m_tokens, &d_model };
        return g_api.module_launch(ctx->fn_update_shortconv_state_batch_snap, gx, 1u, 1u, 64u, 1u, 1u, 0u, ctx->stream, args_st, NULL);
    }
    void *args_st[] = { &p_raw, &p_raw, &p_cs, &p_cs, &m_tokens, &d_model };
    return g_api.module_launch(ctx->fn_update_shortconv_state_batch, gx, 1u, 1u, 64u, 1u, 1u, 0u, ctx->stream, args_st, NULL);
}

int32_t rq_hip_launch_moe_batch(
    uint64_t ctx_handle,
    uint32_t gu_dtype_id,
    uint32_t dn_dtype_id,
    uint64_t router_w,
    uint64_t exp_probs_b,
    uint64_t gu_weights,
    uint64_t gu_scales,
    uint64_t dn_weights,
    uint64_t dn_scales,
    uint64_t moe_in,
    uint64_t moe_in_f16,
    uint64_t router_logits,
    uint64_t sel_ids,
    uint64_t sel_weights,
    uint64_t sorted_tok,
    uint64_t sorted_slot,
    uint64_t sorted_wt,
    uint64_t tile_exp,
    uint64_t tile_start,
    uint64_t tile_len,
    uint64_t n_tiles_ptr,
    uint64_t moe_hidden,
    uint64_t down_slots,
    uint64_t conv_w,
    uint64_t conv_state,
    uint64_t conv_snap,
    uint64_t snap_stride_floats,
    uint64_t residual,
    uint64_t out,
    uint64_t tap_dst,
    uint64_t router_done,
    uint64_t moe_sync,
    uint32_t skip_f16_conv,
    uint32_t m_tokens,
    uint32_t d_model,
    uint32_t d_ff,
    uint32_t n_exp,
    uint32_t top_k,
    uint64_t gu_stride,
    uint64_t dn_stride,
    float route_scale,
    float beta,
    float lb,
    uint32_t router_is_bf16
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_rw = (void *)(uintptr_t)router_w;
    void *p_in = (void *)(uintptr_t)moe_in;
    void *p_rl = (void *)(uintptr_t)router_logits;
    void *p_ep = (void *)(uintptr_t)exp_probs_b;
    void *p_ids = (void *)(uintptr_t)sel_ids;
    void *p_sw = (void *)(uintptr_t)sel_weights;
    void *p_st = (void *)(uintptr_t)sorted_tok;
    void *p_ss = (void *)(uintptr_t)sorted_slot;
    void *p_swt = (void *)(uintptr_t)sorted_wt;
    void *p_te = (void *)(uintptr_t)tile_exp;
    void *p_ts = (void *)(uintptr_t)tile_start;
    void *p_tl = (void *)(uintptr_t)tile_len;
    void *p_nt = (void *)(uintptr_t)n_tiles_ptr;
    int32_t st;

    if (m_tokens <= 8u) {
        void *p_rd = (void *)(uintptr_t)router_done;
        void *args_rt_mb[] = {
            &p_rw, &p_in, &p_ep, &m_tokens, &n_exp, &d_model, &top_k, &route_scale,
            &p_rl, &p_rd, &p_st, &p_ss, &p_swt, &p_te, &p_ts, &p_tl, &p_nt
        };
        uint32_t gx_rt = (n_exp + 3u) / 4u;
        rq_hip_function_t fn_rt;
        if (router_is_bf16 != 0u) {
            fn_rt = (m_tokens >= 2u && m_tokens <= 6u) ? ctx->fn_moe_router_mb_bf16_m[m_tokens - 2u] : ctx->fn_moe_router_mb_bf16;
        } else {
            fn_rt = (m_tokens >= 2u && m_tokens <= 6u) ? ctx->fn_moe_router_mb_f32_m[m_tokens - 2u] : ctx->fn_moe_router_mb_f32;
        }
        st = g_api.module_launch(fn_rt, gx_rt, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args_rt_mb, NULL);
        if (st != 0) {
            return st;
        }
        if (router_done == 0ull) {
            void *args_sel[] = { &p_rl, &p_ep, &m_tokens, &n_exp, &top_k, &route_scale, &p_ids, &p_sw };
            uint32_t gx_sel = (m_tokens + 3u) / 4u;
            st = g_api.module_launch(ctx->fn_moe_select_top8_batch, gx_sel, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args_sel, NULL);
            if (st != 0) { return st; }
            uint32_t n_gu_chunks = (d_ff + 127u) / 128u;
            uint32_t n_dn_chunks = (d_model + 255u) / 256u;
            void *p_gw = (void *)(uintptr_t)(n_tiles_ptr + 16ull);
            void *p_dw = (void *)(uintptr_t)(n_tiles_ptr + 16ull + 16384ull);
            void *args_bkt[] = { &p_ids, &p_sw, &m_tokens, &n_exp, &top_k, &n_gu_chunks, &n_dn_chunks, &p_st, &p_ss, &p_swt, &p_te, &p_ts, &p_tl, &p_nt, &p_gw, &p_dw };
            st = g_api.module_launch(ctx->fn_moe_bucket_sort_tiles, 1u, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args_bkt, NULL);
            if (st != 0) { return st; }
        }
        uint32_t total_assign = m_tokens * top_k;
        uint32_t max_tiles = n_exp + (total_assign + 63u) / 64u;
        if (total_assign < max_tiles) {
            max_tiles = total_assign;
        }
        void *p_guw = (void *)(uintptr_t)gu_weights;
        void *p_gus = (void *)(uintptr_t)gu_scales;
        void *p_hid = (void *)(uintptr_t)moe_hidden;
        uint32_t gy_gu = (d_ff + 63u) / 64u;
        if (gu_dtype_id == RQ_DTYPE_NVFP4) {
            void *p_in16 = (void *)(uintptr_t)moe_in_f16;
            if (skip_f16_conv == 0u) {
                uint32_t n_conv = m_tokens * d_model;
                void *args_c[] = { &p_in, &p_in16, &n_conv };
                uint32_t gx_c = ((n_conv >> 2) + 255u) / 256u;
                st = g_api.module_launch(ctx->fn_f32_to_f16_vec, gx_c, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args_c, NULL);
                if (st != 0) { return st; }
            }
            void *args_gu_mb[] = { &p_guw, &p_gus, &p_in16, &p_st, &p_te, &p_ts, &p_tl, &p_nt, &d_model, &d_ff, &gu_stride, &beta, &lb, &p_hid };
            st = g_api.module_launch(ctx->fn_moe_gate_up_situ_mb_nvfp4, max_tiles, gy_gu, 1u, 128u, 1u, 1u, 0u, ctx->stream, args_gu_mb, NULL);
        } else if (gu_dtype_id == RQ_DTYPE_Q8_0) {
            void *args_gu_mb[] = { &p_guw, &p_gus, &p_in, &p_st, &p_te, &p_ts, &p_tl, &p_nt, &d_model, &d_ff, &gu_stride, &beta, &lb, &p_hid };
            st = g_api.module_launch(ctx->fn_moe_gate_up_situ_mb_q8_0, max_tiles, gy_gu, 1u, 128u, 1u, 1u, 0u, ctx->stream, args_gu_mb, NULL);
        } else {
            return 1;
        }
        if (st != 0) {
            return st;
        }

        void *p_dnw = (void *)(uintptr_t)dn_weights;
        void *p_dns = (void *)(uintptr_t)dn_scales;
        void *p_dsl = (void *)(uintptr_t)down_slots;
        void *p_cw = (void *)(uintptr_t)conv_w;
        void *p_cs = (void *)(uintptr_t)conv_state;
        void *p_sn = (void *)(uintptr_t)conv_snap;
        void *p_res = (void *)(uintptr_t)residual;
        void *p_out = (void *)(uintptr_t)out;
        void *p_td = (void *)(uintptr_t)tap_dst;
        void *p_ms = (void *)(uintptr_t)moe_sync;
        void *args_dn_mb[] = {
            &p_dnw, &p_dns, &p_hid, &p_ss, &p_swt, &p_te, &p_ts, &p_tl, &p_nt,
            &m_tokens, &d_ff, &d_model, &top_k, &dn_stride, &p_dsl,
            &p_cw, &p_cs, &p_sn, &snap_stride_floats, &p_res, &p_out, &p_td, &p_ms
        };
        uint32_t gy_dn = (d_model + 255u) / 256u;
        if (dn_dtype_id == RQ_DTYPE_NVFP4) {
            st = g_api.module_launch(ctx->fn_moe_down_mb_nvfp4, max_tiles, gy_dn, 1u, 128u, 1u, 1u, 0u, ctx->stream, args_dn_mb, NULL);
        } else if (dn_dtype_id == RQ_DTYPE_Q8_0) {
            st = g_api.module_launch(ctx->fn_moe_down_mb_q8_0, max_tiles, gy_dn, 1u, 128u, 1u, 1u, 0u, ctx->stream, args_dn_mb, NULL);
        } else {
            return 1;
        }
        if (st != 0 || moe_sync != 0ull) {
            return st;
        }
        uint32_t gx_red = (d_model + 63u) / 64u;
        void *args_red[] = { &p_dsl, &m_tokens, &d_model, &top_k, &p_cw, &p_cs, &p_sn, &snap_stride_floats, &p_res, &p_out };
        return g_api.module_launch(ctx->fn_moe_reduce_postconv_batch_snap, gx_red, 1u, 1u, 64u, 1u, 1u, 0u, ctx->stream, args_red, NULL);
    }

    void *args_rt[] = { &p_rw, &p_in, &m_tokens, &n_exp, &d_model, &p_rl };
    uint32_t gx_rt = (m_tokens + 31u) / 32u;
    uint32_t gy_rt = (n_exp + 31u) / 32u;
    rq_hip_function_t fn_rt = (router_is_bf16 != 0u) ? ctx->fn_gemm_bf16_w_f16_x_batch : ctx->fn_gemm_f32_batch;
    st = g_api.module_launch(fn_rt, gx_rt, gy_rt, 1u, 128u, 1u, 1u, 0u, ctx->stream, args_rt, NULL);
    if (st != 0) {
        return st;
    }

    void *args_sel[] = { &p_rl, &p_ep, &m_tokens, &n_exp, &top_k, &route_scale, &p_ids, &p_sw };
    uint32_t gx_sel = (m_tokens + 3u) / 4u;
    st = g_api.module_launch(ctx->fn_moe_select_top8_batch, gx_sel, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args_sel, NULL);
    if (st != 0) {
        return st;
    }

    uint32_t n_gu_chunks = (d_ff + 127u) / 128u;
    uint32_t n_dn_chunks = (d_model + 255u) / 256u;
    uint64_t gu_work_ptr = n_tiles_ptr + 16ull;
    uint64_t dn_work_ptr = gu_work_ptr + 16384ull;

    void *p_gw = (void *)(uintptr_t)gu_work_ptr;
    void *p_dw = (void *)(uintptr_t)dn_work_ptr;
    void *args_bkt[] = { &p_ids, &p_sw, &m_tokens, &n_exp, &top_k, &n_gu_chunks, &n_dn_chunks, &p_st, &p_ss, &p_swt, &p_te, &p_ts, &p_tl, &p_nt, &p_gw, &p_dw };
    st = g_api.module_launch(ctx->fn_moe_bucket_sort_tiles, 1u, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args_bkt, NULL);
    if (st != 0) {
        return st;
    }

    uint32_t total_assign = m_tokens * top_k;
    uint32_t max_tiles = n_exp + (total_assign + 63u) / 64u;
    if (total_assign < max_tiles) {
        max_tiles = total_assign;
    }

    void *p_dsl = (void *)(uintptr_t)down_slots;
    void *p_guw = (void *)(uintptr_t)gu_weights;
    void *p_gus = (void *)(uintptr_t)gu_scales;
    void *p_hid = (void *)(uintptr_t)moe_hidden;
    void *args_gu[] = { &p_guw, &p_gus, &p_in, &p_st, &p_te, &p_ts, &p_tl, &p_nt, &p_gw, &d_model, &d_ff, &gu_stride, &beta, &lb, &p_hid };
    uint32_t gx_gu_tot = max_tiles * n_gu_chunks;
    if (gu_dtype_id == RQ_DTYPE_NVFP4) {
        st = g_api.module_launch(ctx->fn_moe_gate_up_situ_batch_nvfp4, gx_gu_tot, 1u, 1u, 512u, 1u, 1u, 0u, ctx->stream, args_gu, NULL);
    } else if (gu_dtype_id == RQ_DTYPE_Q8_0) {
        st = g_api.module_launch(ctx->fn_moe_gate_up_situ_batch_q8_0, gx_gu_tot, 1u, 1u, 512u, 1u, 1u, 0u, ctx->stream, args_gu, NULL);
    } else {
        return 1;
    }
    if (st != 0) {
        return st;
    }

    void *p_dnw = (void *)(uintptr_t)dn_weights;
    void *p_dns = (void *)(uintptr_t)dn_scales;
    void *args_dn[] = { &p_dnw, &p_dns, &p_hid, &p_ss, &p_swt, &p_te, &p_ts, &p_tl, &p_nt, &p_dw, &d_ff, &d_model, &dn_stride, &p_dsl };
    uint32_t gx_dn_tot = max_tiles * n_dn_chunks;
    if (dn_dtype_id == RQ_DTYPE_NVFP4) {
        st = g_api.module_launch(ctx->fn_moe_down_batch_nvfp4, gx_dn_tot, 1u, 1u, 512u, 1u, 1u, 0u, ctx->stream, args_dn, NULL);
    } else if (dn_dtype_id == RQ_DTYPE_Q8_0) {
        st = g_api.module_launch(ctx->fn_moe_down_batch_q8_0, gx_dn_tot, 1u, 1u, 512u, 1u, 1u, 0u, ctx->stream, args_dn, NULL);
    } else {
        return 1;
    }
    if (st != 0) {
        return st;
    }

    void *p_cw = (void *)(uintptr_t)conv_w;
    void *p_cs = (void *)(uintptr_t)conv_state;
    void *p_res = (void *)(uintptr_t)residual;
    void *p_out = (void *)(uintptr_t)out;
    uint32_t gx_red = (d_model + 63u) / 64u;
    if (snap_stride_floats > 0ull && conv_snap != 0ull) {
        void *p_sn = (void *)(uintptr_t)conv_snap;
        void *args_red[] = { &p_dsl, &m_tokens, &d_model, &top_k, &p_cw, &p_cs, &p_sn, &snap_stride_floats, &p_res, &p_out };
        return g_api.module_launch(ctx->fn_moe_reduce_postconv_batch_snap, gx_red, 1u, 1u, 64u, 1u, 1u, 0u, ctx->stream, args_red, NULL);
    }
    uint32_t gy_red = (m_tokens + 31u) / 32u;
    uint32_t upd_state = (gy_red == 1u) ? 1u : 0u;
    void *args_red[] = { &p_dsl, &m_tokens, &d_model, &top_k, &p_cw, &p_cs, &p_res, &upd_state, &p_out };
    st = g_api.module_launch(ctx->fn_moe_reduce_postconv_batch, gx_red, gy_red, 1u, 64u, 1u, 1u, 0u, ctx->stream, args_red, NULL);
    if (st != 0 || gy_red == 1u) {
        return st;
    }
    void *args_upd[] = { &p_dsl, &m_tokens, &d_model, &top_k, &p_cs };
    return g_api.module_launch(ctx->fn_moe_update_shortconv_state_batch, gx_red, 1u, 1u, 64u, 1u, 1u, 0u, ctx->stream, args_upd, NULL);
}


int32_t rq_hip_launch_gemm_q8_0_qkvgr_bf16_mb(
    uint64_t ctx_handle,
    uint64_t wq,
    uint64_t wk,
    uint64_t wv,
    uint64_t wgate,
    uint64_t wrel,
    uint64_t wsink,
    uint64_t wk_dyn,
    uint64_t wv_dyn,
    uint64_t xq,
    uint64_t xk,
    uint64_t xv,
    uint32_t m_tokens,
    uint32_t n_in,
    uint32_t q_dim,
    uint32_t kv_dim,
    uint32_t rel_dim,
    uint32_t n_head,
    uint32_t dyn_len,
    uint64_t out_q,
    uint64_t out_k,
    uint64_t out_v,
    uint64_t out_gate,
    uint64_t out_rel,
    uint64_t out_sink,
    uint64_t out_k_dyn,
    uint64_t out_v_dyn
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_wq = (void *)(uintptr_t)wq;
    void *p_wk = (void *)(uintptr_t)wk;
    void *p_wv = (void *)(uintptr_t)wv;
    void *p_wg = (void *)(uintptr_t)wgate;
    void *p_wr = (void *)(uintptr_t)wrel;
    void *p_ws = (void *)(uintptr_t)wsink;
    void *p_wkd = (void *)(uintptr_t)wk_dyn;
    void *p_wvd = (void *)(uintptr_t)wv_dyn;
    void *p_xq = (void *)(uintptr_t)xq;
    void *p_xk = (void *)(uintptr_t)xk;
    void *p_xv = (void *)(uintptr_t)xv;
    void *p_oq = (void *)(uintptr_t)out_q;
    void *p_ok = (void *)(uintptr_t)out_k;
    void *p_ov = (void *)(uintptr_t)out_v;
    void *p_og = (void *)(uintptr_t)out_gate;
    void *p_or = (void *)(uintptr_t)out_rel;
    void *p_os = (void *)(uintptr_t)out_sink;
    void *p_okd = (void *)(uintptr_t)out_k_dyn;
    void *p_ovd = (void *)(uintptr_t)out_v_dyn;
    void *args[] = {
        &p_wq, &p_wk, &p_wv, &p_wg, &p_wr, &p_ws, &p_wkd, &p_wvd,
        &p_xq, &p_xk, &p_xv,
        &m_tokens, &n_in, &q_dim, &kv_dim, &rel_dim, &n_head, &dyn_len,
        &p_oq, &p_ok, &p_ov, &p_og, &p_or, &p_os, &p_okd, &p_ovd
    };
    rq_hip_function_t fn = (m_tokens >= 2u && m_tokens <= 6u) ? ctx->fn_gemm_q8_0_qkvgr_bf16_mb_m[m_tokens - 2u] : ctx->fn_gemm_q8_0_qkvgr_bf16_mb;
    return g_api.module_launch(fn, 64u, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_gemm_q8_0_postconv_mb(
    uint64_t ctx_handle,
    uint64_t w,
    uint64_t x,
    uint32_t m_tokens,
    uint32_t n_in,
    uint32_t n_out,
    uint64_t conv_w,
    uint64_t conv_state,
    uint64_t conv_snap,
    uint64_t snap_stride_floats,
    uint64_t inp_sa,
    uint64_t block_dst,
    uint64_t block_dup_stride_floats,
    uint32_t block_dup_count,
    uint64_t out
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_w = (void *)(uintptr_t)w;
    void *p_x = (void *)(uintptr_t)x;
    void *p_cw = (void *)(uintptr_t)conv_w;
    void *p_cs = (void *)(uintptr_t)conv_state;
    void *p_sn = (void *)(uintptr_t)conv_snap;
    void *p_sa = (void *)(uintptr_t)inp_sa;
    void *p_bd = (void *)(uintptr_t)block_dst;
    void *p_o = (void *)(uintptr_t)out;
    void *args[] = {
        &p_w, &p_x, &m_tokens, &n_in, &n_out, &p_cw, &p_cs, &p_sn, &snap_stride_floats,
        &p_sa, &p_bd, &block_dup_stride_floats, &block_dup_count, &p_o
    };
    rq_hip_function_t fn = (m_tokens >= 2u && m_tokens <= 6u) ? ctx->fn_gemm_q8_0_postconv_mb_m[m_tokens - 2u] : ctx->fn_gemm_q8_0_postconv_mb;
    return g_api.module_launch(fn, 72u, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_gemm_q8_0_mb_f32(
    uint64_t ctx_handle,
    uint64_t w,
    uint64_t x,
    uint32_t m_tokens,
    uint32_t n_in,
    uint32_t n_out,
    float softcap,
    uint64_t out
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_w = (void *)(uintptr_t)w;
    void *p_x = (void *)(uintptr_t)x;
    void *p_o = (void *)(uintptr_t)out;
    void *args[] = { &p_w, &p_x, &m_tokens, &n_in, &n_out, &softcap, &p_o };
    rq_hip_function_t fn = (m_tokens >= 2u && m_tokens <= 6u) ? ctx->fn_gemm_q8_0_mb_f32_m[m_tokens - 2u] : ctx->fn_gemm_q8_0_mb_f32;
    uint32_t rows_per_blk = (m_tokens >= 2u && m_tokens <= 6u) ? 8u : 4u;
    uint32_t gx = (n_out + rows_per_blk - 1u) / rows_per_blk;
    if (gx > 128u) {
        gx = 128u;
    }
    return g_api.module_launch(fn, gx, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_gemm_q8_0_argmax_mb(
    uint64_t ctx_handle,
    uint64_t w,
    uint64_t x,
    uint32_t m_tokens,
    uint32_t n_in,
    uint32_t n_out,
    uint64_t block_vals,
    uint64_t block_ids,
    uint64_t out_ids
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    uint32_t n_blocks = 64u;
    void *p_w = (void *)(uintptr_t)w;
    void *p_x = (void *)(uintptr_t)x;
    void *p_bv = (void *)(uintptr_t)block_vals;
    void *p_bi = (void *)(uintptr_t)block_ids;
    void *p_out = (void *)(uintptr_t)out_ids;
    void *args1[] = { &p_w, &p_x, &m_tokens, &n_in, &n_out, &p_bv, &p_bi };
    rq_hip_function_t fn1 = (m_tokens >= 2u && m_tokens <= 6u) ? ctx->fn_gemm_q8_0_argmax_mb_stage1_m[m_tokens - 2u] : ctx->fn_gemm_q8_0_argmax_mb_stage1;
    int32_t st = g_api.module_launch(fn1, n_blocks, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args1, NULL);
    if (st != 0) {
        return st;
    }
    void *args2[] = { &p_bv, &p_bi, &n_blocks, &p_out };
    return g_api.module_launch(ctx->fn_argmax_mb_stage2, m_tokens, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args2, NULL);
}

int32_t rq_hip_launch_quantize_bf16_to_q8_0(
    uint64_t ctx_handle,
    uint64_t src,
    uint64_t dst,
    uint32_t n_rows,
    uint32_t n_in
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_s = (void *)(uintptr_t)src;
    void *p_d = (void *)(uintptr_t)dst;
    void *args[] = { &p_s, &p_d, &n_rows, &n_in };
    uint64_t total_blocks = (uint64_t)n_rows * (n_in >> 5);
    uint32_t gx = (uint32_t)((total_blocks + 3ull) / 4ull);
    return g_api.module_launch(ctx->fn_quantize_bf16_to_q8_0, gx, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_dspark_ctx_mix_norm(
    uint64_t ctx_handle,
    uint64_t taps_buf,
    uint32_t tap_stride_tokens,
    uint32_t tap_ring_offset,
    uint32_t tap_ring_cap,
    uint64_t mix_w,
    uint64_t norm_w,
    uint32_t pos0,
    uint32_t m_tokens,
    uint32_t d_model,
    float eps,
    uint64_t out_f32,
    uint64_t out_f16,
    uint32_t out_ring_cap
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_tb = (void *)(uintptr_t)taps_buf;
    void *p_mw = (void *)(uintptr_t)mix_w;
    void *p_nw = (void *)(uintptr_t)norm_w;
    void *p_o32 = (void *)(uintptr_t)out_f32;
    void *p_o16 = (void *)(uintptr_t)out_f16;
    void *args[] = {
        &p_tb, &tap_stride_tokens, &tap_ring_offset, &tap_ring_cap,
        &p_mw, &p_nw, &pos0, &m_tokens, &d_model, &eps, &p_o32, &p_o16, &out_ring_cap
    };
    return g_api.module_launch(ctx->fn_dspark_ctx_mix_norm, m_tokens, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_dspark_qk_norm_rope_kv_store(
    uint64_t ctx_handle,
    uint64_t q_cur,
    uint64_t k_cur,
    uint64_t v_cur,
    uint64_t q_norm_w,
    uint64_t k_norm_w,
    uint64_t k_cache,
    uint64_t v_cache,
    uint64_t draft_params,
    uint32_t pos0,
    uint32_t full_pos0,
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
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_q = (void *)(uintptr_t)q_cur;
    void *p_k = (void *)(uintptr_t)k_cur;
    void *p_v = (void *)(uintptr_t)v_cur;
    void *p_qn = (void *)(uintptr_t)q_norm_w;
    void *p_kn = (void *)(uintptr_t)k_norm_w;
    void *p_kc = (void *)(uintptr_t)k_cache;
    void *p_vc = (void *)(uintptr_t)v_cache;
    void *p_dp = (void *)(uintptr_t)draft_params;
    void *args[] = {
        &p_q, &p_k, &p_v, &p_qn, &p_kn, &p_kc, &p_vc, &p_dp,
        &pos0, &full_pos0, &m_tokens, &is_swa, &swa_cap, &n_head, &n_head_kv, &head_dim,
        &eps, &freq_base, &store_to_kv
    };
    uint32_t gx = ((q_cur != 0ull) ? n_head : 0u) + n_head_kv;
    return g_api.module_launch(ctx->fn_dspark_qk_norm_rope_kv_store, gx, m_tokens, 1u, 128u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_dspark_embed_block(
    uint64_t ctx_handle,
    uint64_t target_embd_q8,
    uint64_t tok_norm_w,
    uint64_t mask_embd,
    uint64_t draft_params,
    uint32_t anchor_id,
    uint32_t m_blk,
    uint32_t d_model,
    float eps,
    uint64_t out
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_te = (void *)(uintptr_t)target_embd_q8;
    void *p_tn = (void *)(uintptr_t)tok_norm_w;
    void *p_me = (void *)(uintptr_t)mask_embd;
    void *p_dp = (void *)(uintptr_t)draft_params;
    void *p_o = (void *)(uintptr_t)out;
    void *args[] = { &p_te, &p_tn, &p_me, &p_dp, &anchor_id, &m_blk, &d_model, &eps, &p_o };
    return g_api.module_launch(ctx->fn_dspark_embed_block, m_blk, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_dspark_block_attn(
    uint64_t ctx_handle,
    uint64_t q_blk,
    uint64_t k_blk,
    uint64_t v_blk,
    uint64_t k_cache,
    uint64_t v_cache,
    uint64_t draft_params,
    uint32_t pos0,
    uint32_t full_pos0,
    uint32_t m_blk,
    uint32_t is_swa,
    uint32_t sliding_window,
    uint32_t swa_cap,
    uint32_t n_head,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint64_t split_m,
    uint64_t split_l,
    uint64_t split_o,
    uint64_t attn_o
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_q = (void *)(uintptr_t)q_blk;
    void *p_k = (void *)(uintptr_t)k_blk;
    void *p_v = (void *)(uintptr_t)v_blk;
    void *p_kc = (void *)(uintptr_t)k_cache;
    void *p_vc = (void *)(uintptr_t)v_cache;
    void *p_dp = (void *)(uintptr_t)draft_params;
    void *p_sm = (void *)(uintptr_t)split_m;
    void *p_sl = (void *)(uintptr_t)split_l;
    void *p_so = (void *)(uintptr_t)split_o;
    void *p_o = (void *)(uintptr_t)attn_o;
    void *sargs[] = {
        &p_q, &p_k, &p_v, &p_kc, &p_vc, &p_dp,
        &pos0, &full_pos0, &m_blk, &is_swa, &sliding_window, &swa_cap,
        &n_head, &n_head_kv, &head_dim, &p_sm, &p_sl, &p_so, &p_o
    };
    uint32_t g_cnt = n_head / n_head_kv;
    uint32_t gz = (g_cnt * m_blk + 15u) / 16u;
    uint32_t max_splits = (is_swa != 0u) ? 2u : 8u;
    int32_t st = g_api.module_launch(ctx->fn_dspark_block_attn, n_head_kv, max_splits, gz, 128u, 1u, 1u, 0u, ctx->stream, sargs, NULL);
    if (st != 0) {
        return st;
    }
    void *cargs[] = {
        &p_dp, &pos0, &full_pos0, &m_blk, &is_swa, &sliding_window, &max_splits,
        &n_head, &head_dim, &p_sm, &p_sl, &p_so, &p_o
    };
    return g_api.module_launch(ctx->fn_dspark_block_attn_combine, n_head, m_blk, 1u, 128u, 1u, 1u, 0u, ctx->stream, cargs, NULL);
}

int32_t rq_hip_launch_dspark_add_residual_rmsnorm(
    uint64_t ctx_handle,
    uint64_t x,
    uint64_t delta,
    uint64_t norm_w,
    uint32_t m_blk,
    uint32_t d_model,
    float eps,
    uint64_t norm_out
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_x = (void *)(uintptr_t)x;
    void *p_d = (void *)(uintptr_t)delta;
    void *p_nw = (void *)(uintptr_t)norm_w;
    void *p_o = (void *)(uintptr_t)norm_out;
    void *args[] = { &p_x, &p_d, &p_nw, &m_blk, &d_model, &eps, &p_o };
    return g_api.module_launch(ctx->fn_dspark_add_residual_rmsnorm, m_blk, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_dspark_swiglu_mul(
    uint64_t ctx_handle,
    uint64_t gate,
    uint64_t up,
    uint32_t n,
    uint64_t out
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_g = (void *)(uintptr_t)gate;
    void *p_u = (void *)(uintptr_t)up;
    void *p_o = (void *)(uintptr_t)out;
    void *args[] = { &p_g, &p_u, &n, &p_o };
    uint32_t gx = (n + 255u) / 256u;
    return g_api.module_launch(ctx->fn_dspark_swiglu_mul, gx, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_dspark_qkv_mb_q8_0(
    uint64_t ctx_handle,
    uint64_t wq,
    uint64_t wk,
    uint64_t wv,
    uint64_t x,
    uint32_t m_tokens,
    uint32_t n_in,
    uint32_t q_dim,
    uint32_t kv_dim,
    uint64_t out_q,
    uint64_t out_k,
    uint64_t out_v
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    if (m_tokens >= 2u && m_tokens <= 6u) {
        void *p_wq = (void *)(uintptr_t)wq;
        void *p_wk = (void *)(uintptr_t)wk;
        void *p_wv = (void *)(uintptr_t)wv;
        void *p_x = (void *)(uintptr_t)x;
        void *p_oq = (void *)(uintptr_t)out_q;
        void *p_ok = (void *)(uintptr_t)out_k;
        void *p_ov = (void *)(uintptr_t)out_v;
        void *args[] = { &p_wq, &p_wk, &p_wv, &p_x, &m_tokens, &n_in, &q_dim, &kv_dim, &p_oq, &p_ok, &p_ov };
        uint32_t total = q_dim + 2u * kv_dim;
        uint32_t div = (m_tokens <= 4u) ? 8u : 4u;
        uint32_t gx = (total + div - 1u) / div;
        if (gx > 256u) { gx = 256u; }
        return g_api.module_launch(ctx->fn_dspark_qkv_mb_q8_0_m[m_tokens - 2u], gx, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args, NULL);
    }
    int32_t st = rq_hip_launch_gemm_q8_0_mb_f32(ctx_handle, wq, x, m_tokens, n_in, q_dim, 0.0f, out_q);
    if (st != 0) { return st; }
    st = rq_hip_launch_gemm_q8_0_mb_f32(ctx_handle, wk, x, m_tokens, n_in, kv_dim, 0.0f, out_k);
    if (st != 0) { return st; }
    return rq_hip_launch_gemm_q8_0_mb_f32(ctx_handle, wv, x, m_tokens, n_in, kv_dim, 0.0f, out_v);
}

int32_t rq_hip_launch_dspark_ffn_gate_up_swiglu_mb_q8_0(
    uint64_t ctx_handle,
    uint64_t w_gate,
    uint64_t w_up,
    uint64_t x,
    uint32_t m_tokens,
    uint32_t n_in,
    uint32_t d_ff,
    uint64_t out_act,
    uint64_t tmp_gate,
    uint64_t tmp_up
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    if (m_tokens >= 2u && m_tokens <= 6u) {
        void *p_wg = (void *)(uintptr_t)w_gate;
        void *p_wu = (void *)(uintptr_t)w_up;
        void *p_x = (void *)(uintptr_t)x;
        void *p_oa = (void *)(uintptr_t)out_act;
        void *args[] = { &p_wg, &p_wu, &p_x, &m_tokens, &n_in, &d_ff, &p_oa };
        uint32_t gx = (d_ff + 3u) / 4u;
        if (gx > 256u) { gx = 256u; }
        return g_api.module_launch(ctx->fn_dspark_ffn_gate_up_swiglu_mb_q8_0_m[m_tokens - 2u], gx, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args, NULL);
    }
    int32_t st = rq_hip_launch_gemm_q8_0_mb_f32(ctx_handle, w_gate, x, m_tokens, n_in, d_ff, 0.0f, tmp_gate);
    if (st != 0) { return st; }
    st = rq_hip_launch_gemm_q8_0_mb_f32(ctx_handle, w_up, x, m_tokens, n_in, d_ff, 0.0f, tmp_up);
    if (st != 0) { return st; }
    return rq_hip_launch_dspark_swiglu_mul(ctx_handle, tmp_gate, tmp_up, m_tokens * d_ff, out_act);
}

int32_t rq_hip_launch_dspark_markov_rnn_step(
    uint64_t ctx_handle,
    uint64_t markov_w1_bf16,
    uint64_t joint_w_bf16,
    uint64_t joint_b,
    uint64_t hidden_i,
    uint64_t f_rnn,
    uint64_t draft_params,
    uint64_t prev_tok_ptr,
    uint64_t state_in,
    uint64_t state_out,
    uint64_t markov_out,
    uint32_t d_model,
    uint32_t rank
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_w1 = (void *)(uintptr_t)markov_w1_bf16;
    void *p_jw = (void *)(uintptr_t)joint_w_bf16;
    void *p_jb = (void *)(uintptr_t)joint_b;
    void *p_hi = (void *)(uintptr_t)hidden_i;
    void *p_fr = (void *)(uintptr_t)f_rnn;
    void *p_dp = (void *)(uintptr_t)draft_params;
    void *p_pt = (void *)(uintptr_t)prev_tok_ptr;
    void *p_si = (void *)(uintptr_t)state_in;
    void *p_so = (void *)(uintptr_t)state_out;
    void *p_mo = (void *)(uintptr_t)markov_out;
    void *args[] = { &p_w1, &p_jw, &p_jb, &p_hi, &p_fr, &p_dp, &p_pt, &p_si, &p_so, &p_mo, &d_model, &rank };
    uint32_t gx = (rank + 3u) / 4u;
    return g_api.module_launch(ctx->fn_dspark_markov_rnn_step, gx, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_dspark_markov_argmax_q8_0(
    uint64_t ctx_handle,
    uint64_t w2_q8,
    uint64_t w2_bias,
    uint64_t base_logits,
    uint64_t markov,
    uint32_t rank,
    uint32_t n_vocab,
    uint64_t block_vals,
    uint64_t block_ids,
    uint64_t out_slot,
    uint64_t prev_tok_ptr
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    uint32_t n_blocks = 64u;
    void *p_w2 = (void *)(uintptr_t)w2_q8;
    void *p_wb = (void *)(uintptr_t)w2_bias;
    void *p_bl = (void *)(uintptr_t)base_logits;
    void *p_mk = (void *)(uintptr_t)markov;
    void *p_bv = (void *)(uintptr_t)block_vals;
    void *p_bi = (void *)(uintptr_t)block_ids;
    void *p_os = (void *)(uintptr_t)out_slot;
    void *p_pt = (void *)(uintptr_t)prev_tok_ptr;
    void *args1[] = { &p_w2, &p_wb, &p_bl, &p_mk, &rank, &n_vocab, &p_bv, &p_bi };
    int32_t st = g_api.module_launch(ctx->fn_dspark_markov_bias_argmax_q8_0_stage1, n_blocks, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args1, NULL);
    if (st != 0) {
        return st;
    }
    void *args2[] = { &p_bv, &p_bi, &n_blocks, &p_os, &p_pt };
    return g_api.module_launch(ctx->fn_dspark_argmax_stage2_store, 1u, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args2, NULL);
}

int32_t rq_hip_launch_dspark_markov_sample_top64_q8_0(
    uint64_t ctx_handle,
    uint64_t w2_q8,
    uint64_t w2_bias,
    uint64_t base_logits,
    uint64_t markov,
    uint32_t rank,
    uint32_t n_vocab,
    float softcap,
    uint64_t draft_params,
    uint32_t step_idx,
    float inv_temp,
    float uniform_u,
    uint64_t logits_buf,
    uint64_t part_vals,
    uint64_t part_ids,
    uint64_t out_tok,
    uint64_t prev_tok_ptr,
    uint64_t out_cand_ids,
    uint64_t out_cand_probs
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_w2 = (void *)(uintptr_t)w2_q8;
    void *p_wb = (void *)(uintptr_t)w2_bias;
    void *p_bl = (void *)(uintptr_t)base_logits;
    void *p_mk = (void *)(uintptr_t)markov;
    void *p_lb = (void *)(uintptr_t)logits_buf;
    void *args1[] = { &p_w2, &p_wb, &p_bl, &p_mk, &rank, &n_vocab, &softcap, &p_lb };
    int32_t st = g_api.module_launch(ctx->fn_dspark_markov_bias_logits_q8_0, 64u, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args1, NULL);
    if (st != 0) {
        return st;
    }
    uint32_t n_parts = 64u;
    void *p_pv = (void *)(uintptr_t)part_vals;
    void *p_pi = (void *)(uintptr_t)part_ids;
    void *args2[] = { &p_lb, &n_vocab, &p_pv, &p_pi };
    st = g_api.module_launch(ctx->fn_dspark_top64_stage1, n_parts, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args2, NULL);
    if (st != 0) {
        return st;
    }
    uint32_t total_cands = n_parts * 64u;
    void *p_dp = (void *)(uintptr_t)draft_params;
    void *p_ot = (void *)(uintptr_t)out_tok;
    void *p_pt = (void *)(uintptr_t)prev_tok_ptr;
    void *p_ci = (void *)(uintptr_t)out_cand_ids;
    void *p_cp = (void *)(uintptr_t)out_cand_probs;
    void *args3[] = { &p_pv, &p_pi, &total_cands, &p_dp, &step_idx, &inv_temp, &uniform_u, &p_ot, &p_pt, &p_ci, &p_cp };
    return g_api.module_launch(ctx->fn_dspark_top64_sample_stage2, 1u, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args3, NULL);
}

int32_t rq_hip_launch_quantize_q8_0_to_nvfp4(
    uint64_t ctx_handle,
    uint64_t src_q8,
    uint64_t dst_nvfp4,
    uint64_t row_scales,
    uint32_t n_rows,
    uint32_t n_in
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_s = (void *)(uintptr_t)src_q8;
    void *p_d = (void *)(uintptr_t)dst_nvfp4;
    void *p_sc = (void *)(uintptr_t)row_scales;
    void *args[] = { &p_s, &p_d, &p_sc, &n_rows, &n_in };
    uint32_t gx = (n_rows + 3u) / 4u;
    return g_api.module_launch(ctx->fn_quantize_q8_0_to_nvfp4, gx, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_quantize_bf16_to_nvfp4(
    uint64_t ctx_handle,
    uint64_t src_bf16,
    uint64_t dst_nvfp4,
    uint64_t row_scales,
    uint32_t n_rows,
    uint32_t n_in
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_s = (void *)(uintptr_t)src_bf16;
    void *p_d = (void *)(uintptr_t)dst_nvfp4;
    void *p_sc = (void *)(uintptr_t)row_scales;
    void *args[] = { &p_s, &p_d, &p_sc, &n_rows, &n_in };
    uint32_t gx = (n_rows + 3u) / 4u;
    return g_api.module_launch(ctx->fn_quantize_bf16_to_nvfp4, gx, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_gemm_nvfp4_mb_f32(
    uint64_t ctx_handle,
    uint64_t w,
    uint64_t row_scales,
    uint64_t x_f32,
    uint64_t x_f16,
    uint32_t m_tokens,
    uint32_t n_in,
    uint32_t n_out,
    uint64_t out
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    uint32_t n_elems = m_tokens * n_in;
    void *p_xf32 = (void *)(uintptr_t)x_f32;
    void *p_xf16 = (void *)(uintptr_t)x_f16;
    void *cargs[] = { &p_xf32, &p_xf16, &n_elems };
    int32_t st = g_api.module_launch(ctx->fn_f32_to_f16_vec, (n_elems + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, cargs, NULL);
    if (st != 0) {
        return st;
    }
    void *p_w = (void *)(uintptr_t)w;
    void *p_sc = (void *)(uintptr_t)row_scales;
    void *p_o = (void *)(uintptr_t)out;
    void *args[] = { &p_w, &p_sc, &p_xf16, &m_tokens, &n_in, &n_out, &p_o };
    uint32_t gx = (n_out + 3u) / 4u;
    if (gx > 512u) { gx = 512u; }
    uint32_t idx = (m_tokens >= 1u && m_tokens <= 6u) ? (m_tokens - 1u) : 0u;
    return g_api.module_launch(ctx->fn_gemm_nvfp4_mb_f32_m[idx], gx, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_dspark_qkv_mb_nvfp4(
    uint64_t ctx_handle,
    uint64_t wq,
    uint64_t sq,
    uint64_t wk,
    uint64_t sk,
    uint64_t wv,
    uint64_t sv,
    uint64_t x_f32,
    uint64_t x_f16,
    uint32_t m_tokens,
    uint32_t n_in,
    uint32_t q_dim,
    uint32_t kv_dim,
    uint64_t out_q,
    uint64_t out_k,
    uint64_t out_v
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    uint32_t n_elems = m_tokens * n_in;
    void *p_xf32 = (void *)(uintptr_t)x_f32;
    void *p_xf16 = (void *)(uintptr_t)x_f16;
    void *cargs[] = { &p_xf32, &p_xf16, &n_elems };
    int32_t st = g_api.module_launch(ctx->fn_f32_to_f16_vec, (n_elems + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, cargs, NULL);
    if (st != 0) {
        return st;
    }
    void *p_wq = (void *)(uintptr_t)wq;
    void *p_sq = (void *)(uintptr_t)sq;
    void *p_wk = (void *)(uintptr_t)wk;
    void *p_sk = (void *)(uintptr_t)sk;
    void *p_wv = (void *)(uintptr_t)wv;
    void *p_sv = (void *)(uintptr_t)sv;
    void *p_oq = (void *)(uintptr_t)out_q;
    void *p_ok = (void *)(uintptr_t)out_k;
    void *p_ov = (void *)(uintptr_t)out_v;
    void *args[] = { &p_wq, &p_sq, &p_wk, &p_sk, &p_wv, &p_sv, &p_xf16, &m_tokens, &n_in, &q_dim, &kv_dim, &p_oq, &p_ok, &p_ov };
    uint32_t total = q_dim + 2u * kv_dim;
    uint32_t gx = (total + 3u) / 4u;
    if (gx > 256u) { gx = 256u; }
    return g_api.module_launch(ctx->fn_dspark_qkv_mb_nvfp4_m[m_tokens - 2u], gx, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_dspark_ffn_gate_up_swiglu_mb_nvfp4(
    uint64_t ctx_handle,
    uint64_t w_gate,
    uint64_t s_gate,
    uint64_t w_up,
    uint64_t s_up,
    uint64_t x_f32,
    uint64_t x_f16,
    uint32_t m_tokens,
    uint32_t n_in,
    uint32_t d_ff,
    uint64_t out_act
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    uint32_t n_elems = m_tokens * n_in;
    void *p_xf32 = (void *)(uintptr_t)x_f32;
    void *p_xf16 = (void *)(uintptr_t)x_f16;
    void *cargs[] = { &p_xf32, &p_xf16, &n_elems };
    int32_t st = g_api.module_launch(ctx->fn_f32_to_f16_vec, (n_elems + 1023u) / 1024u, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, cargs, NULL);
    if (st != 0) {
        return st;
    }
    void *p_wg = (void *)(uintptr_t)w_gate;
    void *p_sg = (void *)(uintptr_t)s_gate;
    void *p_wu = (void *)(uintptr_t)w_up;
    void *p_su = (void *)(uintptr_t)s_up;
    void *p_oa = (void *)(uintptr_t)out_act;
    void *args[] = { &p_wg, &p_sg, &p_wu, &p_su, &p_xf16, &m_tokens, &n_in, &d_ff, &p_oa };
    uint32_t gx = (d_ff + 3u) / 4u;
    if (gx > 256u) { gx = 256u; }
    return g_api.module_launch(ctx->fn_dspark_ffn_gate_up_swiglu_mb_nvfp4_m[m_tokens - 2u], gx, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_dspark_markov_argmax_nvfp4(
    uint64_t ctx_handle,
    uint64_t w2_nvfp4,
    uint64_t w2_scales,
    uint64_t w2_bias,
    uint64_t base_logits,
    uint64_t markov,
    uint32_t rank,
    uint32_t n_vocab,
    uint64_t block_vals,
    uint64_t block_ids,
    uint64_t out_slot,
    uint64_t prev_tok_ptr
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    uint32_t n_blocks = 64u;
    void *p_w2 = (void *)(uintptr_t)w2_nvfp4;
    void *p_sc = (void *)(uintptr_t)w2_scales;
    void *p_wb = (void *)(uintptr_t)w2_bias;
    void *p_bl = (void *)(uintptr_t)base_logits;
    void *p_mk = (void *)(uintptr_t)markov;
    void *p_bv = (void *)(uintptr_t)block_vals;
    void *p_bi = (void *)(uintptr_t)block_ids;
    void *p_os = (void *)(uintptr_t)out_slot;
    void *p_pt = (void *)(uintptr_t)prev_tok_ptr;
    void *args1[] = { &p_w2, &p_sc, &p_wb, &p_bl, &p_mk, &rank, &n_vocab, &p_bv, &p_bi };
    int32_t st = g_api.module_launch(ctx->fn_dspark_markov_bias_argmax_nvfp4_stage1, n_blocks, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args1, NULL);
    if (st != 0) {
        return st;
    }
    void *args2[] = { &p_bv, &p_bi, &n_blocks, &p_os, &p_pt };
    return g_api.module_launch(ctx->fn_dspark_argmax_stage2_store, 1u, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args2, NULL);
}

int32_t rq_hip_launch_dspark_markov_sample_top64_nvfp4(
    uint64_t ctx_handle,
    uint64_t w2_nvfp4,
    uint64_t w2_scales,
    uint64_t w2_bias,
    uint64_t base_logits,
    uint64_t markov,
    uint32_t rank,
    uint32_t n_vocab,
    float softcap,
    uint64_t draft_params,
    uint32_t step_idx,
    float inv_temp,
    float uniform_u,
    uint64_t logits_buf,
    uint64_t part_vals,
    uint64_t part_ids,
    uint64_t out_tok,
    uint64_t prev_tok_ptr,
    uint64_t out_cand_ids,
    uint64_t out_cand_probs
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_w2 = (void *)(uintptr_t)w2_nvfp4;
    void *p_sc = (void *)(uintptr_t)w2_scales;
    void *p_wb = (void *)(uintptr_t)w2_bias;
    void *p_bl = (void *)(uintptr_t)base_logits;
    void *p_mk = (void *)(uintptr_t)markov;
    void *p_lb = (void *)(uintptr_t)logits_buf;
    void *args1[] = { &p_w2, &p_sc, &p_wb, &p_bl, &p_mk, &rank, &n_vocab, &softcap, &p_lb };
    int32_t st = g_api.module_launch(ctx->fn_dspark_markov_bias_logits_nvfp4, 64u, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args1, NULL);
    if (st != 0) {
        return st;
    }
    uint32_t n_parts = 64u;
    void *p_pv = (void *)(uintptr_t)part_vals;
    void *p_pi = (void *)(uintptr_t)part_ids;
    void *args2[] = { &p_lb, &n_vocab, &p_pv, &p_pi };
    st = g_api.module_launch(ctx->fn_dspark_top64_stage1, n_parts, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args2, NULL);
    if (st != 0) {
        return st;
    }
    uint32_t total_cands = n_parts * 64u;
    void *p_dp = (void *)(uintptr_t)draft_params;
    void *p_ot = (void *)(uintptr_t)out_tok;
    void *p_pt = (void *)(uintptr_t)prev_tok_ptr;
    void *p_ci = (void *)(uintptr_t)out_cand_ids;
    void *p_cp = (void *)(uintptr_t)out_cand_probs;
    void *args3[] = { &p_pv, &p_pi, &total_cands, &p_dp, &step_idx, &inv_temp, &uniform_u, &p_ot, &p_pt, &p_ci, &p_cp };
    return g_api.module_launch(ctx->fn_dspark_top64_sample_stage2, 1u, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args3, NULL);
}

int32_t rq_hip_launch_set_verify_params_from_draft(
    uint64_t ctx_handle,
    uint64_t verify_params,
    uint64_t token_ids_dst,
    uint64_t key_pos,
    uint64_t draft_toks,
    uint64_t stoch_params,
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
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_vp = (void *)(uintptr_t)verify_params;
    void *p_ti = (void *)(uintptr_t)token_ids_dst;
    void *p_kp = (void *)(uintptr_t)key_pos;
    void *p_dt = (void *)(uintptr_t)draft_toks;
    void *p_sp = (void *)(uintptr_t)stoch_params;
    void *args[] = {
        &p_vp, &p_ti, &p_kp, &p_dt, &p_sp,
        &anchor_id, &pos0, &full_pos0, &m_tokens,
        &inv_temp_bits, &min_p_bits, &log_min_p_bits,
        &v_seed0, &v_seed1, &u0, &u1, &u2, &u3, &u4
    };
    return g_api.module_launch(ctx->fn_set_verify_params_from_draft, 1u, 1u, 1u, 32u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_verify_greedy_accept(
    uint64_t ctx_handle,
    uint64_t draft_toks,
    uint64_t target_argmax,
    uint32_t k,
    uint64_t out_result
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_dt = (void *)(uintptr_t)draft_toks;
    void *p_ta = (void *)(uintptr_t)target_argmax;
    void *p_or = (void *)(uintptr_t)out_result;
    void *args[] = { &p_dt, &p_ta, &k, &p_or };
    return g_api.module_launch(ctx->fn_verify_greedy_accept, 1u, 1u, 1u, 32u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_dspark_markov_sample_gumbel_nvfp4(
    uint64_t ctx_handle,
    uint64_t w2_nvfp4,
    uint64_t w2_scales,
    uint64_t w2_bias,
    uint64_t base_logits,
    uint64_t markov,
    uint32_t rank,
    uint32_t n_vocab,
    float softcap,
    uint64_t draft_params,
    uint32_t step_idx,
    float inv_temp,
    uint32_t seed0,
    uint32_t seed1,
    uint64_t part_m,
    uint64_t part_l,
    uint64_t part_keys,
    uint64_t part_ids,
    uint64_t done_cnt,
    uint64_t out_max,
    uint64_t out_z,
    uint64_t out_tok,
    uint64_t prev_tok_ptr
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_w2 = (void *)(uintptr_t)w2_nvfp4;
    void *p_sc = (void *)(uintptr_t)w2_scales;
    void *p_wb = (void *)(uintptr_t)w2_bias;
    void *p_bl = (void *)(uintptr_t)base_logits;
    void *p_mk = (void *)(uintptr_t)markov;
    void *p_dp = (void *)(uintptr_t)draft_params;
    void *p_pm = (void *)(uintptr_t)part_m;
    void *p_pl = (void *)(uintptr_t)part_l;
    void *p_pk = (void *)(uintptr_t)part_keys;
    void *p_pi = (void *)(uintptr_t)part_ids;
    void *p_dc = (void *)(uintptr_t)done_cnt;
    void *p_om = (void *)(uintptr_t)out_max;
    void *p_oz = (void *)(uintptr_t)out_z;
    void *p_ot = (void *)(uintptr_t)out_tok;
    void *p_pt = (void *)(uintptr_t)prev_tok_ptr;
    void *args[] = {
        &p_w2, &p_sc, &p_wb, &p_bl, &p_mk, &rank, &n_vocab, &softcap,
        &p_dp, &step_idx, &inv_temp, &seed0, &seed1,
        &p_pm, &p_pl, &p_pk, &p_pi, &p_dc, &p_om, &p_oz, &p_ot, &p_pt
    };
    return g_api.module_launch(ctx->fn_dspark_markov_sample_gumbel_nvfp4, 64u, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_dspark_markov_sample_gumbel_q8_0(
    uint64_t ctx_handle,
    uint64_t w2_q8,
    uint64_t w2_bias,
    uint64_t base_logits,
    uint64_t markov,
    uint32_t rank,
    uint32_t n_vocab,
    float softcap,
    uint64_t draft_params,
    uint32_t step_idx,
    float inv_temp,
    uint32_t seed0,
    uint32_t seed1,
    uint64_t part_m,
    uint64_t part_l,
    uint64_t part_keys,
    uint64_t part_ids,
    uint64_t done_cnt,
    uint64_t out_max,
    uint64_t out_z,
    uint64_t out_tok,
    uint64_t prev_tok_ptr
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_w2 = (void *)(uintptr_t)w2_q8;
    void *p_wb = (void *)(uintptr_t)w2_bias;
    void *p_bl = (void *)(uintptr_t)base_logits;
    void *p_mk = (void *)(uintptr_t)markov;
    void *p_dp = (void *)(uintptr_t)draft_params;
    void *p_pm = (void *)(uintptr_t)part_m;
    void *p_pl = (void *)(uintptr_t)part_l;
    void *p_pk = (void *)(uintptr_t)part_keys;
    void *p_pi = (void *)(uintptr_t)part_ids;
    void *p_dc = (void *)(uintptr_t)done_cnt;
    void *p_om = (void *)(uintptr_t)out_max;
    void *p_oz = (void *)(uintptr_t)out_z;
    void *p_ot = (void *)(uintptr_t)out_tok;
    void *p_pt = (void *)(uintptr_t)prev_tok_ptr;
    void *args[] = {
        &p_w2, &p_wb, &p_bl, &p_mk, &rank, &n_vocab, &softcap,
        &p_dp, &step_idx, &inv_temp, &seed0, &seed1,
        &p_pm, &p_pl, &p_pk, &p_pi, &p_dc, &p_om, &p_oz, &p_ot, &p_pt
    };
    return g_api.module_launch(ctx->fn_dspark_markov_sample_gumbel_q8_0, 64u, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_verify_stochastic_gpu(
    uint64_t ctx_handle,
    uint64_t v_logits,
    uint64_t q_logits,
    uint64_t draft_toks,
    uint64_t draft_max,
    uint64_t draft_z,
    uint64_t stoch_params,
    uint32_t k,
    uint32_t n_vocab,
    uint32_t use_min_p,
    uint64_t part_m,
    uint64_t part_l,
    uint64_t target_max,
    uint64_t target_z,
    uint64_t part_keys,
    uint64_t part_ids,
    uint64_t fb_keys,
    uint64_t fb_ids,
    uint64_t verify_sync,
    uint64_t out_result
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    uint32_t b_rows = k + 1u;
    void *p_vl = (void *)(uintptr_t)v_logits;
    void *p_ql = (void *)(uintptr_t)q_logits;
    void *p_dt = (void *)(uintptr_t)draft_toks;
    void *p_dm = (void *)(uintptr_t)draft_max;
    void *p_dz = (void *)(uintptr_t)draft_z;
    void *p_sp = (void *)(uintptr_t)stoch_params;
    void *p_pm = (void *)(uintptr_t)part_m;
    void *p_pl = (void *)(uintptr_t)part_l;
    void *p_tm = (void *)(uintptr_t)target_max;
    void *p_tz = (void *)(uintptr_t)target_z;
    void *p_pk = (void *)(uintptr_t)part_keys;
    void *p_pi = (void *)(uintptr_t)part_ids;
    void *p_fk = (void *)(uintptr_t)fb_keys;
    void *p_fi = (void *)(uintptr_t)fb_ids;
    void *p_vs = (void *)(uintptr_t)verify_sync;
    void *p_or = (void *)(uintptr_t)out_result;
    int32_t st;
    if (use_min_p != 0u) {
        void *args0[] = { &p_vl, &p_sp, &b_rows, &n_vocab, &p_pm, &p_vs, &p_tm };
        st = g_api.module_launch(ctx->fn_verify_row_max, 64u, b_rows, 1u, 128u, 1u, 1u, 0u, ctx->stream, args0, NULL);
        if (st != 0) {
            return st;
        }
    }
    void *args1[] = {
        &p_vl, &p_ql, &p_dt, &p_dm, &p_dz, &p_sp,
        &b_rows, &n_vocab, &use_min_p, &p_pm, &p_pl, &p_vs, &p_tm, &p_tz, &p_or
    };
    st = g_api.module_launch(ctx->fn_verify_softmax_accept, 64u, b_rows, 1u, 128u, 1u, 1u, 0u, ctx->stream, args1, NULL);
    if (st != 0) {
        return st;
    }
    void *args2[] = {
        &p_vl, &p_ql, &p_tm, &p_tz, &p_dm, &p_dz, &p_sp,
        &k, &n_vocab, &p_pk, &p_pi, &p_fk, &p_fi, &p_vs, &p_or
    };
    return g_api.module_launch(ctx->fn_verify_sample_residual_or_bonus, 64u, 1u, 1u, 128u, 1u, 1u, 0u, ctx->stream, args2, NULL);
}

int32_t rq_hip_vision_init(
    uint64_t ctx_handle,
    const uint8_t *hsaco,
    size_t hsaco_len,
    int32_t *out_status,
    uint8_t *err_buf,
    size_t err_cap,
    uint32_t *out_err_len
) {
    *out_status = 0;
    *out_err_len = 0;
    if (!g_api_loaded || ctx_handle == 0) {
        *out_err_len = rq_rt_copy_cstr(err_buf, err_cap, "HIP runtime context not initialized");
        return RQ_RT_UNAVAILABLE;
    }
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    if (ctx->vision_module != NULL) {
        return RQ_RT_OK;
    }
    const uint8_t *code_ptr = hsaco;
    size_t code_len = hsaco_len;
    if (code_len == 0) {
        code_ptr = g_embedded_vision_hsaco;
        code_len = g_embedded_vision_hsaco_len;
    }
    if (code_ptr == NULL || code_len == 0) {
        *out_err_len = rq_rt_copy_cstr(err_buf, err_cap, "no embedded vision HSACO available; run ./scripts/build_kernels.sh");
        return RQ_RT_ERROR;
    }
    rq_hip_module_t vmod = NULL;
    int32_t st = g_api.module_load_data(&vmod, code_ptr);
    if (st != 0) {
        *out_status = st;
        rq_rt_set_hip_err(st, err_buf, err_cap, out_err_len);
        return RQ_RT_ERROR;
    }
    if (
        rq_load_fn(vmod, "vision_patch_conv2d_pos_cls", &ctx->fn_vision_patch_conv2d_pos_cls, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(vmod, "vision_layernorm", &ctx->fn_vision_layernorm, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(vmod, "vision_gemm_bf16_wmma", &ctx->fn_vision_gemm_bf16_wmma, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(vmod, "vision_rope_2d_qk", &ctx->fn_vision_rope_2d_qk, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(vmod, "vision_flash_attn_bidir_hd64", &ctx->fn_vision_flash_attn_bidir_hd64, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK ||
        rq_load_fn(vmod, "vision_spatial_merge_2x2_to_bf16", &ctx->fn_vision_spatial_merge_2x2_to_bf16, out_status, err_buf, err_cap, out_err_len) != RQ_RT_OK
    ) {
        g_api.module_unload(vmod);
        return RQ_RT_ERROR;
    }
    ctx->vision_module = vmod;
    return RQ_RT_OK;
}

int32_t rq_hip_launch_vision_patch_conv2d_pos_cls(
    uint64_t ctx_handle,
    uint64_t pixels_chw,
    uint64_t patch_w,
    uint64_t pos_embd,
    uint64_t cls_embd,
    uint64_t cls_pos_embd,
    uint32_t width,
    uint32_t height,
    uint32_t patch_size,
    uint32_t base_side,
    uint32_t d_vit,
    uint64_t out
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_px = (void *)(uintptr_t)pixels_chw;
    void *p_pw = (void *)(uintptr_t)patch_w;
    void *p_pe = (void *)(uintptr_t)pos_embd;
    void *p_ce = (void *)(uintptr_t)cls_embd;
    void *p_cp = (void *)(uintptr_t)cls_pos_embd;
    void *p_out = (void *)(uintptr_t)out;
    uint32_t n_pos = (width / patch_size) * (height / patch_size) + 1u;
    uint32_t smem_bytes = 3u * patch_size * patch_size * (uint32_t)sizeof(float);
    void *args[] = { &p_px, &p_pw, &p_pe, &p_ce, &p_cp, &width, &height, &patch_size, &base_side, &d_vit, &p_out };
    return g_api.module_launch(ctx->fn_vision_patch_conv2d_pos_cls, n_pos, 1u, 1u, 256u, 1u, 1u, smem_bytes, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_vision_layernorm(
    uint64_t ctx_handle,
    uint64_t x,
    uint64_t w,
    uint64_t b,
    uint32_t n_pos,
    uint32_t d_vit,
    float eps,
    uint64_t out_f32,
    uint64_t out_bf16
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_x = (void *)(uintptr_t)x;
    void *p_w = (void *)(uintptr_t)w;
    void *p_b = (void *)(uintptr_t)b;
    void *p_of = (void *)(uintptr_t)out_f32;
    void *p_ob = (void *)(uintptr_t)out_bf16;
    void *args[] = { &p_x, &p_w, &p_b, &n_pos, &d_vit, &eps, &p_of, &p_ob };
    return g_api.module_launch(ctx->fn_vision_layernorm, n_pos, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_vision_gemm_bf16_wmma(
    uint64_t ctx_handle,
    uint64_t w,
    uint64_t x,
    uint64_t bias,
    uint64_t ls_w,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t apply_gelu,
    uint64_t out_f32,
    uint64_t out_bf16,
    uint64_t residual_f32
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_w = (void *)(uintptr_t)w;
    void *p_x = (void *)(uintptr_t)x;
    void *p_b = (void *)(uintptr_t)bias;
    void *p_ls = (void *)(uintptr_t)ls_w;
    void *p_of = (void *)(uintptr_t)out_f32;
    void *p_ob = (void *)(uintptr_t)out_bf16;
    void *p_res = (void *)(uintptr_t)residual_f32;
    uint32_t gx = (m + 63u) / 64u;
    uint32_t gy = (n + 63u) / 64u;
    void *args[] = { &p_w, &p_x, &p_b, &p_ls, &m, &n, &k, &apply_gelu, &p_of, &p_ob, &p_res };
    return g_api.module_launch(ctx->fn_vision_gemm_bf16_wmma, gx, gy, 1u, 128u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_vision_rope_2d_qk(
    uint64_t ctx_handle,
    uint64_t q,
    uint64_t k,
    uint32_t n_pos,
    uint32_t patch_w,
    uint32_t n_heads,
    uint32_t head_dim,
    float theta
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_q = (void *)(uintptr_t)q;
    void *p_k = (void *)(uintptr_t)k;
    void *args[] = { &p_q, &p_k, &n_pos, &patch_w, &n_heads, &head_dim, &theta };
    return g_api.module_launch(ctx->fn_vision_rope_2d_qk, n_pos, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_vision_flash_attn_bidir_hd64(
    uint64_t ctx_handle,
    uint64_t q,
    uint64_t k,
    uint64_t v,
    uint32_t n_pos,
    uint32_t n_heads,
    uint64_t out_bf16
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_q = (void *)(uintptr_t)q;
    void *p_k = (void *)(uintptr_t)k;
    void *p_v = (void *)(uintptr_t)v;
    void *p_ob = (void *)(uintptr_t)out_bf16;
    uint32_t gx = (n_pos + 63u) / 64u;
    void *args[] = { &p_q, &p_k, &p_v, &n_pos, &n_heads, &p_ob };
    return g_api.module_launch(ctx->fn_vision_flash_attn_bidir_hd64, gx, n_heads, 1u, 128u, 1u, 1u, 0u, ctx->stream, args, NULL);
}

int32_t rq_hip_launch_vision_spatial_merge_2x2_to_bf16(
    uint64_t ctx_handle,
    uint64_t x_with_cls,
    uint32_t patch_w,
    uint32_t patch_h,
    uint32_t d_vit,
    uint64_t out_bf16
) {
    rq_hip_ctx_t *ctx = (rq_hip_ctx_t *)(uintptr_t)ctx_handle;
    void *p_x = (void *)(uintptr_t)x_with_cls;
    void *p_ob = (void *)(uintptr_t)out_bf16;
    uint32_t gx = (d_vit + 255u) / 256u;
    uint32_t gy = (patch_w >> 1) * (patch_h >> 1);
    void *args[] = { &p_x, &patch_w, &patch_h, &d_vit, &p_ob };
    return g_api.module_launch(ctx->fn_vision_spatial_merge_2x2_to_bf16, gx, gy, 1u, 256u, 1u, 1u, 0u, ctx->stream, args, NULL);
}
