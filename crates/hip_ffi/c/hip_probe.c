#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef int32_t (*rq_hip_get_device_count_fn)(int32_t *);
typedef int32_t (*rq_hip_driver_get_version_fn)(int32_t *);
typedef int32_t (*rq_hip_runtime_get_version_fn)(int32_t *);
typedef int32_t (*rq_hip_set_device_fn)(int32_t);
typedef int32_t (*rq_hip_mem_get_info_fn)(size_t *, size_t *);
typedef int32_t (*rq_hip_get_device_props_r0600_fn)(void *, int32_t);
typedef const char *(*rq_hip_get_error_string_fn)(int32_t);

enum {
    RQ_PROBE_OK = 0,
    RQ_PROBE_UNAVAILABLE = 1,
    RQ_PROBE_RUNTIME_ERR = 2,
    RQ_HIP_ERR_NO_DEVICE = 100,
    RQ_PROP_R0600_SIZE = 1472,
    RQ_PROP_OFF_NAME = 0,
    RQ_PROP_OFF_TOTAL_MEM = 288,
    RQ_PROP_OFF_WARP_SIZE = 308,
    RQ_PROP_OFF_CU_COUNT = 388,
    RQ_PROP_OFF_INTEGRATED = 396,
    RQ_PROP_OFF_GCN_ARCH = 1160
};

typedef struct {
    int32_t device_count;
    int32_t driver_version;
    int32_t runtime_version;
    int32_t hip_status;
    uint32_t err_len;
} rq_hip_count_out_t;

typedef struct {
    uint64_t total_mem_bytes;
    uint64_t free_mem_bytes;
    uint32_t compute_units;
    uint32_t warp_size;
    uint32_t integrated;
    uint32_t name_len;
    uint32_t arch_len;
    int32_t hip_status;
    uint32_t err_len;
} rq_hip_device_out_t;

static void *rq_hip_handle = NULL;

static uint32_t rq_copy_cstr(uint8_t *dst, size_t cap, const char *src) {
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

static uint32_t rq_copy_fixed_cstr(uint8_t *dst, size_t cap, const uint8_t *src, size_t max_src) {
    if (dst == NULL || cap == 0 || src == NULL) {
        return 0;
    }
    size_t len = 0;
    while (len < max_src && src[len] != 0) {
        len += 1;
    }
    if (len > cap) {
        len = cap;
    }
    memcpy(dst, src, len);
    return (uint32_t)len;
}

static void *rq_open_hip(uint8_t *err_buf, size_t err_cap, uint32_t *err_len) {
    if (rq_hip_handle != NULL) {
        return rq_hip_handle;
    }
    void *h = dlopen("libamdhip64.so", RTLD_LAZY);
    if (h == NULL) {
        const char *msg = dlerror();
        *err_len = rq_copy_cstr(err_buf, err_cap, msg != NULL ? msg : "dlopen(libamdhip64.so) failed");
        return NULL;
    }
    rq_hip_handle = h;
    return h;
}

static void rq_set_hip_error(void *h, int32_t status, uint8_t *err_buf, size_t err_cap, uint32_t *err_len) {
    rq_hip_get_error_string_fn err_str_fn = (rq_hip_get_error_string_fn)dlsym(h, "hipGetErrorString");
    const char *msg = err_str_fn != NULL ? err_str_fn(status) : "HIP runtime error";
    *err_len = rq_copy_cstr(err_buf, err_cap, msg != NULL ? msg : "HIP runtime error");
}

int32_t rq_hip_probe_count(rq_hip_count_out_t *out, uint8_t *err_buf, size_t err_cap) {
    memset(out, 0, sizeof(*out));
    void *h = rq_open_hip(err_buf, err_cap, &out->err_len);
    if (h == NULL) {
        return RQ_PROBE_UNAVAILABLE;
    }
    rq_hip_get_device_count_fn get_count = (rq_hip_get_device_count_fn)dlsym(h, "hipGetDeviceCount");
    if (get_count == NULL) {
        out->err_len = rq_copy_cstr(err_buf, err_cap, "missing symbol hipGetDeviceCount in libamdhip64.so");
        return RQ_PROBE_UNAVAILABLE;
    }
    int32_t count = 0;
    int32_t status = get_count(&count);
    if (status == RQ_HIP_ERR_NO_DEVICE) {
        out->device_count = 0;
        out->hip_status = status;
        out->err_len = rq_copy_cstr(err_buf, err_cap, "no HIP-capable GPU device detected");
        return RQ_PROBE_UNAVAILABLE;
    }
    if (status != 0) {
        out->hip_status = status;
        rq_set_hip_error(h, status, err_buf, err_cap, &out->err_len);
        return RQ_PROBE_RUNTIME_ERR;
    }
    out->device_count = count;
    rq_hip_driver_get_version_fn drv_fn = (rq_hip_driver_get_version_fn)dlsym(h, "hipDriverGetVersion");
    if (drv_fn != NULL) {
        int32_t ver = 0;
        if (drv_fn(&ver) == 0) {
            out->driver_version = ver;
        }
    }
    rq_hip_runtime_get_version_fn rt_fn = (rq_hip_runtime_get_version_fn)dlsym(h, "hipRuntimeGetVersion");
    if (rt_fn != NULL) {
        int32_t ver = 0;
        if (rt_fn(&ver) == 0) {
            out->runtime_version = ver;
        }
    }
    return RQ_PROBE_OK;
}

int32_t rq_hip_probe_device(
    int32_t index,
    rq_hip_device_out_t *out,
    uint8_t *name_buf,
    size_t name_cap,
    uint8_t *arch_buf,
    size_t arch_cap,
    uint8_t *err_buf,
    size_t err_cap
) {
    memset(out, 0, sizeof(*out));
    void *h = rq_open_hip(err_buf, err_cap, &out->err_len);
    if (h == NULL) {
        return RQ_PROBE_UNAVAILABLE;
    }
    rq_hip_get_device_props_r0600_fn get_props =
        (rq_hip_get_device_props_r0600_fn)dlsym(h, "hipGetDevicePropertiesR0600");
    if (get_props == NULL) {
        out->err_len = rq_copy_cstr(err_buf, err_cap, "missing symbol hipGetDevicePropertiesR0600 in libamdhip64.so");
        return RQ_PROBE_UNAVAILABLE;
    }
    uint8_t prop_buf[RQ_PROP_R0600_SIZE];
    memset(prop_buf, 0, sizeof(prop_buf));
    int32_t status = get_props(prop_buf, index);
    if (status != 0) {
        out->hip_status = status;
        rq_set_hip_error(h, status, err_buf, err_cap, &out->err_len);
        return RQ_PROBE_RUNTIME_ERR;
    }
    size_t total_global = 0;
    int32_t warp_size = 0;
    int32_t cu_count = 0;
    int32_t integrated = 0;
    memcpy(&total_global, prop_buf + RQ_PROP_OFF_TOTAL_MEM, sizeof(total_global));
    memcpy(&warp_size, prop_buf + RQ_PROP_OFF_WARP_SIZE, sizeof(warp_size));
    memcpy(&cu_count, prop_buf + RQ_PROP_OFF_CU_COUNT, sizeof(cu_count));
    memcpy(&integrated, prop_buf + RQ_PROP_OFF_INTEGRATED, sizeof(integrated));
    out->total_mem_bytes = (uint64_t)total_global;
    out->warp_size = warp_size > 0 ? (uint32_t)warp_size : 0;
    out->compute_units = cu_count > 0 ? (uint32_t)cu_count : 0;
    out->integrated = integrated != 0 ? 1 : 0;
    out->name_len = rq_copy_fixed_cstr(name_buf, name_cap, prop_buf + RQ_PROP_OFF_NAME, 256);
    out->arch_len = rq_copy_fixed_cstr(arch_buf, arch_cap, prop_buf + RQ_PROP_OFF_GCN_ARCH, 256);

    rq_hip_set_device_fn set_dev = (rq_hip_set_device_fn)dlsym(h, "hipSetDevice");
    rq_hip_mem_get_info_fn mem_info = (rq_hip_mem_get_info_fn)dlsym(h, "hipMemGetInfo");
    if (set_dev != NULL && mem_info != NULL && set_dev(index) == 0) {
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        if (mem_info(&free_bytes, &total_bytes) == 0) {
            out->free_mem_bytes = (uint64_t)free_bytes;
            if (out->total_mem_bytes == 0) {
                out->total_mem_bytes = (uint64_t)total_bytes;
            }
        }
    }
    return RQ_PROBE_OK;
}
