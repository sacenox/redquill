# redquill Architecture

`redquill` implements a dedicated inference engine in the Blood programming language (`anomalyco/blood`, pinned to `v0.0.28`) for Thinking Machines Lab's Inkling 2 Mini (`inkling2_loop`), tuned for `framey` (AMD Ryzen AI 9 HX 370 Zen 5, Radeon 890M `gfx1150`, 93 GiB RAM / 47.9 GiB shared GPU memory, CachyOS with ROCm and Vulkan).

## System Design

`redquill` separates pure-Blood model logic from native GPU host code through a workspace boundary and a Blood `service` interface:

```mermaid
flowchart LR
    CLI["crates/cli (redquill)"] --> CORE["crates/core (redquill_core, pure Blood)"]
    CLI --> HIP["crates/hip_ffi (redquill_hip_ffi, FFI shim)"]
    HIP -->|"implements Backend service"| CORE
    HIP -->|"dlopen libamdhip64.so"| ROCM["ROCm HIP Runtime (gfx1150)"]
```

- **`crates/core` (`redquill_core`):** Pure Blood (`caps: []`, zero FFI, zero `std.Unsafe`). Holds `gguf` (zero-copy `std.ReadMap` parser, dtype math, and `Inkling2Config` validator), `backend` (the swappable `Backend` service plus the pure-Blood `CpuBackend` reference path), and future `model`, `tokenizer`, `state`, and `sampler` modules.
- **`crates/hip_ffi` (`redquill_hip_ffi`):** Thin FFI boundary isolating `extern service` declarations and C shims. Loads `libamdhip64.so` dynamically with `dlopen("libamdhip64.so", RTLD_LAZY)` so Blood's manifest linker allowlist stays untouched and missing ROCm libraries return a typed `BackendError.Unavailable` error.
- **`crates/cli` (`redquill`):** Entry binary (`redquill.main`) wiring `std.sys.Host`, `std.os.Libc` (for `std.os.mmap_ro`), and the chosen `Backend` layer.

### Swappable Backend Strategy

1. **Pure-Blood CPU reference (`CpuBackend`):** Executes exact math layer-by-layer to verify numerical parity against the `llama.cpp` oracle.
2. **Custom HIP `.hsaco` for `gfx1150` (`HipBackend`):** Initial primary GPU backend. Pre-compiles custom `gfx1150` kernels with `hipcc --genco --offload-arch=gfx1150` and dispatches them through `libamdhip64.so`, requiring no `rocblas`/`hipblas` packages.
3. **Vulkan SPIR-V (deferred):** Benchmarked only after `HipBackend` reaches oracle parity and fused decode targets, so backend selection rests on real measurements.

## Inkling 2 Mini Dataflow

`Inkling-2-Mini-UD-Q4_K_XL.gguf` (16.42 GiB, 744 tensors, 26.4B physical parameters / ~3.4B single-pass / ~5.4B effective) uses zero K-quants and exactly four tensor dtypes:

| Dtype | GGML ID | Block Elements | Block Bytes | Tensor Count | Role |
|---|---|---|---|---|---|
| `F32` | `0` | `1` | `4` | `518` | Norms, clips, relative bias, short-conv weights, residual queries, routers, biases, loop controllers, NVFP4 `.scale` |
| `Q8_0` | `8` | `32` | `34` | `154` | `token_embd`, `output`, `attn_{q,k,v,output,gate,rel}`, layers `20..23` MoE experts |
| `BF16` | `30` | `1` | `2` | `32` | `attn_sink_proj` (24), Full-layer `attn_{k,v}_conv_proj` (8) |
| `NVFP4` | `40` | `64` | `36` | `40` | Layers `0..19` `ffn_gate_up_exps` and `ffn_down_exps` (plus per-expert `F32` `.scale` applied on every pass) |

### Schedule and State

- **24 physical layers -> 48 logical visits:** Prelude `0..5` (1x) -> Core `6..17` (3x fixed loop, `gate_rank = 64`, `is_varloop = false`) -> Coda `18..23` (1x).
- **48 independent KV and short-conv slots:** 40 sliding-window attention (SWA) slots (`W = 1024`, 160 MiB fixed F16) plus 8 Full-attention slots (physical layers `5, 11, 17, 23`, 32 KiB/token F16) plus 48 causal 4-tap short-conv states (`l_cache = 4`, `6656 x 3` F32 per visit, 3.83 MiB/sequence).
- **Block Attention Residuals (`block_size = 6`):** Weightless RMSNorm (`eps = 1e-6`) over accumulated block states and current hidden state; pushes `inpSA` and resets `cur = attn_out` at `ip % 6 == 0`.
- **Cross-pass looped controllers (passes 1 and 2 on layers `6..17`):** Resets `cur` and `blocks` to prelude outputs at pass entry, reads the previous pass message bank via `loop_msg_query`, and applies rank-64 gated gain/forget controllers (`Q`, `K`, `V`, `FFN`) before layer norms.

### Attention and MoE

- **No RoPE (`rope.dimension_count = 0`):** Hybrid 5:1 SWA:Full GQA (`H_q = 24`, `H_kv = 8`, `d_h = 128`). Uses learned query-dependent relative position bias (`d_rel = 16`, `extent = 1024`), per-head L2-clip (`Q`, `K` at `16*sqrt(2)`; `R` at `8.0`), V RMSNorm, Full-layer log Q/R scaling (`floor = 8192`, `alpha = 0.1`), per-query attention sinks (`attn_sink_proj`), sigmoid output gate (`attn_gate`), and post-attention short-conv (with dynamic per-head reversed-lag K/V conv on Full layers).
- **MoE with SiTU (all 24 layers):** 128 routed experts, `top_k = 8`, `d_ff = 1152`, F32 sigmoid router with `exp_probs_b` and `route_scale = 8.0`. Stacked `ffn_gate_up_exps` `[2304, 2304, 128]` and `ffn_down_exps` `[1152, 2304, 128]` apply per-expert `F32` `.scale` on layers `0..19` across all 3 passes, followed by SiTU (`beta = 4.0`, `lb = 25.0`), weighted sum, and `ffn_post_conv`.
- **Final head:** Depth mix -> `output_norm` -> `output.weight` -> logit softcap `30.0 * tanh(x / 30.0)` -> slice `[:200058]`.

## Oracle Baseline

- **Weights:** `/home/sean/workbench/oracle/models/Inkling-2-Mini-UD-Q4_K_XL.gguf` (Apache 2.0)
- **Reference oracle:** `llama.cpp` (`b13838`, Vulkan RADV `gfx1150`, `-ngl 99 -fa 0`)
- **Baseline throughput (`llama-bench -p 512 -n 128`):** `261.40 tok/s` (`pp512`), `16.20 tok/s` (`tg128`)

## Milestones

- **M0 (Foundation):** Architecture spec, Blood `v0.0.28` workspace isolating FFI, zero-copy GGUF v3 parser and `Inkling2Config` validator (`redquill inspect`), and HIP `gfx1150` runtime probe (`redquill probe`).
- **M1 (CPU Parity):** Byte-level BPE tokenizer (`200,058` vocab, `424,413` merges) and pure-Blood `CpuBackend` forward pass matching oracle logits and greedy tokens.
- **M2 (HIP GPU Parity):** Custom `gfx1150` `.hsaco` kernels (`NVFP4`, `Q8_0`, `BF16`, `F32`, SiTU, ShortConv, Block AttnRes, RelBias SWA/Full attention, looped controllers) matching oracle logits.
- **M3 (Fused Decode):** Kernel fusion and memory-traffic reduction targeting throughput above the `16.20 tok/s` `tg128` baseline.
- **M4 (Backend Evaluation and Polish):** Benchmark alternative Vulkan SPIR-V backend against `HipBackend`, add streaming CLI/server ergonomics, and evaluate optional Phase 2 vision (`mmproj`) and speculative drafting.
