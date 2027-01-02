# <img src="docs/assets/redquill-icon.jpg" alt="redquill icon" width="36" height="36" align="absmiddle"> redquill

Dedicated bare-metal inference engine for Thinking Machines Lab's Inkling 2 Mini (`inkling2_loop`), written in [Blood](https://github.com/anomalyco/blood) (`0.0.28`) with custom AMD `gfx1150` HIP `.hsaco` kernels. Tuned for `framey` (AMD Ryzen AI 9 HX 370, Radeon 890M `gfx1150`, 47.9 GiB shared GPU memory, 82.6 GB/s measured LPDDR5X peak). Pairs with the sibling coding harness [sacenox/redquill-swe](https://github.com/sacenox/redquill-swe).

![redquill concept artwork](docs/assets/redquill-concept.jpg)

## Capabilities

### Core engine (`crates/core`)

Pure Blood (`caps: []`, zero FFI, zero `std.Unsafe`). Implements a zero-copy `std.ReadMap` GGUF v3 parser for all four Inkling 2 Mini tensor dtypes (`F32`, `Q8_0`, `BF16`, `NVFP4`), a byte-level BPE tokenizer (`200,058` vocab, `424,413` merges), deterministic SIMD-accelerated sampling, Inkling 2 chat rendering, and a layer-by-layer CPU reference forward pass (`cos = 1.0` against the `llama.cpp` oracle).

### Custom `gfx1150` HIP backend (`crates/hip_ffi`)

Loads `libamdhip64.so` dynamically via `dlopen` with embedded `.hsaco` images (overridable via `--hsaco`) and no `rocblas` or `hipblas` dependency.

- `Q8_0` Full-KV cache by default (`--kv-type q8_0|f16`), reducing 64k-context KV VRAM from 2,288 MiB to 1,328 MiB while keeping 40 sliding-window slots in `F16`
- FlashDecoding Split-K (`B=1`) and Shared-KV (`B=2..6`) attention across all 16 compute units
- Bit-exact load-time BF16 narrowing of `loop_ctrl` and MoE router weights (`+0.000000` BPB delta on 4K and 16K UTF-8 corpora)
- Captured HIP Graphs for `B=1` decode and `B=2..6` speculative verification, plus RDNA 3.5 WMMA batched prefill

### DSpark speculative decoding

Zero-replay target verification (`--draft`, `--draft-k`) with `4/6` decode-before-quantize NVFP4 startup quantization of the drafter weights and an adaptive draft-length controller (`--draft-k auto` runs `auto(max=5)`). Verification is lossless under greedy decoding and preserves the exact target marginal distribution under stochastic sampling.

### Inkling 2 Vision (`--mmproj`)

Zero-copy `mmproj-BF16.gguf` (`inkling2v`) loader, pure-Blood PNG/JPEG/BMP/WebP and data-URL decoding via `pkg/image`, and an embedded `gfx1150` BF16 WMMA `vision.hsaco` encoder with GPU-to-GPU multimodal prefill handoff. Image tokens carry FNV-1a sentinels (`0x8000_0000` tag) so repeated images in a cached prefix skip ViT re-encoding.

### OpenAI-compatible HTTP/SSE server (`redquill serve`)

Serves single-slot inference with an SWA-persistent prefix cache, trigger-activated tool-call JSON grammar (`<|content_invoke_tool_json|>` to `<|end_message|>`), server-side `max_thinking_tokens` TMLv0 soft-close, and a live 5-shape `ThinkingLoopDetector` (enabled by default; detects exact suffix cycles, normalized sentence repeats, trigram overlap, and lexicon/anchor stalls).

| Endpoint | Purpose |
| :--- | :--- |
| `POST /v1/chat/completions` | Chat inference (SSE or JSON), offline base64 `image_url`, tools, `reasoning_effort`, `max_thinking_tokens`, `thinking_loop_detect`, `tool_grammar` |
| `POST /v1/completions` | Raw text completions (SSE or JSON) |
| `POST /v1/tokenize` | Tokenize raw text or rendered chat messages |
| `POST /v1/kv/drop` | Zero-RoPE Full-KV span compaction with post-drop `full_kv_len` log-scaling |
| `POST /v1/kv/reset` | Clear active KV and short-conv state |
| `GET /v1/models` | Active model metadata and vision capability flag |
| `GET /v1/stats` | Rolling `pp`/`tg` throughput, KV cache/drop counters, DSpark accept rate, thinking cap and loop-close totals |
| `GET /health` | Server readiness, backend, and vision status |

## Benchmarks

Measured on `framey` (Ryzen AI 9 HX 370, Radeon 890M `gfx1150`, 47.9 GiB shared GPU memory, CachyOS `performance` profile) with `Inkling-2-Mini-UD-Q4_K_XL.gguf` (16.42 GiB), default `Q8_0` Full-KV, against `llama.cpp` `b13838` Vulkan RADV (`-ngl 99 -fa 0`).

| Workload | `redquill` (HIP `gfx1150`) | `llama.cpp` (`b13838` VK) | Relative |
| :--- | ---: | ---: | ---: |
| Prefill `pp512` | `653.81 tok/s` | `261.40 tok/s` | `2.50x` |
| Prefill `pp2048` | `643.25 tok/s` | - | - |
| Decode `tg128` (`d=0`, `B=1`) | `18.87 tok/s` (`52.99 ms/tok`) | `16.20 tok/s` | `1.16x` |
| Decode `tg128` (`d=48k`, `B=1`) | `14.03 tok/s` | - | `+14.8%` vs `F16` KV (`12.22`) |
| DSpark code (Python, greedy, `auto(max=5)`) | `34.50 tok/s` | `16.20 tok/s` (no draft) | `2.13x` (`1.72x` vs `llama.cpp` DSpark) |
| DSpark thinking (`effort 0.7`) | `22.72 tok/s` | `12.74 tok/s` (`llama.cpp` DSpark) | `1.78x` |
| Vision encode (`test_card.png`, `mmproj-BF16`) | `42.50 ms` (`cos = 0.999970`) | `180-214 ms` | `4.2-5.0x` |
| Terminal-Bench 4.1 (6 tasks, `L0 -> R0` with `pi`) | `469.0` pp / `16.6` tg tok/s | `144.6` pp / `10.9` tg tok/s | `3.24x` pp / `1.52x` tg |

At `d=0`, `B=1` decode sustains `87.9%` of `framey`'s `82.6 GB/s` LPDDR5X peak bandwidth. In the 6-task Terminal-Bench 4.1 engine-isolation run (`1200s` per task, identical `pi` harness), `redquill` lifted micro partial criteria from `148/203` (`72.9%`) to `170/203` (`83.7%`) and lowered mean wall time from `1,001.4s` to `912.8s` (`0/6` full `Pass@1` on both arms; decode speedup reached `1.94x` at `35k-43k` context).

## Build and Quickstart

### Requirements

- Linux with [Blood `0.0.28`](https://github.com/anomalyco/blood) on `PATH` (`$HOME/.blood/bin`)
- ROCm (`/opt/rocm/bin/hipcc` at build time, `libamdhip64.so` at runtime) and Python 3 for kernel embedding; `--backend cpu` runs without ROCm
- Inkling 2 Mini GGUF weights (plus optional DSpark draft GGUF and `mmproj-BF16.gguf`)

### Build and test

```bash
./scripts/build_kernels.sh
BLOOD_CPU=native blood build --release --lto thin redquill.main -o redquill
```

Run checks and the 112 unit tests (`crates/core` and `crates/cli`):

```bash
blood check && blood lint && blood test
```

### Usage

Inspect weights and probe HIP devices:

```bash
./redquill inspect model.gguf
./redquill probe
```

Run text or multimodal generation:

```bash
./redquill run model.gguf "Hello" --steps 64
./redquill run model.gguf "Describe this image." \
  --mmproj mmproj-BF16.gguf --image photo.png --chat --steps 128
```

Start the OpenAI-compatible HTTP/SSE server with DSpark and vision:

```bash
./redquill serve model.gguf \
  --draft dspark.gguf --draft-k auto \
  --mmproj mmproj-BF16.gguf \
  --kv-type q8_0 --max-ctx 65536 \
  --host 127.0.0.1 --port 8080
```

Run benchmarks, the UTF-8 BPB parity gate, and vision verification:

```bash
./redquill bench model.gguf --pp 512 --tg 128 --depth 0 --runs 3
./redquill bench model.gguf --pp 0 --tg 128 --depth 48000 --max-ctx 65536 --runs 3
./redquill eval-bpb model.gguf corpus.txt --max-tokens 4096 --max-ctx 8192
./redquill vision-check mmproj-BF16.gguf test_card.png --oracle test_card_embd.f32
```

Other subcommands: `tokenize <model.gguf> <text>` and `eval-ids <model.gguf> <id1,id2,...>`. Pass `--backend cpu` to `run`, `eval-ids`, `serve`, or `vision-check` to run the pure-Blood CPU reference path.

## Repository Layout

- `crates/core/` (`redquill_core`): Pure-Blood GGUF parser, BPE tokenizer, ops, KV/conv state, CPU forward pass, vision, sampler, chat renderer, tool JSON grammar, DSpark logic, and `ThinkingLoopDetector`
- `crates/hip_ffi/` (`redquill_hip_ffi`): `libamdhip64.so` FFI boundary (`c/hip_probe.c`, `c/hip_runtime.c`), HIP host runtime, and `gfx1150` kernels (`kernels/inkling2.hip`, `kernels/vision.hip`)
- `crates/cli/` (`redquill`): Unified CLI (`main.blood`) and HTTP/SSE server (`server.blood`)
- `scripts/build_kernels.sh`: Compiles `inkling2.hip` and `vision.hip` to `.hsaco` and emits embedded C byte arrays
- [docs/architecture.md](docs/architecture.md): Inkling 2 Mini dataflow, layer schedule, and milestone notes

## Status and Limitations

- Targets Thinking Machines Lab's Inkling 2 Mini (`inkling2_loop`) and `inkling2v` vision weights only; other GGUF model architectures are rejected by the loader.
- HIP kernels target `gfx1150` (`REDQUILL_HIP_ARCH` overrides the compile target in `scripts/build_kernels.sh`, but other ROCm GPUs are untested).
- `redquill serve` maintains a single active sequence slot and accepts only inline base64 `data:image/...` URLs for vision (no remote URL fetching).
- `--backend cpu` exists for numerical parity verification and fallback rather than interactive throughput.

## License

No `LICENSE` file is currently committed in this repository. Inkling 2 Mini model weights are distributed by Thinking Machines Lab under the Apache 2.0 license.
