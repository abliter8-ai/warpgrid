# AGENTS.md — abliter8-ai/warpgrid

Guidance for coding and benchmarking agents working in this fork of [`cglab-public/warpgrid`](https://github.com/cglab-public/warpgrid).

## Repository layout and verified build targets

- Core C++20 server, scheduler, and CLI entry point: `src/main.cpp`
- Portable FITQ 2.0 archive loader (parallel expert packing): `src/fitq2_loader.hpp`
- `Hy4.1-flash` AMD ROCm/HIP (`gfx1151`) backend:
  - `src/models/hy4_flash/rocm/kernels.hip` — MLA, iHC, GEMM, sparse attention, DFly2.1 helpers
  - `src/models/hy4_flash/rocm/fitq2.hip` — FITQ 2.0 dense/MoE kernels and FWHT rotation
  - `src/models/hy4_flash/rocm/attn_run.hip` — Sliding-window attention (`run_window_kernel`, padded V stride)
  - `src/models/hy4_flash/rocm/loader.hip` — Parallel Engram/weight loader and UMA memory plan
  - `src/models/hy4_flash/rocm/model.hip` / `model.hpp` — Layer graph, HIP graphs, DFly2.1 dispatch
- Standard benchmark suite and frozen corpus: `bench/README.md`, `bench/suite.toml`

Build on Linux with ROCm 7.x (`gfx1151`):

```sh
make -j16 ROCM=1 ROCM_ARCH=gfx1151 \
  warpgrid tests/test_host \
  tests/test_hy4_flash_rocm tests/test_hy4_flash_rocm_kv tests/test_hy4_flash_rocm_vision
```

Verify correctness before measuring speed:

```sh
./tests/test_host
./tests/test_hy4_flash_rocm
./tests/test_hy4_flash_rocm_kv
./tests/test_hy4_flash_rocm_vision
```

All four test binaries verify strict bit-exactness across batch sizes and must pass with zero failures (`741/741` host + `83/83` ROCm GPU tests at the `feat/hy41-gfx1151-hillclimb` tip).

## Register-spill discipline on RDNA 3.5 (`gfx1151`)

- Every kernel in `src/models/hy4_flash/rocm/*.o` must compile with **zero register spills** (`private_segment_fixed_size == 0` / `vgpr_spill_count == 0`). Inspect AMDGPU metadata via `llvm-readobj --notes` on the compiled object files after any kernel edit.
- Do not enable `kColumns = 2` for `kParts = 8` in `fitq2_rows_kernel` (`M = 17..32`): it hits the 256-VGPR ceiling on `kFineWords >= 3` decoders (`Fq3p5`+) and spills 8 bytes, regressing batched `o_proj` throughput.
- Keep `run_window_kernel` at `8` waves (`kWindowKeyTiles = 5`, `kColumns = 4`) with `a.k.ld_val` `+64` padding when divisible by `512`. Widening `run_window_kernel` to 16 waves doubles `Q` loads and barrier overhead (`+90 ms` on 4K prefill).
- Keep `swiglu_rotate_rows_fp16_kernel`, 1-pass `expert_sum_rotate_fp16_kernel`, and `rotate_rows_fp16_fused_kernel` gated to decode (`T <= 32`) or wide `K >= 8192`: applying them at `T = 4096` regresses prefill by `~72 ms` due to recomputed `expf` and reduced block parallelism.
- `WARPGRID_HY4_PROFILE=1` disables HIP graph capture. Always collect real decode numbers with profiling off, and run stage profiling separately.

## Model and runtime work

A successful load is the baseline. Match the exact device, workload, required features, input length, reply reserve and concurrency to the engine and weight format. Count shared memory once. Check revisions, hashes, tokenizer, draft heads and licence terms before downloading.

- Reproduce benchmark controls for comparisons. For normal use, verify the release card's sampling, stopping rules, chat template and actual server behaviour. Keep supported tools, reasoning, audio and vision available. Test each through the intended interface.
- Evaluate credible hardware-specific engines alongside general runtimes. Separate engine gains from changes in quantisation. If a kernel is missing, identify the operation, shape, type, dispatch and build target. Check flags, drivers and upstream patches. When in scope, build or tune it, verify dispatch and compare correctness and speed to a reference.
- Inspect cache and recurrent state layout. Reserve working buffers, other requests and headroom. Test Q8 or FP8 cache against a reference where viable. Separate allocated capacity, actual input and tested recall. A short launch test sets no context ceiling.
- For mixtures of experts, measure routing during prompt processing and generation before fixing placement. Check how many fit, transfers, hit rates, stalls and contention. Consider CPU, GPU and NPU splits including their transfer costs.
- Compare plain decoding with supported multi-token prediction (MTP) and compatible draft heads such as DFly2.1, DFlash or DSpark. Inspect the checkpoint, conversion and tokenizer first. Record acceptance, output agreement, memory and end-to-end speed.
- Repeat close results. Retest the best combination with required features together. Report time to first token, prompt and generation rates separately, peak memory, useful context and quality. For concurrent users, include queueing and latency per user alongside aggregate throughput.

Finish performance work by answering: **What useful capability or performance did we leave on the table, and what evidence justifies that choice?**
