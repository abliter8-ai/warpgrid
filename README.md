**Agents** · Read [AGENTS.md](./AGENTS.md) before setup. [Project data](./docs/abliter8/repo.json)

![warpgrid on AMD Strix Halo ROCm. Sixteen of 512 routed experts activate per token in each mixture-of-experts layer.](./docs/abliter8/hero.png)

# warpgrid

Serve **Tencent Hy4.1-flash (185B total, 10B active)** in compressed FITQ 2.0 (`3.05 bpw`, `83.58 GiB`) on a **128 GB AMD Strix Halo** workstation with 100% memory-resident Engram tables, DFly2.1 speculative drafting, 27-layer vision, and `4 x 262K` FP8 context — booting in **42–43 seconds** (nearly half upstream's 81–86 s) and reading fresh prompts at **1,006 tok/s at 3.7K** through **882 tok/s at 120K** with **zero GPU register spills**.

Keeping all `83.58 GiB` of weights and INT4 Engram tables resident requires ~`95.4 GiB` of unified memory (128 GB Strix Halo; 64 GB variants cannot hold this pack resident without NVMe offload). Real-world reply speed with default sampling (`temperature=0.6`) and thinking enabled sits at **25–33 tok/s** solo and **60.5 tok/s** across 4 mixed streams — lower than greedy (`temperature=0`) non-thinking boilerplate code peaks.

This is the [abliter8-ai](https://github.com/abliter8-ai) fork of [cglab-public/warpgrid](https://github.com/cglab-public/warpgrid/tree/4ab1566481e69be2c56c0b9064396516c82a1379) (`feat/hy41-gfx1151-hillclimb`), focused on zero-spill AMD RDNA 3.5 (`gfx1151`) ROCm performance for `Hy4.1-flash` FITQ 2.0. All other upstream backends (NVIDIA CUDA, Apple Metal 4, AMD CDNA 4 `gfx950`) and multi-model recipes remain intact — see [BENCHMARKS.md](./BENCHMARKS.md), [RECIPES.md](./RECIPES.md), and [CLI Reference](./docs/CLI_REFERENCE.md).

## How it compares against base WarpGrid and Crucible

All three FITQ 2.0 runs were measured on the same 128 GB AMD Strix Halo (Radeon 8060S, ROCm 7.2.4, `4 x 262K` FP8 KV, 100% RAM-resident INT4 Engram, Vision and tools enabled). Upstream Crucible `v0.59.1` EXL3 figures are from the [published Crucible v0.59.1 release](https://github.com/jaedync/crucible-strix-halo/releases/tag/v0.59.1) on Strix Halo 128 GB.

Compares cold prompt reading (prefill) on the same 128 GB AMD Strix Halo (Radeon 8060S, ROCm 7.2.4) across four engine builds: this fork (auto chunk=4096, 3.7K HTTP), upstream WarpGrid (2K HTTP, chunk=1024), abliter8 Crucible v0.59.1 FITQ 2.0 (4K HTTP), and upstream Crucible v0.59.1 EXL3-4.0bpw release baseline (4K). Full boot, decode, and quality figures follow in the table.

![abliter8 WarpGrid reached 1,006 tok/s cold prefill, ahead of upstream WarpGrid (986), abliter8 Crucible FITQ 2.0 (910), and upstream Crucible EXL3 (706).](./docs/abliter8/engines.png)

| Engine and format | Cold prefill (tok/s) | Cold boot | Plain c=4 | 4x10 quality |
| --- | --- | --- | --- | --- |
| abliter8 WarpGrid (FITQ 2.0, this fork) | 1006.0 | 41-44 s | 60.9-62.5 tok/s | 37/40 (92.5%) |
| Upstream WarpGrid 4ab1566 (FITQ 2.0) | 986.0 | 81-86 s | 54.1-59.2 tok/s | 35/40 (87.5%) |
| abliter8 Crucible v0.59.1 (FITQ 2.0) | 909.8 | 53 s | 58.8 tok/s | 35/40 (87.5%) |
| Upstream Crucible v0.59.1 (EXL3 4.0bpw) | 705.6 | not reported | 50.3 tok/s | not run |

Moving from Crucible EXL3 to FITQ 2.0 lifts prompt reading by +29% in Crucible and +43% in this WarpGrid fork while cutting cold boot to 42 seconds and keeping all 545 kernels spill-free. [Tested kernel revision](https://github.com/abliter8-ai/warpgrid/tree/c83efa10bb8a6521e9a4b5f6bd788978a37dd0de)

| Metric | Upstream Crucible `v0.59.1` (`EXL3 4.0bpw`) | [abliter8 Crucible](https://github.com/abliter8-ai/crucible-strix-halo/tree/feat/hy4flash-fitq2-v0591) (`FITQ 2.0`) | Upstream WarpGrid (`4ab1566`, `FITQ 2.0`) | **abliter8 WarpGrid (`c83efa1`, this fork)** |
| --- | ---: | ---: | ---: | ---: |
| GPU register spills | — | **0** (`303` kernels) | 4 (`243–365` vspill) | **0** (`545` kernels) |
| Cold startup | — | 53 s | 81.3–86.1 s | **41.4–43.6 s** |
| Cold prefill (`2K–4K`) | 705.6 tok/s | 909.8–913.9 tok/s | 986.0–994.4 tok/s | **1,006.0 tok/s** (`1,012.6` pure 4K) |
| Cold prefill (`~30K–32K`) | 643.8 tok/s | 866.2 tok/s | 903.6–914.9 tok/s | **958.4 tok/s** (`939.1` @ 60K, `882.0` @ 120K) |
| Plain solo decode (`c=1`, no draft) | 16.5 tok/s | 20.8–21.0 tok/s | 22.8 tok/s | **22.9–23.0 tok/s** |
| Plain batched decode (`c=4`, no draft) | 50.3 tok/s | 58.8 tok/s | 54.1–59.2 tok/s | **60.9–62.5 tok/s** |
| Drafted solo code (`temp=0`, think off) | — | 42.0 tok/s | 49.0 tok/s *(boilerplate)* | **41.8–46.4 tok/s** (`47.9` boilerplate) |
| Drafted `c=4` code (`temp=0`, think off) | 65.2 tok/s | 75.9 tok/s | 68.4–105.5 tok/s | **78.0 tok/s** (`105.1` boilerplate) |
| Drafted `c=4` thinking (`temp=0`) | — | 52.8 tok/s | 69.8 tok/s | **74.1 tok/s** (`74.9` at `draft-k 5`) |
| Realistic daily (`temp=0.6`, think on) | — | — | — | **24.9–33.0 solo · 60.5 `c=4`** |
| Frozen 16K `4×10` quality | — | 35/40 (`87.5%`) | 35/40 (`87.5%`) | **37/40 (`92.5%`)** |

### Real-world stock Crucible comparator (EXL3 4.10 bpw + NVMe Engram)

An independent Strix Halo run on **stock Crucible** serving **Honkware EXL3 4.10 bpw + auto-attached BF16 DFly2-LC + BF16 NVMe Engram** recorded three live turns:

| Turn | Prefill | Decode (with BF16 DFly2-LC) | Duration |
| --- | ---: | ---: | ---: |
| Turn 1 | 586.0 tok/s | 40.2 tok/s | 14.0 s |
| Turn 2 | 620.4 tok/s | 22.8 tok/s | 90.7 s |
| Turn 3 | 498.8 tok/s | 34.4 tok/s | 48.2 s |

**Why our `3.05 bpw` FITQ 2.0 build pulls ahead on a 128 GB Strix Halo:**

1. **Prompt reading is 1.6×–2.0× faster (`958–1,006` vs `499–620 tok/s`):** Moving from `4.10` to `3.05 bpw` cuts main weight traffic across the 256 GB/s LPDDR5X bus by ~26–34%, and pairing FITQ 2.0 with our zero-spill 4K-chunk prefill kernels roughly halves cold prompt wait times. Keeping the `33 GB` INT4 Engram tables in unified RAM also removes SSD sensitivity on slower drives, though we have not yet run a controlled RAM-vs-NVMe Engram A/B on identical weights.
2. **Higher worst-case decode floor (`23.0` plain vs `16.5 tok/s` plain):** On Turn 2 above (`90.7 s`), lower draft acceptance on a harder prompt pulled stock Crucible EXL3 down to `22.8 tok/s` *even with drafting on*. On this WarpGrid FITQ 2.0 fork, the **undrafted floor alone is already `23.0 tok/s`** — matching that drafted low point before DFly2.1 adds any speedup — while realistic `temp=0.6` thinking-on turns run `24.9–33.0 tok/s`, Cheblan P1–P6 averages `41.7 tok/s`, and greedy code reaches `41.8–47.9 tok/s`.
3. **The honest trade-off:** EXL3 `4.10 bpw` + BF16 NVMe Engram carries higher weight precision and frees up ~33 GB of RAM for desktop apps (on a fast NVMe SSD, asynchronous Engram prefetching and row caching can hide most Engram lookup latency during decode anyway). On a dedicated 128 GB Strix Halo, `3.05 bpw` FITQ 2.0 + RAM INT4 Engram still leaves `~25 GiB` free with `4 × 262K` FP8 KV, roughly doubles prompt-reading speed, and retains **`37/40 (92.5%)`** on the frozen 16K `4×10` suite (isolated BF16-vs-INT4 Engram recall and RAM-vs-NVMe deltas have not yet been ablated).

## What changed on AMD Strix Halo

| Area | Upstream (`4ab1566`) | This fork (`c83efa1`) | Measured effect |
| --- | ---: | ---: | --- |
| AMDGPU register spills (`hy4_flash/rocm/*.o`) | 4 spills (`243–365` vspill) | **0 spills** (`545` kernels) | Eliminates scratch-memory stalls in `gemm_kernel` and `fused_weights_kernel` |
| Cold startup (`83.58 GiB` weights + `33 GB` Engram) | 81.3–86.1 s | **41.4–43.6 s** | `-48%` via 16-thread expert packing + 8-thread double-buffered async Engram load |
| Default prefill chunk (`128 GB` UMA) | `1024` | **auto `4096`** | `+17.0%` profiled 4K prefill (`861.2 -> 1,007.9 rows/s`); `1,012.6 tok/s` unprofiled |
| Sliding-window attention V-stride (`attn_run.hip`) | unpadded | **`+64` pad on `mod 512`** | `-64 ms` (`-14.4%`) across `run_window` + `run_value` on 4K prefill |
| MoE expert dispatch (`fitq2.hip`) | runtime `switch(code)` | **uniform-code typed kernels** | `-40 ms` across 41 uniform MoE layers (`Fq2p5` / `Fq3` / `Fq3p5`) |
| Decode micro-fusions (`kernels.hip`, `fitq2.hip`) | multi-pass | **split-K `ihc_pre`, 1-wave `moe_act`** | Plain `c=4` decode `54.1–59.2 -> 60.9–62.5 tok/s`; `c=1` prose `+6.4%` |

## How fast does it read prompts?

Time spent reading a brand-new prompt before the first word appears (**prefill**) dominates agentic and long-document workflows.

Measured end-to-end over HTTP on a single 128 GB Strix Halo (Radeon 8060S, ROCm 7.2.4) with auto-selected chunk=4096, 4x262K FP8 KV cache, resident INT4 Engram tables, and unique prompts per depth (0 cached tokens except 20 boilerplate tokens at 7.4K).

![Cold HTTP prompt reading reached 1,005.98 tok/s at 3.7K tokens and stayed at 882.02 tok/s at 120.5K tokens.](./docs/abliter8/prefill.png)

| Prompt depth | Cold HTTP prefill (tok/s) | Wait to first token |
| --- | --- | --- |
| 3,719 tokens | 1006.0 | 3.7 s |
| 7,399 tokens | 984.2 | 7.5 s |
| 21,799 tokens | 951.8 | 22.9 s |
| 29,479 tokens | 958.4 | 30.8 s |
| 59,759 tokens | 939.1 | 63.6 s |
| 120,479 tokens | 882.0 | 136.6 s |

Prompt reading stays above 939 tok/s all the way to 60K tokens (63.6 s wait) and 882 tok/s at 120K tokens (136.6 s wait). Pure engine-only 4K prefill without HTTP overhead measures 1,012.6 tok/s. [Tested kernel revision](https://github.com/abliter8-ai/warpgrid/tree/c83efa10bb8a6521e9a4b5f6bd788978a37dd0de)

## How fast does it write replies?

Upstream WarpGrid's [standard benchmark suite](./bench/README.md) measures prose and code separately over HTTP with **`temperature=0`, thinking disabled, and a unique prefix per request**. We report those upstream-comparable rows alongside **real-world day-to-day runs** (`temperature=0.6`, `top_p=0.95`, thinking enabled, plus deep 29K-token context) so you can compare directly against upstream and still know what to expect in daily use.

### Single user (`c=1`)

Compares single-user (c=1) wall-clock generation speed with DFly2.1 drafting (draft-k 4, balanced default) against plain decoding (draft-k 0) across both upstream-comparable greedy (temp=0) runs and realistic default-sampling (temp=0.6, top_p=0.95, thinking on) runs on 512-token completions.

![DFly2.1 drafting lifted single-user speed from 23 tok/s plain to 30-42 tok/s greedy and 25-29 tok/s under default temp=0.6 sampling.](./docs/abliter8/solo.png)

| Workload | DFly2.1 (k=4) (tok/s) | Plain (k=0) (tok/s) |
| --- | --- | --- |
| Code · thinking off · temp 0 | 41.8 | 22.9 |
| Maths · thinking on · temp 0 | 40.4 | 23.0 |
| Prose · thinking off · temp 0 | 30.3 | 23.0 |
| Code · thinking on · temp 0 | 30.2 | 23.0 |
| Code · thinking on · temp 0.6 | 29.1 | 23.0 |
| Prose · thinking on · temp 0.6 | 24.9 | 23.0 |

Greedy non-thinking code matches upstream benchmark style (41.8 tok/s on complex code, up to 46.4 tok/s at draft-k 6 and 47.9 tok/s on boilerplate). Expect 25-29 tok/s solo in real short-prompt chats (and 33.0 tok/s at 28.7K context) with temperature 0.6 and thinking enabled. [Tested kernel revision](https://github.com/abliter8-ai/warpgrid/tree/c83efa10bb8a6521e9a4b5f6bd788978a37dd0de)

### Four concurrent streams (`c=4`) and draft-depth sweep

All speculative settings (`draft-k 4..7`) matched plain (`draft-k 0`) **byte-for-byte on 3/3 greedy parity checks** (prose, code, maths).

| Setting | `c=1` Code (greedy) | `c=1` Prose (greedy) | `c=1` Maths think (greedy) | `c=4` Code agg (greedy) | `c=4` Prose agg (greedy) | `c=4` Code think agg (greedy) | Best for |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `draft-k 0` (plain) | 22.9 tok/s | 23.0 tok/s | 23.0 tok/s | 60.9 tok/s | 62.5 tok/s | 62.5 tok/s | Baseline parity / zero draft overhead |
| **`draft-k 4` (recommended)** | 41.8 tok/s | **30.3 tok/s** | 40.4 tok/s | **78.0 tok/s** | 69.7 tok/s | 74.1 tok/s | **Best balanced default** (`105.1 tok/s` on boilerplate code) |
| `draft-k 5` | 40.6 tok/s | 26.7 tok/s | 41.7 tok/s | 72.0 tok/s | **72.2 tok/s** | **74.9 tok/s** | Multi-user reasoning and prose |
| `draft-k 6` | **46.4 tok/s** | 25.6 tok/s | 40.8 tok/s | 77.7 tok/s | 68.5 tok/s | 72.6 tok/s | Solo coding (`31.5 tok/s` thinking-on code) |
| `draft-k 7` | 44.6 tok/s | 25.4 tok/s | **44.1 tok/s** | 70.3 tok/s | 62.3 tok/s | 66.5 tok/s | Solo maths reasoning (slower at `c=4`) |

**Realistic daily use (`draft-k 4`, `temperature=0.6`, `top_p=0.95`, thinking enabled):**
- Single user: **24.9 tok/s** wall (`25.1` decode) on prose, **29.1 tok/s** wall (`29.2` decode) on code, and **33.0 tok/s** sustained decode at **28.7K context** (after a 30.2 s cold prefill).
- Four concurrent diverse prompts (`c=4` mixed): **60.5 tok/s** aggregate (`15.1–21.0 tok/s` per stream, `2,048` tokens in `33.8 s`).

**Cheblan P1–P6 solo sterile suite (`draft-k 4`, `temperature=0`, `n=3` trials, 256 tokens):**
- **41.70 tok/s** EN grand mean (`P1–P3, P5–P6`; `41.77 tok/s` across all 6 including Russian `P4` at `42.09 tok/s`, peaking at `54.26 tok/s` on `P6`).
- Cold TTFT `346.7 ms` / warm prefix-cached TTFT `74.7 ms`; `6/6` prompts `100%` SHA-256 bit-identical across warm trials (`4/6` identical even across cold-vs-prefix-cached FP8 KV boundaries).

## Does answer quality hold up?

Frozen 4x10 evaluation (40 tasks across LiveCodeBench v6, MATH-500, MMLU-Pro STEM, and IFEval + Tool calling) run at concurrency 4 with a 16,384-token budget and 600-second timeout per item on Radeon 8060S (draft-k 4, auto chunk=4096, FP8 KV, resident INT4 Engram).

![37 of 40 correct overall (92.5%): 10/10 on maths and STEM knowledge, 9/10 on instructions and tools, and 8/10 on coding.](./docs/abliter8/tasks.png)

| Task | Passed |
| --- | --- |
| Maths (MATH-500) | 10 / 10 |
| Science and technical knowledge (MMLU-Pro STEM) | 10 / 10 |
| Following instructions and using tools (IFEval + Tool) | 9 / 10 |
| Coding (LiveCodeBench v6) | 8 / 10 |
| **Total** | **37 / 40** |

37 of 38 completed items passed (97.4%, zero truncation stalls). All 4/4 tool-calling items passed; the 2 coding misses hit the 600 s per-item timeout and 1 instruction item missed a strict lipogram constraint. Ten questions per category is a compact check — test your own workload before deploying. [Tested kernel revision](https://github.com/abliter8-ai/warpgrid/tree/c83efa10bb8a6521e9a4b5f6bd788978a37dd0de)

- **Exact greedy parity:** `3/3` byte-identical outputs (`content` + `reasoning`) between plain (`draft-k 0`) and drafted (`draft-k 4, 5, 6, 7`) across prose, code, and maths.
- **Vision and tools:** Solid red `128×128` PNG identified cleanly as `"Red"`; strict `get_weather` tool call returned valid JSON (`finish_reason="tool_calls"`), plus `4/4` tool-calling passes inside the `4×10` suite.

## Build and verify the kernels

Linux x86_64 with ROCm 7.x (`hipcc`, `hipBLAS`, `hipBLASLt`, `liburing`), `g++` (C++20), and an AMD `gfx1151` GPU. Runs in under two minutes with zero model downloads.

```sh
git clone -b feat/hy41-gfx1151-hillclimb https://github.com/abliter8-ai/warpgrid.git
cd warpgrid
make -j16 ROCM=1 ROCM_ARCH=gfx1151 warpgrid tests/test_host \
  tests/test_hy4_flash_rocm tests/test_hy4_flash_rocm_kv tests/test_hy4_flash_rocm_vision
./tests/test_host
./tests/test_hy4_flash_rocm
./tests/test_hy4_flash_rocm_kv
./tests/test_hy4_flash_rocm_vision
```

Expect `Host tests: 741 passed, 0 failed`, `Hy4Flash ROCm kernels: 62 PASS, 0 FAIL`, `Hy4Flash ROCm KV: 11 PASS, 0 FAIL`, and `Hy4Flash ROCm vision: 10 PASS, 0 FAIL` (`824/824` total). This verifies bit-exact single-row vs batched kernel parity. [Check the source](https://github.com/abliter8-ai/warpgrid/tree/c83efa10bb8a6521e9a4b5f6bd788978a37dd0de)

## Serve `Hy4.1-flash` on Strix Halo 128 GB

Requires ~`84 GiB` of disk space for [`abliter8-ai/Hy4.1-flash-FITQ2-3.05bpw`](https://huggingface.co/abliter8-ai/Hy4.1-flash-FITQ2-3.05bpw) and a 128 GB AMD Strix Halo running Linux with ROCm 7.2+.

```sh
./warpgrid \
  --model /path/to/Hy4.1-flash-FITQ2-3.05bpw \
  --host 127.0.0.1 \
  --port 8758 \
  --max-slots 4 \
  --max-seq-len 262144 \
  --draft-k 4
```

Confirm GPU residency, auto-selected `chunk=4096`, DFly2.1 drafting, and Vision in the startup log:

```text
[hy4_flash] ready in 42.9 s: VRAM 95.38 GiB (25.08 free), GTT 0.02 GiB, slots=4 seq=262144 chunk=4096 kv=fp8 dfly_k=4 vision=on
```

Verify active speculative drafting on live requests by checking `spec=dspark(mean_a=...)` in server logs or `GET /status`.

## What did not work (reverted)

Recording failed experiments saves the next engineer an evening:

- **16-wave `run_window_kernel`:** Doubling active waves from 8 to 16 cut `Q` reuse in half, doubled `Q` memory reads and barrier syncs, and regressed `run_window` by **`+89.6 ms`** on 4K prefill (`409.8 -> 499.3 ms`). Keeping 8 waves and adding `+64` V-stride padding cut `run_window` to **`350.9 ms`** instead.
- **`kColumns = 2` at `kParts = 8` in `fitq2_rows_kernel`:** Hit the 256-VGPR ceiling on `kFineWords >= 3` decoders (`Fq3p5`+), spilling 8 bytes and dropping batched `c=4` code throughput from `105.5` to `101.3 tok/s`. Reverted to `kParts < 8` (`0` spills).
- **Prefill-width (`T = 4096`) fused SwiGLU, 1-pass expert sum, and single-block row rotation:** Recomputing `expf` twice and reducing block parallelism added **`+72 ms`** on 4K prefill (`moe_shared +28.5 ms`, `attn_proj +19.7 ms`, `moe_sum/latent +23.6 ms`). Keeping those fusions gated to decode (`T <= 32`) kept both wins.

## What we left on the table

**What useful capability or performance did we leave on the table, and what evidence justifies that choice?**

1. **Higher default `draft-k` (`5` or `6`):** `draft-k 6` lifts greedy solo coding to `46.4 tok/s`, and `draft-k 5` lifts `c=4` thinking to `74.9 tok/s`, but both slow solo prose by `12–15%` (`30.3 -> 25.6–26.7 tok/s`). We keep `--draft-k 4` as the recommended default and expose `5` and `6` as workload options.
2. **Lossy KV/weight shortcuts or dropping Engram/Vision:** We kept full 262K FP8 KV, 100% resident INT4 Engram tables, 27-layer ViT vision, strict tool calling, and byte-exact greedy batch-invariance across all 824 unit tests rather than trading accuracy or capabilities for synthetic decode gains.
3. **29K-context plain (`k=0`) decode measurement:** The 29K-context decode row in the single-user chart compares measured `temp=0.6` drafted decode (`33.0 tok/s`) against the short-prompt plain reference (`22.9 tok/s`); plain `k=0` at 29K was not measured separately because sliding-window + sparse global attention keeps KV read cost nearly flat at that depth.

## Help, upstream credits and licence

- Report issues on [abliter8-ai/warpgrid issues](https://github.com/abliter8-ai/warpgrid/issues) with your GPU model, unified RAM size, ROCm version, commit SHA, exact command, and sanitised logs. For security issues, see [SECURITY.md](./SECURITY.md). For contribution rules, see [CONTRIBUTING.md](./CONTRIBUTING.md).
- Upstream engine and all non-`hy4_flash` backends: [cglab-public/warpgrid](https://github.com/cglab-public/warpgrid/tree/4ab1566481e69be2c56c0b9064396516c82a1379) (Apache-2.0).
- Apache License 2.0 — see [LICENSE](./LICENSE). Model weights carry their own licence terms; check [`abliter8-ai/Hy4.1-flash-FITQ2-3.05bpw`](https://huggingface.co/abliter8-ai/Hy4.1-flash-FITQ2-3.05bpw) before redistribution.
