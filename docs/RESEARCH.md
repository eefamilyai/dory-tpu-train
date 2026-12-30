# Dory 2.0 TPU run: research log

Kept by Claude. It started on 2026-12-30 and is updated as results come in. All times are UTC.

**Hardware:** GCP TPU v6e-4 (europe-west4-a), 4 chips with 32 GB HBM each, one TensorCore per chip.

**Stack:** venv312 with torch 2.15.0+cpu, torch_tpu 0.3.0 (DeferAndFuse), jax 0.12.1, tokamax 0.0.19, datasets 5.2.0.

**Model:** Dory 2.0 4B, 52 layers: 23 GDP (gated DeltaProduct, m=3), 23 MLP and 6 attention.
- Layout: 14 input layers, 24 recurrent layers looped 1-4 times, 14 output layers.
- GDP heads: 96 value heads (V=32) and 8 key heads (K=64). The delta rule runs over L = 3·T = 3072 per sequence.

**Training:**
- 4 ranks × accum 2 × batch 1 × seq 1024 = 8192 tokens per step.
- One layer group (~170M params) trains at a time and rotates every 40 steps.

---

## 1. Where the time goes (live profile of rank 0, 6 s, 2026-12-30 ~03:05)

The device was busy 91% of the window. Device time by category:

| category | share | what it is |
|---|---|---|
| custom-call | **60.8%** | almost all tokamax GDN-2 delta-rule kernels (attention kernels ~0.2%) |
| data formatting | 14.1% | copies/transposes, see section 1.1 |
| convolution fusion | 9.3% | the actual dense matmuls (projections, MLPs) |
| loop fusion | 5.3% | elementwise |
| broadcast | 4.2% | |
| reduce | 2.9% | |
| everything else | ~3% | |

- **GDN-2 kernel:** forward 3.53 ms and backward 5.16 ms per GDP layer call, for 96 heads × 3072 steps.
- **Launch counts:** in 6 s, ~510 forward launches and ~220 backward launches. Forward calls outnumber backward because of checkpoint recompute and the no-grad layers below the trained group.
- **MFU:** ~19.2 useful GFLOP per token. At 6.4k tok/s that is about **3.4%** of v6e peak (918 TFLOP/s per chip).
- **Why so low:** the GDN kernels are latency-bound on tiny dependent matmuls, and the matrix unit (256×256) is mostly idle. The real matmuls take only 9% of the time.

### 1.1 What the non-kernel time is (`xp_fmt.py`, same profile)
Most of it is glue around the GDN-2 kernel, which tokamax's wrapper does outside the kernel:

| op | time in 6 s | why |
|---|---|---|
| transposes / as_strided / slice_backward on `[1, 96 chunks, 32, 96 heads, 32]` | ~380 ms (**6.9%**) | `_chunkify` / `_unchunk`: [B,T,H,D] (token-major) to [B*H, chunks, 32, D] (head-major) and back, for 6 inputs in forward and 7 inputs + 6 grads in backward |
| reduce_window_sum on `[96, 96, 32, 64]` | 117 ms (2.1%) | `jnp.cumsum(g)` inside each chunk, on g **broadcast over K=64**: 64x redundant, because Dory's decay is one scalar per head |
| reduce sum `[96, 96, 32]` + mul `[96, 96, 32, 64]` | 130 ms (2.4%) | backward of that broadcast (sum dg over K) |
| repeat_interleave_backward `[3072, 8, 64]` | 53 ms (1%) | 8 key heads repeated to 96 for the kernel |
| reshape `[1024, 9216]` | ~105 ms (1.9%) | v/w for the m=3 DeltaProduct steps interleaved into the sequence |

- **Total:** about **12-14%** of device time is GDN glue, on top of the kernel's 61%. The GDP delta rule is about 75% of all chip time.
- **Real matmuls** (projections, MLPs, LM head: "convolution fusion") are only 9.3%.
- **Standalone:** forward is 5.34 ms with the wrapper, against 3.53 ms for the kernel alone in training, so the glue costs ~1.8 ms per forward call.

---

## 2. Trials on the live run

| trial | result | lesson |
|---|---|---|
| `--log-every 25` (fewer host syncs) | kept, ~+3-5% | |
| cached loop-conditioning input | kept, neutral | |
| GDN-2 bf16 + chunk 64 + lazy (stride-0) inputs | **NaN** in the first steps | chunk 64 is numerically broken for this kernel under strong decay (see 3.2). Bring switches up one at a time. |
| no checkpointing for loops / output layers | **OOM** after a group switch | memory depends on where the trained group sits (a low group means backward crosses almost every layer) |
| tokamax `gated_delta_net` with native 8→96 GQA (`DORY_GDN_GROUPED=1`) | exact (~1e-6 vs the old kernel, 1e-7 vs float64). 1.4x faster fwd+bwd in isolation, but **x0.99 end-to-end** (same 550 steps: 948 s vs 962 s) | see below |

**Lessons from the grouped-kernel trial:**
- **Compare runs on identical steps.** Every relaunch from the same save replays the same steps, with the same loops and groups. Recover the time per 25-step segment from `train_log.jsonl` (`/tmp/dory/grp_ab.py`).
- **Don't trust the running average after a restart.** The `tokens_per_s` running average includes compile time, which made a wash look 28% slower.
- **Under DeferAndFuse, an output nobody uses never runs.** My first forward-only timings measured nothing because the outputs were dropped.

---

## 3. Kernel research

### 3.1 Heads per grid step: `_MAX_TB = 16` in tokamax GDN-2
- **The cap:** `tokamax/_src/ops/experimental/gdn2/pallas_mosaic_tpu_kernel.py` packs at most 16 (batch·head) rows into each grid step (`_select_tb`). The backward module aliases the same function.
- **Our grid:** (96/16 = 6, 3072/32 = 96 chunks), so 576 small sequential steps per call. v6e has one TensorCore, so all grid steps run one after another.
- **Why a bigger group should help:** each row is independent. With 48 or 96 rows per step the same work runs in 192 or 96 fuller steps, which amortizes per-step latency.
- **Footprint at tb=96, chunk 32:** about 8 MB of blocks (~17 MB double-buffered), under the scoped VMEM limit.
- **CPU check (interpret mode):** tb ∈ {16, 24, 32, 48, 96} gives **identical** outputs and gradients, with max difference ≤ 3e-7 (rounding).
- **The patch:** replace `_select_tb` in both modules before the first trace (see `gdn2_tb_bench.py`). If it pays off in training, it is a few lines in `dory2_torchtpu.py` behind an env switch.
- **TPU result** (2026-12-30 04:02, chip 0, real layer-25 inputs, T=3072, chunk 32):

  | tb (rows per grid step) | fwd ms | fwd+bwd ms | vs tb16 |
  |---|---|---|---|
  | 16 (stock) | 5.34 | 11.81 | identical |
  | 24 | 5.28 | 11.62 | identical |
  | 32 | 5.25 | 11.55 | identical |
  | 48 | 5.23 | 11.50 | identical |
  | 96 | out of VMEM even at 100 MiB | | |

  - At the default scoped VMEM limit, anything above 16 fails to compile (`CompileTimeScopedVmemOom`). So does chunk 64 at fp32.
  - **Conclusion: only 2.6% faster. Per-grid-step overhead is not the bottleneck; the work inside each step is. Not applied.**

### 3.2 GDN-2 at chunk 64 is wrong under strong decay
- With synthetic gates down to about -60 per step, chunk 64 output differs from chunk 32 by **60% relative**.
- The forward computes `g_c = cumsum(g)` inside each chunk. Over 64 steps (~21 decay steps of up to -26 on real data) the exponentials leave the fp32 range.
- This is the likely cause of the bf16/chunk-64 NaN. **Keep chunk 32 for GDN-2.**
- The old kernel is also inaccurate at chunk 32 for very harsh gates: 35% error vs float64 at gate -94. Real gates (min about -26) are fine.
- The tokamax `gated_delta_net` op (scalar gate, `safe_gate`) stays exact at -94. The real-gate check at c64 is in the pause benchmark.

### 3.2b Why chunk 64 breaks, and a risk at chunk 32
- **Where it fails:** `_decayed_gram` factors `exp(g_i - g_j)` as `exp(g_i - g0) * exp(g0 - g_j)`, with g0 the first token of the chunk, and clamps at 80.
- **The underflow:** when the decay accumulated inside one chunk passes ~87, `exp(g_i - g0)` underflows to 0 in fp32. Two late tokens that should weight each other ~1 then get 0.
- **Chunk 64 vs 32:** chunk 64 doubles the decay a chunk can accumulate, so it fails first.
- **Risk at chunk 32:** a layer whose gates accumulate more than ~87 within 32 positions would be silently wrong at chunk 32 too. The sequence is 3 x 1024 positions, because of the DeltaProduct steps. `gdn2_prec_bench.py` prints the worst within-chunk decay of the captured layer.
- **To do:** check the other layers' gates.

### 3.2b-2 Confirmed: the stock GDN-2 kernel is wrong on strong-decay heads (2026-12-30 05:30)
- **How it was measured** (`layer_scan.py` + `exact_check.py`):
  - Inputs: every GDP layer's real delta-rule inputs, from the step-57651 weights at loops=1 on a Chinese web text and a math reasoning trace.
  - Reference: the model's own torch `delta_rule` run in **float64**.
  - The torch delta rule in fp32 matches that reference to 2.6e-7 to 5.7e-7, so the original code is exact.

| layer input | max decay in one 32-step chunk | heads > 87 | GDN-2 c32 layer error | GDN-2 c16 | worst head |
|---|---|---|---|---|---|
| math, layer 5 | 295 | 1/96 | 5.8e-2 | 3.2e-2 | h58: **71%** wrong |
| math, layer 6 | 359 | 1/96 | **2.1e-1** | 1.2e-1 | h6: 51% |
| zh, layer 5 | 301 | 1/96 | 7.1e-2 | 4.0e-2 | h58: **75%** |
| zh, layer 6 | 140 | 2/96 | 8.5e-2 | 2.4e-2 | h6: 21%, h89: 6.5% |
| math, layer 2 | 100 | 1/96 | 5.2e-3 | 1.8e-7 | h31: 10% |
| math, layer 10 | 17 | 0/96 | 7.4e-5 | 3.1e-7 | fine |

("layer N" = the Nth GDP layer call.)

- **Cause:** the factored `exp(g_i - g0) * exp(g0 - g_j)` in `_decayed_gram` underflows or clamps once the decay inside a chunk passes ~87 (3.2b). A few "fast-forgetting" heads do exactly that.
- **Chunk 16 is not a fix:** it only helps where the decay per 16 steps stays under 87.
- **Impact:** since the switch to GDN-2 (night of 2026-12-29/30), training has run a wrong forward and backward on a handful of heads in the early GDP layers. Inference (llama.cpp, or the torch path) computes them exactly.
  - The forgetting check (4.5) uses the exact torch path and still found English loss improving, so the damage so far looks small.
  - But training is fitting the model to the kernel's errors.
- **Candidate fix, same speed:** the tokamax `gated_delta_net` kernel (`DORY_GDN_GROUPED=1`, 3 / 2). On TPU it was exact at gate -94 per step, and in training it ran at the same speed as GDN-2 (x0.99, 02:10-02:29, no NaN). `grouped_check.py` verifies it on these exact inputs: XLA algorithm on CPU, then the Mosaic kernel on chip 0 against the float64 reference.
- **CPU result** (tokamax's XLA implementation, chunk 64, vs float64): every checked layer has error 2.8e-7 to 3.0e-7, worst head ≤ 1.0e-6. That includes layers 5 and 6, where GDN-2 is 50-75% wrong on one head.
- **How long:** the GDN-2 kernel has been in training since step 25,275 (the jump from ~1.6k to ~6k tok/s). That is ~290M of the run's ~345M tokens.
- **End-to-end effect** (`e2e_check.py`, 2026-12-30 06:20-06:32): same weights (step-60.5k save), same 1024-token block, loops=1. Exact torch delta rule vs the GDN-2 kernel (CPU interpret):

  | text | loss, exact (= inference) | loss, GDN-2 kernel (= training) | gap | final hidden-state difference |
  |---|---|---|---|---|
  | Chinese web | 2.5093 | 2.5122 | +0.003 | 9.9% |
  | math reasoning | 0.7710 | 0.7755 | +0.005 | 17% |
  | English web | 2.5920 | 2.6053 | +0.013 | 12% |

  - **The trained weights do slightly better under exact math** (what llama.cpp computes) than under the kernel they were trained with. So the bug has not hurt the model as it will be used.
  - It does mean training optimised a slightly different function: final hidden states differ 10-17%. Gradients for the affected heads were off.
  - The likely cost is somewhat less efficient learning, not damage. With the forgetting check (also exact math) showing small gains, the practical effect so far looks small.
  - **Lesson for the runbook:** validate a kernel against the exact float64 reference on real activations from every layer, not one layer.
- **Chip result and switch** (06:42, `pause_grouped.sh`, chip 0, vs float64):
  - Grouped Mosaic kernel, chunk 64: layer error 1.5e-7 to 2.9e-7, worst head ≤ 7.4e-7 on all 6 checked layers.
  - Stock GDN-2 on the chip showed the same errors as on the CPU (worst heads 10-75%).
  - **Training switched** at 06:42:57 (step 61526, `DORY_GDN_GROUPED=1 DORY_GDN_CHUNK=64`), with no NaN in the first steps.
  - **Speed:** the median 25-step segment after the first 15 min is 32.2 s (6.35k tok/s, n=14), against 34.6-35.1 s (5.8-5.9k) on GDN-2. So the exact kernel is at least as fast.

### 3.2c Matmul precision inside the kernel (tried, failed)
- **The cost:** all 8 forward and 14 backward matmuls use `precision=HIGHEST`. On TPU an fp32 HIGHEST matmul is ~6 bf16 MXU passes, against 3 for HIGH and 1 for DEFAULT ([PyTorch/XLA precision tutorial](https://docs.pytorch.org/xla/master/tutorials/precision_tutorial.html), [Google, "Large Scale Distributed Linear Algebra With TPUs"](https://arxiv.org/pdf/2112.09017): ~6x for fp32).
- **Why it should matter here:** the tiles are tiny (`[16, 32, 64]`) and chained (the inverse is 4 dependent doubling steps). The kernel is probably bound by pass count and latency, not FLOPs, which also fits the poor gain from bigger tiles.
- **Outside evidence:** the SLA paper measured tokamax's KDA kernel 1.7-2.6x faster with bf16 inputs ([arXiv 2611.06828](https://arxiv.org/pdf/2611.06828)).
- **Test:** `gdn2_prec_bench.py` swaps the kernel modules' `jnp` for a proxy whose matmul follows a policy:
  - native HIGH / DEFAULT;
  - explicit bf16x3 or bf16x1;
  - either of those with the (I+T)^-1 inverse kept at HIGHEST.
  It measures error against HIGHEST (CPU interpret mode for the explicit policies) and timing on a chip (next pause).
- **CPU accuracy** (real layer-25 inputs, T=384, chunk 32; RMS relative error vs HIGHEST over out and the 6 grads):

  | policy | error |
  |---|---|
  | x3 (all matmuls bf16x3) | 2.5e-5 to 2.1e-4 |
  | **inv_x3** (inverse kept HIGHEST) | **5.9e-6 to 1.5e-5** |
  | x1 (all bf16) | 1.8e-2 to 9.9e-2: too lossy |
  | inv_x1 | 2.9e-3 to 7.1e-3: borderline, not auto-applied |

- **TPU result** (2026-12-30 05:06, chip 0, real layer-25 inputs, T=3072, chunk 32, tb 16; error = RMS relative vs HIGHEST, worst of out and 6 grads):

  | policy | fwd ms | fwd+bwd ms | speed vs HIGHEST | worst error |
  |---|---|---|---|---|
  | highest (stock) | 5.33 | 11.80 | 1.00x | 0 |
  | native_high (`Precision.HIGH`) | 3.70 | 7.89 | 1.50x | 5.2e-4 |
  | native_default | 3.34 | 7.21 | 1.64x | 1.2e-1 (= bf16x1) |
  | **x3** (explicit bf16x3 everywhere) | **3.72** | **7.72** | **1.53x** | **2.1e-4** (dk) |
  | inv_x3 (inverse kept HIGHEST) | 4.46 | 8.45 | 1.40x | 1.4e-5 |
  | x1 | 3.32 | 7.10 | 1.66x | 1.2e-1 |
  | inv_x1 | 4.01 | 7.29 | 1.62x | 7.6e-3 |

  - **Pass count was the bottleneck:** 6 passes down to 3 gives 1.53x, but 3 down to 1 only adds 8% more.
  - **The inverse alone is expensive:** keeping its 4 chained doubling steps at HIGHEST costs 0.7 ms of the 7.7.
  - **Native HIGH is less accurate than the explicit split:** Mosaic's own `HIGH` has error ~2.5x the explicit split and is a bit slower.
  - **Chosen automatically: x3.** Error 2e-4 is well under the bf16 rounding of the surrounding model (~4e-3).
  - **Decay check:** the worst within-chunk decay on this layer is 34.8, under the ~87 underflow limit (see 3.2b).
- **Training result: x3 gave a NaN loss** at step 57655, 4 steps after the 05:07 relaunch.
  - The trainer's guard ("loss became non-finite; stopping before saving bad weights") stopped it, so no weights were harmed.
  - `pause_prec.sh` fell back to the stock kernel at 05:09:51. That run passed the same steps (57656: loss 1.29).
  - **Cost:** ~8 min of training (bench 30 s, two compiles).
  - **Lesson:** a one-layer, one-sequence benchmark is not enough to clear a precision change. Errors that are 2e-4 on layer 25 can blow up on another layer or sequence.
  - **Prime suspect:** the WY inverse `(I+T)^-1` by repeated squaring. Its entries can grow very large, so its bf16x3 errors get amplified (inv_x3, which keeps it at HIGHEST, has 15x lower error).
  - `layer_scan.py` tests every GDP layer's real inputs (current weights, Chinese and math text) under highest, x3 and inv_x3 on the CPU before any further try.
- **Switch:** `gdn_prec.py` + `DORY_GDN_PREC=<policy>`, read by `dory2_torchtpu.py` (an experimental patch, not in this repo; the policy that ran made the loss NaN, LESSONS.md 3). Unset = unchanged. A CPU test confirmed it changes the kernel and that `highest` stays bit-identical.
- **`pause_prec.sh`:**
  1. At a save, times all policies on chip 0.
  2. Relaunches with the fastest one that is at least 10% faster with error < 1e-4 (`x3`: < 5e-4).
  3. Falls back to the plain relaunch if the new run dies or logs NaN.
- **Related:** "ReWY: Faster Backpropagation for Delta-Rule Attention, from 7 to 3 matrix multiplications" ([arXiv 2611.01940](https://arxiv.org/pdf/2611.01940)). The backward kernel is 5.16 of the 8.7 ms per GDP layer call.
  - **Method:** it treats the chunk's WY correction as one triangular residual system. That removes the inverse's adjoint and two auxiliary adjoints, leaving 3 products instead of 7 in the WY part of the backward (the state scan is unchanged).
  - **Scope:** covers scalar-gate GDN. DeltaProduct isn't mentioned.
  - **Results:** "1.15–1.81×" backward speedup on NVIDIA GPUs; "1.18–1.70×" on H100/H200.
  - **Code:** Triton (GPU and Ascend) at https://github.com/flashserve/ReWY. No Pallas.
  - **Verdict:** porting it into tokamax's Pallas backward is a multi-day kernel job. Worth it for the next run, not this one.

### 3.3 Web research (2026-12-30)
- **tokamax PR #2105**, single-kernel scalar-gate GDN forward (merged ~Dec 3 2026, `Config.single_kernel_fwd`, `Config.mini_batch` = value heads per grid cell): forward 5.3→4.3 ms up to 18→11 ms on TPU7x. It requires **bf16** q/k/v, chunk 64, and no conv/segments/state. https://github.com/openxla/tokamax/pull/2105
- **MaxText PR #4348**, fused inter-chunk scan, **heads batched per grid cell** (8 fwd / 4 bwd, bounded by the 16 MB scoped VMEM). Independent **v6e-8 repro: +19.4% tok/s**; the PR is closed and was not merged. https://github.com/AI-Hypercomputer/maxtext/pull/4348
- **google-pytorch/torchtitan Qwen3.5 TPU series** (#47, #73-#80, #272, #273, #289), our exact stack (TorchTPU + tokamax):
  - **#74:** tokamax kernel via `pallas.jax_op`, with forward returning the pullback leaves (the same design as our `gdn_grouped.py`): 2.5k → 4.7k tok/s/device.
  - **#75:** graph capture ("GraphTrainer", 2 layers per fwd/bwd executable) +47%.
  - **Reach:** 20-40% MFU on TPU7x, but at **32-64K tokens per device**. We run 1024 tokens per micro-step per chip.
  - **Flags they used:** `xla_tpu_scoped_vmem_limit_kib`, and kernels requesting 90% of VMEM.
  - https://github.com/google-pytorch/torchtitan/pull/80 · https://github.com/google-pytorch/torchtitan/pull/272
- **SLA paper** (arXiv 2611.06828):
  - Small heads underfill the 256×256 MXU, and most of the speedup comes from head sharing plus fusion.
  - Their packing shares gates across value heads, so it **changes the model**. It is not exact for Dory, which has a decay and beta per value head.
  - Per-head Pallas pipeline overhead is ~1.5-2.5 µs.
  - https://arxiv.org/html/2611.06828v1
- **Other kernels:** maelie-labs/deltanet-tpu needs K=V=128. FlyWheel is attention/serving only.

### 3.3b Profile on the grouped kernel (2026-12-30 07:20, live capture, 5.6 s of device time)
| category | share | what |
|---|---|---|
| custom calls (kernels) | 55.5% | GDN fwd intra 1.39 s, GDN fwd state/output (`chunk_kda_fwd_h_o_varlen`) 0.86 s, GDN bwd 0.83 s |
| data formatting | 14.5% | mostly transposes of `[96,1,3072,32]` ↔ `[1,3072,96,32]` (value heads to head-major and back, ~0.4 s) |
| matmuls | 10.1% | projections, MLP |
| loop fusion | 7.7% | another 0.13 s of the same transposes, elementwise |
| pad | 7.3% | **`f32[96,1,3072,128]`, 3 per GDN call**: the state/output kernel pads K 64→128 and V 32→128 |

- **So ~72% of device time is the GDN path.** That is the kernels plus the transposes and padding around them.
- The state kernel works on a padded `[128,128]` state per head instead of `[64,32]`. q/k are repeated 8→96 heads before padding. Its saved state residual is `f32[96,1,48,128,128]` (302 MB per call).
- The chip is busy 98% of the time (gaps 2.3%), so host overhead is not the limit.

**Tuning options found in tokamax 0.0.19** (`kda/pallas_mosaic_tpu.py`, `Config`). The API never sets them; the default is only `Config(chunk_size=64)`.
- `two_pass_bf16`: bf16 inputs. The triangular inverse runs in bf16 with one Newton-Schulz refinement step, and the intermediates stay fp32. bf16 inputs also enable the single-kernel forward.
- `mini_batch`: value heads per grid step, a multiple of 12 here (the GQA group).
- `rematerialize_for_backward`: drop the saved per-chunk state and rebuild it in backward.
- `single_kernel_fwd`: one fused forward kernel. bf16 only for us.
- Set them with `GDN_IMPLEMENTATIONS["mosaic_tpu"].replace(config=Config(...))`, which also sets the backward op's config. The wrapper switch is `gdn_grouped.cfg.py` (`DORY_GDN_CFG`, `DORY_GDN_DTYPE=bf16`). It was smoke-tested on CPU.

**Fairer speed measure** (`speed_norm.py`). A step's loop count is a fixed function of the step number, so I divide each 25-step segment by its layer passes (28 + 24 per loop). The formula matches the logged loops 100% of the time.

| run | kernel | s per 1000 layer passes (median) | tok/s at the average loop mix |
|---|---|---|---|
| 50900-55000 | GDN-2, old mix | 16.41 | 5.9k |
| 55007-57650 | GDN-2, old mix | 15.95 | 6.1k |
| 57655-61525 | GDN-2, mix v2 | 16.14 | 6.0k |
| 61540-64300 | **grouped** | **15.08** | **6.4k** |

- **The exact grouped kernel is ~7% faster than GDN-2.**

**Next test, ready** (`scripts/pause_cfg.sh`, run only with the owner's approval). It benches 9 configs plus batch 2 on chip 0 against the float64 refs from 6 layers. It then relaunches with the fastest one that passes `choose_cfg.py`:
- fp32 variants must equal the current kernel;
- bf16 variants need worst head < 2e-2 and grads within 2e-2;
- the pick must be at least 8% faster.

Safeguards: staged fallbacks, a 90-min watchdog, and a revert at the next save if the run is 3% slower per layer pass after 25 min.

**Result** (pause 08:15 UTC, chip 0, `gdn_cfg_bench.py`). Real activations, one GDP call `[1,3072,96,32]`, error vs float64 over 6 layers, grads vs the current fp32 kernel:

| variant | fwd ms | fwd+bwd ms | fwd err (worst head) | grad err | note |
|---|---|---|---|---|---|
| f32 c64 (current) | 4.75 | 8.46 | 2.9e-7 (7.4e-7) | - | |
| f32 c128 | 4.69 | 10.24 | 4.1e-7 (1.3e-6) | 5.9e-7 | slower bwd |
| f32 c64 remat | 4.75 | 12.72 | same | 0 | rebuild costs more than it saves |
| f32 c64 mini_batch 24 | 4.75 | 8.46 | same | 0 | same as default |
| f32 c64 mini_batch 48 | - | - | - | - | VMEM OOM at compile |
| **bf16 c64 two-pass** | **2.71** | **4.91** | 3.5e-3 (5.2e-3) | 4.8e-3 | **1.72x** |
| bf16 c64 two-pass, 2-kernel fwd | 2.71 | 4.91 | same | same | single-kernel fwd makes no difference |
| **bf16 c128 two-pass** (chosen) | **2.36** | **4.91** | 3.5e-3 (5.2e-3) | 4.8e-3 | **1.72x**, faster fwd |
| bf16 c64 one-pass | 1.96 | 3.44 | 8.1e-3 (2.3e-2) | 1.0e-2 | fails the 2e-2 head limit |
| f32 c64 batch 2 | - | 16.89 | - | - | exactly 2x batch 1: no gain |

- **The error comes from rounding q/k/v to bf16** (~0.4% per element), not from the kernel. It is the same size as the bf16 GEMMs that already produce q/k/v.
- **No head is badly off:** worst 0.5%, against 10-75% for GDN-2.
- **Training relaunched with bf16 c128 two-pass** at 08:17:41 (`DORY_GDN_CHUNK=128 DORY_GDN_CFG=two_pass_bf16=1 DORY_GDN_DTYPE=bf16`), from the 08:14 save (step 66000). Healthy: loss 1.23-1.53, hbm 11.5 GB, no NaN.
- **Training speed** (`speed_norm.py`, after a 12-min warmup, 37 segments): 11.45 s per 1000 layer passes, against 14.81 for grouped fp32. That is **1.29x faster: 8.5k tok/s at the average loop mix, against 6.55k.**
- Since the GDN-2 run (16.14 → 11.45), the two switches together give **1.41x**.
- **Loss** (mean of logged records): GDN-2 fp32 1.603 (steps 58.1k-61.5k), grouped fp32 1.553 (62.6k-66.0k), grouped bf16 1.498 (66.0k-67.1k). It is still falling, with no sign of harm.

### 3.3c Profile on the bf16 kernel: now host-bound (2026-12-30 09:28, live, 6 s window)
- **The chips are busy only 56% of the time** (3.38 of 6.0 s). With the fp32 kernels it was 98%.
- **All the idle gaps sit at one point:** after the `repeat_interleave` module and before the next `add`. That is where PyTorch hands the GDP layer to the JAX kernel through `torch.tpu.pallas.jax_op`.
  - Typical gaps are ~11 ms and ~50 ms.
  - One gap of 1.86 s was a layer-group switch.
- **What happened:** the host cost of each handoff was always there, but hidden while the device was slower than the host. The 1.7x faster kernel exposed it.

| category (device time) | share | note |
|---|---|---|
| kernels | 42% | bwd `_fused_dhu_wy_intra_cumsum` 2.1 ms/call is now the biggest; fwd intra 0.78 ms; state/output 0.76 ms |
| data formatting | 18% | bf16 value-head layout copies `[1,3072,96,32]`, the transposes into the kernel, and the 138M-element gradient flatten for the all-reduce |
| matmuls | 14% | |
| pad | 11% | **still `f32[96,1,3072,128]`**: two-pass keeps u/w/kg in fp32, and the state kernel pads K and V to 128. q/k pads are now only `bf16[8,...]` |

- **Group-switch cost** (`switch_cost.py`): a least-squares fit over 212 segments of 25 steps gives 9.9 ms per layer pass and **1.45 s per group switch**. That is ~4% of the time. Rotating every 80 steps instead of 40 would halve it, but it changes the training schedule.
- **Next lever: fewer host handoffs per token.** First test: `BATCH=2 ACCUM=1`, which has the same tokens and math per step and half the handoffs.
- **What the host does while the chips are idle** (`xp_gapcause.py`): the host Python threads are sampled every 0.2 ms inside each chip-idle gap of the 09:28 profile, using the profiler's Python tracer.
  - **The one 1.86 s gap:** 72% of the main thread's samples sit in `torch._jit_internal.is_scripting` called from `torch.no_grad().__init__`, and no other Python thread is running. A trivial function taking that long is the signature of Python's own garbage collector. In 3.12 the collector runs at the next function entry after an allocation, so its time lands on whatever small call comes next. The gap happens at a group switch (optimizer deleted, new one built).
  - **The 58 short gaps (714 ms in 6 s, 12%):** the main thread waits in `run_backward` while the autograd thread is busy. It is replaying checkpointed forwards (`mul`, `_to_copy`, pack and unpack hooks) and dispatching backward ops. That is plain op-dispatch cost.
  - **Prior art:** TorchTitan turns automatic GC off, collects once, then collects every `gc_freq` (50) steps on every rank. This prevents random host stalls and stragglers, and with 4 ranks a stall on any one of them stalls all four at the all-reduce.
- **Bench on free chips** (12:24, after the stop; `scripts/bench_series.sh`, resumed from step 82,985, loops fixed at 2, groups rotating, 300 steps, second half measured):
  - Run A (BATCH=2 ACCUM=1, no fixes) gives a **median 12,488 tok/s per 10-step segment** but 9,487 tok/s overall. The slow segments are the group switches.
  - In the bench each group is new to the process, so its graphs compile at the switch. The live run, once warm, pays ~1.45 s per switch instead.
  - The profile inside a steady stretch shows the **chips 98% busy** (gaps total 92 ms per 6 s). At batch 2 the steady state is device-bound again, and the host only costs at group switches.
- **Bench results** (median tok/s per 10-step segment in the second half / overall tok/s including group switches):

| run | setting | median | overall | HBM |
|---|---|---|---|---|
| A | BATCH=2 ACCUM=1 | 12,488 | 9,487 | 12.2 GB |
| GF | A + `DORY_GC=50` + `DORY_FROZEN_CACHE=1` | 12,485 | 9,482 | 12.2 GB |
| B4 | BATCH=4 ACCUM=1 (16k tokens per step) | 11,272 | 9,921 | 12.5 GB |

  - **The GC and frozen-cache fixes change nothing.** The steady state is device-bound, and the bench cannot show warm group-switch stalls, where GC might matter.
  - **Batch 4 is 10% slower per token in steady state.** It looks better overall only because the cold-compile switch cost is spread over twice the tokens.
  - **Batch 2 is the setting to keep.**
  - **Further speed has to come from the device side:** the value-head padding to 128 in the state kernel (11% pad ops, plus wasted lanes in the kernel), the layout copies (18%), and the bwd kernel `_fused_dhu_wy_intra_cumsum` (now the largest kernel).
- **Fixes being benchmarked** (`scripts/bench_run.sh` with the trainer's `DORY_BENCH_*` switches, chips free after the stop):
  - `DORY_GC=50`: freeze startup objects, turn automatic GC off, collect generation 1 every 50 steps and everything not frozen every 500.
  - `DORY_FROZEN_CACHE=1`: keep the fp32 copy of the frozen conv, gate and norm weights instead of converting them on every call. 146 tensors; the output is bit-identical on CPU (`fc_smoke.py`).
- **Result (live, 09:50):** BATCH=2 ACCUM=1 gave **9.53 s per 1000 layer passes vs 10.98** (1.15x, ≈10.1k tok/s), with steady loss and no NaN, so it was kept. Host profile (python tracer): the main thread is busy all the time. Autograd-thread self time is spread over many small aten ops (mul 384 ms, _to_copy 202 ms per 6 s), and checkpoint pack/unpack hooks add ~180 ms.

### 3.4 Ideas queue (not yet tested), most promising first
1. ~~Heads per step (3.1)~~: measured, +2.6% only, dropped.
1a. **Matmul precision** (3.2c), next pause.
2. **Larger micro-batch:** `--batch 2 --accum 1` gives the same tokens per step with half the launches. HBM is 12.8-13.2 of 32 GB, so there is room. Kernel time only drops if more rows per grid step amortize latency, which ties in with 3.1.
3. **Do the broadcasts and repeats inside the JAX op:** scalar g/beta → [B,L,H,K/V], and 8→96 head repeats. They then fuse into one XLA program instead of separate torch ops. This targets the 14% data formatting; see 1.1 to confirm where it goes.
4. **Graph capture of 2-layer blocks** (torchtitan #75), for the ~39% outside the kernels. Bigger engineering job.
5. **Fix the GDN-2 chunk-64 numerics** (gate-safe exponentials) to halve the sequential steps.
6. **The `gated_delta_net` single-kernel forward** needs bf16 inputs. Test the accuracy on real gates before any training use.

---

## 4. Data research

### 4.1 Mix before 2026-12-30 (all English)
- Math/logic/reasoning traces 49%: finemath, OpenMathReasoning, OpenR1 + PrismMath, logic sets, OpenCodeReasoning.
- Science Q&A 12%; code 9%; chat 8% (ultrachat).
- General text 22%: FineWeb-Edu 14%, Wikipedia 8%.

### 4.2 Forgetting: what the literature says
- **Replay share:** in math-heavy continued pretraining, ~5-10% general text is usually enough to keep general knowledge ([EvoLM](https://arxiv.org/pdf/2506.16029), [replay scaling law](https://arxiv.org/pdf/2505.07796), [Mix Early, Forget Less, ICLR 2026](https://iclr.cc/virtual/2026/10013483)). One newer paper argues for 25-50% ([TFGN](https://arxiv.org/pdf/2605.15053)).
- **What's at risk:** anything with **zero** share. For Dory that is Chinese and other languages, fiction/creative writing, and emotional/casual conversation.

### 4.3 Bug: every relaunch re-read the head of every dataset
- **What happened:** `Blocks._rows` did `stream(name).skip(500).shuffle(seed=1000+step, buffer_size=1000)`. In datasets 5.2, `shuffle` after `skip` keeps the **shard order fixed**, so only the 1000-row buffer is shuffled.
- **Evidence** (`replay_probe.py`): two relaunch seeds share **39 of their first 200 documents in every source**, even sources with 14-144 shards. That matches drawing both from the same first ~1,200 rows.
- **Impact:** about 10 relaunches since step 24,559 each re-read the first few thousand documents of every source. Those documents were trained on many times, and part of the low loss (~1.0-1.2) may be memorized text.
- **Fix** (`DORY_FRESH_DATA=1`): shuffle **before** skipping, so the shard order is randomized per relaunch. Single-file sources get a random offset of up to 20k rows. The held-out head (first 500 rows) is excluded by content hash, cached in `/workspace/out/heldout_keys/`.

### 4.4 Mix v2 (`DORY_MIX=v2`, user decision 2026-12-30)

| source | share | datasets (licence; check before publishing weights or data) |
|---|---|---|
| math / math_reason / reason_math | 8 / 6 / 6% | unchanged |
| science, logic, reason_code | 7, 7, 6% | unchanged |
| web, wiki, code, chat | 11, 5, 9, 5% | unchanged |
| zh_web | 7% | opencsg/Fineweb-Edu-Chinese-V2.1 (check) |
| zh_wiki | 3% | wikimedia/wikipedia 20231101.zh (CC BY-SA) |
| zh_lit | 4% | nhatnguyet/sach-co (CC BY 4.0), hugfaceguy0001/ClassicChineseTexts (check), manu/project_gutenberg zh (public domain) |
| zh_chat | 3% | m-a-p/COIG-CQIA: zhihu, ruozhiba, human_value, wikihow, xhs (check) |
| books | 4% | manu/project_gutenberg en (public domain), one 60k-character window per book |
| eq | 4% | thu-coai/esconv (**CC BY-NC 4.0**), Estwld/empathetic_dialogues_llm (derived from EmpatheticDialogues, check), allenai/prosocial-dialog |
| teach | 5% | HuggingFaceTB/cosmopedia: khanacademy, openstax, stories (Apache-2.0) |

- **Math/reasoning:** 49% → 33%.
- **General English text:** web + wiki + books = 20%.
- **Chinese:** 17%. The tokenizer handles it well (0.91 tokens per character).

### 4.4b Relaunch with mix v2 (2026-12-30 04:04)
- **How:** paused after the 04:01 save at step 55,000, then relaunched from step 55,004 with `DORY_MIX=v2 DORY_FRESH_DATA=1`.
- **Tests first** (`mix2_test.py`, VM CPU): all 17 sources stream and render.
- **Overlap of the first 100 documents** between two relaunch seeds: web 8, math 3, chat 13, science 1. That is down from ~20 (39 of 200) for every source before.
  - The residual overlap is not explained by the starting shard: an extra random offset of up to 3000 rows didn't change it. It may be duplicates in the sources themselves. Small enough to leave.
- **Held-out key counts below 500** (logic 285, books 309) mean duplicate rows in those sources' heads. For books, many Gutenberg texts share their first 300 characters.
- **At start:**
  - Hugging Face returned some HTTP 429 (rate limit) while 4 ranks x 17 sources opened their streams. It passed after the first minutes.
  - One codeparrot JSON file is too big for pyarrow's parser. The loader reopens with a new seed after 20 s.
- **First loss:** 1.4-1.9, up from ~1.0-1.2 on the old mix. Expected: new languages and domains, and no more replayed documents.

- **Speed on mix v2:** the median 25-step segment after the first 15 min is 35.1 s (5.8k tok/s), against 34.6 s (5.9k tok/s) for the previous run. The difference is within noise, so the heavier data pipeline is not holding the chips back.
  - The running average is lower early (5.0k at 25 min vs 5.7k) because of startup compiles.
  - Host RAM is ~80 GB per rank and stable (315 of 708 GB used).

### 4.5 Forgetting check (`forget_check.py`, VM CPU, loops=2, 4×1024-token blocks per domain)
Original model (`/workspace/merged`) vs current weights. All of these sources are held out from training.

Original model vs the step-55000 weights (the last save before mix v2):

| domain (held out) | original | step 55000 | change |
|---|---|---|---|
| web (FineWeb, not -edu) | 2.639 | 2.615 | -0.024 |
| Wikipedia en (last shard) | 2.118 | 2.092 | -0.026 |
| chat (UltraChat test) | 1.760 | 1.711 | -0.050 |
| code (codeparrot valid) | 1.228 | 1.215 | -0.014 |
| math (GSM8K test) | 1.108 | 1.148 | **+0.040** |
| fiction (Gutenberg en) | 2.825 | 2.801 | -0.024 |
| Chinese Wikipedia | 2.687 | 2.718 | **+0.031** |
| Chinese web (FineWeb-2) | 2.504 | 2.523 | **+0.018** |

- **Reading:** no catastrophic forgetting after 300M tokens. English general text, code and fiction improved slightly.
- **Chinese drifted worse**, as expected with a zero share. Mix v2 now covers it.
- **GSM8K got worse despite the math focus.** Possibly format: GSM8K's short Q/A style differs from the long reasoning traces the run trains on.
- **Noise:** each value is only 4 x 1024 tokens, so changes under ~0.03 are within noise.
- **Next:** rerun after a few hours on mix v2: `python forget_check.py 4` (VM CPU, nice 19, ~10 min).

---

### 4.6 Quality vs the released model (`forget_check.py` with `FC_BASE=/workspace/base`, step-69,523 save, 2026-12-30 09:25-10:05)
Same method as 4.5: exact torch delta rule on CPU, loops=2, 4×1024-token held-out blocks per domain. "Original" here is the **released** `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`, not the 50.3M-token start point.

| domain | released | step 69.5k | change |
|---|---|---|---|
| web (fineweb, not -edu) | 2.8215 | 2.5979 | -0.224 |
| wikipedia en (last shard) | 2.2515 | 2.0083 | -0.243 |
| chat (ultrachat test) | 2.0172 | 1.6927 | -0.325 |
| code (codeparrot valid) | 1.2913 | 1.2099 | -0.081 |
| math (gsm8k test) | 1.2000 | 1.1375 | -0.063 |
| fiction (gutenberg en) | 2.9347 | 2.7450 | -0.190 |
| chinese wikipedia | 2.8038 | 2.6095 | -0.194 |
| chinese web (fineweb-2) | 2.6126 | 2.4378 | -0.175 |

- **Lower next-token loss on every held-out domain.** Most of the English gain came from the first 50M tokens (compare 4.5).
- **This is raw-text loss on distributions close to the training mix** (for example, ultrachat test vs ultrachat train). It is not a task benchmark: instruction following and reasoning accuracy need a generation eval (GSM8K/MMLU-style).

### 4.7 Task benchmark: the chat answer format is broken (2026-12-30 10:10-10:40, CPU, exact delta rule, loops=2)
`mcq_check.py` and `fmt_check.py` score multiple choice the way `train_torchtpu.evaluate()` does. Each question goes in the chat template, followed by "Answer with only the letter.", and the answer is the highest-scoring letter token.

| model | ARC-Challenge (150), letter | MMLU (150), letter | ARC (60), letter | ARC (60), cloze | ARC (60), cloze per byte |
|---|---|---|---|---|---|
| released | **0.867** | **0.740** | 0.867 | 0.433 | 0.517 |
| start of the TPU run (50.3M tokens, Kaggle) | – | – | 0.817 | 0.333 | 0.450 |
| step 71,622 (435.8M tokens) | **0.213** | **0.227** | 0.133 | 0.383 | 0.367 |

Greedy replies to MMLU prompts:
- Released and start-50M answer `C<|im_end|>`, `B<|im_end|>`, `A<|im_end|>`, all correct.
- Step 71.6k writes sentences instead: "The first person to discover the Earth's rotation…", "I don't have access to the specific text of the passage".

**Reading:**
- **Instruction following in the chat format collapsed during the TPU run:** letter accuracy is at or below chance.
- **Knowledge is mostly intact.** Plain-text cloze scoring is within noise for the sum score (n=60, standard error ≈ 0.06), and lower per byte.
- **Likely cause:** the trainer renders every source as plain text ("All raw text, no chat template"), including chats as `user: … assistant: …`. For ~385M tokens nothing used the `<|im_start|>` format, so the format the released model was tuned on decayed. Raw-text loss improving on every domain (4.6) hid this.
- **Why it wasn't caught:** every relaunch passed `--skip-before-eval`, so the trainer's own ARC/MMLU check never ran.

**Knowledge check on 200 questions** (`cloze_check.py`, plain prompt, seed-1 shuffles, trained = step 71,622): released ARC-Challenge 0.475 (per byte 0.540), MMLU 0.390 (0.440); trained ARC 0.415 (0.495), MMLU 0.345 (0.420). **Knowledge is not higher after 385M tokens; if anything it is slightly lower.** The raw-text loss gain in 4.6 looks like the model drifting from a chat model back toward a plain text predictor, not new knowledge.

**Fix for any future run:**
- Render dialogue sources (chat, zh_chat, eq) with the tokenizer's chat template.
- Keep a small multiple-choice eval running, e.g. 50 items every save on CPU.

### 3.4 Unpadded GDN kernels (prepared offline 2026-12-30, tested on TPU the same night)
- **Result** (new VM, resumed from step 24,559, `scripts/nopad_test.sh`):
  - One-chip check: every config (K only, V only, both, both + native out) was bit-exact, difference 0.0. The best, `0_0_native`, was 23.1% faster on forward + backward at batch 2.
  - 4-chip A/B (`bench_run.sh`, 300 steps, 2 loops, groups rotating, batch 2): median **10,049 → 12,782 tok/s (+27.2%)**; overall incl. compiles 7,630 → 8,712 (+14.2%); HBM 12.0 GB in both. The loss was identical at all 31 logged steps.
  - The 8-15% guess below was too low. `launch.sh` now uses `NOPAD=1` (K=0, V=0, native=1) by default.
- **What:** tokamax 0.0.19 pads K (64) and V (32) to 128 lanes in HBM before every KDA/GDN Pallas call and slices the results back. Seen in the bf16 profile as 11% of device time in pad ops, plus slice copies and a padded per-chunk state residual.
- **Backward:** Dory's backward (`_fused_dhu_wy_intra_cumsum`) never pads; it takes K/V from the forward's already-sliced residuals, so the 11% pad ops are all in the forward state/output kernel. The patch also covers the two context-parallel backward summaries for consistency (Dory doesn't use them).
- **Patch:** a copy of tokamax with a switch (`_dory_align.py`): `TOKAMAX_KDA_ALIGN_K/V` = 128 (default, upstream bit for bit) or 0 (the block spans the real head dim, which Pallas allows when a block equals the full array dim).
  - Only HBM shapes, BlockSpecs, scratch and pads follow the switch. The VMEM and mini-batch estimates keep the lane-padded sizes, because Mosaic still pads 64/32-wide lanes to 128 in VMEM, so mini_batch stays as upstream.
  - Second opt-in, `TOKAMAX_KDA_NATIVE_OUT=1`: the state/output kernel writes o straight into `[B,T,H*V]` bf16 when V is unpadded. Upstream allows this only when V % 128 == 0. For Dory it works because mini_batch is a multiple of 12 and 12 × 32 = 384. It saves the f32 output, its transpose and its cast.
- **Expected:** removes the pad and slice copies. The saved state shrinks ~2x, not 8x, because XLA's HBM tiling keeps the 32-wide last dim at 128 lanes. Rough guess 8-15% end to end, if Mosaic lowers every op at 64/32 wide.
- **Risk:** in-kernel matmuls with N=32 or contraction 64, the `kg` transpose `[BT,64]→[64,BT]`, and lane concatenation of 32-wide pieces (native out). The TPU test tries K-only, V-only and both, so a partial win survives a lowering failure.
- **Test on TPU** (`scripts/nopad_test.sh`): ~5 min on one chip comparing every config with the upstream path (same math, so the relative difference must be ≤ 1e-5), then a 4-chip A/B with `bench_run.sh` if one config is ≥ 3% faster.

### 4.9 Data format for the next run: DORY_MIX=v3 (prepared 2026-12-30)
- **Chat-format sources:** chat, zh_chat, eq, math_reason, reason_math, science, logic and reason_code, plus the new nemo_chat (NVIDIA Nemotron-Post-Training-Dataset-v2: chat, math, code and stem splits; gated).
  - They go through the tokenizer's chat template. The loss mask is 1 on each assistant reply, its `<|im_end|>` included, and 0 on system/user turns and the template scaffolding.
  - `<think>` traces become `reasoning_content` with `enable_thinking=True`; other rows use `enable_thinking=False`.
  - A turn whose rendering is not a prefix of the full conversation is masked, so the template's history-thinking truncation can't misalign it.
- **Shares:** 58% chat-format, 42% raw text.
- **Checked offline** with the real tokenizer and template on a few made-up conversations: only the reply tokens are trained, including the thinking. Not yet run on real data.
- **Fail-fast:** a gated source that can't be opened stops the trainer at start, because `Blocks` would otherwise retry it forever. A source that renders 5000 rows in a row to nothing raises an error.
- **Quiz guard** (`scripts/quiz_guard.sh`): quizzes the baseline, then every save. A passing save is kept as `last_good_state.pt`. Two saves in a row more than 0.08 below the baseline stop training.

### 4.8 End of the run (2026-12-30)
- Training stopped at the 12:22 save: step 82,985, 528.9M tokens.
- The merged model was built on the VM (`/workspace/final`, 8.2 GB). Only its small files reached the bucket: the VM's service account could not write (LESSONS 21), and the Cloud Shell relay ran at ~100 KB/s (LESSONS 23).
- The bucket turned out to be public (`allUsers` read), so the model was not uploaded there.
- Billing switched off at ~13:35 UTC (`billingEnabled: false`). The VM has been unreachable since, and the final model is probably lost.
- The 50.3M-token checkpoint, which the owner kept a copy of, is the start point for the next run.

### 4.10 Long context (2026-12-31)
- **Facts** (model card): pre-trained on 7T tokens at 8K, then a 50B-token context extension at 256K, then long-context SFT (RULER 256K, MRCR 200K) and long-context RL. The attention layers use no position embedding, so short training can't break the architecture, only wear the skill down.
- **Our runs train at 1,024 tokens.** 256K training doesn't fit on a v6e-4: one sequence needs ~1.6 GB of saved activations per layer pass, ~200 GB with loops, against 128 GB on all 4 chips. It would also be slow (~10M tokens an hour, ~0.02% of NVIDIA's extension).
- **Risk:** in PRISM (arXiv 2603.17074), extra short training dropped a model's 128K score from 59 to 6.5. A linear merge back toward the base recovered 42, and an attention-only merge 38.
- **Plan (owner decision 2026-12-31):** keep the 1K run. At the end, blend only the long-range weights toward the released model (`tools/blend_longctx.py`, attention q/k/v/o plus delta-rule A_log/dt_bias/a_proj/b_proj/conv1d, ~5% of the weights), and pick the blend with `tools/recall_check.py` and the letter quiz.
- **First recall result (2026-12-31, step 37,739, 158M tokens at 1K):** pass-key recall 6/6 at 4K, 16K and 32K for both the released model and the save, answer log-probability about -1e-6 everywhere. No loss is visible, but the test is saturated, so it can't show damage either. Added `--task multikey` (every line a look-alike key/number pair, ask for one), which is hard well below 256K; use it to compare blends.
- **Many-key recall and the blend (2026-12-31, 10 items per cell):** the released model scored 10/10 at 4K and 16K with log-probability -0.000. A save at step 46,302 (228M tokens) scored 10/10 at 4K and 8/10 at 16K (-0.200): the first sign of wear. On a second set of 16K items, the save at step 49,083 scored 10/10 (-0.018), the attn+gates blend at alpha 0.5 10/10 (-0.010), and at alpha 1.0 10/10 (-0.006). Both blends quizzed ARC 0.84 / MMLU 0.66 against the save's 0.84 / 0.67. So the damage at 16K is small so far, and resetting the long-range weights recovers most of it at no quiz cost. Plan: alpha 1.0 at the end unless the final comparison says otherwise. The long-range weights had moved ~4% (attention q/k/v/o 3.7-4.3%, a_proj/b_proj 4.1-4.5%, conv1d 1.9%, A_log/dt_bias ~0.02%).
- **Loop gap (same day, step 32,077, same 100+100 quiz items):** 1 loop ARC 0.67 / MMLU 0.63, 2 loops 0.82 / 0.72, 4 loops 0.88 / 0.70. The 1-loop gap is large, which supports loop self-distillation ([RL_PLAN.md](RL_PLAN.md) Phase 2). The released model's 1-loop score hasn't been measured, so part of the gap may be by design.
- **Not adopted (review sent to DeepSeek):** the v4 draft (long-context tasks at 4K, middle-truncated). Cutting the middle of long-doc QA keeps answers whose evidence was removed, which trains the model to answer without support. At 4K almost no long example fits whole.

## 5. Tools and how to rerun
- **Live profile** (no pause): `python -m jax.collect_profile 9012 6000 --log_dir /tmp/dory/live --no_perfetto_link`. Then run `xp_hlo.py`, `xp_fmt.py` and `xp_timeline.py` on the newest `*.xplane.pb`. Rank 0 serves the profiler on port 9012 (`DORY_PROFILER_PORT`).
- **Same-step A/B of two runs:** `python /tmp/dory/grp_ab.py`.
- **Kernel benchmarks:** `gdn2_tb_bench.py` (`cpu` = interpret-mode correctness, `tpu` = timing on one chip; `GDN_VMEM_MB`, `GDN_CHUNKS`). Also `gdn_grouped_test.py`.
- **Data:** `ds_probe.py` (which datasets stream), `replay_probe.py` (relaunch replay), `mix2_test.py` (new sources + fresh-data check).
- **Gotcha:** importing `torch` autoloads torch_tpu. In CPU-only helpers, set `TORCH_DEVICE_BACKEND_AUTOLOAD=0` and/or stub `tokamax.experimental.torch_tpu.ops.gdn2`.

**Script locations:**
- In this repo: `tools/` (the analysis, benchmark and evaluation scripts kept), `train/` (the training code), `scripts/` (VM setup, safe pause/relaunch, benchmark runs, export).
- Scripts named above but not in `tools/` were one-off probes. Their results are recorded here.
- The scripts assume they run from `/tmp/dory/` on the VM, with captured activations in `/tmp/dory/layer_act/`.
