# Lessons from the 2026-12-30 TPU run

Each of these cost real money or time once. Read this list before the next run.

1. **Search the current docs before porting, launching or debugging on a platform you don't know.**
   - Early on we guessed at TPU setup and lost about US$40 of compute.
   - The fixes (TorchTPU instead of torch_xla, Python 3.12, the pinned torch) were all documented online.

2. **Check every kernel against an exact float64 reference, on real activations, from every layer.**
   - tokamax's experimental GDN-2 kernel passed a one-layer check, but it is wrong on fast-forgetting heads. Its factored `exp(g_i - g0) * exp(g0 - g_j)` underflows once the decay inside one chunk passes ~87.
   - A few heads in early layers were 10-75% off, and that went unnoticed for ~290M tokens.
   - `tools/layer_scan.py` captures each layer's real inputs. `tools/exact_check.py` and `tools/grouped_check.py` compare against float64.

3. **A good benchmark error does not rule out a NaN in training.**
   - A bf16x3 matmul setting scored 2e-4 error in the one-layer benchmark and still made the loss NaN within a few steps.
   - Relaunch with an automatic fallback (`scripts/pause_cfg.sh`). The trainer's non-finite guard keeps the last good save.

4. **The faster setting that stuck:**
   - bf16 q/k/v into the exact grouped kernel with `two_pass_bf16` (a refined triangular inverse): 1.72x faster kernel, worst head 0.5% error, loss kept falling.
   - The one-pass bf16 setting failed the per-head limit (2.3%).
   - Batch 2, more heads per grid step, recompute instead of saving, and fp32 chunk 128 gave nothing.

5. **HF `datasets` streaming: `.skip(n)` before `.shuffle()` keeps the shard order fixed.**
   - Every relaunch re-read the same head of every dataset. Two relaunches shared 39/200 of their first rows.
   - Shuffle first, then skip a random offset, and exclude held-out rows by content hash (`DORY_FRESH_DATA=1`).

6. **Keep CPU jobs on the VM away from the trainer's cores.**
   - One JAX-on-CPU process uses ~13 threads, and 12 of them slowed training 3x.
   - Use `taskset -c 150-179 nice -n 19` (the v6e-4 host has 180 vCPUs).

7. **Compare runs fairly.**
   - The loop count (1-4) changes step time ~3x, and the first ~15 minutes after a launch are compile time.
   - `tools/speed_norm.py` divides by layer passes and skips the warmup; raw tok/s averages misled us more than once.

8. **Memory:**
   - Turning gradient checkpointing off looked fine at 13 of 32 GB, then went OOM after a layer-group switch. Memory depends on which group trains.
   - Keep checkpointing on.

9. **TorchTPU specifics:**
   - DDP is slow (TorchTPU issue #4411), so gradients are summed with one functional `all_reduce` per step.
   - Each log line syncs every chip, so log every 25 steps.
   - `TORCH_TPU_DEFER_AND_FUSE=1` helps.
   - Importing torch autoloads torch_tpu: set `TORCH_DEVICE_BACKEND_AUTOLOAD=0` in CPU-only helpers.

10. **Forgetting:**
    - The first mix was 49% math/reasoning traces and all English.
    - Checked with exact math, English, code and fiction still improved over the base model, while Chinese and GSM8K got slightly worse (within noise).
    - Mix v2 adds 17% Chinese, books, dialogue and teaching text. Re-run `tools/forget_check.py` after long runs.

11. **Change a running job only at a save**, one change at a time, with a written fallback. Saves happen every 30 minutes, so a pause costs ~5 minutes plus ~15 minutes of slower compile steps.

12. **Use TorchTPU, not torch_xla.** torch_xla is deprecated for this path. Its graph compiles took up to ~50 minutes per shape.

13. **Avoid eager recompiles:**
    - Every new shape or index pattern compiles a new program. Indexing in a Python loop over positions compiled once per index.
    - Keep the sequence length a multiple of 128 and the shapes fixed.
    - Don't pull Python scalars out of device tensors every step (`.item()`): each one syncs, and the old loop leaked them.

14. **The delta rule was the bottleneck:**
    - On v6e, `torch.linalg.solve_triangular` in the plain PyTorch delta rule took ~25 ms of each GDP layer's ~31 ms forward.
    - A Pallas kernel was the fix: first GDN-2, now the exact grouped kernel (`train/gdn_grouped.py`).

15. **Live profiling without stopping training:** rank 0 serves the profiler on port 9012 (`DORY_PROFILER_PORT`). Capture with `python -m jax.collect_profile 9012 6000 --log_dir /tmp/dory/live`, then read it with `tools/xp_hlo.py`, `tools/xp_fmt.py` and `tools/xp_timeline.py`.

## Cost notes
- v6e-4 on demand: about US$10.80 per hour (europe-west4, December 2026), billed while the VM exists.
- About US$40 went on trial and error that reading the docs first would have avoided (lesson 1).
- A pause at a save costs ~5 minutes of training plus ~15 minutes at lower speed while kernels recompile. Batch changes into one pause where you can.
