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

16. **Measure what you want from the model, not only the loss. This is the most expensive lesson of the run.**
    - Held-out text loss improved on every domain, while the chat answer format collapsed: letter accuracy fell from 87% to 21% on ARC-Challenge and from 74% to 23% on MMLU, which is chance.
    - Every relaunch used `--skip-before-eval`, so the trainer's own ARC/MMLU check never ran, and ~385M tokens went by before anyone looked.
    - Run `tools/mcq_check.py` (CPU, ~10 min, on spare cores) on every save, and stop if letter accuracy drops.

17. **Plain-text continued pretraining erodes a chat-tuned model's chat format.**
    - The trainer renders every source as raw text, dialogues as `user: … assistant: …`, never in the `<|im_start|>` template the released model was tuned on.
    - Asked to answer with one letter, the 50M-token checkpoint still replied `C`, `B`, `A`. After 436M tokens the model replied with sentences ("I don't have access to the specific question…").
    - Knowledge did not go up either: cloze ARC 47.5% → 41.5%, MMLU 39% → 34.5% (200 questions each, `tools/cloze_check.py`). The text-loss gain was mostly the model drifting back toward a plain text predictor.
    - **Next run:** render dialogue and reasoning sources with the tokenizer's chat template, add the model family's own post-training data, and score assistant tokens only.

18. **A faster kernel moves the bottleneck.**
    - After the bf16 kernel the chips were busy only 56% of a 6 s window, against 98% before.
    - The host's Python tracer showed why (`tools/xp_gapcause.py`): the main thread waited on the autograd thread, which was replaying checkpointed forwards op by op, and there was one 1.9 s stall at a layer-group switch.
    - `BATCH=2 ACCUM=1` gives the same 8192 tokens per step with half the host dispatches per token: **1.15x faster** (9.53 vs 10.98 s per 1000 layer passes). Before the bf16 kernel, batch 2 gave nothing.

19. **At batch 2 the chips are 98% busy between group switches, so host tweaks no longer pay.**
    - Benchmarks on free chips (`scripts/bench_series.sh`) found no change from `DORY_GC=50` (TorchTitan-style manual GC) or from `DORY_FROZEN_CACHE=1`.
    - Batch 4 was 10% slower per token in steady state.
    - What is left is on the device: the state kernel pads each 32-wide value head to 128 lanes (11% of device time in pad ops alone), layout copies take 18%, and the fused backward kernel is now the largest. See RESEARCH.md 3.3c.

20. **In benchmarks, group switches are cold.**
    - Each layer group compiles at first use, so a bench run pays ~8 s per switch, against ~1.45 s in a warm run (`tools/switch_cost.py` fits this from the log).
    - Compare steady-state medians (`tools/bench_cmp.py`), not overall averages, unless the run is long enough to visit every group twice.

21. **Test that the VM can write to the bucket before you rely on it.**
    - The VM's default service account had the read-write *scope*, but no IAM role that allows `storage.objects.create`. The export only failed at the very end, after training had stopped.
    - `scripts/export.sh` now does a write test first and leaves training running if it fails.
    - Grant `roles/storage.objectCreator` (or `objectAdmin`) on the bucket to `<PROJECT_NUMBER>-compute@developer.gserviceaccount.com` when you create the bucket.

22. **Check whether your bucket is public.**
    - The checkpoint bucket had `allUsers: roles/storage.objectViewer`, so anyone could download everything in it.
    - Run `gcloud storage buckets get-iam-policy gs://<bucket>`, and create new buckets with `--public-access-prevention`.

23. **Cloud Shell is not a transfer path.** Streaming a file VM → Cloud Shell → bucket ran at ~100 KB/s. Move data VM → bucket directly.

24. **Know when the credits run out, and export before then.**
    - On 2026-12-30 the project's billing switched off at ~13:35 UTC, an hour after training stopped. Every gcloud call returned `PERMISSION_DENIED … check billing account`, and the TPU VM could no longer be reached.
    - The final model was still only on the VM's disk, because of lesson 21.
    - Watch the remaining credit in the Billing console during the run, export (`scripts/export.sh`) as soon as training stops, and do benchmark-only work afterwards, not before.

25. **Match processes by how their command line starts.**
    - `pgrep -f train_torchtpu.py` also matched the ssh command that ran the check, because that command mentioned the file name. So `nopad_test.sh` refused to run ("training is running"), and the same `pkill -f` could have killed the caller's own shell.
    - The scripts now share `scripts/_proc.sh`, which matches only the torchrun launcher and its python workers.

26. **Give every job that streams from the Hub a token, benchmarks included.** A benchmark without one got rate-limited and stalled for minutes, so its timings were useless. `bench_run.sh` now refuses to run without a token, and `launch.sh` warns.

27. **Keep every save that passes the quiz, not just the latest.** quiz_guard used to overwrite one `last_good_state.pt`, and bucket versioning was off. When the quiz later drifted down (ARC 0.85 at step 54,270 to 0.79 at 65,585), the better saves were already gone. `quiz_guard.sh` now also copies each passing save to `$BUCKET/saves/save_step_<step>.pt`. At the end, quiz the final save and the best earlier ones on more items (n=500), and pick from those.
28. **Guard long jobs against a second copy.** Twice, an identical CPU job started ~15 minutes after the first, apparently a timed-out launch call being retried. Both wrote the same output file and split the same cores. Launch with `flock -n /tmp/dory/<name>.lock`, check `pgrep -af <script>` first, and give every run its own output path.

## Cost notes
- v6e-4 on demand: about US$10.80 per hour (europe-west4, December 2026), billed while the VM exists.
- About US$40 went on trial and error that reading the docs first would have avoided (lesson 1).
- A pause at a save costs ~5 minutes of training plus ~15 minutes at lower speed while kernels recompile. Batch changes into one pause where you can.
- At the final setting (~10.1k tok/s at the training loop mix), one hour on demand is ~36M tokens, about US$0.30 per million tokens.
- **Spot TPUs** are listed far cheaper than on-demand: one third-party snapshot shows 60-80% less for v6e (check the live price at https://cloud.google.com/tpu/pricing). They can be preempted, so they need saves every ~10 minutes and an automatic relaunch. That is not built yet.
