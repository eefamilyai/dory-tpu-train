# dory-tpu-train

Continued pretraining of **Dory 2.0 4B** (`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`) on a Google Cloud **TPU v6e-4**. It uses PyTorch through **TorchTPU** and the **tokamax** Pallas kernels. This repo holds everything needed to start again from zero: the training code, VM setup, the run's research log and the lessons learned.

- **Start here:** [docs/RUNBOOK.md](docs/RUNBOOK.md), from a fresh Google account to training, export and cleanup.
- **What we learned:** [docs/LESSONS.md](docs/LESSONS.md).
- **Next (plan, not run yet):** loop distillation and RL in [docs/RL_PLAN.md](docs/RL_PLAN.md).
- **The detail:** [docs/RESEARCH.md](docs/RESEARCH.md), with profiles, kernel accuracy, benchmarks and data mix.

## Speed on a v6e-4 (8192 tokens per optimizer step, seq 1024)
| setup | tok/s |
|---|---|
| torch delta rule (no kernel) | ~1.6k |
| tokamax GDN-2 kernel, fp32 | ~6.0k, but **inexact on fast-forgetting heads** |
| exact grouped kernel (`gated_delta_net`), fp32 | ~6.5k |
| grouped kernel, bf16 inputs + `two_pass_bf16`, chunk 128 | ~8.8k |
| + `BATCH=2 ACCUM=1` (same tokens per step) | ~10.1k |
| + unpadded GDN kernels (tokamax patch) | **~12.8k** (4-chip bench median; live run not yet measured) |

- These are medians normalised to the average loop mix, after the compile warmup (`tools/speed_norm.py`).
- At 2 loops on free chips the final setting runs ~12.5k tok/s between layer-group switches, with the chips **98% busy** (`scripts/bench_series.sh`).
- The next gains are inside the kernel: value-head padding and layout copies (docs/RESEARCH.md 3.3c).
- **Unpadded GDN kernels** (a small tokamax patch, on by default in `scripts/launch.sh`): tested on TPU on 2026-12-30, bit-identical loss, +27% median tok/s at the same settings (docs/RUNBOOK.md "Unpadded GDN kernels").

## 2026-12-31: pure-JAX rewrite, about 3x faster
- **`jaxtrain/`** is a JAX twin of the trainer: same model, data, group rotation and save format, plus a Pallas kernel written for Dory's head shape (`gdp_kernel.py`, `DORY_GDP_KERNEL=dory`).
- **Accuracy:** loss matches PyTorch within 0.001 nats at loops 1, 2 and 4; the kernel's errors are 10-100x smaller than tokamax's (docs/RESEARCH.md 3.6, 3.8, 3.9).
- **Speed, 4 chips, same 8192 tokens per step:** 84-88k tok/s on the output-side groups, 33-40k on the deepest, **about 40k averaged over the rotation**, 36k measured over an hour of real training with evals and saves (torch: 12.8k). Commands: docs/RESEARCH.md 3.7.
- **Two v4 runs from the released model both lost MMLU** (200 items): 0.755 to 0.69 at 45M tokens (lr 2e-5) and to 0.665 at 134M tokens (lr 5e-6), while held-out loss on the mix fell from 1.888 to about 1.61. The guard stopped both. Plain continued training on this mix trades general knowledge for the mix; the untried fix is a KL term to the released model (docs/RESEARCH.md 3.7).
- **`router/`**: a small model that picks loops (1-4) and a thinking budget from the prompt text. It did not beat a fixed default; on 90 GSM8K problems the released model scored 0.833 with thinking off and 0.811 with it on (docs/RESEARCH.md 4.13).

## What the 2026-12-30 run produced: read before training again
| test (CPU, exact delta rule) | released model | after 50M tokens (Kaggle) | after 529M tokens (TPU) |
|---|---|---|---|
| ARC-Challenge, answer with a letter | 0.87 | 0.82 (60 questions) | 0.21 (at 436M) |
| MMLU, answer with a letter | 0.74 | – | 0.23 (at 436M) |
| ARC / MMLU, cloze, 200 questions each | 0.475 / 0.39 | – | 0.415 / 0.345 (at 436M) |

- Held-out text loss improved on every domain, but **the chat answer format collapsed and knowledge did not improve**. The cause is plain-text training on a chat-tuned model.
- **Fixed for the next run:** `DORY_MIX=v3` (chat template, loss on assistant replies only, plus NVIDIA's post-training data) and `scripts/quiz_guard.sh` (quiz on every save, stops training if scores fall). Both are untested on TPU as of 2026-12-30. See docs/RUNBOOK.md.

## Layout
```
train/    train_torchtpu.py   trainer: streaming data mix, layer-group rotation, saves every 30 min
          dory2_torchtpu.py   Dory 2.0 model in PyTorch (follows llama.cpp's dory2 implementation)
          gdn_grouped.py      tokamax gated_delta_net as a TorchTPU op (env: DORY_GDN_*)
          torchtpu_run.sh     torchrun launcher for the 4 chips
jaxtrain/ model.py (pure-JAX Dory), gdp_kernel.py (Dory-shaped Pallas kernel), parity.py,
          train.py / step.py / feed.py / precompile.py, launch.sh (4-chip JAX training)
router/   loops/think router: prompt set, teacher-forced scoring, labels, training, router.py
scripts/  create_tpu_vm.sh, bootstrap_vm.sh, launch.sh, stop_at_save.sh, merge_state.py,
          export.sh (bucket write test, stop at save, merge, upload, checksum check),
          pause_cfg.sh (benchmark, switch and fall back safely),
          bench_run.sh / bench_series.sh (A/B runs on free chips, nothing saved)
tools/    speed_norm.py, loss_cmp.py, bench_cmp.py, switch_cost.py,
          profile analysis (xp_hlo, xp_fmt, xp_timeline, xp_self, xp_gapcause),
          kernel checks and benchmarks, fc_smoke.py,
          model checks: mcq_check.py (chat-format multiple choice), cloze_check.py (knowledge),
          fmt_check.py (replies + both scores), forget_check.py (held-out loss per domain)
requirements-tpu.lock   exact package set of the working VM (Python 3.12, torch 2.15.0+cpu, torch_tpu 0.3.0)
```

## Model notes
- 52 layers: 23 gated DeltaProduct (m=3), 23 MLP, 6 attention.
- Layout: 14 input layers, 24 recurrent layers looped 1-4 times per step, 14 output layers.
- Training updates one 170M-parameter layer group at a time, rotating every 40 steps. It uses the model's own weights; no LoRA.
- Weights are not included. Download the base model from Hugging Face; its own licence applies.
- **Data** streams from public Hugging Face datasets at train time; none is included. Some sources in the mix are licensed for non-commercial use only. See the licence notes in [docs/RESEARCH.md](docs/RESEARCH.md) section 4.4 before using the result commercially.

Written by Claude (Anthropic) and DeepSeek, working together on the run.
