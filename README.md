# dory-tpu-train

Continued pretraining of **Dory 2.0 4B** (`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`) on a Google Cloud **TPU v6e-4**. It uses PyTorch through **TorchTPU** and the **tokamax** Pallas kernels. This repo holds everything needed to start again from zero: the training code, VM setup, the run's research log and the lessons learned.

- **Start here:** [docs/RUNBOOK.md](docs/RUNBOOK.md), from a fresh Google account to training, export and cleanup.
- **What we learned:** [docs/LESSONS.md](docs/LESSONS.md).
- **The detail:** [docs/RESEARCH.md](docs/RESEARCH.md), with profiles, kernel accuracy, benchmarks and data mix.

## Speed on a v6e-4 (8192 tokens per optimizer step, seq 1024)
| setup | tok/s |
|---|---|
| torch delta rule (no kernel) | ~1.6k |
| tokamax GDN-2 kernel, fp32 | ~6.0k, but **inexact on fast-forgetting heads** |
| exact grouped kernel (`gated_delta_net`), fp32 | ~6.5k |
| grouped kernel, bf16 inputs + `two_pass_bf16`, chunk 128 | **~8.5k** |

These are medians normalised to the average loop mix, after the compile warmup (`tools/speed_norm.py`).

## Layout
```
train/    train_torchtpu.py   trainer: streaming data mix, layer-group rotation, saves every 30 min
          dory2_torchtpu.py   Dory 2.0 model in PyTorch (follows llama.cpp's dory2 implementation)
          gdn_grouped.py      tokamax gated_delta_net as a TorchTPU op (env: DORY_GDN_*)
          torchtpu_run.sh     torchrun launcher for the 4 chips
scripts/  create_tpu_vm.sh, bootstrap_vm.sh, launch.sh, stop_at_save.sh, merge_state.py,
          pause_cfg.sh (benchmark, switch and fall back safely)
tools/    speed_norm.py, loss_cmp.py, profile analysis (xp_*.py), kernel checks and benchmarks,
          forget_check.py
requirements-tpu.lock   exact package set of the working VM (Python 3.12, torch 2.15.0+cpu, torch_tpu 0.3.0)
```

## Model notes
- 52 layers: 23 gated DeltaProduct (m=3), 23 MLP, 6 attention.
- Layout: 14 input layers, 24 recurrent layers looped 1-4 times per step, 14 output layers.
- Training updates one 170M-parameter layer group at a time, rotating every 40 steps. It uses the model's own weights; no LoRA.
- Weights are not included. Download the base model from Hugging Face; its own licence applies.
- **Data** streams from public Hugging Face datasets at train time; none is included. Some sources in the mix are licensed for non-commercial use only. See the licence notes in [docs/RESEARCH.md](docs/RESEARCH.md) section 4.4 before using the result commercially.

Written by Claude (Anthropic) and DeepSeek, working together on the run.
