# Runbook: from a fresh Google account to training

This takes you from nothing to Dory 2.0 4B training on a Cloud TPU v6e-4, then to exporting the result. Every command here was used on the 2026-12-30 run, except where marked.

**Cost:** a v6e-4 VM was about **US$10.80 per hour** on demand (europe-west4, December 2026). Billing runs while the VM exists, whether or not it is training. Delete it when you are done (step 9).

## 1. Google Cloud account and project
1. Sign in at https://console.cloud.google.com with a Google account. Create a billing account and add credits or a card.
2. Create a project and note its ID (`my-project` below).
3. Install the gcloud CLI (https://cloud.google.com/sdk/docs/install), then run:
   ```bash
   gcloud auth login
   gcloud config set project my-project
   gcloud services enable tpu.googleapis.com compute.googleapis.com storage.googleapis.com
   ```
4. **TPU quota:**
   - Check IAM & Admin → Quotas for the v6e quota in your zone. New projects often have none.
   - Request it there, or ask Google Cloud support for v6e quota as the v6e docs say (https://cloud.google.com/tpu/docs/v6e-intro).
   - The TPU Research Cloud programme (https://sites.research.google/trc/) can also give free quota.

## 2. A bucket for checkpoints
The VM's disk goes away with the VM, so keep a copy of every save in Cloud Storage:
```bash
gcloud storage buckets create gs://my-dory-ckpt --location=europe-west4
```

## 3. Create the TPU VM
```bash
PROJECT=my-project NAME=dory-v6e bash scripts/create_tpu_vm.sh
```
- The script tries several zones until one has capacity. v6e capacity is often short, so it can take a while.
- Then connect with the `ssh` line it prints: `gcloud compute tpus tpu-vm ssh dory-v6e --zone <zone>`.

**When no zone has capacity, queue for it.** Do this in several zones at once:
```bash
for z in europe-west4-a us-east5-a us-central1-a; do
  gcloud alpha compute tpus queued-resources create dory-q-$z --node-id dory-v6e-$z --zone $z \
    --accelerator-type v6e-4 --runtime-version tpu-ubuntu2204-base
done
gcloud alpha compute tpus queued-resources list --zone <zone>   # repeat per zone
```
- Newer gcloud versions also accept the command without `alpha`.
- **Wait for ACTIVE before you cancel the others.** A request in PROVISIONING is not a VM yet, and one did not come up on 2026-12-29.
- Then delete the other requests (`queued-resources delete <id> --zone <zone> --force`). Each one that comes up bills like a VM.

## 4. Set up the VM (about 15 minutes)
On the VM:
```bash
git clone https://github.com/eefamilyai/dory-tpu-train.git && cd dory-tpu-train
BUCKET=gs://my-dory-ckpt bash scripts/bootstrap_vm.sh
```
`bootstrap_vm.sh` does the following:
1. Makes a Python 3.12 venv in `~/venv312` with `uv`, from `requirements-tpu.lock`. This is the exact package set of the working VM:
   - **Python 3.12 is required**: tokamax's TorchTPU ops do not import on 3.11.
   - **torch must stay 2.15.0+cpu**: torch_tpu 0.3.0 otherwise pulls torch 2.16, which fails to import.
2. Copies `train/` to `/workspace/code`.
3. Fetches `trainer_state.pt` from the bucket if one is there; otherwise training starts fresh.
4. Downloads the base model `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` to `/workspace/base`.
5. Writes `/workspace/merged`: the base model with any trained layers from `trainer_state.pt` written in.

**Hugging Face login:** needed if the base model asks you to accept its terms. It also raises dataset rate limits; anonymous streaming hits HTTP 429 at startup. Run `~/venv312/bin/hf auth login` before the bootstrap.

## 5. Train
```bash
bash scripts/launch.sh
tail -f /workspace/torch_train.log
```
- **First steps:** the first ~15 minutes are slow while kernels compile, roughly 300-900 tok/s. After that it runs at ~8.5k tok/s at the average loop mix (5-9k depending on loop count).
- **Log line every 25 steps:** step, loss, loops (1-4), tokens_total, tokens_per_s (a running average since launch) and hbm_gb (~11-14 of 32 GB).
- **Records:** `/workspace/out/train_log.jsonl`.
- **Fair speed comparison between runs:** `python tools/speed_norm.py`. It divides by the layer passes of each step's loop count.
- **Saves:**
  - Written atomically to `/workspace/out/trainer_state.pt` every 30 minutes after launch. It holds the layer weights (fp16), the step and the token count, but **no optimizer state**. That is fine: each layer group gets a fresh optimizer with an 8-step warmup anyway.
  - Copy saves to the bucket now and then: `gcloud storage cp /workspace/out/trainer_state.pt gs://my-dory-ckpt/`.
- **Stop it:** `bash scripts/stop_at_save.sh` waits for the next save and then stops training, so nothing is lost. `bash scripts/launch.sh` resumes from that save.

**Settings in `launch.sh`:**

| setting | what |
|---|---|
| `DORY_MIX=v2` | 17 sources: math/reasoning 26%, science/logic 14%, English web/wiki/code/chat 30%, Chinese 17%, teaching 5%, books 4%, empathy dialogue 4% |
| `DORY_FRESH_DATA=1` | fresh rows on every relaunch (see LESSONS.md, replay) |
| `DORY_GDN_GROUPED=1` | exact delta-rule kernel (tokamax `gated_delta_net`) |
| `DORY_GDN_CHUNK=128 DORY_GDN_CFG=two_pass_bf16=1 DORY_GDN_DTYPE=bf16` | bf16 inputs with a refined inverse, 1.7x faster kernel, worst head 0.5% error. Fallback: `DORY_GDN_CHUNK=64 DORY_GDN_CFG= DORY_GDN_DTYPE=` (fp32, exact) |
| `ACCUM=2 BATCH=1 SEQ=1024` | 8192 tokens per optimizer step over 4 chips. Batch 2 gave no speedup. |
| layer groups of 170M parameters, rotating every 40 steps | only one group trains at a time, so it fits in memory |

**Never set:** `DORY_GDN_PREC=x3` (NaN), or `--no-ckpt-loops` / `--no-ckpt-output` (OOM after a group switch).

## 6. Watch for trouble
- **`loss became non-finite; stopping before saving bad weights`**: the trainer stopped itself, and the last save is still good. Relaunch with the fp32 fallback kernel setting.
- **HTTP 429 / `CAPACITY` errors from datasets** at startup: these retry by themselves.
- **Speed far below ~8k tok/s after 20 minutes:** check that nothing else is using the CPU (`uptime`). A stray CPU job slowed training 3x once. Confine any CPU-side job with `taskset -c 150-179 nice -n 19`.

## 7. Change something safely
- Make changes only at a save: `scripts/stop_at_save.sh`, change, then `scripts/launch.sh`.
- For kernel or precision changes, use the pattern in `scripts/pause_cfg.sh`. It covers:
  - a benchmark on one chip against float64 references from real layers;
  - automatic fallbacks if the new run dies or logs a NaN;
  - a watchdog;
  - a fair speed check that switches back if the change is slower.

## 8. Export the model
After the final save:
```bash
bash scripts/stop_at_save.sh
~/venv312/bin/python scripts/merge_state.py --base /workspace/base --state /workspace/out/trainer_state.pt --out /workspace/final
gcloud storage cp -r /workspace/final gs://my-dory-ckpt/final
gcloud storage cp /workspace/out/trainer_state.pt /workspace/out/train_log.jsonl gs://my-dory-ckpt/
```
- `/workspace/final` is a normal Hugging Face folder: safetensors, config and tokenizer.
- The base model's licence applies to the weights (see its model card).

## 9. Delete the VM (stops the bill)
```bash
gcloud compute tpus tpu-vm delete dory-v6e --zone <zone>
```
Check the bucket has everything first. The bucket itself costs a few cents per GB per month.
