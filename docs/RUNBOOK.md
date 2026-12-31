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
The VM's disk goes away with the VM, so keep a copy of every save in Cloud Storage. Make the bucket private, and give the VM's service account permission to write to it:
```bash
gcloud storage buckets create gs://my-dory-ckpt --location=europe-west4 --public-access-prevention
PROJECT_NUMBER=$(gcloud projects describe my-project --format='value(projectNumber)')
gcloud storage buckets add-iam-policy-binding gs://my-dory-ckpt \
  --member=serviceAccount:${PROJECT_NUMBER}-compute@developer.gserviceaccount.com --role=roles/storage.objectAdmin
gcloud storage buckets get-iam-policy gs://my-dory-ckpt   # no allUsers / allAuthenticatedUsers here
```
- Without the binding, the VM can read the bucket but not write it, even with the `devstorage.read_write` scope. On 2026-12-30 this only showed up at export time.
- `objectAdmin` also allows overwriting `trainer_state.pt`. `objectCreator` is enough if every upload gets a new name, which `scripts/export.sh` does.
- **Test it from the VM before training:** `echo ok > /tmp/t && gcloud storage cp /tmp/t gs://my-dory-ckpt/write_test.txt`.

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
- **First steps:** the first ~15 minutes are slow while kernels compile, roughly 300-900 tok/s. After that it runs at ~10k tok/s at the average loop mix: about 12.5k at 2 loops between layer-group switches, lower at 3-4 loops.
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
| `ACCUM=1 BATCH=2 SEQ=1024` | 8192 tokens per optimizer step over 4 chips. 1.15x faster than `ACCUM=2 BATCH=1` with the bf16 kernel (half the host dispatches per token). Batch 4 is 10% slower per token. |
| layer groups of 170M parameters, rotating every 40 steps | only one group trains at a time, so it fits in memory |

**Never set:** `DORY_GDN_PREC=x3` (NaN), or `--no-ckpt-loops` / `--no-ckpt-output` (OOM after a group switch).

**Optional, measured neutral:** `DORY_GC=50` (manual garbage collection) and `DORY_FROZEN_CACHE=1` (cached fp32 copies of frozen small weights). Both made no difference at batch 2, but may help if a change makes the host the bottleneck again.

**Data format: use `DORY_MIX=v3` (the launch.sh default).** On 2026-12-30 plain-text training (v2) destroyed the chat answer format (LESSONS.md 16-17).
- v3 renders the dialogue and question/answer sources with the tokenizer's chat template and trains on the assistant replies only. Reasoning traces become the template's thinking part.
- About 42% stays raw text (web, wiki, books, code, Chinese web/wiki/literature, textbooks).
- It adds NVIDIA's post-training data for this model family (`nvidia/Nemotron-Post-Training-Dataset-v2`, English splits). That dataset is gated: accept its terms on huggingface.co with the account whose token the VM uses, then `export HF_TOKEN=...` before launch.sh. Without it the trainer stops at start with a clear message; `DORY_DROP=nemo_chat` runs without it.
- The log line `data mix v3: ...` at start shows the shares in use.

**Run the quiz guard next to training, from the start:**
```bash
BUCKET=gs://my-dory-ckpt nohup bash scripts/quiz_guard.sh > /tmp/dory/quiz_guard.log 2>&1 &
```
- It first quizzes the start point as the baseline, then each new save: ARC-Challenge and MMLU, 100 questions each, answer with one letter, on CPU cores the trainer does not use.
- A save that passes is kept as `/workspace/out/last_good_state.pt`, and uploaded to `$BUCKET/last_good_state.pt` when BUCKET is set.
- Two saves in a row more than 0.08 below the baseline stop training.
- Results go to `/tmp/dory/quiz_log.jsonl`.

The same quiz by hand:
```bash
TPU_VISIBLE_DEVICES= JAX_PLATFORMS=cpu taskset -c 150-179 nice -n 19 \
  ~/venv312/bin/python tools/mcq_check.py trained 100 /workspace/out/trainer_state.pt   # also run once with: base 100
```
The released model scores ~0.87 (ARC-Challenge) and ~0.74 (MMLU). Stop and investigate if the trained weights fall well below.

## 5b. DORY_MIX=v4
v3's chat format with a new table and no repeats. The data code is `train/data_v4.py`; the table, the reasons and the run-out estimates are in [RESEARCH.md](RESEARCH.md) 4.11.

**Before the first launch:**
- `train/data_v4.py`, `train/chatfmt.py` and `train/honest_eval.py` must be in `/workspace/code` (`cp train/*.py /workspace/code/`).
- A Hugging Face token with access to `nvidia/Nemotron-Post-Training-Dataset-v2`, as for v3 (`DORY_DROP=nemo_chat` runs without it).
- Build the test-set cache once: `~/venv312/bin/python /workspace/code/honest_eval.py`. Without it the trainer builds it at start, on all four ranks at once.
- On any PC, without torch: `python tools/data_v4_selftest.py` (no network) and `python tools/data_v4_check.py --tok <tokenizer folder>` (streams a few rows of every dataset).

**Launch:**
```bash
DORY_MIX=v4 bash scripts/launch.sh
```
- `DORY_FRESH_DATA`, which `launch.sh` sets, has no effect on v4. `DORY_DROP` works. `DORY_V4_RESERVE` (48) is the number of blocks each source reads ahead on each chip.
- At start the log shows the table (source, share, format, parts), `v4: N data parts opened in Ns` and, on a resume, `v4: data position restored in Ns`.
- **Opening takes minutes.** All parts are opened in parallel before the first step. The slowest is `opencsg/Fineweb-Edu-Chinese-V2.1` (about 29,000 files): 8 minutes on a home PC, not yet timed on the VM.

**What the data does:**
- No row is used twice. A part that runs out is dropped from its source; a source that runs out leaves the mix on every chip and the other shares are rescaled. The log says so (`v4: step N: used up and removed from the mix: ...`, and a record `{"data_removed": [...], "step": N}` in `train_log.jsonl`).
- 1% of the groups (question, theory or problem) are never trained on. The trainer's closing evaluation and `DORY_MIX=v4 python tools/val_loss.py ...` are built from those rows only. They are different rows from v3's held-out heads, so don't compare v4 losses with v3 losses.

**The data log.** Every save adds `{"data": {source: counts}, "step": N}` to `train_log.jsonl`. Counts are totals over the four chips since the data started:

| count | meaning |
|---|---|
| `read` | stream position: rows pulled from the source's datasets (the furthest chip, summed over parts) |
| `kept` | rows that passed every filter (each chip holds up to about 48 blocks of them per source, read ahead and not yet trained) |
| `capped` | dropped because their group already had `cap` rows |
| `heldout` | dropped because their group is held out |
| `dup` | exact duplicates |
| `empty` | the mapper had nothing to use (a missing answer, a trace cut off inside `<think>`) |
| `long` | over 30,000 characters in a chat source: surely over the token limit |
| `contaminated` | shares a long n-gram with a test set |
| `unrendered` | over 6,144 tokens, or nothing to train on after the chat template |

**Resume.**
- Saves are made at a stop check (every 20 steps), so the weights and the data position in `trainer_state.pt` (`data_state`) match. `stop_at_save.sh` works as before.
- On a restart each chip replays its row selection up to the saved position: it downloads and maps those rows again, without tokenising. The later in a run, the longer this takes; it has not been timed on the TPU VM. Training then continues at the next unused row (the rest of a half-used row is skipped).
- A save without `data_state` (v1-v3) starts the data from row 0. So does a change of parts (another `DORY_DROP`, an edited table) or of the number of chips, and rows already trained on are then used again.
- A dataset that changes on the Hub between launches gives a warning (`resume is not exact`).
- A dropped connection reopens that part at the same row. After 20 failures in a row (about 30 minutes) the part is given up with a `GIVING UP` line and the run goes on without it.

## 6. Watch for trouble
- **`loss became non-finite; stopping before saving bad weights`**: the trainer stopped itself, and the last save is still good. Relaunch with the fp32 fallback kernel setting.
- **HTTP 429 / `CAPACITY` errors from datasets** at startup: these retry by themselves.
- **Speed far below ~8k tok/s after 20 minutes:** check that nothing else is using the CPU (`uptime`). A stray CPU job slowed training 3x once. Confine any CPU-side job with `taskset -c 150-179 nice -n 19`.

## 7. Change something safely
- Make changes only at a save: `scripts/stop_at_save.sh`, change, then `scripts/launch.sh`.
- **Benchmark on free chips instead** when you can: `scripts/bench_run.sh` runs N steps from the current save without writing anything, with the loop count and layer group fixed. Compare runs with `tools/bench_cmp.py`. `scripts/bench_series.sh` is the 2026-12-30 series.
- For kernel or precision changes in a running job, use the pattern in `scripts/pause_cfg.sh`. It covers:
  - a benchmark on one chip against float64 references from real layers;
  - automatic fallbacks if the new run dies or logs a NaN;
  - a watchdog;
  - a fair speed check that switches back if the change is slower.

### Unpadded GDN kernels (tokamax patch, on by default)
**Tested on TPU on 2026-12-30:** every config was bit-exact on one chip; on 4 chips `NOPAD_K=0 NOPAD_V=0 NOPAD_NATIVE=1` ran a median 12,782 tok/s vs 10,049 stock (+27%) with identical loss at every logged step. `launch.sh` now uses it by default.

tokamax 0.0.19 pads Dory's key and value heads (64 and 32) to 128 before its forward state/output kernel (Dory's backward kernel already runs unpadded). The patch `train/tokamax-0.0.19-dory-align.patch` makes that padding a setting, on a copy of tokamax in `/workspace/code/tokamax_dory`; the installed package is not changed. With the variables unset it pads as upstream does.

| variable | value |
|---|---|
| `TOKAMAX_KDA_ALIGN_K`, `TOKAMAX_KDA_ALIGN_V` | `128` (default) = upstream, `0` = no padding |
| `TOKAMAX_KDA_NATIVE_OUT` | `1` = the forward writes its output directly in the final layout (needs `ALIGN_V=0`) |

With training stopped, run the whole test (install, one-chip check, then a 4-chip A/B if the gain is at least 3%):
```bash
bash scripts/nopad_test.sh
```
Or step by step:
```bash
bash scripts/install_tokamax_patch.sh
TPU_VISIBLE_DEVICES=0 PYTHONPATH=/workspace/code/tokamax_dory ~/venv312/bin/python tools/nopad_check.py
```
- `nopad_check.py` compiles each config in its own process, compares the output and all gradients with the 128/128 baseline and writes `/tmp/dory/nopad_check.json`. A config passes as `exact` (relative difference at most 1e-5) or `rounding` (only rare one-step bf16 rounding flips: max difference within 2 bf16 steps, mean difference at most 1e-3). Anything else is `FAIL`.
- `launch.sh` uses `NOPAD=1` with K=0, V=0, native=1 and installs the patched copy on its first launch. `NOPAD=0` goes back to the stock tokamax.
- Rerun `nopad_test.sh` after any change to tokamax, jax or the kernel settings; the patch is for tokamax 0.0.19 only.

## 8. Export the model
Before exporting, check that long context survived (next section), and compare held-out loss (val loss) of the released model, the start state and the save on the same tokens:
```bash
VAL_OUT=/tmp/dory/val_cur.json TPU_VISIBLE_DEVICES= JAX_PLATFORMS=cpu DORY_MIX=v3 taskset -c 90-119 nice -n 19 \
  ~/venv312/bin/python tools/val_loss.py base /workspace/out/last_good_state.pt --loops 2
```
- It uses the trainer's own held-out blocks (the first 500 rows of each source, which training skips): 20 blocks of 512 tokens per source, assistant tokens only for chat sources, per-source loss plus means. The blocks are cached, so later runs score the same tokens.
- The trainer's own closing evaluation crashed in runs launched before commit 55325d3 (a variable-name bug in `heldout_blocks`). The save happens before it, so nothing is lost; use `val_loss.py` instead.

### Keep the 256K context: long-range blend and recall check
Dory 2.0 was extended to 256K tokens (50B tokens at 256K, then long-context SFT and RL). Our runs train at 1,024 tokens, which a single v6e-4 can't change: one 256K sequence would need roughly 200 GB of saved activations. Training that short can wear down long-range recall (PRISM, arXiv 2603.17074, saw a 128K score fall from 59 to 6.5), so at the end:
1. See how far the long-range weights moved: `python tools/blend_longctx.py --state /workspace/out/last_good_state.pt --drift-only`.
2. Write blends that reset only those weights partway toward the released model (`--alpha 0.5`, `0.7`, `1.0`; `--set attn+gates` = the 6 attention layers plus the delta-rule memory controls, about 5% of the weights). Every other trained weight is kept. Each file is ~6.6 GB in `/workspace/blend/`.
3. Score the released model, the save and each blend on many-key recall, and quiz each blend:
```bash
TPU_VISIBLE_DEVICES= JAX_PLATFORMS=cpu taskset -c 120-149 nice -n 19 ~/venv312/bin/python tools/recall_check.py \
  base /workspace/out/last_good_state.pt /workspace/blend/blend_attn+gates_a0.70.pt \
  --task multikey --lengths 4096,16384 --depths 0.1,0.3,0.5,0.7,0.9 --per-depth 2
TPU_VISIBLE_DEVICES= JAX_PLATFORMS=cpu ~/venv312/bin/python tools/mcq_check.py trained 100 /workspace/blend/blend_attn+gates_a0.70.pt
```
4. Keep the blend that brings recall (key_logp first, then key_acc) back to the released level while keeping the quiz score, and export that one (`merge_state.py --state <blend>`).
- `recall_check.py` scores the reply teacher-forced (no generation code needed). Measured on 30 CPU cores: ~40 s per sample at 4K, ~160-300 s at 16K, ~330 s at 32K.
- Use `--task multikey`, not the default pass key. On 2026-12-31 the released model and a 158M-token save both scored 6/6 on the pass key at 4K, 16K and 32K, with the answer at near-certain probability, so that test can't show damage at these lengths. The many-key task fills the context with look-alike key/number lines (RULER's many-key needle test) and leaves headroom at 4K-16K.
- Give each run its own `RECALL_OUT` and check `pgrep -af recall_check` first: two runs writing one file overwrite each other.

```bash
BUCKET=gs://my-dory-ckpt bash scripts/export.sh
```
- It tests the bucket write first, and if that fails it leaves training running.
- It then waits for the next save, stops training, and builds `/workspace/final` with `scripts/merge_state.py`.
- It uploads to new names (`final-step<N>/`, `trainer_state_step<N>.pt`, `logs-step<N>/`) and compares CRC32C checksums. It ends with `EXPORT_DONE`, or `EXPORT_FAILED` if the files are still only on the VM.
- `/workspace/final` is a normal Hugging Face folder: safetensors, config and tokenizer.
- The base model's licence applies to the weights (see its model card).

## 8b. Loop self-distillation (optional, after the run; docs/RL_PLAN.md phase 2)
The model at 4 loops teaches itself at fewer loops. On 2026-12-31 one loop scored ARC 0.67 against 0.88 at four, so there is a gap to close.
1. Put the chosen save in place as the start: `cp <save> /workspace/out/trainer_state.pt` (keep a copy of the old file).
2. Measure before: `MCQ_LOOPS=1` and `MCQ_LOOPS=4` quizzes, and `val_loss.py <save> --loops 1,2,4`.
3. Launch with the same script and settings, plus the distillation switch:
```bash
DORY_DISTILL=1 nohup bash scripts/launch.sh --hours 3 > /workspace/torch_train.log 2>&1 &
```
- Each micro-batch runs the live weights at 4 loops under `no_grad` (the teacher), then the student at 1, 2 or 3 loops. Loss = CE + 0.5 · KL(teacher ‖ student) on the scored tokens, per 256-token chunk. 15% of steps are plain 4-loop CE steps with no teacher pass, so the 4-loop path keeps its own training signal. The log shows `loss` (the CE, comparable with earlier runs) and `kl` (averaged over all steps in the window, including the plain ones at 0).
- Settings: `DORY_DISTILL_W` (0.5), `DORY_DISTILL_T` (1.0), `DORY_DISTILL_TEACHER_LOOPS` (4), `DORY_DISTILL_STUDENT` (`1:0.35,2:0.35,3:0.15,4:0.15`).
- Expected cost: 1.2-1.4x a normal step per token (our two estimates differ), and ~2 GB more HBM (~15-17 GB of 32) for the teacher's and student's log-probabilities kept per chunk. If HBM is tight, compute the KL in 128-token chunks. Not yet run on a TPU: bench it first (with and without `DORY_DISTILL=1`, `DORY_BENCH_STEPS=20 DORY_BENCH_LOOPS=2`) and check that the first `kl` values are finite and not huge.
4. Measure after, the same way. Keep the result if 1 and 2 loops improve and 4 loops holds. Then redo the long-range blend and recall check (§8).

## 8c. Honest tests (datasets training never reads)
The trainer's held-out loss comes from the datasets it trains on, so repeats and near-duplicates can make it fall while the model learns little. `train/honest_eval.py` holds tests from datasets that are never in the training mix.

| what | sets | what it measures |
|---|---|---|
| honest loss | `gsm8k_test`, `math500` | worked math solutions |
| | `s1k_traces` | long reasoning traces (30 problems with correct answers) |
| | `counsel_chat` | therapists' answers to real questions |
| | `prontoqa`, `folio_val` | the logic label only (very few scored tokens, so noisy) |
| | `wikitext_test`, `pg19_test`, `c4_val`, `skypile_zh` | plain text: Wikipedia, old books, web, Chinese web |
| EQ quizzes | `emobench_eu`, `emobench_ea`, `siqa` | what someone feels, what to do or say (EmoBench is half Chinese) |
| logic quizzes | `zebra_mc`, `prontoqa_mc`, `folio_mc`, five BIG-Bench Hard tasks | deduction |
| math quiz | `aqua_test` | algebra word problems |

`gsm8k_test` problems are new, but training includes GSM8K's training split, so it is the closest of these to the training data.

```bash
python train/honest_eval.py    # once before training: builds the decontamination set, prints its counts
TPU_VISIBLE_DEVICES= JAX_PLATFORMS=cpu taskset -c 150-179 nice -n 19 ~/venv312/bin/python tools/skills_quiz.py \
  base /workspace/out/last_good_state.pt --loops 2                      # quizzes, 200 items per set
TPU_VISIBLE_DEVICES= JAX_PLATFORMS=cpu taskset -c 90-119 nice -n 19 ~/venv312/bin/python tools/val_loss.py \
  base /workspace/out/last_good_state.pt --honest --loops 2             # honest loss, under "honest" in the JSON
```
- `--dry` on either tool builds the sets and prints counts without loading a model. `tools/honest_check.py --tok <tokenizer folder>` shows an example of each set and tests the decontamination.
- **Decontamination:** the training data pipeline calls `contaminated(text)` on every row. A row that shares 13 words in a row (Chinese: 20 characters) with any test item above, with the Chinese translations of the GSM8K test, or with an ARC-Challenge or MMLU test question, is dropped. Test texts shorter than that can't be caught. `meta-math/GSM8K_zh` carries those translations inside its `train` split: the data pipeline should also keep only rows whose `split` column is `train`. The set is cached in `$DORY_DECONTAM_CACHE` (default `/workspace/out/decontam_ngrams.bin`).
- **What counts as real improvement:** honest loss down and skill accuracy up, while ARC-Challenge and MMLU hold. A fall in the mix's held-out loss alone doesn't count.
- **Noise:** with 200 items, one accuracy has a standard error of about 0.035, so treat small differences as nothing and look at the group means. `chance` in the table is what guessing would score.

## 9. Delete the VM (stops the bill)
```bash
gcloud compute tpus tpu-vm delete dory-v6e --zone <zone>
```
Delete only after `export.sh` printed `EXPORT_DONE`. The VM's disk goes with it. The bucket itself costs a few cents per GB per month.
