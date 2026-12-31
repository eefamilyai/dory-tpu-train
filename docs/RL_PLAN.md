# Plan after continued pretraining: loop distillation and RL

Drafted 2026-12-31 by Claude and DeepSeek for the owner. Nothing here has run yet. Costs are estimates, at ~14 SGD per hour for the v6e-4.

## Key facts
- **No generation path on the TPU.** `train/dory2_torchtpu.py` has no KV cache and no recurrent decode step, so on-policy RL rollouts can't run there without new code: a GDN state step, an attention KV cache and loops. Our guess is 1-2 days of risky work, at an unknown speed.
- **Dory2 does run in vLLM on GPU.** The model card points to vLLM PR #69214 and a fork branch with per-request loop counts, last-loop KV caching and self-speculative loop drafting. NVIDIA's own RL was GRPO with NeMo RL and NeMo Gym, on GPUs, across 23 environments.
- **GPU access on Google Cloud.** Free-trial accounts can't attach GPUs. GPUs need the account upgraded to paid (spend past the credit then goes to the card) and a GPU quota request, which can take days. The other route is renting one 80 GB GPU elsewhere.
- **Loops.** Elastic Latent Recurrence trains by mixing loop counts in each update; we found no loop distillation in the paper (from its abstract). Our trainer already samples 1-4 loops per step, with one loop every 10th step.

## Phase 0: measure first (CPU, free)
- **Loop gap.** Quiz the final model at loops 1, 2 and 4: `MCQ_LOOPS=1 python tools/mcq_check.py trained 100 <state>`. If 1 loop already scores close to 4, phase 2 isn't worth its compute.
  - First result (step 32,077, same 100+100 items): 1 loop ARC 0.67 / MMLU 0.63, 2 loops 0.82 / 0.72, 4 loops 0.88 / 0.70. The gap is large, so phase 2 stays in. Still to do: the released model at 1 loop, to see how much of the gap is by design.
- **Long context.** Run `tools/recall_check.py --task multikey` on the released model and the final model (RUNBOOK, "Keep the 256K context"). The pass-key task was saturated (6/6 at 4K-32K for both models at step 37,739).

## Phase 1: finish pretraining (current account)
Run to the end, blend only the long-range weights (`tools/blend_longctx.py`), pick the blend by recall and quiz, then export.

## Phase 2: loop self-distillation (TPU, second pretraining account)
The owner's idea: the model at 4 loops teaches itself at 1-2 loops. It needs no generation, so our trainer can do it.
- **Status (2026-12-31):** built into the trainer behind `DORY_DISTILL=1` (RUNBOOK §8b); not yet run on a TPU. The owner asked for it to be built while the main run continues.
- **Teacher:** the live weights at 4 loops under `no_grad`. A frozen copy is ruled out: it would add 8 GB of HBM (13 → 21 of 32) and go stale.
- **Student:** the same weights at 1, 2 or 3 loops (35/35/15%). The other 15% are plain 4-loop CE steps, so the teacher's own path keeps training (DeepSeek's review).
- **Loss:** `CE + 0.5 · T² · KL(teacher ‖ student)` on the scored tokens (assistant tokens in chat sources), T = 1 by default, computed per 256-token lm_head chunk so no full-vocab tensor is held.
- **Data:** 50-100M tokens of the v3 chat sources.
- **Cost (estimate by layer passes, not measured):** the teacher is a 4-loop forward without backward (~124 layer passes). The student averages 1.8 loops with recompute and backward (~284). A normal step averages 2.5 loops (~352), so a distill step costs ~1.2x per token (DeepSeek estimates 1.3-1.4x): ~9-10k tok/s, and 50-100M tokens in ~1.5-3 h, ~20-40 SGD.
- **Expected:** better 1-2 loop quality and a higher self-speculative acceptance rate. 4-loop quality should hold, because the teacher is always at 4 loops; check it.
- **Afterwards:** repeat the quiz at loops 1/2/4, recall, and the long-range blend if recall dropped.

## Phase 3: RL (GPU, RL account)
- **Stack:** vLLM (Dory2 fork) for rollouts, with TRL or verl for training.
- **3a. Rejection sampling first.** Sample 4-8 answers per prompt, keep the ones that check out (math answers, code tests), then fine-tune on them. It's cheaper and lower risk than GRPO, on the same setup.
- **3b. GRPO with verifiable rewards:** math answer checks, code unit tests and instruction-following checkers, with a chat reward model later. Sample the loop count 1-4 per rollout so every loop count improves.
- **Size:** 500-2,000 prompts × 4-8 samples per run on one 80 GB GPU, ~20-100 SGD per run, 2-3 days including setup.
- **Gates for every run:** the letter quiz, recall, and GSM8K/IFEval with vLLM before and after. Blend the long-range weights again if recall drops.

## If no GPUs
Either write the TPU decode path (1-2 days, risky, unknown speed), or run offline DPO on existing preference data in our trainer (needs no generation, but is weaker than on-policy RL).
