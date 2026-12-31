# Loops / think router for Dory 2.0 4B

Picks, per user request, the number of recurrent loops (1-4) and a thinking budget
(0 = off, 1 = up to 256 tokens, 2 = up to 1024, 3 = no limit).

```python
from router import decide
decide("What is 17 * 23 + 9?")   # {"loops": ..., "think_budget": ...}
```

Needs numpy, torch (CPU), transformers, `router_weights.npz` and the encoder
[intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small)
(MIT, about 470 MB, downloaded on first use). `Router.decide` takes `loops_tolerance` (reply NLL that
may be given up for fewer loops, nats per token) and `think_threshold`: higher spends less compute,
lower spends more. The encoder reads at most 128 tokens (the start and the end of the request).

**It is not better than always using 3 loops yet:** its loop choices have no measurable skill, and its
think budgets come from teacher forcing that one real-generation check did not support. Numbers and
limits: docs/RESEARCH.md 4.13.

## Files
| file | what it does |
|---|---|
| `fetch.py` | downloads the train rows into `raw/` (public sets anonymously; three gated Nemotron shards, about 540 MB, into `nemo/`) |
| `build_data.py` | `data/prompts.jsonl`: train splits only, test overlap dropped, 10% held out by group hash |
| `score.py` | teacher-forced NLL with `jaxtrain/model.py` on one TPU chip: loops 1-4, and think budgets at loops 3 |
| `train_router.py` | labels, the trade-off tables, the MLP on frozen e5 embeddings, evaluation, export |
| `validate_think.py` | GSM8K with thinking off and on, by real generation on a llama.cpp server |
| `router.py` | the runtime: e5-small on CPU plus two small MLPs in numpy |
| `env.sh` | TPU environment for chip 1 |

## Rebuild (TPU VM)
Copy this folder to `/workspace/speed/router`, with `lib/` holding `train/data_v4.py`,
`train/honest_eval.py`, `train/chatfmt.py` and `jaxtrain/model.py`.

```bash
cd /workspace/speed/router && . ./env.sh
python fetch.py && python build_data.py
python score.py loops && python score.py think      # resumes if rerun
python train_router.py labels && python train_router.py train
python validate_think.py --n 100 --minutes 80
```

## Labels
- **Loops:** the label is the smallest loop count whose mean reply NLL is within 0.02 nats per token of
  the best of the four (reply scored with thinking off). The router does not classify it. It predicts
  each loop count's NLL gap to loops 4 and takes the fewest loops within `loops_tolerance`, which beat
  a 4-class head. The default tolerance is the largest that is no worse than always 3 loops on the
  validation prompts.
- **Think:** NLL of the final reply with no trace, with the first 256 trace tokens, the first 1024 and
  the whole trace (at most 1024 from the start plus 2048 from the end). 0 if the whole trace gains less
  than 0.1 nats per token, else the smallest budget with 80% of the gain. Prompts without a reference
  trace (multiple choice, casual chat, writing, most Chinese chat) do not train the think head.

The reference traces come from other models and people. Teacher forcing asks whether the trace makes
the reference answer more likely, not whether Dory's own thinking would. See 4.13 for the check by
generation.
