"""Download the train rows the router set needs into raw/<name>.jsonl.

Public datasets are read anonymously (no token), so this does not use the account's API quota that the
trainer's streams share. Small files are read whole; of the big ones only the first row group(s) or
the first megabytes. NVIDIA's Nemotron set is gated: its three shards are downloaded once into nemo/
with hf_hub_download and the account's configured token.
"""
import io
import json
import os
import random
import sys

import pyarrow.parquet as pq
import requests
from fsspec.implementations.http import HTTPFileSystem

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")
NEMO = os.path.join(HERE, "nemo", "data")
SEED = 7


def url(repo, path):
    return f"https://huggingface.co/datasets/{repo}/resolve/main/{path}"


def get(repo, path, nbytes=None):
    head = {"Range": f"bytes=0-{nbytes - 1}"} if nbytes else {}
    r = requests.get(url(repo, path), headers=head, timeout=600)
    r.raise_for_status()
    return r.content


def jsonl(repo, path, nbytes=None):
    lines = get(repo, path, nbytes).split(b"\n")
    if nbytes and len(lines) > 1:
        lines = lines[:-1]  # the last line is cut
    return [json.loads(x) for x in lines if x.strip()]


def parquet(repo, path):
    return pq.read_table(io.BytesIO(get(repo, path))).to_pylist()


def parquet_head(repo, path, groups=1, columns=None, cap=20000):
    """The first row group(s) of a big parquet file, by range requests."""
    fs = HTTPFileSystem()
    with fs.open(url(repo, path), "rb", block_size=4 << 20) as f:
        pf = pq.ParquetFile(f)
        out = []
        for g in range(min(groups, pf.num_row_groups)):
            out += next(pf.iter_batches(batch_size=cap, row_groups=[g], columns=columns)).to_pylist()
            if len(out) >= cap:
                break
    return out[:cap]


def nemo(shard, want, on):
    """Rows of one Nemotron shard with reasoning on/off, drawn from a few row groups."""
    path = os.path.join(NEMO, shard + ".parquet")
    if not os.path.exists(path):
        from huggingface_hub import hf_hub_download
        hf_hub_download("nvidia/Nemotron-Post-Training-Dataset-v2", f"data/{shard}.parquet",
                        repo_type="dataset", local_dir=os.path.dirname(NEMO))
    pf = pq.ParquetFile(path)
    rng = random.Random(SEED)
    groups = list(range(pf.num_row_groups))
    rng.shuffle(groups)
    out = []
    for g in groups:
        flags = pf.read_row_group(g, columns=["reasoning"]).column("reasoning").to_pylist()
        idx = [i for i, v in enumerate(flags) if (v == "on") == on]
        if not idx:
            continue
        take = rng.sample(idx, min(len(idx), max(100, want // 8)))
        out += pf.read_row_group(g, columns=["messages"]).take(take).to_pylist()
        if len(out) >= want:
            break
    return out


MATH = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory",
        "prealgebra", "precalculus"]
CQIA = ["zhihu", "exam", "coig_pc", "wiki", "douban", "finance", "chinese_traditional"]
MOT = "open-r1/Mixture-of-Thoughts"


def cqia():
    from huggingface_hub import HfApi
    files = [(f.path, f.size) for f in HfApi(token=False).list_repo_tree("m-a-p/COIG-CQIA", repo_type="dataset",
                                                                          recursive=True)
             if hasattr(f, "size") and f.path.endswith(".jsonl") and f.path.split("/")[0] in CQIA]
    rows = []
    rng = random.Random(SEED)
    for sub in CQIA:
        mine = []
        for path, size in sorted(x for x in files if x[0].startswith(sub + "/")):
            got = jsonl("m-a-p/COIG-CQIA", path, 1_500_000 if size > 1_500_000 else None)
            mine += [{"instruction": r.get("instruction"), "input": r.get("input"), "output": r.get("output")}
                     for r in got]
        rng.shuffle(mine)
        rows += mine[:600]
    return rows


JOBS = {
    "gsm8k": lambda: parquet("openai/gsm8k", "main/train-00000-of-00001.parquet"),
    "math": lambda: [r for n in MATH
                     for r in parquet("EleutherAI/hendrycks_math", f"{n}/train-00000-of-00001.parquet")],
    "gsm8k_zh": lambda: [json.loads(x) for x in get("meta-math/GSM8K_zh", "GSM8K_zh.json").split(b"\n") if x.strip()]
    if get("meta-math/GSM8K_zh", "GSM8K_zh.json", 1) == b"{" else json.loads(get("meta-math/GSM8K_zh", "GSM8K_zh.json")),
    "folio": lambda: jsonl("tasksource/folio", "folio_v2_train.jsonl"),
    "proofwriter": lambda: parquet("tasksource/proofwriter",
                                   "data/train-00000-of-00002-6176cf3d78f48858.parquet"),
    "knights": lambda: [r for n, k in ((2, 200), (3, 1000), (4, 1000), (5, 1000), (6, 1000), (7, 1000), (8, 1000))
                        for r in jsonl("K-and-K/knights-and-knaves", f"train/people{n}_num{k}.jsonl")],
    "arc_easy": lambda: parquet("allenai/ai2_arc", "ARC-Easy/train-00000-of-00001.parquet"),
    "arc_challenge": lambda: parquet("allenai/ai2_arc", "ARC-Challenge/train-00000-of-00001.parquet"),
    "mmlu_aux": lambda: parquet("cais/mmlu", "auxiliary_train/train-00000-of-00001.parquet"),
    "csqa": lambda: parquet("tau/commonsense_qa", "data/train-00000-of-00001.parquet"),
    "mbpp": lambda: parquet("google-research-datasets/mbpp", "full/train-00000-of-00001.parquet"),
    "writing": lambda: parquet_head("euclaise/writingprompts",
                                    "data/train-00000-of-00002-105e07cb0d199464.parquet", cap=6000),
    "dolly": lambda: jsonl("databricks/databricks-dolly-15k", "databricks-dolly-15k.jsonl"),
    "everyday": lambda: parquet("HuggingFaceTB/everyday-conversations-llama3.1-2k",
                                "data/train_sft-00000-of-00001.parquet"),
    "cqia": cqia,
    "zh_distill": lambda: jsonl("Congliu/Chinese-DeepSeek-R1-Distill-data-110k", "distill_r1_110k.jsonl",
                                30_000_000),
    "openr1": lambda: parquet_head("open-r1/OpenR1-Math-220k", "all/default-00000-of-00010.parquet",
                                   columns=["messages"], cap=2500),
    "mot_code": lambda: parquet_head(MOT, "code/train-00000-of-00008.parquet", columns=["messages"], cap=2500),
    "mot_science": lambda: parquet_head(MOT, "science/train-00000-of-00004.parquet", columns=["messages"],
                                        cap=2500),
    "nemo_chat_on": lambda: nemo("chat-00006-of-00012", 3000, True),
    "nemo_code": lambda: nemo("code-00000-of-00002", 800, False),
    "nemo_stem": lambda: nemo("stem-00000-of-00002", 1200, False),
}


def main():
    os.makedirs(RAW, exist_ok=True)
    for name in sys.argv[1:] or list(JOBS):
        path = os.path.join(RAW, f"{name}.jsonl")
        if os.path.exists(path):
            continue
        try:
            rows = JOBS[name]()
            with open(path + ".part", "w", encoding="utf-8") as f:
                f.writelines(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in rows)
            os.replace(path + ".part", path)
            print(f"{name:16s} {len(rows):7d} rows {os.path.getsize(path) / 1e6:8.1f} MB", flush=True)
        except Exception as e:
            print(f"{name:16s} FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
