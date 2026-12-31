"""Continue training Dory 2.0 in pure JAX: the training semantics of train/train_torchtpu.py, one
controller process for all chips. Start it with jaxtrain/launch.sh.

Same as the torch trainer: group-wise training (layer groups from the output side, --group-params,
rotating every --rotate-steps, fp32 master weights and a fresh AdamW with an 8-step warmup per
group, bf16 frozen weights, grad-norm clip 1.0), loop counts and data source per row from
random.Random(step), the same data code (DORY_MIX, data_v4.py with 4 data ranks), loss = mean over
data ranks of sum(NLL)/counted, loop self-distillation (DORY_DISTILL=1), DORY_BENCH_*, the same
trainer_state.pt (torch.save: fp16 decoder layers, step, tokens, data_state), log lines and export.

Different: the 4 torchrun ranks are "data ranks" inside one process. With fewer chips than data ranks
each chip runs its ranks one after another, so the data and the gradient are the same on 1, 2 or 4
chips.

New switches: --remat auto|none|save-matmuls|full, --precompile, --data-bench N, --stop-step N, a
stop file (<out>/stop: save at the next 20-step check and exit), DORY_EXACT_RESUME=1 (the save also
holds the trained group's fp32 weights, so the step after a resume gives the same loss; the torch
trainer ignores that entry).
"""
import argparse
import gc
import glob
import json
import logging
import math
import os
import pickle
import shutil
import statistics
import subprocess
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import feed as F  # noqa: E402

# jax is imported inside the functions: the data processes import this file and must stay without it.

INFLIGHT = 2  # steps dispatched ahead of the one being waited for


def note(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="/workspace/base")
    ap.add_argument("--out", default="out")
    ap.add_argument("--resume-dir", default="", help="also look for trainer_state.pt under this folder")
    ap.add_argument("--hours", type=float, default=11.0, help="whole run, including evals")
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--seq-max", type=int, default=0, help="only --seq is supported (no curriculum)")
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--batch", type=int, default=2, help="sequences per micro-batch per data rank")
    ap.add_argument("--ranks", type=int, default=4, help="data ranks (the torch trainer's chips)")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup-steps", type=int, default=8,
                    help="linear LR warm-up after every group switch (each switch has a fresh AdamW)")
    ap.add_argument("--group-params", type=float, default=170e6)
    ap.add_argument("--rotate-steps", type=int, default=40)
    ap.add_argument("--eval-items", type=int, default=200)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--export", action="store_true", help="save the full updated model at the end")
    ap.add_argument("--export-only", action="store_true",
                    help="no training: write (and with --ckpt-uri copy) the model of the save in --out")
    ap.add_argument("--run-before-eval", action="store_true")
    ap.add_argument("--no-after-eval", action="store_true")
    ap.add_argument("--save-minutes", type=float, default=30.0)
    ap.add_argument("--stop-step", type=int, default=0, help="save and exit at this step, rounded up to a 20-step check (tests)")
    ap.add_argument("--remat", default=os.environ.get("DORY_JAX_REMAT", "auto"),
                    choices=["auto", "none", "save-matmuls", "full"])
    ap.add_argument("--hbm-limit", type=float, default=31.5, help="GB per chip for --remat auto")
    ap.add_argument("--cache-dir", default=os.environ.get("DORY_JAX_CACHE", "/workspace/speed/jax_cache"))
    ap.add_argument("--prefetch", type=int, default=8, help="steps of batches kept ready")
    ap.add_argument("--data", default="mix", choices=["mix", "synthetic"],
                    help="synthetic: random token rows, to measure speed without the data pipeline")
    ap.add_argument("--precompile", action="store_true", help="compile every step program, then exit")
    ap.add_argument("--precompile-workers", type=int, default=0)
    ap.add_argument("--groups", default="", help="--precompile: only these groups, e.g. 0,1")
    ap.add_argument("--data-bench", type=int, default=0, help="measure the data pipeline over N steps")
    ap.add_argument("--lazy", action="store_true",
                    help="compile missing step programs in the background while training; until a group's "
                         "programs exist its turn goes to a group that has them")
    ap.add_argument("--train-hours", type=float, default=0.0, help="train this long (replaces --hours)")
    ap.add_argument("--wait-for", default="", help="start the data processes, then wait for this file "
                                                   "before touching the chips")
    ap.add_argument("--eval-at-save", action="store_true",
                    help="held-out loss, ARC and MMLU at step 0 and after every save (one EVAL line)")
    ap.add_argument("--eval-per-source", type=int, default=20, help="held-out blocks per source")
    ap.add_argument("--arc-items", type=int, default=0, help="fewer ARC than MMLU items (--eval-items)")
    ap.add_argument("--guard-mmlu-drop", type=float, default=0.0,
                    help="with --guard-mmlu: the floor is the step-0 MMLU minus this")
    ap.add_argument("--guard-mmlu", type=float, default=0.0,
                    help="with --eval-at-save: save and exit after 2 evals in a row with MMLU under this "
                         "or held-out loss over the step-0 value")
    ap.add_argument("--ckpt-uri", default=os.environ.get("DORY_CKPT_URI", ""),
                    help="copy every save and the export under this gs:// prefix (size and crc32c checked)")
    ap.add_argument("--build-eval-sets", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.seq_max > args.seq:
        ap.error("the sequence-length curriculum (--seq-max > --seq) is not supported")
    return args


def settings(tt):
    """Run settings that come from the environment, parsed by the torch trainer's module."""
    distill = None
    if tt.DISTILL:
        distill = {"w": tt.DISTILL_W, "t": tt.DISTILL_T, "teacher": tt.DISTILL_TEACHER_LOOPS}
    plan = {"student": tt.DISTILL_STUDENT if tt.DISTILL else None, "bench_loops": tt.BENCH_LOOPS}
    return distill, plan


def loop_counts(plan):
    if plan["bench_loops"]:
        return [plan["bench_loops"]]
    if plan["student"]:
        return sorted({n for n, w in plan["student"] if w > 0})
    return [1, 2, 3, 4]


def feed_spec(args, plan, step, data_state, resumed):
    return dict(plan, model=args.model, ranks=args.ranks, seq=args.seq, accum=args.accum,
                batch=args.batch, step=step, data_state=data_state, resumed=resumed)


def find_state(args):
    dirs = [f"{args.out}/trainer_state.pt"]
    if args.resume_dir:
        dirs = sorted(glob.glob(f"{args.resume_dir}/**/trainer_state.pt", recursive=True)) + dirs
    found = sorted((p for p in dirs if os.path.exists(p)), key=os.path.getmtime)
    return found[-1] if found else None


def data_bench(args):
    """Data pipeline alone, consumed as fast as it can be produced."""
    tt = F.torch_trainer()
    _, plan = settings(tt)
    if tt.V4:
        tt.data_v4.contaminated_fn()("warm up")
    t0 = time.time()
    data = F.Feed(feed_spec(args, plan, 0, None, False), tt.MIX, depth=args.prefetch)
    per_step = args.seq * args.accum * args.batch * args.ranks
    steps, marks = 0, []
    try:
        while steps < args.data_bench:
            item = data.get()
            if item[0] == "ready":
                for line in item[2]:
                    note(line)
                note(f"data ready in {time.time() - t0:.0f}s")
                t0 = time.time()
            elif item[0] == "sync":
                marks.append((time.time(), item[1], item[5]))
                note(f"step {item[1]}: {item[5] / 1e6:.1f}M tokens tokenised so far, {item[4]} sources")
            elif item[0] == "batch":
                steps += 1
                if steps == 1:
                    first = time.time()
                    note(f"first batch after {first - t0:.0f}s")
                if steps % 50 == 0:
                    note(f"{steps} steps consumed: {(steps - 1) * per_step / (time.time() - first):.0f} tok/s")
            else:
                break
    finally:
        data.close()
    out = {"steps": steps, "consumed_tok_s": round((steps - 1) * per_step / (time.time() - first))}
    if len(marks) > 2 and marks[-1][2]:
        mid = marks[len(marks) // 2]
        span = marks[-1][0] - mid[0]
        out["consumed_tok_s_2nd_half"] = round((marks[-1][1] - mid[1]) * per_step / span)
        out["tokenised_tok_s_2nd_half"] = round((marks[-1][2] - mid[2]) / span)
        out["tokenised_tok_s_all"] = round(marks[-1][2] / (marks[-1][0] - t0))
    note(f"DATA_BENCH {out}")


def build_eval_sets(args):
    """Held-out blocks per source and the ARC/MMLU quiz, into <out>/eval_sets.pkl. Run as its own
    memory-capped process: the dataset streams it opens go away with it."""
    F.cap_memory()
    tt = F.torch_trainer()
    tok = tt.load_tokenizer(args.model)
    t0 = time.time()
    sets = (tt.heldout_blocks(tok, 512, per_source=args.eval_per_source),
            tt.multiple_choice(tok, args.eval_items))
    if args.arc_items:
        sets[1]["arc_challenge"] = sets[1]["arc_challenge"][:args.arc_items]
    os.makedirs(args.out, exist_ok=True)
    with open(f"{args.out}/eval_sets.tmp", "wb") as f:
        pickle.dump(sets, f)
    os.replace(f"{args.out}/eval_sets.tmp", f"{args.out}/eval_sets.pkl")
    note("eval sets: " + ", ".join(f"{n} {len(b)} blocks" for n, b in sets[0].items()) + "; "
         + ", ".join(f"{n} {len(i)} items" for n, i in sets[1].items()) + f" ({time.time() - t0:.0f}s)")


def _gcloud(*cmd, timeout=3600):
    """`gcloud storage ...`. A snap install is run without its wrapper: snap-confine would not start from
    the trainer process."""
    script = "/snap/google-cloud-cli/current/lib/gcloud.py"
    base = ["/usr/bin/python3", "-S", script] if os.path.exists(script) else ["gcloud"]
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    return subprocess.run([*base, "storage", *cmd], capture_output=True, text=True, timeout=timeout, check=True,
                          env=env).stdout


def _gcloud_json(*cmd):
    data = json.loads(_gcloud(*cmd, "--format=json", timeout=1800))
    return data[0] if isinstance(data, list) else data


def upload(path, dest):
    """Copy one file to a new object (never over an existing one) and compare size and crc32c."""
    error = None
    for _ in range(3):
        try:
            t0 = time.time()
            if not dest.startswith("gs://"):  # a local folder stands in for the bucket in tests
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                shutil.copyfile(path, dest)
                note(f"BUCKET OK {dest} size {os.path.getsize(dest)} (local copy)")
                return True
            _gcloud("cp", "--no-clobber", path, dest)
            local = _gcloud_json("hash", path)["crc32c_hash"]
            remote = _gcloud_json("objects", "describe", dest)
            if remote["crc32c_hash"] == local and int(remote["size"]) == os.path.getsize(path):
                note(f"BUCKET OK {dest} size {remote['size']} crc32c {local} ({time.time() - t0:.0f}s)")
                return True
            error = f"size/crc32c differ: {remote.get('size')} {remote.get('crc32c_hash')} vs {local}"
        except Exception as failed:  # noqa: BLE001  (a copy must never stop training)
            error = f"{failed!r:.100} {(getattr(failed, 'stderr', '') or '')[-400:]}"
        time.sleep(20)
    note(f"BUCKET FAILED {dest}: {error}")
    return False


class Trainer:
    """Weights on the chips, the step programs and the group being trained."""

    def __init__(self, args, distill):
        import jax
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec

        import model as M
        import step as S
        # tokamax logs a several-kB warning per attention layer and compile (no autotuning entry)
        logging.getLogger("absl").setLevel(logging.ERROR)
        self.jax, self.jnp, self.M, self.S, self.args = jax, jnp, M, S, args
        S.setup_cache(args.cache_dir)
        os.makedirs(f"{args.cache_dir}/exe", exist_ok=True)
        self.devices = jax.devices()
        chips = len(self.devices)
        if args.ranks % chips:
            raise SystemExit(f"{args.ranks} data ranks do not divide over {chips} chips")
        self.mesh = Mesh(np.array(self.devices), ("data",))
        self.rep = NamedSharding(self.mesh, PartitionSpec())
        self.data = NamedSharding(self.mesh, PartitionSpec("data"))
        self.cfg = M.load_config(args.model)
        self.shapes = S.param_shapes(args.model)
        self.groups = S.layer_groups(self.cfg, self.shapes, args.group_params)
        self.spec = S.Spec(chips=chips, ranks=args.ranks, accum=args.accum, batch=args.batch,
                           seq=args.seq, distill=distill)
        self.topology = [self.devices[0].device_kind, chips]
        self.programs = {}
        self.loading = {}  # (group, loops) -> Future of a program being loaded ahead
        self.loader = ThreadPoolExecutor(1)
        self.active = None
        self.train, self.m, self.v = {}, {}, {}
        self._eval_fns, self._paths = None, {}
        rep = self.rep
        self._freeze = jax.jit(lambda t: {n: x.astype(jnp.bfloat16) for n, x in t.items()}, out_shardings=rep)
        self._thaw = jax.jit(lambda f: {n: x.astype(jnp.float32) for n, x in f.items()}, out_shardings=rep)

    # ------------------------------------------------- programs

    def program_path(self, group, loops):
        names = self.S.group_names(self.shapes, self.groups[group])
        key = self.S.program_key(self.cfg, self.shapes, self.spec, names, loops,
                                 [self.args.remat, self.args.hbm_limit], self.topology)
        return f"{self.args.cache_dir}/exe/{key}.pkl", names

    def keep_loaded(self, group, upcoming, loop_list):
        """Hold the programs of `group` and `upcoming` only, loading the latter's ahead in the
        background. Each loaded program takes about 90 MB of HBM, so all 92 would take 8 GB."""
        wanted = {group, upcoming}
        for key in [k for k in self.programs if k[0] not in wanted]:
            del self.programs[key]
        for key in [k for k in self.loading if k[0] not in wanted]:
            self.loading.pop(key).cancel()
        for g in (group, upcoming):
            for loops in loop_list:
                key = (g, loops)
                if key not in self.programs and key not in self.loading:
                    path = self.program_path(g, loops)[0]
                    if os.path.exists(path):  # compiling stays in the training thread
                        self.loading[key] = self.loader.submit(self.S.load_executable, path)

    def ready(self, group, loop_list):
        """Are all of this group's step programs compiled?"""
        for loops in loop_list:
            if (group, loops) not in self._paths:
                self._paths[(group, loops)] = self.program_path(group, loops)[0]
            if not os.path.exists(self._paths[(group, loops)]):
                return False
        return True

    def compile_in_background(self, loop_list, workers):
        """Compile every missing step program on a few threads while training goes on."""
        jobs = [(g, n) for g in range(len(self.groups)) for n in loop_list
                if not os.path.exists(self.program_path(g, n)[0])]
        note(f"lazy compile: {len(jobs)} of {len(self.groups) * len(loop_list)} step programs to compile")
        if not jobs:
            return
        left, lock = [len(jobs)], threading.Lock()

        def one(group, loops):
            t0 = time.time()
            try:
                path, names = self.program_path(group, loops)
                fn, info = self.S.compile_step(self.cfg, self.shapes, self.spec, names, loops, self.mesh,
                                               remat=self.args.remat, hbm_limit=self.args.hbm_limit * 1e9)
                self.S.save_executable(path, fn, info)
                what = f"compiled in {time.time() - t0:.0f}s, remat {info['remat']}"
            except Exception as error:  # noqa: BLE001  (that group is skipped)
                what = f"FAILED: {error!r:.300}"
            with lock:
                left[0] -= 1
                note(f"lazy compile: group {group} loops {loops} {what}; {left[0]} left")

        pool = ThreadPoolExecutor(workers)
        for job in jobs:
            pool.submit(one, *job)

    def program(self, group, loops):
        got = self.programs.get((group, loops))
        if got:
            return got
        ahead = self.loading.pop((group, loops), None)
        if ahead is not None:
            try:
                self.programs[(group, loops)] = fn = ahead.result()[0]
                return fn
            except Exception as error:  # load it again below, or compile
                note(f"loading group {group} loops {loops} ahead failed: {error!r:.300}")
        path, names = self.program_path(group, loops)
        t0, how = time.time(), "loaded"
        fn = None
        if os.path.exists(path):
            try:
                fn, info = self.S.load_executable(path)
            except Exception as error:  # a stale or foreign file: compile again
                note(f"cannot load {path}: {error!r:.300}")
        if fn is None:
            how = "compiled"
            fn, info = self.S.compile_step(self.cfg, self.shapes, self.spec, names, loops, self.mesh,
                                           remat=self.args.remat, hbm_limit=self.args.hbm_limit * 1e9)
            try:
                self.S.save_executable(path, fn, info)
            except Exception as error:
                note(f"could not save the executable: {error!r:.300}")
        mem = info.get("mem") or {}
        note(f"step program group {group} loops {loops}: {how} in {time.time() - t0:.1f}s, "
             f"remat {info['remat']}, peak {mem.get('total', 0) / 1e9:.1f} GB "
             f"(args {mem.get('args', 0) / 1e9:.1f}, temp {mem.get('temp', 0) / 1e9:.1f}), "
             f"{info.get('gflops', 0)} GFLOP"
             + (f", trace {info['trace_s']}s compile {info['compile_s']}s, waited for the trace lock "
                f"{info.get('waited_s', 0)}s, failed remat attempts {info.get('failed_s', 0)}s"
                if how == "compiled" else "")
             + (f", {info['all_reduce']} all-reduce in the HLO" if "all_reduce" in info else ""))
        self.programs[(group, loops)] = fn
        return fn

    # ------------------------------------------------- weights

    def load(self, state, exact):
        """Released weights, with the decoder layers of a save on top."""
        self.params = self.M.load_params(self.args.model, sharding=self.rep)
        if set(self.params) != set(self.shapes):
            raise SystemExit("loaded tensors differ from the safetensors headers")
        if state is None:
            return
        unknown = set(state["weights"]) - set(self.params)
        if unknown:
            raise SystemExit(f"the save holds tensors the model lacks: {sorted(unknown)[:3]}")
        weights = state["weights"]
        if exact:
            # the fp16 save rounds values under 6e-5: keep the released tensor where the save is just that
            released = self.jax.device_get({n: self.params[n] for n in weights})
            weights = {n: w for n, w in weights.items()
                       if not np.array_equal(np.asarray(released[n]).astype(np.float16), w.numpy())}
            note(f"exact resume: {len(released) - len(weights)} of {len(released)} saved tensors are the released ones")
        self.params.update(self.M.params_from_state(weights, sharding=self.rep))
        if exact and "jax_exact" in state:
            for name, x in state["jax_exact"].items():
                self.params[name] = self.jax.device_put(x.numpy(), self.rep)
            note(f"exact resume: {len(state['jax_exact'])} fp32 weights of the trained group restored")

    def freeze(self):
        """Put the trained group back into bf16 storage."""
        if self.train:
            self.params.update(self._freeze(self.train))
        self.train, self.m, self.v = {}, {}, {}
        self.active = None

    def select(self, group):
        """Train `group`: fp32 master weights and fresh AdamW moments."""
        self.freeze()
        self.active = group
        names = self.S.group_names(self.shapes, self.groups[group])
        held = {n: self.params.pop(n) for n in names}
        self.train = self._thaw(held)
        # one allocation each: the step donates them, so no two names may share a buffer
        zeros = lambda x: self.jnp.zeros(x.shape, self.jnp.float32, device=self.rep)
        self.m = {n: zeros(x) for n, x in self.train.items()}
        self.v = {n: zeros(x) for n, x in self.train.items()}
        # an exact resume leaves fp32 weights outside the group only if the group just changed
        stray = {n: x for n, x in self.params.items() if x.dtype != self.jnp.bfloat16}
        if stray:
            self.params.update(self._freeze(stray))
        return sum(math.prod(self.shapes[n]) for n in names)

    def step(self, loops, ids, mask, lr, t):
        jax = self.jax
        fn = self.program(self.active, loops)
        step_size = lr / (1 - self.S.B1 ** t)
        sqrt_bc2 = math.sqrt(1 - self.S.B2 ** t)
        put = jax.device_put
        self.train, self.m, self.v, metrics = fn(
            self.train, self.m, self.v, self.params, put(ids, self.data), put(mask, self.data),
            put(np.float32(step_size), self.rep), put(np.float32(sqrt_bc2), self.rep))
        return metrics

    def weights(self):
        return {**self.params, **self.train}

    # ------------------------------------------------- evaluation

    def evaluate(self, tt, heldout, choice_sets):
        jax, jnp, M, cfg = self.jax, self.jnp, self.M, self.cfg
        params = {**self.params, **(self._freeze(self.train) if self.train else {})}
        # the kernels cannot be partitioned over a mesh: evaluate on the first chip's copy alone
        params = {n: next(shard.data for shard in x.addressable_shards if shard.device == self.devices[0])
                  for n, x in params.items()}

        if self._eval_fns is None:
            @jax.jit
            def nll(p, ids, mask):
                labels = jnp.concatenate([ids[:, 1:], ids[:, :1]], 1)
                keep = jnp.concatenate([mask[:, 1:], jnp.zeros_like(mask[:, :1])], 1)
                return M.token_nll(p, ids, labels, keep, 2, cfg)

            @jax.jit
            def pick(p, ids, last, choices):
                hidden = M.forward(p, ids, 2, cfg)
                return jnp.argmax(M.chunk_logits(p, hidden[0, last])[choices])

            self._eval_fns = nll, pick
        nll, pick = self._eval_fns

        result, everything, scored = {}, 0.0, 0
        for name, blocks in heldout.items():
            total, count = 0.0, 0
            for block, mask in blocks:
                s, n = nll(params, np.array([block], np.int32), np.array([mask], np.int32))
                total, count = total + float(s), count + int(n)
            result[f"loss_{name}"] = round(total / count, 4) if count else float("nan")
            everything, scored = everything + total, scored + count
        if scored:
            result["val_loss"] = round(everything / scored, 4)
        for name, items in choice_sets.items():
            # the attention kernel takes whole 128-token blocks; 512 as the held-out blocks
            length = -(-max(len(it[0]) for it in items) // 512) * 512
            width = max(len(it[1]) for it in items)
            right = 0
            for ids, choices, answer in items:
                n = len(ids)
                ids = np.array([list(ids) + [11] * (length - n)], np.int32)
                choices = np.array(list(choices) + [choices[0]] * (width - len(choices)), np.int32)
                right += int(pick(params, ids, n - 1, choices)) == answer
            result[f"acc_{name}"] = round(right / len(items), 4)
        return result

    def export(self, source, target):
        """Write the full model beside its config, in fp16 so small updates survive."""
        import shutil

        import torch
        from safetensors.torch import save_file
        os.makedirs(target, exist_ok=True)
        host = self.M.state_from_params(self.weights(), prefix="")
        save_file({n: torch.from_numpy(np.ascontiguousarray(np.array(x))) for n, x in host.items()},
                  f"{target}/model.safetensors", metadata={"format": "pt"})
        for file in glob.glob(f"{source}/*"):
            if file.endswith((".json", ".jinja")) and "index" not in file:
                shutil.copy(file, target)


class Saver:
    """trainer_state.pt in the torch trainer's format, written by a background thread (the weights
    are copied off the chips first, so training goes on while the file is written)."""

    def __init__(self, out, uri=""):
        self.out, self.uri, self.thread, self.error = out, uri.rstrip("/"), None, None

    def room(self, need=8e9):
        """Make space for a save: the older of the two kept files goes first. False if still short."""
        prev = f"{self.out}/trainer_state.prev.pt"
        if os.path.exists(prev):
            os.remove(prev)
        free = shutil.disk_usage(self.out).free
        if free < need:
            note(f"SAVE SKIPPED: only {free / 1e9:.1f} GB free in {self.out}")
        return free >= need

    def wait(self):
        if self.thread:
            self.thread.join()
            self.thread = None
        if self.error:
            raise self.error

    def save(self, host, step, tokens, data_state, exact):
        self.wait()

        def write():
            try:
                import torch
                t0 = time.time()
                state = {"weights": {n: torch.from_numpy(np.array(x, np.float16)) for n, x in host.items()},
                         "step": step, "tokens": tokens}
                if data_state is not None:
                    state["data_state"] = {"parts": data_state[0],
                                           "vectors": torch.from_numpy(np.array(data_state[1], np.int64))}
                if exact:
                    state["jax_exact"] = {n: torch.from_numpy(np.array(x, np.float32))
                                          for n, x in exact.items()}
                tmp, current = f"{self.out}/trainer_state.tmp", f"{self.out}/trainer_state.pt"
                torch.save(state, tmp)
                if os.path.exists(current):
                    os.replace(current, f"{self.out}/trainer_state.prev.pt")
                os.replace(tmp, current)
                note(f"saved step {step} ({tokens / 1e6:.1f}M tokens) in {time.time() - t0:.0f}s")
                if self.uri:
                    upload(current, f"{self.uri}/step_{step}_{int(t0)}/trainer_state.pt")
            except BaseException as error:  # noqa: BLE001
                self.error = error

        self.thread = threading.Thread(target=write)
        self.thread.start()


def run(args):
    start = time.time()
    tt = F.torch_trainer()
    import torch
    distill, plan = settings(tt)
    os.makedirs(args.out, exist_ok=True)

    found = find_state(args)
    state, step, tokens_done, saved_data = None, 0, 0, None
    if found:
        state = torch.load(found, map_location="cpu", weights_only=True)
        step, tokens_done = state["step"], state["tokens"]
        saved_data = state.get("data_state")
        if saved_data is not None:
            saved_data = {"parts": list(saved_data["parts"]), "vectors": saved_data["vectors"].numpy()}

    if args.export_only:
        if not found:
            raise SystemExit(f"--export-only: no trainer_state.pt in {args.out}")
        trainer = Trainer(args, distill)
        trainer.load(state, False)
        note(f"exporting the model of {found} (step {step})")
        return export_model(args, trainer, step)

    real = args.data == "mix"
    for name, _ in tt.MIX if real else ():  # fail now, not hang: the streams retry forever
        if name in tt.GATED_SOURCES:
            try:
                tt.data_v4.check_gated(name) if tt.V4 else next(iter(tt.stream(name)))
            except Exception as error:
                raise SystemExit(f"cannot open source {name} ({error!r:.300}). Accept the dataset's terms "
                                 f"on huggingface.co and set HF_TOKEN, or relaunch with DORY_DROP={name}")
    spec = feed_spec(args, plan, step, saved_data, bool(found))
    if real:
        if tt.V4:  # build the test-set n-gram cache once, not in four processes at once
            tt.data_v4.contaminated_fn()("warm up")
        data = F.Feed(spec, tt.MIX, depth=args.prefetch)
    else:
        with open(f"{args.model}/config.json", encoding="utf-8") as f:
            data = F.Synthetic(spec, json.load(f)["vocab_size"])
    try:
        if args.eval_at_save and not os.path.exists(f"{args.out}/eval_sets.pkl"):
            # as its own process, so its memory and streams end with it
            subprocess.run([sys.executable, "-u", os.path.abspath(__file__), *sys.argv[1:], "--build-eval-sets"],
                           check=True)
        if args.wait_for:
            note(f"data processes running; waiting for {args.wait_for} before using the chips")
            last = time.time()
            while not os.path.exists(args.wait_for):
                time.sleep(5)
                if time.time() - last > 300 and real:
                    note(f"warm-up: {data.out.qsize()} batches and syncs ready")
                    last = time.time()
            start = time.time()
        train_loop(args, tt, data, distill, plan, state, found, step, tokens_done, start)
    finally:
        data.close()


def train_loop(args, tt, data, distill, plan, state, found, step, tokens_done, start):
    trainer = Trainer(args, distill)
    jax = trainer.jax
    if os.environ.get("DORY_PROFILER_PORT"):
        jax.profiler.start_server(int(os.environ["DORY_PROFILER_PORT"]))
    exact = os.environ.get("DORY_EXACT_RESUME") == "1"
    note(f"loading model on {len(trainer.devices)} TPU chip(s), {args.ranks} data ranks")
    t0 = time.time()
    trainer.load(state, exact)
    jax.block_until_ready(trainer.params)
    note(f"weights on the chips in {time.time() - t0:.0f}s")
    if found:
        note(f"resumed from {found} at step {step} ({tokens_done / 1e6:.1f}M tokens)")
    else:
        note("no previous checkpoint found, starting from the released model")
    del state
    groups = trainer.groups
    note(f"{len(groups)} layer groups, {args.rotate_steps} steps each")

    def log(record):
        with open(f"{args.out}/train_log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    heldout = choice_sets = None
    before, eval_seconds = {}, 0.0

    def eval_data():
        tok = tt.load_tokenizer(args.model)
        return tt.heldout_blocks(tok, 512, per_source=20), tt.multiple_choice(tok, args.eval_items)

    baseline_file = f"{args.out}/eval_baseline.json"
    guard = {"fails": 0, "saves": 0, "stop": False}
    last_eval = {}

    def run_eval(at):
        """One EVAL line; with --guard-mmlu, count evals in a row that look broken."""
        nonlocal eval_seconds
        t0 = time.time()
        result = trainer.evaluate(tt, heldout, choice_sets)
        eval_seconds = time.time() - t0
        base = before.get("val_loss")
        floor = args.guard_mmlu
        if args.guard_mmlu_drop and "acc_mmlu" in before:
            floor = round(before["acc_mmlu"] - args.guard_mmlu_drop, 4)
        bad = bool(args.guard_mmlu) and at > 0 and (
            result.get("acc_mmlu", 1.0) < floor - 1e-9 or (base is not None and result["val_loss"] > base))
        if at > 0:
            guard["fails"] = guard["fails"] + 1 if bad else 0
        losses = ",".join(f"{k[5:]}={v}" for k, v in result.items() if k.startswith("loss_"))
        note(f"EVAL step={at} mtok={tokens_done / 1e6:.1f} val_loss={result.get('val_loss')} "
             f"arc={result.get('acc_arc_challenge')} mmlu={result.get('acc_mmlu')} "
             f"guard={'bad' + str(guard['fails']) if bad else 'ok'} floor={floor} seconds={eval_seconds:.0f} "
             f"{losses}")
        log({"eval": "save", "step": at, "tokens_total": tokens_done, **result})
        last_eval.clear()
        last_eval.update(result)
        if at > 0 and before:
            with open(baseline_file, "w", encoding="utf-8") as f:
                json.dump({"before": before, "fails": guard["fails"]}, f)
        if guard["fails"] >= 2:
            guard["stop"] = True
            note(f"GUARD: 2 evals in a row with MMLU under {floor} or held-out loss over the "
                 f"step-0 value ({base}): saving and exiting")
        return result

    if args.eval_at_save:
        with open(f"{args.out}/eval_sets.pkl", "rb") as f:
            heldout, choice_sets = pickle.load(f)  # written by build_eval_sets() in this folder
        if os.path.exists(baseline_file):
            with open(baseline_file, encoding="utf-8") as f:
                saved_baseline = json.load(f)
            before, guard["fails"] = saved_baseline["before"], saved_baseline["fails"]
            note(f"step-0 eval from {baseline_file}: val_loss={before.get('val_loss')} "
                 f"mmlu={before.get('acc_mmlu')}")
        elif not found:
            before.update(run_eval(0))
            with open(baseline_file, "w", encoding="utf-8") as f:
                json.dump({"before": before, "fails": 0}, f)
            if args.guard_mmlu and not args.guard_mmlu_drop and before.get("acc_mmlu", 1.0) < args.guard_mmlu:
                note(f"GUARD warning: MMLU is already under {args.guard_mmlu} before training")
    elif args.run_before_eval:
        heldout, choice_sets = eval_data()
        t0 = time.time()
        before = trainer.evaluate(tt, heldout, choice_sets)
        eval_seconds = time.time() - t0
        note(f"BEFORE {before}")
    else:
        note("SKIPPING the 'before' evaluation")

    loop_list = loop_counts(plan)
    if args.lazy:
        first = (step // args.rotate_steps) % len(groups)
        if not any(trainer.ready(g, loop_list) for g in range(len(groups))):
            note(f"lazy compile: nothing compiled yet, compiling group {first} first")
            for loops in loop_list:  # here, so no background thread compiles the same file
                trainer.program(first, loops)
        trainer.compile_in_background(loop_list, args.precompile_workers or 4)
    kind, data_names, notes = data.get()
    assert kind == "ready"
    for line in notes:
        note(line)
    if args.data == "mix":
        note(f"data mix {os.environ.get('DORY_MIX', 'v1')}: " + ", ".join(f"{n} {s:.3f}" for n, s in tt.MIX)
             + (" (chat-format sources: assistant tokens only)" if tt.CHAT_FORMAT else ""))
    if tt.V4 and args.data == "mix":
        note("v4 table (source, share, format, parts):\n" + "\n".join(tt.data_v4.describe(tt.MIX)))
    if distill:
        note(f"loop self-distillation: teacher {distill['teacher']} loops (no_grad), student "
             f"{plan['student']}, loss = CE + {distill['w']} * T^2 * KL, T = {distill['t']}")
    log({"eval": "before", "step": step, **before})

    saver = Saver(args.out, args.ckpt_uri)
    stop_file = os.environ.get("DORY_STOP_FILE", f"{args.out}/stop")
    per_step = args.seq * args.accum * args.batch * args.ranks
    deadline = start + args.hours * 3600 - min(1.5 * eval_seconds + 420, args.hours * 1800)
    data_vectors = None
    inflight, pending = deque(), []  # dispatched steps; finished steps not yet logged
    durations = deque(maxlen=10)
    last_done = None
    last_save = last_log = train_start = time.time()
    run_tokens, in_group, bench_first = 0, 0, step
    stopped_by_file = False

    def finish_one():
        nonlocal last_done
        metrics = inflight.popleft()
        jax.block_until_ready(metrics["gnorm"])
        now = time.time()
        if last_done is not None:
            durations.append(now - last_done)
        last_done = now
        pending.append(metrics)

    def drain():
        while inflight:
            finish_one()

    sums = {"loss": 0.0, "loss_all": 0.0, "kl": 0.0, "gnorm": 0.0, "n": 0}

    def collect():
        """Fold the finished steps into the running means; stop on a non-finite value."""
        for metrics in jax.device_get(pending):
            sums["loss"] += float(np.mean(metrics["ce"][:args.accum]))  # data rank 0, as the torch log
            sums["loss_all"] += float(np.mean(metrics["ce"]))
            sums["kl"] += float(np.mean(metrics["kl"][:args.accum]))
            sums["gnorm"] += float(metrics["gnorm"])
            sums["n"] += 1
        pending.clear()
        if not all(math.isfinite(sums[k]) for k in ("loss", "loss_all", "kl", "gnorm")):
            raise RuntimeError("loss became non-finite; stopping before saving bad weights")

    def save(final=False):
        nonlocal last_done
        if tt.BENCH_STEPS:
            return
        drain()
        collect()
        saver.wait()
        if not saver.room():
            return
        t0 = time.time()
        host = jax.device_get({n: x for n, x in trainer.weights().items() if n.startswith("model.layers.")})
        held = jax.device_get(trainer.train) if os.environ.get("DORY_EXACT_RESUME") == "1" else None
        data_state = None
        if data_vectors is not None:
            data_state = (data_names, data_vectors)
            log({"data": tt.data_v4.summarise(data_names, data_vectors.tolist()), "step": step})
        note(f"save at step {step}: weights copied in {time.time() - t0:.1f}s")
        saver.save(host, step, tokens_done, data_state, held)
        del host
        if args.eval_at_save:
            guard["saves"] += 1
            # an eval over 5 minutes runs at every other save only
            if final or eval_seconds <= 300 or guard["saves"] % 2 == 0:
                run_eval(step)
        last_done = None

    if args.train_hours:
        deadline = time.time() + args.train_hours * 3600
    window, chosen = None, None
    turns = {}  # group -> turns it got in this process (--lazy: shows the imbalance)

    def group_of(turn):
        """The layer group for this rotation turn; with --lazy, a compiled one while its own is not."""
        target = turn % len(groups)
        if tt.BENCH_GROUP is not None:
            return int(tt.BENCH_GROUP) % len(groups)
        if args.lazy and not trainer.ready(target, loop_list):
            have = [g for g in range(len(groups)) if trainer.ready(g, loop_list)]
            if have:
                return have[turn % len(have)]
        return target

    gc.collect()
    gc.freeze()
    while True:
        item = data.get()
        if item[0] == "sync":
            _, at, vectors, gone, left, _ = item
            data_vectors = vectors
            if gone:
                note(f"v4: step {at}: used up and removed from the mix: {', '.join(gone)}")
                log({"data_removed": gone, "step": at})
            continue
        if item[0] == "empty":
            note("v4: every source is used up")
            break
        _, at, loops, ids, mask = item
        assert at == step, (at, step)
        # v4 saves here, after the data sync and before the step, so weights and position match
        if tt.V4 and step % F.SYNC_EVERY == 0 and run_tokens > 0 and time.time() - last_save > 60 * args.save_minutes:
            save()
            last_save = time.time()
        if guard["stop"]:
            break
        if step % F.SYNC_EVERY == 0 and run_tokens > 0:
            stopped_by_file = os.path.exists(stop_file)
            if stopped_by_file or time.time() > deadline:
                break
        if args.stop_step and step >= args.stop_step and step % F.SYNC_EVERY == 0:  # a save point
            break
        if step // args.rotate_steps != window:  # one choice per turn
            window = step // args.rotate_steps
            chosen = group_of(window)
            if args.lazy:
                turns[chosen] = turns.get(chosen, 0) + 1
                scheduled = window % len(groups)
                have = sum(trainer.ready(g, loop_list) for g in range(len(groups)))
                note(f"turn {window} from step {step}: group {chosen}"
                     + (f" (scheduled {scheduled}, not compiled yet)" if chosen != scheduled else "")
                     + f"; {have}/{len(groups)} groups compiled")
                log({"turn": window, "step": step, "group": chosen, "scheduled": scheduled, "compiled_groups": have})
        wanted = chosen
        if wanted != trainer.active:
            drain()
            count = trainer.select(wanted)
            in_group, last_done = 0, None
            note(f"training layers {min(groups[wanted])}-{max(groups[wanted])} ({count / 1e6:.0f}M weights)")
            trainer.keep_loaded(wanted, group_of(window + 1), loop_list)
        if (wanted, loops) not in trainer.programs:
            drain()
            trainer.program(wanted, loops)
            last_done = None  # loading time is not step time
        lr = args.lr * min(1.0, (in_group + 1) / args.warmup_steps)  # fresh optimizer per group, so warm up again
        inflight.append(trainer.step(loops, ids, mask, lr, in_group + 1))
        while len(inflight) > INFLIGHT:
            finish_one()
        step += 1
        in_group += 1
        tokens_done += per_step
        run_tokens += per_step

        if step % args.log_every == 0 or time.time() - last_log > 120:
            drain()
            collect()
            n = max(sums["n"], 1)
            record = {"step": step, "loss": round(sums["loss"] / n, 6), "loops": loops, "seq": args.seq,
                      "tokens_total": tokens_done,
                      "tokens_per_s": round(run_tokens / (time.time() - train_start)),
                      "wall": round(time.time(), 3), "loss_all": round(sums["loss_all"] / n, 6),
                      "gnorm": round(sums["gnorm"] / n, 3)}
            if durations:
                record["step_ms"] = round(1000 * statistics.median(durations))
                record["tok_s_med10"] = round(per_step / statistics.median(durations))
            if distill:
                record["kl"] = round(sums["kl"] / n, 4)
            stats = trainer.devices[0].memory_stats() or {}
            if stats:
                record["hbm_gb"] = round(stats.get("bytes_in_use", 0) / 1e9, 1)
                record["hbm_peak_gb"] = round(stats.get("peak_bytes_in_use", 0) / 1e9, 1)
            log(record)
            note(str(record))
            sums.update(dict.fromkeys(sums, 0))
            last_log = time.time()
        if tt.BENCH_STEPS and step - bench_first >= tt.BENCH_STEPS:
            drain()
            note("BENCH_DONE")
            sys.stdout.flush()
            data.close()
            os._exit(0)
        if not tt.V4 and time.time() - last_save > 60 * args.save_minutes:
            save()
            last_save = time.time()

    drain()
    collect()
    if turns:
        note("turns per group: " + ", ".join(f"{g}:{turns[g]}" for g in sorted(turns)))
    if guard["stop"]:  # saved just before the eval that tripped it
        saver.wait()
        data.close()
        note("GUARD: stopped")
        return
    if not (stopped_by_file or args.stop_step):
        # as the torch trainer at its deadline: the last group goes back to bf16 before the save
        trainer.freeze()
    save(final=True)  # a stop file or --stop-step saves like a periodic save
    saver.wait()
    data.close()
    if guard["stop"]:
        note("GUARD: stopped")
        return
    if stopped_by_file:
        os.remove(stop_file)
        note("stop file: saved and stopping")
        return
    if args.stop_step:
        note(f"stopped at step {step}")
        return
    if not args.no_after_eval:
        note("running the 'after' evaluation")
        if heldout is None:
            heldout, choice_sets = eval_data()
        after = dict(last_eval) if args.eval_at_save and last_eval else trainer.evaluate(tt, heldout, choice_sets)
        log({"eval": "after", "step": step, "tokens_total": tokens_done, **after})
        note(f"AFTER  {after}")
        print(f"{'metric':22s}{'before':>10s}{'after':>10s}")
        for key in after:
            print(f"{key:22s}{before.get(key, float('nan')):10.4f}{after[key]:10.4f}")
        print("loss_*: lower is better.  acc_*: higher is better.")
    if args.export:
        export_model(args, trainer, step)


def export_model(args, trainer, step):
    if shutil.disk_usage(args.out).free < 10e9 and os.path.exists(f"{args.out}/trainer_state.prev.pt"):
        os.remove(f"{args.out}/trainer_state.prev.pt")
    trainer.export(args.model, f"{args.out}/merged")
    note("updated model written")
    if args.ckpt_uri:
        stamp = f"{args.ckpt_uri.rstrip('/')}/merged_step_{step}_{int(time.time())}"
        done = [upload(path, f"{stamp}/{os.path.basename(path)}")
                for path in sorted(glob.glob(f"{args.out}/merged/*"))]
        note(f"export copied: {sum(done)} of {len(done)} files OK")


def main():
    args = parse_args()
    if args.precompile:
        import precompile
        return precompile.run(args)
    if args.data_bench:
        return data_bench(args)
    if args.build_eval_sets:
        return build_eval_sets(args)
    return run(args)


if __name__ == "__main__":
    code = 0
    try:
        main()
    except SystemExit as error:
        if isinstance(error.code, str):
            print(error.code, flush=True)
        code = error.code if isinstance(error.code, int) else int(error.code is not None)
    except BaseException:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        code = 1
    # streaming-dataset threads can keep the interpreter alive forever after the work is done
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
