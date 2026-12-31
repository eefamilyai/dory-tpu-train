"""Training batches for jaxtrain/train.py, built off the training process. No jax here.

One process per data rank (the torch trainer's 4 torchrun ranks, kept as "virtual ranks" so the data
split and the saved data_state vectors are the same), each owning that rank's sources. A thread in the
trainer stacks the ranks' rows and does what the torch trainer's ranks did together with all_reduce:
drop sources that ran out, and collect every rank's data counters at each 20-step check.

The data code itself is the torch trainer's: train/train_torchtpu.py (mixes, Blocks, render,
held-out blocks, quizzes) and train/data_v4.py. It is imported, not copied.
"""
import multiprocessing as mp
import os
import queue
import random
import sys
import threading
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.environ.get("DORY_TRAIN_DIR", os.path.join(HERE, "..", "train"))
SYNC_EVERY = 20  # the torch trainer's stop check / data sync interval
MEM_GB = float(os.environ.get("DORY_FEED_MEM_GB", "64"))  # hard cap on a data process's memory
# On the 180-core host every library in every data process would start 180 threads, whose stacks
# count against the cap (pthread_create then fails with EAGAIN).
THREAD_ENV = {"OMP_NUM_THREADS": "8", "OPENBLAS_NUM_THREADS": "8", "MKL_NUM_THREADS": "8",
              "RAYON_NUM_THREADS": "8", "TOKIO_WORKER_THREADS": "8", "MALLOC_ARENA_MAX": "4"}


def cap_memory(gb=MEM_GB):
    """Hard memory cap for this process, so that a runaway reader dies alone (the VM is shared).

    A watchdog ends the process when its resident memory passes the cap. Behind it, RLIMIT_DATA makes
    the kernel refuse allocations past 4/3 of the cap (it counts heap and private writable mappings,
    which run well above resident memory: thread stacks, allocator reservations)."""
    if not sys.platform.startswith("linux"):
        return
    import resource
    limit, backstop = int(gb * 1e9), int(gb * 4 / 3 * 1e9)
    resource.setrlimit(resource.RLIMIT_DATA, (backstop, backstop))

    def watch():
        page = os.sysconf("SC_PAGE_SIZE")
        while True:
            with open("/proc/self/statm") as f:
                rss = int(f.read().split()[1]) * page
            if rss > limit:
                print(f"data process {os.getpid()}: {rss / 1e9:.1f} GB resident, over the "
                      f"{gb:.0f} GB cap: exiting", flush=True)
                os._exit(3)
            time.sleep(0.2)

    threading.Thread(target=watch, daemon=True).start()


def torch_trainer():
    """train/train_torchtpu.py as a module (its tokenizer, data and quiz code; torch on CPU only)."""
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    os.environ.pop("DORY_GDN_GROUPED", None)  # would import the TorchTPU kernel
    os.environ.pop("LOCAL_RANK", None)
    sys.modules.setdefault("tokamax.experimental.torch_tpu.ops.gdn2", None)  # never load torch_tpu
    if TRAIN_DIR not in sys.path:
        sys.path.append(TRAIN_DIR)
    import train_torchtpu
    return train_torchtpu


def draw_step(step, plan):
    """(the step's shared RNG, its loop count), drawn in the same order as the torch trainer."""
    shared = random.Random(step)
    loops = 1 if step % 10 == 0 else shared.randint(1, 4)
    if plan.get("student"):  # DORY_DISTILL=1
        loops = shared.choices([n for n, _ in plan["student"]], [w for _, w in plan["student"]])[0]
    if plan.get("bench_loops"):
        loops = plan["bench_loops"]
    return shared, loops


def _die_with_parent():
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").prctl(1, 9)  # PR_SET_PDEATHSIG, SIGKILL
    except OSError:
        pass


def _producer(rank, spec, out, ctl):
    try:
        _die_with_parent()
        cap_memory()
        tt = torch_trainer()
        tok = tt.load_tokenizer(spec["model"])
        names = [n for n, _ in tt.MIX]
        shares = [s for _, s in tt.MIX]
        start, ranks, seq = spec["step"], spec["ranks"], spec["seq"]
        notes, parts, tokens = [], None, None
        t0 = time.time()
        if tt.V4:
            v4 = tt.data_v4
            sources = {n: v4.Blocks(n, tok, seq, rank, ranks) for n in names}
            parts = v4.part_names(sources)
            v4.contaminated_fn()("warm up")
            v4.warm(sources)
            notes.append(f"v4: {len(parts)} data parts opened in {time.time() - t0:.0f}s")
            saved = spec["data_state"]
            if saved is None:
                if spec["resumed"]:
                    notes.append("v4: the save has no data_state (not a v4 save): data starts from row 0")
            elif list(saved["parts"]) != parts or len(saved["vectors"]) != ranks:
                notes.append("v4: the saved data_state is for other parts or another chip count: "
                             "data starts from row 0")
            else:
                t0 = time.time()
                v4.restore(sources, parts, saved["vectors"][rank])
                notes.append(f"v4: data position restored in {time.time() - t0:.0f}s")
        else:
            sources = {n: tt.Blocks(n, tok, seq, rank, ranks, skip=500, seed=1000 + start) for n in names}
        out.put(("ready", parts, notes))

        def tokenised():
            if not tt.V4:
                return 0
            return sum(r.stats["tokens"] for s in sources.values() for r in s.runs)

        accum, batch = spec["accum"], spec["batch"]
        step, first = start, True
        while True:
            if tt.V4 and (step % SYNC_EVERY == 0 or first):
                vector = v4.data_vector(sources)  # before check_exhausted, as in the torch trainer
                flags = [n in names and sources[n].check_exhausted() for n in sources]
                out.put(("sync", step, vector, flags, tokenised()))
                names, shares = ctl.get()
                if not names:
                    return
            first = False
            shared, loops = draw_step(step, spec)
            ids = np.empty((accum, batch, seq), np.int32)
            mask = np.empty((accum, batch, seq), np.int32)
            for micro in range(accum):
                for b in range(batch):
                    name = shared.choices(names, shares)[0]
                    block, m = sources[name].next()
                    ids[micro, b] = block
                    mask[micro, b] = m
            out.put(("batch", step, loops, ids, mask))
            step += 1
    except BaseException:  # noqa: BLE001  (the trainer must hear of it)
        out.put(("error", rank, traceback.format_exc()))


class Synthetic:
    """--data synthetic: random token rows, to measure the trainer without the data pipeline.

    A step's rows depend only on the step number, so a resumed run gets the same ones. Loop counts are
    drawn like real steps. No syncs and no data_state."""

    def __init__(self, spec, vocab):
        self.spec, self.vocab, self.step, self.ready = spec, vocab, spec["step"], False

    def get(self):
        if not self.ready:
            self.ready = True
            return ("ready", None, ["synthetic data: random token ids, every position scored"])
        step, self.step = self.step, self.step + 1
        shape = (self.spec["ranks"], self.spec["accum"], self.spec["batch"], self.spec["seq"])
        ids = np.random.default_rng([1234, step]).integers(0, self.vocab, shape, dtype=np.int32)
        return ("batch", step, draw_step(step, self.spec)[1], ids, np.ones(shape, np.int32))

    def close(self):
        pass


class Feed:
    """get() returns, in order:
      ("ready", part_names, notes)
      ("sync", step, vectors [ranks, len] int64, removed source names, sources left, tokens tokenised)
      ("batch", step, loops, ids [ranks, accum, batch, seq], mask)
      ("empty",)            every source is used up
    """

    def __init__(self, spec, mix, depth=8):
        ctx = mp.get_context("spawn")
        self.ranks = spec["ranks"]
        self.names = tuple(n for n, _ in mix)
        self.shares = tuple(s for _, s in mix)
        self.source_order = tuple(self.names)
        self.out = queue.Queue(depth)
        self.from_rank = [ctx.Queue(depth) for _ in range(self.ranks)]
        self.to_rank = [ctx.Queue() for _ in range(self.ranks)]
        self.procs = [ctx.Process(target=_producer, args=(r, spec, self.from_rank[r], self.to_rank[r]),
                                  daemon=True, name=f"feed{r}") for r in range(self.ranks)]
        before = {k: os.environ.get(k) for k in THREAD_ENV}
        for k, v in THREAD_ENV.items():
            os.environ.setdefault(k, v)  # read by the children as they start
        for p in self.procs:
            p.start()
        for k, v in before.items():
            if v is None:
                os.environ.pop(k, None)
        self.closed = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _from(self, r):
        while not self.closed:
            try:
                msg = self.from_rank[r].get(timeout=2)
            except queue.Empty:
                if not self.procs[r].is_alive() and self.from_rank[r].empty():
                    raise RuntimeError(f"data rank {r} died (exit code {self.procs[r].exitcode})")
                continue
            if msg[0] == "error":
                raise RuntimeError(f"data rank {msg[1]} failed:\n{msg[2]}")
            return msg
        raise SystemExit

    def _put(self, item):
        while not self.closed:
            try:
                self.out.put(item, timeout=1)
                return
            except queue.Full:
                pass
        raise SystemExit

    def _run(self):
        try:
            ready = [self._from(r) for r in range(self.ranks)]
            notes = ready[0][2]
            self._put(("ready", ready[0][1], notes))
            while True:
                msgs = [self._from(r) for r in range(self.ranks)]
                kind, step = msgs[0][0], msgs[0][1]
                assert all(m[0] == kind and m[1] == step for m in msgs), "data ranks out of step"
                if kind == "sync":
                    vectors = np.array([m[2] for m in msgs], np.int64)
                    gone = [n for i, n in enumerate(self.source_order) if any(m[3][i] for m in msgs)]
                    if gone:  # the same arithmetic as the torch trainer, so the draws match
                        left = [(n, s) for n, s in zip(self.names, self.shares) if n not in gone]
                        total = sum(s for _, s in left)
                        self.names = tuple(n for n, _ in left)
                        self.shares = tuple(s / total for _, s in left)
                    for q in self.to_rank:
                        q.put((self.names, self.shares))
                    self._put(("sync", step, vectors, gone, len(self.names), sum(m[4] for m in msgs)))
                    if not self.names:
                        self._put(("empty",))
                        return
                else:
                    self._put(("batch", step, msgs[0][2], np.stack([m[3] for m in msgs]),
                               np.stack([m[4] for m in msgs])))
        except SystemExit:
            pass
        except BaseException as error:  # noqa: BLE001
            self.out.put(("error", error))

    def get(self):
        item = self.out.get()
        if item[0] == "error":
            raise item[1]
        return item

    def close(self):
        self.closed = True
        for p in self.procs:
            p.terminate()
        for p in self.procs:
            p.join(timeout=10)
