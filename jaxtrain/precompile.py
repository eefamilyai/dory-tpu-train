"""Compile every (layer group, loop count) step program ahead of the run and save the executables,
so the trainer only loads files. Same arguments as train.py:

    python jaxtrain/precompile.py --model /workspace/base [--precompile-workers 8] [--groups 0,1]

The workers are threads of one process. XLA compiles outside the Python lock, so those run in
parallel; step.compile_step lets only one thread trace at a time. Separate worker processes are not used: a program for a 4-chip mesh
needs the process that holds all 4 chips, and tokamax picks its TPU kernels from
jax.default_backend(), which a process without chips would get wrong.
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import feed as F  # noqa: E402
import train as T  # noqa: E402


def run(args):
    start = time.time()
    tt = F.torch_trainer()
    distill, plan = T.settings(tt)
    trainer = T.Trainer(args, distill)
    groups = [int(g) for g in args.groups.split(",")] if args.groups else range(len(trainer.groups))
    jobs = [(g, loops) for g in groups for loops in T.loop_counts(plan)]
    todo = [j for j in jobs if not os.path.exists(trainer.program_path(*j)[0])]
    workers = args.precompile_workers or 8
    T.note(f"precompile: {len(trainer.groups)} layer groups, {len(jobs)} step programs, {len(todo)} to "
           f"compile with {workers} workers, into {args.cache_dir}/exe")

    def one(job):
        t0 = time.time()
        trainer.program(*job)
        trainer.programs.pop(job, None)  # on disk now; free the loaded copy
        return job, time.time() - t0

    failed = []
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(one, job): job for job in todo}
        for done, future in enumerate(as_completed(futures), 1):
            try:
                job, seconds = future.result()
                T.note(f"precompile {done}/{len(todo)}: group {job[0]} loops {job[1]} took {seconds:.0f}s")
            except Exception as error:  # noqa: BLE001
                failed.append(futures[future])
                T.note(f"precompile {done}/{len(todo)}: group {futures[future][0]} loops "
                       f"{futures[future][1]} FAILED: {error!r:.500}")
    T.note(f"precompile done in {time.time() - start:.0f}s" + (f", FAILED: {failed}" if failed else ""))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    code = 0
    try:
        run(T.parse_args())
    except SystemExit as error:
        code = int(error.code or 0)
    sys.stdout.flush()
    os._exit(code)
