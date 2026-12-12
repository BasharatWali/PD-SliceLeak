"""Run a per-scan function over many scans in batches, in parallel processes.

Each batch is spread over `n_workers` processes. After every batch the records are
appended to a CSV log, so a long run can be stopped and restarted: the per-scan
functions in this package skip scans whose output already exists.

Workers are started with the "spawn" method (ITK threads and fork do not mix), so the
function must be importable from a module, e.g. functools.partial(preprocess_scan, ...).
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Iterable

import pandas as pd

THREAD_VARS = (
    "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
)


def _init_worker(threads: int) -> None:
    for var in THREAD_VARS:
        os.environ[var] = str(threads)


def _safe_call(fn: Callable, item) -> dict:
    t0 = time.time()
    try:
        record = dict(fn(item))
        record.setdefault("status", "ok")
    except Exception as exc:  # keep going; the error is logged for this scan
        record = {"status": "error", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc(limit=3)}
    record.setdefault("item", str(item))
    record["seconds"] = round(time.time() - t0, 1)
    return record


def _append_log(records: list[dict], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame(records)
    if log_path.exists():
        new = pd.concat([pd.read_csv(log_path, dtype=str), new.astype(str)], ignore_index=True)
    new.to_csv(log_path, index=False)


def run_in_batches(
    fn: Callable,
    items: Iterable,
    batch_size: int = 8,
    n_workers: int = 2,
    threads_per_worker: int | None = None,
    log_path: str | Path | None = None,
) -> pd.DataFrame:
    """Apply `fn` to every item, `batch_size` items at a time on `n_workers` processes.

    Returns one record (dict from `fn`, plus status/seconds/item) per item.
    `threads_per_worker` sets ITK/OpenMP threads per process (default: CPUs // workers).
    With n_workers=1 the items run in this process (easier to debug).
    """
    items = list(items)
    batches = [items[i : i + batch_size] for i in range(0, len(items), batch_size)]
    threads = threads_per_worker or max(1, (os.cpu_count() or 1) // max(1, n_workers))
    log_path = Path(log_path) if log_path else None
    records: list[dict] = []
    t_start = time.time()

    def report(b: int, batch_records: list[dict], t_batch: float) -> None:
        status = pd.Series([r["status"] for r in batch_records]).value_counts().to_dict()
        done = sum(len(x) for x in batches[:b])
        elapsed = time.time() - t_start
        eta = elapsed / done * (len(items) - done) if done else 0
        print(
            f"batch {b}/{len(batches)} | {status} | {time.time() - t_batch:.0f}s | "
            f"{done}/{len(items)} done | elapsed {elapsed / 60:.1f} min | ETA {eta / 60:.1f} min",
            flush=True,
        )

    if n_workers <= 1:
        for b, batch in enumerate(batches, 1):
            t_batch = time.time()
            batch_records = [_safe_call(fn, item) for item in batch]
            records += batch_records
            if log_path:
                _append_log(batch_records, log_path)
            report(b, batch_records, t_batch)
        return pd.DataFrame(records)

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(n_workers, mp_context=ctx, initializer=_init_worker, initargs=(threads,)) as pool:
        for b, batch in enumerate(batches, 1):
            t_batch = time.time()
            futures = [pool.submit(_safe_call, fn, item) for item in batch]
            batch_records = [f.result() for f in as_completed(futures)]
            records += batch_records
            if log_path:
                _append_log(batch_records, log_path)
            report(b, batch_records, t_batch)
    return pd.DataFrame(records)
