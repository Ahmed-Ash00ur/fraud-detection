"""Replay payments in time order and store the features as the live system would have seen them.

`python -m fraud_detection.features.offline_replay --raw data/raw --out data/processed`
"""

from __future__ import annotations

import argparse
import gc
import multiprocessing as mp
import time
from collections.abc import Iterable, Iterator
from itertools import pairwise
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

from fraud_detection.common.schemas import PartyInfo, PaymentEvent
from fraud_detection.features.processor import FEATURES, FeatureProcessor, ReferenceData
from fraud_detection.features.state_backend import InMemoryBackend, StateBackend


def load_reference(raw: Path) -> ReferenceData:
    accounts = pl.read_parquet(raw / "accounts.parquet")
    merchants = pl.read_parquet(raw / "merchants.parquet")
    devices = pl.read_parquet(raw / "devices.parquet")
    return ReferenceData(
        accounts={
            r[0]: PartyInfo(r[1], r[2], r[3], r[4])
            for r in accounts.select(
                "account_id", "created_at_ms", "kyc_tier", "home_lat", "home_lon"
            ).iter_rows()
        },
        merchants={
            r[0]: PartyInfo(r[1])
            for r in merchants.select("merchant_id", "created_at_ms").iter_rows()
        },
        emulators=frozenset(devices.filter("is_emulator")["device_id"]),
    )


def events_from(frame: pl.DataFrame) -> Iterator[PaymentEvent]:
    for row in frame.select(PaymentEvent.__struct_fields__).iter_rows():
        yield PaymentEvent(*row)


def replay(
    events: Iterable[PaymentEvent],
    processor: FeatureProcessor,
    backend: StateBackend,
    size: int,
    history: int = 0,
) -> NDArray[np.float32]:
    """Features for `size` events. State is read before the event is recorded.

    The first `history` events only build up state.
    """
    out = np.empty((size, len(FEATURES)), dtype=np.float32)
    read, update, extract = backend.read, backend.update, processor.extract
    for i, event in enumerate(events, start=-history):
        if i >= 0:
            out[i] = extract(event, read(event))
        update(event)
    return out


def chunk_bounds(n: int, workers: int) -> list[int]:
    """Split points that give workers equal time.

    Every worker replays all history before its chunk. Recording an event costs about half as much
    as computing its features, so later chunks are smaller.
    """
    r = 2 / 3
    return [round(n * (1 - r**k) / (1 - r**workers)) for k in range(workers + 1)]


def _replay_chunk(raw: Path, start: int, stop: int) -> NDArray[np.float32]:
    gc.disable()  # millions of small live objects; there are no reference cycles to collect
    frame = pl.read_parquet(raw / "transactions.parquet").head(stop)
    processor = FeatureProcessor(load_reference(raw))
    return replay(events_from(frame), processor, InMemoryBackend(), stop - start, history=start)


def replay_file(raw: Path, workers: int) -> NDArray[np.float32]:
    """Features for every stored payment. The result does not depend on `workers`."""
    n = pl.scan_parquet(raw / "transactions.parquet").select(pl.len()).collect().item()
    bounds = chunk_bounds(n, workers)
    jobs = [(raw, a, b) for a, b in pairwise(bounds)]
    if workers == 1:
        return _replay_chunk(*jobs[0])
    # Polars runs threads, so workers must start fresh instead of forking.
    with mp.get_context("spawn").Pool(workers) as pool:
        return np.concatenate(pool.starmap(_replay_chunk, jobs))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    started = time.perf_counter()
    matrix = replay_file(args.raw, args.workers)
    args.out.mkdir(parents=True, exist_ok=True)
    keys = pl.read_parquet(
        args.raw / "transactions.parquet", columns=["transaction_id", "event_ts_ms", "amount"]
    )
    features = pl.DataFrame({name: matrix[:, i] for i, name in enumerate(FEATURES)})
    pl.concat([keys, features], how="horizontal").write_parquet(args.out / "features.parquet")
    print(f"{len(keys)} rows x {len(FEATURES)} features in {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
