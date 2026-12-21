"""Generate the dataset: `python -m fraud_detection.simulator.runner --out data/raw`."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import msgspec
import numpy as np
import polars as pl

from fraud_detection.common.config import load_yaml
from fraud_detection.common.schemas import AUTH_METHODS, CHANNELS, SCENARIOS
from fraud_detection.simulator.config import SimulatorConfig
from fraud_detection.simulator.engine import Engine, FraudRow
from fraud_detection.simulator.entities import AGENT_MCC, P2P_MCC, Population, build_population
from fraud_detection.simulator.fraud import FraudDirector
from fraud_detection.simulator.legit import LegitGenerator

LABEL_SOURCE = ("VICTIM_REPORT", "VICTIM_REPORT", "CHARGEBACK", "INVESTIGATION")


def _names(prefix: str, index: pl.Expr) -> pl.Expr:
    return pl.lit(prefix) + index.cast(pl.String).str.zfill(6)


def simulate(cfg: SimulatorConfig) -> dict[str, pl.DataFrame]:
    """Run the whole simulation and return the output tables."""
    streams = np.random.SeedSequence(cfg.seed).spawn(4)
    rng_pop, rng_legit, rng_engine, rng_fraud = (np.random.default_rng(s) for s in streams)
    pop = build_population(cfg, rng_pop)
    intents = LegitGenerator(cfg, pop, rng_legit).generate()
    engine = Engine(cfg, pop, intents, rng_engine)
    FraudDirector(cfg, pop, engine, rng_fraud).schedule_all()
    kept, amounts, before = engine.run()

    s = intents.take(kept)
    legit = pl.DataFrame(
        {
            "t": s.t, "channel": s.channel, "payer": s.payer, "payee": s.payee,
            "amount": amounts, "balance_before": before, "device": s.device, "subnet": s.subnet,
            "lat": s.lat, "lon": s.lon, "auth": s.auth, "session": s.session,
            "failed": s.failed,
        }
    ).with_columns(
        *(pl.lit(-1, dtype=pl.Int64).alias(c) for c in ("scenario", "incident", "ring", "hop")),
        pl.lit(-1, dtype=pl.Int64).alias("reported"),
    )  # fmt: skip
    fraud = pl.DataFrame(engine.fraud, schema=FraudRow._fields, orient="row")
    fraud = fraud.select(pl.col(c).cast(legit.schema[c]) for c in legit.columns)
    rows = pl.concat([legit, fraud]).sort("t", maintain_order=True).with_row_index("id")
    return _tables(cfg, pop, rows)


def _tables(cfg: SimulatorConfig, pop: Population, rows: pl.DataFrame) -> dict[str, pl.DataFrame]:
    n, start = pop.n_accounts, cfg.start_ms
    to_party = pl.col("payee") >= n
    merchant = pl.DataFrame(
        {
            "payee": np.arange(n, n + len(pop.merchant_mcc)),
            "mcc": pop.merchant_mcc,
        }
    )
    rows = rows.join(merchant, on="payee", how="left", maintain_order="left")
    transactions = rows.select(
        pl.col("id").cast(pl.Int64).alias("transaction_id"),
        (pl.col("t") + start).alias("event_ts_ms"),
        pl.col("channel").replace_strict(dict(enumerate(CHANNELS)), return_dtype=pl.String),
        _names("A", pl.col("payer")).alias("payer_account_id"),
        pl.when(to_party)
        .then(_names("M", pl.col("payee") - n))
        .otherwise(_names("A", pl.col("payee")))
        .alias("payee_id"),
        pl.when(~to_party)
        .then(pl.lit("ACCOUNT"))
        .when(pl.col("mcc") == AGENT_MCC)
        .then(pl.lit("CASH_OUT_AGENT"))
        .otherwise(pl.lit("MERCHANT"))
        .alias("payee_type"),
        pl.col("amount"),
        pl.col("balance_before").alias("payer_balance_before"),
        pl.when(pl.col("device") >= 0).then(_names("D", pl.col("device"))).alias("device_id"),
        pl.when(pl.col("subnet") >= 0)
        .then(pl.format("100.{}.{}.0/24", pl.col("subnet") // 256 + 64, pl.col("subnet") % 256))
        .alias("ip_subnet_24"),
        pl.col("lat").round(4),
        pl.col("lon").round(4),
        pl.col("mcc").fill_null(P2P_MCC),
        pl.col("auth")
        .replace_strict(dict(enumerate(AUTH_METHODS)), return_dtype=pl.String)
        .alias("auth_method"),
        pl.col("session").alias("session_age_sec"),
        pl.col("failed").alias("failed_auth_count_15m"),
    )
    is_fraud = pl.col("scenario") >= 0
    scenario = pl.col("scenario").replace_strict(
        dict(enumerate(SCENARIOS)), default=None, return_dtype=pl.String
    )
    truth = rows.select(
        pl.col("id").cast(pl.Int64).alias("transaction_id"),
        is_fraud.alias("is_fraud_truth"),
        scenario.alias("fraud_scenario"),
        pl.when(pl.col("ring") >= 0).then(pl.col("ring")).alias("ring_id"),
        pl.when(is_fraud).then(pl.col("hop")).alias("hop_index"),
        pl.when(is_fraud).then(pl.col("incident")).alias("incident_id"),
    )
    labels = (
        rows.filter(pl.col("reported") >= 0)
        .select(
            pl.col("id").cast(pl.Int64).alias("transaction_id"),
            (pl.col("t") + start).alias("event_ts_ms"),
            (pl.col("reported") + start).alias("reported_at_ms"),
            pl.lit(True).alias("is_fraud"),
            scenario.alias("fraud_typology"),
            pl.col("scenario")
            .replace_strict(dict(enumerate(LABEL_SOURCE)), return_dtype=pl.String)
            .alias("label_source"),
        )
        .sort("reported_at_ms", "transaction_id")
    )
    accounts = pl.DataFrame(
        {
            "account_id": [f"A{i:06d}" for i in range(n)],
            "user_id": [f"U{u:06d}" for u in pop.user],
            "created_at_ms": pop.created + start,
            "kyc_tier": pop.kyc_tier,
            "home_lat": pop.lat.round(4),
            "home_lon": pop.lon.round(4),
        }
    )
    merchants = pl.DataFrame(
        {
            "merchant_id": [f"M{i:06d}" for i in range(len(pop.merchant_mcc))],
            "mcc": pop.merchant_mcc,
            "created_at_ms": pop.merchant_created + start,
        }
    )
    devices = pl.DataFrame(
        {
            "device_id": [f"D{i:06d}" for i in range(len(pop.device_emulator))],
            "is_emulator": pop.device_emulator,
        }
    )
    return {
        "transactions": transactions,
        "ground_truth_eval": truth,
        "fraud_labels": labels,
        "accounts": accounts,
        "merchants": merchants,
        "devices": devices,
    }


def file_sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def summarise(tables: dict[str, pl.DataFrame]) -> dict[str, object]:
    joined = tables["transactions"].join(tables["ground_truth_eval"], on="transaction_id")
    fraud = joined.filter("is_fraud_truth")
    by_scenario = fraud.group_by("fraud_scenario").agg(pl.len(), pl.col("amount").sum())
    return {
        "transactions": len(joined),
        "fraud_transactions": len(fraud),
        "fraud_rate_count": len(fraud) / len(joined),
        "fraud_rate_value": float(fraud["amount"].sum()) / float(joined["amount"].sum()),
        "reported_share": len(tables["fraud_labels"]) / max(len(fraud), 1),
        "scenarios": {
            r["fraud_scenario"]: {"transactions": r["len"], "egp": round(r["amount"])}
            for r in by_scenario.sort("fraud_scenario").to_dicts()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/simulator.yaml")
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()

    cfg = load_yaml(args.config, SimulatorConfig)
    if args.seed is not None:
        cfg = msgspec.structs.replace(cfg, seed=args.seed)
    started = time.perf_counter()
    tables = simulate(cfg)
    args.out.mkdir(parents=True, exist_ok=True)
    checksums = {}
    for name, frame in tables.items():
        path = args.out / f"{name}.parquet"
        frame.write_parquet(path)
        checksums[name] = file_sha256(path)
    manifest = {
        "seed": cfg.seed,
        "start_ms": cfg.start_ms,
        "days": cfg.days,
        "drift_day": cfg.drift_day,
        "summary": summarise(tables),
        "sha256": checksums,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest["summary"], indent=2))
    print(f"done in {time.perf_counter() - started:.1f}s -> {args.out}")


if __name__ == "__main__":
    main()
