"""Public datasets must be used without looking ahead. Uses made-up data, not the originals."""

import numpy as np
import polars as pl
import pytest
import torch
from conftest import ROOT
from sklearn.metrics import average_precision_score

from fraud_detection.common.config import load_yaml
from fraud_detection.external.elliptic import (
    ANCESTOR_FEATURES,
    EVERYTHING,
    OWN,
    Elliptic,
    ancestor_features,
    chain_length,
    over_parents,
)
from fraud_detection.external.elliptic_sage import scores
from fraud_detection.external.ieee import (
    CARD,
    DAY,
    NUMBERS,
    REPORT_DELAY,
    TEXT,
    UNDOCUMENTED,
    History,
    Payments,
    card_history,
    link_features,
    prepare,
    report_history,
)
from fraud_detection.external.paired import Comparison, recall_at
from fraud_detection.external.validate_elliptic import EllipticConfig, network_feature
from fraud_detection.external.validate_ieee import IeeeConfig


def made_up(n: int = 600, seed: int = 0) -> Elliptic:
    """Random transactions in 10 time steps; every link goes from an older to a newer one."""
    rng = np.random.default_rng(seed)
    step = np.sort(rng.integers(1, 11, n))
    a, b = np.sort(rng.integers(0, n, (2, 3 * n)), axis=0)
    ok = (a != b) & (step[a] == step[b])
    links = np.unique(np.stack([a[ok], b[ok]]), axis=1)
    x = rng.normal(size=(n, len(EVERYTHING))).astype(np.float32)
    return Elliptic(step, rng.integers(-1, 2, n), x, links[0], links[1])


def test_descendants_and_leaking_columns_change_nothing() -> None:
    d = made_up()
    cut = 400  # positions are in time order inside every step
    x = d.x.copy()
    x[cut:] = 9.0
    x[:, len(OWN) :] = -5.0
    old = d.child < cut
    changed = Elliptic(d.step, d.label, x, d.parent[old], d.child[old])
    before, after = ancestor_features(d), ancestor_features(changed)
    assert before.shape[1] == len(ANCESTOR_FEATURES)
    np.testing.assert_array_equal(before[:cut], after[:cut])

    fit = np.arange(len(d.step)) < 200
    kwargs = {"hidden": 8, "layers": 2, "dropout": 0.0, "epochs": 5, "learning_rate": 0.01}
    cpu = torch.device("cpu")
    a = scores(d, fit, cpu, use_links=True, seed=1, **kwargs)  # type: ignore[arg-type]
    b = scores(changed, fit, cpu, use_links=True, seed=1, **kwargs)  # type: ignore[arg-type]
    np.testing.assert_allclose(a[:cut], b[:cut], atol=1e-6)
    assert not np.allclose(a[cut:], b[cut:])


def test_parent_statistics_by_hand() -> None:
    values = np.array([[1.0], [3.0], [10.0], [0.0]], dtype=np.float32)
    parent, child = np.array([0, 1, 2]), np.array([2, 2, 3])
    got = over_parents(values, parent, child)
    assert got["mean"][2:, 0].tolist() == [2.0, 10.0]
    assert got["std"][2:, 0].tolist() == [1.0, 0.0]
    assert (got["min"][2, 0], got["max"][2, 0]) == (1.0, 3.0)
    assert np.isnan(got["mean"][:2]).all()
    assert chain_length(4, parent, child).tolist() == [0, 0, 1, 2]
    with pytest.raises(ValueError, match="cycle"):
        chain_length(2, np.array([0, 1]), np.array([1, 0]))


def test_network_scores_on_fitting_steps_ignore_their_own_labels() -> None:
    d = made_up()
    cfg = load_yaml(ROOT / "configs/external_elliptic.yaml", EllipticConfig)
    small = {"fit": (1, 6), "choose": (7, 8), "test": {"t": (9, 10)}, "folds": 2}
    network = type(cfg.network)(hidden=8, layers=1, dropout=0.0, epochs=5, learning_rate=0.01)
    cfg = type(cfg)(
        **{**{f: getattr(cfg, f) for f in cfg.__struct_fields__}, **small, "network": network}
    )
    first = d.step <= 3
    flipped = Elliptic(d.step, np.where(first, -d.label, d.label), d.x, d.parent, d.child)
    a = network_feature(d, cfg, 1, use_links=True)
    b = network_feature(flipped, cfg, 1, use_links=True)
    np.testing.assert_allclose(a[first], b[first], atol=1e-6)
    assert not np.allclose(a[~first], b[~first])


def test_comparison_matches_sklearn_and_pairs_the_draws() -> None:
    rng = np.random.default_rng(1)
    period, y = np.repeat(np.arange(8), 200), rng.random(1600) < 0.1
    good, bad = y + rng.normal(size=1600), y * 0.2 + rng.normal(size=1600)
    c = Comparison(period, y, {"good": [good, good], "bad": [bad]}, k=20, draws=200)
    assert c.value("good", "PR-AUC")[0] == pytest.approx(average_precision_score(y, good))
    mean, low, high = c.difference("good", "bad", "PR-AUC")
    assert 0 < low < mean < high
    assert c.difference("good", "good", "Recall at 20") == (0.0, 0.0, 0.0)
    top = recall_at(period, np.ones(1600, dtype=bool), good, 20)
    assert np.bincount(period, weights=top).tolist() == [20.0] * 8


def test_elliptic_windows_must_be_in_order() -> None:
    cfg = load_yaml(ROOT / "configs/external_elliptic.yaml", EllipticConfig)
    fields = {f: getattr(cfg, f) for f in cfg.__struct_fields__}
    with pytest.raises(ValueError, match="overlap"):
        EllipticConfig(**{**fields, "choose": (29, 34)})


def card_payments(n: int = 3000, seed: int = 0) -> pl.DataFrame:
    """Random payments in the shape of the IEEE-CIS files."""
    rng = np.random.default_rng(seed)
    empty = {c: pl.Series([None] * n, dtype=pl.String) for c in [*TEXT, "id_33"]}
    numbers = {c: rng.integers(0, 5, n).astype(np.float64) for c in [*NUMBERS, *UNDOCUMENTED]}
    ts = np.sort(rng.integers(DAY, 40 * DAY, n))
    ts[1::50] = ts[::50]  # some payments share a second
    card = rng.integers(0, 150, n)
    device = [None if d > 50 else f"phone {d}" for d in rng.integers(0, 70, n)]
    return pl.DataFrame(
        {
            **empty,
            **numbers,
            **{c: card for c in CARD},
            "TransactionDT": np.sort(ts),
            "D1": np.sort(ts) // DAY,  # every card history starts on day 0
            "addr1": card % 9,
            "addr2": np.ones(n),
            "P_emaildomain": [f"mail{c % 4}" for c in card],
            "DeviceInfo": device,
            "TransactionAmt": rng.lognormal(4, 1, n).round(2),
            "isFraud": (rng.random(n) < 0.1).astype(np.int64),
        }
    )


def every_feature(p: Payments) -> dict[str, np.ndarray]:
    return {**card_history(p), **report_history(p), **link_features(p)}


def test_ieee_features_ignore_the_future_and_unreported_frauds() -> None:
    frame = card_payments()
    cut = 2000
    now = frame["TransactionDT"][cut]
    later = pl.col("TransactionDT") >= now
    unreported = pl.col("TransactionDT") >= now - REPORT_DELAY
    changed = frame.with_columns(
        pl.when(later).then(pl.col("TransactionAmt") * 9).otherwise("TransactionAmt"),
        pl.when(later).then(pl.lit("phone 1")).otherwise("DeviceInfo").alias("DeviceInfo"),
        pl.when(unreported).then(1 - pl.col("isFraud")).otherwise("isFraud").alias("isFraud"),
    )
    past = (frame["TransactionDT"] < now).to_numpy()
    a, b = every_feature(prepare(frame)), every_feature(prepare(changed))
    for name in a:
        np.testing.assert_allclose(a[name][past], b[name][past], atol=1e-6, err_msg=name)


def test_ieee_history_by_hand() -> None:
    owner, ts = np.array([0, 0, 0, 1, -1]), np.array([10, 20, 20, 30, 40])
    h = History(owner, ts, np.array([1, 2, 4, 8, 16]))
    who, when = np.array([0, 0, 0, 1, -1]), np.array([20, 21, 31, 30, 99])
    count, total = h.totals(who, when, window=11)
    assert count[:4].tolist() == [1, 3, 2, 0]
    assert total[:4].tolist() == [1, 7, 6, 0]
    assert np.isnan(count[4])
    last_time, last_value = h.last(who, when)
    assert last_time.tolist() == [10, 20, 20, -1, -1]
    assert last_value[:3].tolist() == [1.0, 4.0, 4.0]


def test_ieee_reports_of_other_cards_exclude_the_card_itself() -> None:
    frame = card_payments(6).with_columns(
        *(pl.Series(c, [1, 1, 2, 2, 1, 2]) for c in CARD),
        pl.Series("addr1", [1, 1, 1, 1, 1, 1]),
        pl.Series("D1", [1.0, 1.0, 1.0, 1.0, 30.0, 30.0]),
        pl.Series("TransactionDT", [DAY, DAY + 1, DAY + 2, DAY + 3, 30 * DAY, 30 * DAY + 1]),
        pl.Series("DeviceInfo", ["a"] * 6),
        pl.Series("isFraud", [1, 0, 0, 0, 0, 0]),
    )
    p = prepare(frame)
    links = link_features(p)
    assert links["device_other_card_reports"].tolist() == [0, 0, 0, 0, 0, 1]
    assert links["device_cards"].tolist() == [0, 1, 1, 2, 2, 2]
    assert report_history(p)["card_reports"].tolist() == [0, 0, 0, 0, 1, 0]


def test_ieee_windows_match_the_protocol() -> None:
    cfg = load_yaml(ROOT / "configs/external_ieee.yaml", IeeeConfig)
    assert (cfg.fit, cfg.calibrate, cfg.test) == ((1, 90), (106, 120), (136, 182))
