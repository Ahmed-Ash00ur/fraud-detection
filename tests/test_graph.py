"""The graph must be causal, independent of identities, and defined for brand-new accounts."""

import numpy as np
import polars as pl
import pytest
import torch
from conftest import ROOT, World
from numpy.typing import NDArray

from fraud_detection.common.config import load_yaml
from fraud_detection.common.device import seed_everything
from fraud_detection.graph.columns import GRAPH_FEATURES, REPORT_FEATURES
from fraud_detection.graph.sage import PaymentSAGE
from fraud_detection.graph.structural import graph_features
from fraud_detection.graph.temporal import (
    DAY,
    HOUR,
    MINUTE,
    NEVER,
    PaymentGraph,
    Relation,
    build_graph,
    flow_depth,
)
from fraud_detection.graph.train_sage import SageConfig, cross_fit, predict
from fraud_detection.models.dataset import Window

CPU = torch.device("cpu")


def graph_of(tables: dict[str, pl.DataFrame], device: torch.device = CPU) -> PaymentGraph:
    names = ("transactions", "fraud_labels", "accounts", "merchants", "devices")
    tx, labels, accounts, merchants, devices = (tables[n] for n in names)
    return build_graph(tx, labels, accounts, merchants, devices, device)


@pytest.fixture(scope="module")
def graph(world: World) -> PaymentGraph:
    return graph_of(world.tables)


@pytest.fixture(scope="module")
def network() -> PaymentSAGE:
    seed_everything(3)
    return PaymentSAGE().eval()


def sample(world: World, low: int, high: int) -> NDArray[np.int64]:
    """Random payments between two positions, always including the frauds."""
    fraud = world.tables["ground_truth_eval"]["is_fraud_truth"].to_numpy()[low:high]
    picked = np.random.default_rng(0).choice(np.arange(low, high), 1500, replace=False)
    return np.unique(np.concatenate([picked, low + np.flatnonzero(fraud)]))


def assert_same(
    g: PaymentGraph, h: PaymentGraph, events: NDArray[np.int64], net: PaymentSAGE
) -> None:
    a, b = graph_features(g, events, workers=1), graph_features(h, events, workers=1)
    for name in (*REPORT_FEATURES, *GRAPH_FEATURES):
        np.testing.assert_allclose(a[name], b[name], rtol=1e-5, atol=1e-6, err_msg=name)
    np.testing.assert_allclose(predict(net, g, events), predict(net, h, events), atol=1e-5)


def test_changing_the_future_does_not_change_the_past(
    world: World, graph: PaymentGraph, network: PaymentSAGE
) -> None:
    tx = world.tables["transactions"]
    cut = 2 * len(tx) // 3
    future = tx[cut:].with_columns(
        pl.col("amount") * 7,
        pl.col("payer_account_id").reverse(),
        pl.col("payee_id").shuffle(seed=1),
        pl.col("device_id").shuffle(seed=2),
    )
    changed = graph_of({**world.tables, "transactions": pl.concat([tx[:cut], future])})
    assert_same(graph, changed, sample(world, 0, cut), network)
    after = np.arange(len(tx) - 2000, len(tx))
    assert not np.allclose(predict(network, graph, after), predict(network, changed, after))


def test_reports_are_invisible_until_they_arrive(
    world: World, graph: PaymentGraph, network: PaymentSAGE
) -> None:
    tx, labels = world.tables["transactions"], world.tables["fraud_labels"]
    cut = 2 * len(tx) // 3
    now = tx["event_ts_ms"][cut]
    arrived = labels.filter(pl.col("reported_at_ms") < now)
    waiting = labels.filter((pl.col("reported_at_ms") >= now) & (pl.col("event_ts_ms") < now))
    assert len(arrived) > 0 and len(waiting) > 0
    without = graph_of({**world.tables, "fraud_labels": arrived})
    assert_same(graph, without, sample(world, 0, cut), network)


def test_results_do_not_depend_on_who_the_accounts_are(
    world: World, graph: PaymentGraph, network: PaymentSAGE
) -> None:
    renumbered = {
        n: t.reverse() if n in ("accounts", "merchants", "devices") else t
        for n, t in world.tables.items()
    }
    n = len(world.tables["transactions"])
    assert_same(graph, graph_of(renumbered), sample(world, n // 2, n), network)


def test_lookups_are_strictly_before_the_cutoff() -> None:
    one = torch.ones(4, dtype=torch.int64)
    ts = torch.tensor([10, 20, 20, 30])
    r = Relation(one, torch.tensor([5, 6, 7, 8]), ts, torch.arange(4), torch.tensor([1.0, 2, 4, 8]))
    node, t = torch.tensor([1, 1, 1, 0]), torch.tensor([20, 31, 21, 99])
    index, ok = r.recent(node, t, 3, window=11)
    assert [r.other[i][m].tolist() for i, m in zip(index, ok, strict=True)] == [
        [5],
        [8, 7, 6],
        [7, 6, 5],
        [],
    ]
    count, amount = r.totals(node, t, window=11)
    assert count.tolist() == [1, 3, 3, 0]
    assert amount.tolist() == [1, 14, 7, 0]


def test_flow_depth_follows_the_money() -> None:
    #        1 pays 2, 2 passes it to 3, 3 cashes out, 3 buys something small, 2 pays a day later
    ts = np.array([0, 10, 20, 30, 10 + DAY]) * 1
    payer, payee = np.array([1, 2, 3, 3, 2]), np.array([2, 3, 9, 9, 4])
    amount = np.array([1000.0, 900.0, 880.0, 2000.0, 900.0])
    assert flow_depth(ts, payer, payee, amount).tolist() == [1, 2, 3, 1, 1]


def test_the_graph_is_refreshed_once_a_minute(graph: PaymentGraph) -> None:
    event = torch.arange(1000)
    age = graph.ts[event] - graph.snapshot(event)
    assert (age >= 0).all() and (age < MINUTE).all()
    assert (graph.snapshot(event) % HOUR % MINUTE == 0).all()


def test_a_brand_new_account_gets_a_finite_score(network: PaymentSAGE, world: World) -> None:
    first = {**world.tables, "transactions": world.tables["transactions"].head(1)}
    g = graph_of({**first, "fraud_labels": world.tables["fraud_labels"].head(0)})
    assert (g.suspect_from == NEVER).all()
    assert np.isfinite(predict(network, g, np.array([0]))).all()
    assert torch.isfinite(network.embedding(g, torch.tensor([-1]), torch.tensor([0]))).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_cpu_and_gpu_agree(world: World, graph: PaymentGraph) -> None:
    seed_everything(5)
    net = PaymentSAGE().eval()
    events = sample(world, 0, len(graph.ts))
    on_cpu = predict(net, graph, events)
    gpu = torch.device("cuda")
    on_gpu = predict(net.to(gpu), graph_of(world.tables, gpu), events)
    np.testing.assert_allclose(on_cpu, on_gpu, atol=1e-4)


def test_scores_on_training_days_ignore_their_own_labels(world: World, graph: PaymentGraph) -> None:
    cfg = SageConfig(
        seed=1,
        train=Window(5, 24, 31),
        folds=2,
        epochs=1,
        negatives_per_fraud=3,
        batch_size=256,
        learning_rate=0.004,
        weight_decay=0.0,
        side_loss_weight=0.3,
    )
    tx = world.tables["transactions"]
    known = tx["transaction_id"].is_in(world.tables["fraud_labels"]["transaction_id"].implode())
    y = known.to_numpy()
    offset = world.cfg.start_ms - int(tx["event_ts_ms"][0]) // DAY * DAY
    day = (graph.ts.numpy() - offset) // DAY + 1
    first_block = (day >= 5) & (day <= 14)
    # Flip labels inside the first block only: its own scores come from the other block's network.
    flipped = np.where(first_block, np.roll(y, 1), y)
    a, b = cross_fit(graph, y, offset, cfg)[1], cross_fit(graph, flipped, offset, cfg)[1]
    np.testing.assert_array_equal(a[first_block], b[first_block])
    second_block = (day >= 15) & (day <= 24)
    assert not np.array_equal(a[second_block], b[second_block], equal_nan=True)
    assert np.isnan(a[day < 5]).all()


def test_the_network_config_respects_label_maturity() -> None:
    cfg = load_yaml(ROOT / "configs/model_gnn.yaml", SageConfig)
    assert (cfg.train.last_day, cfg.train.labels_as_of_day) == (42, 49)
