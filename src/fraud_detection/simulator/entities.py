"""Accounts, devices, merchants and mule rings.

Accounts and merchants share one integer "party" index: accounts are 0..A-1 and merchants follow.
All times are millisecond offsets from the simulation start.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from fraud_detection.simulator.config import DAY_MS, SimulatorConfig

IntArray = NDArray[np.int64]
FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

# (name, lat, lon, population weight)
CITIES = (
    ("Cairo", 30.04, 31.24, 0.30),
    ("Giza", 30.01, 31.21, 0.14),
    ("Alexandria", 31.20, 29.92, 0.12),
    ("Mansoura", 31.04, 31.38, 0.07),
    ("Tanta", 30.79, 31.00, 0.06),
    ("Zagazig", 30.59, 31.50, 0.06),
    ("Assiut", 27.18, 31.18, 0.05),
    ("Minya", 28.11, 30.75, 0.05),
    ("Ismailia", 30.60, 32.27, 0.03),
    ("Port Said", 31.26, 32.30, 0.03),
    ("Suez", 29.97, 32.55, 0.03),
    ("Luxor", 25.69, 32.64, 0.02),
    ("Aswan", 24.09, 32.90, 0.02),
    ("Hurghada", 27.26, 33.81, 0.02),
)
CITY_LAT = np.array([c[1] for c in CITIES])
CITY_LON = np.array([c[2] for c in CITIES])
CITY_P = np.array([c[3] for c in CITIES])

# (mcc, share of merchants, typical amount multiplier, sells online)
MCCS = (
    ("5411", 0.24, 0.8, False),  # grocery
    ("5812", 0.20, 0.7, False),  # restaurants
    ("5912", 0.12, 0.6, False),  # pharmacy
    ("5541", 0.08, 1.0, False),  # fuel
    ("5651", 0.10, 1.6, True),  # clothing
    ("5732", 0.08, 3.0, True),  # electronics
    ("4814", 0.06, 0.4, True),  # telecom top-up
    ("4900", 0.04, 1.2, True),  # utilities
    ("5816", 0.08, 0.2, True),  # digital goods
)
AGENT_MCC = "6011"
P2P_MCC = "4829"

HOME_SUBNETS = 4000
MOBILE_SUBNETS = 60
FRAUD_SUBNETS = 240
N_CONTACTS = 12
N_FAVOURITES = 10
RING_LAYERS = 3


@dataclass
class Ring:
    """A mule ring: stolen money enters layer 0 and leaves as cash from the last layer."""

    ring_id: int
    start: int
    end: int
    layers: list[list[int]]
    devices: list[int]
    agents: list[int]
    subnets: list[int]
    city: int


@dataclass
class Population:
    n_accounts: int
    user: IntArray
    created: IntArray
    kyc_tier: IntArray
    salaried: BoolArray
    income: FloatArray
    rate: FloatArray
    city: IntArray
    lat: FloatArray
    lon: FloatArray
    home_subnet: IntArray
    device: IntArray
    new_device: IntArray
    new_device_from: IntArray
    contacts: IntArray
    favourites: IntArray
    is_seller: BoolArray
    is_gamer: BoolArray
    merchant_mcc: list[str]
    merchant_mult: FloatArray
    merchant_online: BoolArray
    merchant_city: IntArray
    merchant_lat: FloatArray
    merchant_lon: FloatArray
    merchant_created: IntArray
    agents_by_city: list[IntArray]
    online_merchants: IntArray
    device_emulator: list[bool]
    rings: list[Ring] = field(default_factory=list)
    mules: BoolArray = field(default_factory=lambda: np.zeros(0, dtype=bool))

    def add_devices(self, n: int, emulator: bool = False) -> list[int]:
        first = len(self.device_emulator)
        self.device_emulator.extend([emulator] * n)
        return list(range(first, first + n))


def locate_ip(
    rng: np.random.Generator, city: IntArray, mobile: BoolArray, lat: FloatArray, lon: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Where GeoIP places a connection.

    Fixed lines resolve near the true position. Mobile carriers resolve to the city centre, or to
    Cairo when the traffic leaves through the national gateway.
    """
    n = len(city)
    seen_in = np.where(rng.random(n) < 0.35, 0, city)
    out_lat = np.where(mobile, CITY_LAT[seen_in], lat) + rng.normal(0, 0.06, n)
    out_lon = np.where(mobile, CITY_LON[seen_in], lon) + rng.normal(0, 0.06, n)
    return out_lat, out_lon


def _local_choice(
    rng: np.random.Generator, city: IntArray, size: int, local_share: float
) -> IntArray:
    """For every account pick `size` other accounts, mostly from the same city."""
    n = len(city)
    order = np.argsort(city, kind="stable")
    counts = np.bincount(city, minlength=len(CITIES))
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    offsets = (rng.random((n, size)) * counts[city][:, None]).astype(np.int64)
    local = order[starts[city][:, None] + offsets]
    anywhere = rng.integers(0, n, (n, size))
    picked = np.where(rng.random((n, size)) < local_share, local, anywhere)
    own = np.arange(n)[:, None]
    return np.where(picked == own, (picked + 1) % n, picked).astype(np.int64)


def build_population(cfg: SimulatorConfig, rng: np.random.Generator) -> Population:
    p, lg = cfg.population, cfg.legit
    n = p.accounts

    # A user is identified by the index of their first account; second accounts point to it.
    user = np.arange(n, dtype=np.int64)
    is_second = rng.random(n) < p.second_account_share
    user[is_second] = rng.choice(np.flatnonzero(~is_second), int(is_second.sum()))

    city = rng.choice(len(CITIES), n, p=CITY_P / CITY_P.sum()).astype(np.int64)[user]
    lat = (CITY_LAT[city] + rng.normal(0, 0.05, n))[user]
    lon = (CITY_LON[city] + rng.normal(0, 0.05, n))[user]

    tier = rng.choice([1, 2, 3], n, p=[0.35, 0.30, 0.35]).astype(np.int64)
    salaried = (tier == 3) | ((tier == 2) & (rng.random(n) < 0.5))
    tier_factor = np.array([0.0, 0.6, 1.0, 1.3])[tier]
    income = p.income_median * tier_factor * rng.lognormal(0, p.income_sigma, n)
    is_seller = rng.random(n) < lg.seller_share
    salaried &= ~is_seller
    income[is_seller] *= lg.seller_turnover

    sigma = lg.rate_sigma
    rate = lg.mean_txns_per_day * rng.lognormal(-(sigma**2) / 2, sigma, n)
    rate = np.clip(rate, 0.05, 8.0)

    created = -(rng.gamma(2.0, 300.0, n) + 30).astype(np.int64) * DAY_MS
    opened = rng.random(n) < p.opened_in_window_share
    created[opened] = (rng.random(int(opened.sum())) * cfg.horizon_ms * 0.9).astype(np.int64)
    new_shop = np.flatnonzero(is_seller & (rng.random(n) < lg.new_seller_share))
    created[new_shop] = (rng.uniform(-60, 0.8 * cfg.days, len(new_shop)) * DAY_MS).astype(np.int64)

    # One device per user, some shared within a family, some replaced during the window.
    emulator = (rng.random(n) < 0.003).tolist()
    device = user.copy()
    shared = np.flatnonzero(rng.random(n) < lg.shared_device_share)
    device[shared] = user[rng.integers(0, n, len(shared))]
    upgrade_p = 1 - (1 - lg.device_upgrade_per_month) ** (cfg.days / 30)
    upgrades = np.flatnonzero(rng.random(n) < upgrade_p)
    new_device = np.full(n, -1, dtype=np.int64)
    new_device[upgrades] = np.arange(n, n + len(upgrades))
    new_from = np.full(n, cfg.horizon_ms + 1, dtype=np.int64)
    new_from[upgrades] = (rng.random(len(upgrades)) * cfg.horizon_ms).astype(np.int64)
    emulator.extend([False] * len(upgrades))

    m = p.merchants + p.cash_agents
    mcc_idx = rng.choice(len(MCCS), p.merchants, p=[c[1] for c in MCCS])
    merchant_city = rng.choice(len(CITIES), m, p=CITY_P / CITY_P.sum()).astype(np.int64)
    merchant_city[p.merchants : p.merchants + len(CITIES)] = np.arange(len(CITIES))
    online = np.array([MCCS[i][3] for i in mcc_idx] + [False] * p.cash_agents)
    agents = np.arange(p.merchants, m)

    # Favourite merchants: popularity-weighted, so a few merchants are very busy hubs.
    popularity = np.minimum(rng.pareto(1.3, p.merchants) + 0.2, 25.0)
    favourites = rng.choice(p.merchants, (n, N_FAVOURITES), p=popularity / popularity.sum()).astype(
        np.int64
    )

    pop = Population(
        n_accounts=n,
        user=user,
        created=created,
        kyc_tier=tier,
        salaried=salaried,
        income=income,
        rate=rate,
        city=city,
        lat=lat,
        lon=lon,
        home_subnet=rng.integers(0, HOME_SUBNETS, n)[user],
        device=device,
        new_device=new_device,
        new_device_from=new_from,
        contacts=_local_choice(rng, city, N_CONTACTS, 0.75),
        favourites=favourites,
        is_seller=is_seller,
        is_gamer=rng.random(n) < lg.gamer_share,
        merchant_mcc=[MCCS[i][0] for i in mcc_idx] + [AGENT_MCC] * p.cash_agents,
        merchant_mult=np.array([MCCS[i][2] for i in mcc_idx] + [1.0] * p.cash_agents),
        merchant_online=online,
        merchant_city=merchant_city,
        merchant_lat=CITY_LAT[merchant_city] + rng.normal(0, 0.05, m),
        merchant_lon=CITY_LON[merchant_city] + rng.normal(0, 0.05, m),
        merchant_created=-(rng.gamma(2.0, 400.0, m) + 5).astype(np.int64) * DAY_MS,
        agents_by_city=[agents[merchant_city[agents] == c] for c in range(len(CITIES))],
        online_merchants=np.flatnonzero(online).astype(np.int64),
        device_emulator=emulator,
        mules=np.zeros(n, dtype=bool),
    )
    _build_rings(cfg, pop, rng)
    return pop


def _build_rings(cfg: SimulatorConfig, pop: Population, rng: np.random.Generator) -> None:
    """Create rings with staggered lifetimes, so test-period rings are mostly unseen in training."""
    f = cfg.fraud
    span = cfg.days + 10
    starts = np.sort((np.arange(f.rings) + rng.random(f.rings)) / f.rings * span - 15)
    candidates = rng.permutation(np.flatnonzero(pop.created < 0))
    used = 0
    for ring_id, start_day in enumerate(starts):
        start = int(start_day * DAY_MS)
        length = int(rng.integers(f.ring_days_min, f.ring_days_max + 1))
        city = int(rng.choice(len(CITIES), p=CITY_P / CITY_P.sum()))
        devices = pop.add_devices(int(rng.integers(4, 9)))
        layers: list[list[int]] = []
        for depth in range(RING_LAYERS):
            low, high = (
                (f.collectors_min, f.collectors_max) if depth == 0 else (f.movers_min, f.movers_max)
            )
            size = int(rng.integers(low, high + 1))
            layer = [int(a) for a in candidates[used : used + size]]
            used += size
            for acct in layer:
                pop.mules[acct] = True
                if rng.random() < f.opened_mule_share:
                    # Opened for fraud, then left to age with some ordinary activity.
                    pop.created[acct] = start - int(rng.uniform(5, f.opened_mule_age_days) * DAY_MS)
                    pop.kyc_tier[acct] = int(rng.choice([1, 2, 3], p=[0.5, 0.35, 0.15]))
                    pop.salaried[acct] = False
                    pop.is_seller[acct] = False
                    pop.rate[acct] *= 0.5
                    if rng.random() < 0.5:
                        pop.device[acct] = devices[int(rng.integers(len(devices)))]
            layers.append(layer)
        local_agents = pop.agents_by_city[city]
        pop.rings.append(
            Ring(
                ring_id=ring_id,
                start=start,
                end=start + length * DAY_MS,
                layers=layers,
                devices=devices,
                agents=[int(a) for a in rng.choice(local_agents, min(3, len(local_agents)), False)],
                subnets=[
                    HOME_SUBNETS + MOBILE_SUBNETS + int(s)
                    for s in rng.integers(0, FRAUD_SUBNETS, 2)
                ],
                city=city,
            )
        )
