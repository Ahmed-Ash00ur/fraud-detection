"""Fraud scenarios and the tactic change on the drift day.

Every step is an action on the engine's heap, so later steps depend on what actually settled:
a mule forwards only the money that arrived, and a frozen account breaks the chain.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from fraud_detection.common.schemas import SCENARIOS
from fraud_detection.simulator.config import (
    DAY_MS,
    HOUR_MS,
    MIN_MS,
    DelayConfig,
    SimulatorConfig,
)
from fraud_detection.simulator.engine import Engine, FraudRow
from fraud_detection.simulator.entities import (
    CITIES,
    CITY_LAT,
    CITY_LON,
    FRAUD_SUBNETS,
    HOME_SUBNETS,
    MOBILE_SUBNETS,
    RING_LAYERS,
    Population,
    Ring,
    locate_ip,
)
from fraud_detection.simulator.legit import (
    BIOMETRIC,
    CASH_CAP,
    CASH_OUT,
    CVV,
    ECOM,
    HOUR_WEIGHTS,
    NO_AUTH,
    OTP,
    P2P,
    P2P_CAP,
    PIN,
)

ATO, APP_SCAM, CARD_TESTING, MULE_HOP = range(len(SCENARIOS))
NIGHT_WEIGHTS = np.where(np.arange(24) < 6, 3.0, 1.0)


@dataclass
class Incident:
    """One theft. `reported` is when the victim reports it, or -1 if they never do."""

    incident_id: int
    scenario: int
    reported: int


@dataclass
class Session:
    """Where a payment is made from."""

    device: int
    subnet: int
    lat: float
    lon: float
    auth: int
    session: int
    failed: int


@dataclass
class Dirty:
    """Stolen money waiting in a mule account."""

    amount: float
    incident: Incident
    ring: Ring
    layer: int
    hop: int


@dataclass
class FraudDirector:
    cfg: SimulatorConfig
    pop: Population
    engine: Engine
    rng: np.random.Generator
    dirty: dict[int, Dirty] = field(default_factory=dict)
    freeze_at: dict[int, int] = field(default_factory=dict)
    uses_left: dict[int, int] = field(default_factory=dict)
    incidents: int = 0

    # --- scheduling -----------------------------------------------------------------------
    def schedule_all(self) -> None:
        f = self.cfg.fraud
        usual = HOUR_WEIGHTS / HOUR_WEIGHTS.sum()
        night = HOUR_WEIGHTS * NIGHT_WEIGHTS
        night = night / night.sum()
        plans = (
            (f.ato_per_day, night, self.account_takeover),
            (f.app_scam_per_day, usual, self.app_scam),
            (f.card_testing_per_day, night, self.card_testing),
        )
        for rate, hours, action in plans:
            n = int(self.rng.poisson(rate * self.cfg.days))
            day = self.rng.integers(0, self.cfg.days, n)
            hour = self.rng.choice(24, n, p=hours)
            for t in day * DAY_MS + hour * HOUR_MS + self.rng.integers(0, HOUR_MS, n):
                self.engine.schedule(int(t), action)

    def _drifted(self, t: int) -> bool:
        return t >= self.cfg.drift_ms

    # --- helpers --------------------------------------------------------------------------
    def _uniform(self, low: float, high: float) -> float:
        return float(self.rng.uniform(low, high))

    def _delay(self, median_ms: float, sigma: float) -> int:
        return int(median_ms * self.rng.lognormal(0, sigma))

    def _incident(self, t: int, scenario: int, delay: DelayConfig) -> Incident:
        self.incidents += 1
        reported = -1
        if self.rng.random() < delay.report_prob:
            reported = t + self._delay(delay.median_days * DAY_MS, delay.sigma)
        return Incident(self.incidents, scenario, reported)

    def _victim(self, t: int, min_balance: float, richest_of: int) -> int | None:
        """A random ordinary account; `richest_of` > 1 prefers higher balances."""
        balance = self.engine.balance
        now_ok = [
            int(a)
            for a in self.rng.integers(0, self.pop.n_accounts, 40)
            if not self.pop.mules[a]
            and self.pop.created[a] < t
            and balance[a] >= min_balance
            and not self.engine.frozen[a]
        ][:richest_of]
        return max(now_ok, key=lambda a: balance[a]) if now_ok else None

    def _ring(self, t: int) -> Ring | None:
        live = [
            r
            for r in self.pop.rings
            if r.start <= t < r.end and any(self._usable(a, t, 0) for a in r.layers[0])
        ]
        return live[int(self.rng.integers(len(live)))] if live else None

    def _usable(self, account: int, t: int, layer: int) -> bool:
        if layer == 0 and account not in self.uses_left:
            limit = self.cfg.fraud.collector_max_uses
            self.uses_left[account] = int(self.rng.integers(1, limit + 1))
        if layer == 0 and self.uses_left[account] == 0:
            return False
        return not self.engine.frozen[account] and bool(self.pop.created[account] < t)

    def _mule(self, ring: Ring, layer: int, t: int) -> int | None:
        options = [a for a in ring.layers[layer] if self._usable(a, t, layer)]
        return options[int(self.rng.integers(len(options)))] if options else None

    def _near(self, city: int) -> tuple[float, float]:
        return (
            float(CITY_LAT[city]) + float(self.rng.normal(0, 0.05)),
            float(CITY_LON[city]) + float(self.rng.normal(0, 0.05)),
        )

    def _connect(
        self, own_subnet: int, city: int, at: tuple[float, float]
    ) -> tuple[int, float, float]:
        """Subnet and GeoIP position. Mobile data hides behind addresses used by everyone."""
        mobile = bool(self.rng.random() < 0.45)
        lat, lon = locate_ip(
            self.rng, np.array([city]), np.array([mobile]), np.array([at[0]]), np.array([at[1]])
        )
        if mobile:
            own_subnet = HOME_SUBNETS + int(self.rng.integers(MOBILE_SUBNETS))
        return own_subnet, float(lat[0]), float(lon[0])

    def _home(self, account: int) -> tuple[int, int, tuple[float, float]]:
        """Arguments of `_connect` for someone at their own home."""
        pop = self.pop
        position = (float(pop.lat[account]), float(pop.lon[account]))
        return int(pop.home_subnet[account]), int(pop.city[account]), position

    def _phone(self, account: int, t: int) -> int:
        pop = self.pop
        own = pop.new_device if t >= pop.new_device_from[account] else pop.device
        return int(own[account])

    def _pay(
        self,
        t: int,
        where: Session,
        channel: int,
        payer: int,
        payee: int,
        amount: float,
        incident: Incident,
        scenario: int,
        ring: int = -1,
        hop: int = 0,
        reported: int | None = None,
    ) -> bool:
        when = incident.reported if reported is None else reported
        if when >= 0:
            when = max(when, t + MIN_MS)
        return self.engine.pay_fraud(
            FraudRow(
                t, channel, payer, payee, round(amount, 2), 0.0, where.device, where.subnet,
                where.lat, where.lon, where.auth, where.session, where.failed, scenario,
                incident.incident_id, ring, hop, when,
            )
        )  # fmt: skip

    def _to_mule(
        self, t: int, where: Session, victim: int, ring: Ring, amount: float, incident: Incident
    ) -> None:
        mule = self._mule(ring, 0, t)
        if mule is None:
            return
        amount = min(amount, P2P_CAP)
        if self._pay(
            t, where, P2P, victim, mule, amount, incident, incident.scenario, ring.ring_id, 1
        ):
            self.uses_left[mule] -= 1
            self._freeze_later(mule, incident.reported)
            self._land(t, mule, amount, ring, 0, 1, incident)

    def _freeze_later(self, mule: int, reported: int) -> None:
        """Banks usually freeze a beneficiary soon after the theft is reported."""
        if reported < 0 or mule in self.freeze_at or self.rng.random() > 0.7:
            return
        self.freeze_at[mule] = reported
        self.engine.schedule(
            max(reported, 0) + self._delay(6 * HOUR_MS, 0.5), lambda _: self.engine.freeze(mule)
        )

    # --- mule chain -----------------------------------------------------------------------
    def _land(
        self, t: int, mule: int, amount: float, ring: Ring, layer: int, hop: int, inc: Incident
    ) -> None:
        waiting = self.dirty.get(mule)
        if waiting is not None:
            waiting.amount += amount
            waiting.incident = inc
            return
        self.dirty[mule] = Dirty(amount, inc, ring, layer, hop)
        median = 5 * HOUR_MS if self._drifted(t) else 18 * MIN_MS
        self.engine.schedule(
            t + MIN_MS + self._delay(median, 0.8), lambda now: self._flush(now, mule)
        )

    def _mule_session(self, t: int, mule: int, ring: Ring) -> Session:
        pop, rng = self.pop, self.rng
        own_phone = self._phone(mule, t)
        if self._drifted(t):
            device = pop.add_devices(1)[0] if rng.random() < 0.5 else own_phone
        else:
            device = ring.devices[int(rng.integers(len(ring.devices)))]
            if own_phone not in ring.devices and rng.random() < 0.75:
                device = own_phone
        if device == own_phone and own_phone not in ring.devices:
            place = self._home(mule)
        else:
            subnet = ring.subnets[int(rng.integers(len(ring.subnets)))]
            place = (subnet, ring.city, self._near(ring.city))
        return Session(
            device,
            *self._connect(*place),
            BIOMETRIC if rng.random() < 0.4 else PIN,
            int(np.clip(rng.lognormal(np.log(70), 0.8), 5, 3600)),
            int(rng.poisson(0.08)),
        )

    def _flush(self, t: int, mule: int) -> None:
        """Forward what arrived, minus the mule's commission, or cash it out at the last layer."""
        held = self.dirty.pop(mule)
        rng, delay = self.rng, self.cfg.labels.mule_hop
        ring, inc = held.ring, held.incident
        amount = min(held.amount * self._uniform(0.88, 0.98), self.engine.balance[mule])
        where = self._mule_session(t, mule, ring)
        reported = -1
        if inc.reported >= 0 and rng.random() < delay.report_prob:
            reported = max(inc.reported, t) + self._delay(delay.median_days * DAY_MS, delay.sigma)

        # Short chains skip the middle layer.
        next_layer = held.layer + 1
        if held.layer == 0 and rng.random() < 0.3:
            next_layer = RING_LAYERS - 1
        if held.layer == RING_LAYERS - 1:
            self._cash_out(t, mule, amount, ring, held.hop + 1, inc, where, reported)
            return
        parts = int(rng.integers(2, 4)) if self._drifted(t) else int(rng.integers(1, 3))
        shares = rng.dirichlet(np.full(parts, 4.0))
        when = t
        for share in shares:
            target = self._mule(ring, next_layer, when)
            if target is not None:
                part = round(float(share) * amount / 10) * 10.0
                self._hop(
                    when, where, mule, target, part, ring, next_layer, held.hop + 1, inc, reported
                )
            when += self._delay(3 * MIN_MS, 0.6)

    def _hop(
        self, when: int, where: Session, mule: int, target: int, amount: float, ring: Ring,
        layer: int, hop: int, inc: Incident, reported: int,
    ) -> None:  # fmt: skip
        def act(now: int) -> None:
            if self._pay(
                now, where, P2P, mule, target, min(amount, P2P_CAP), inc, MULE_HOP, ring.ring_id,
                hop, reported,
            ):  # fmt: skip
                self._freeze_later(target, reported)
                self._land(now, target, min(amount, P2P_CAP), ring, layer, hop, inc)

        self.engine.schedule(when, act)

    def _cash_out(
        self, t: int, mule: int, amount: float, ring: Ring, hop: int, inc: Incident,
        where: Session, reported: int,
    ) -> None:  # fmt: skip
        when = t
        while amount >= 50:
            part = min(CASH_CAP * self._uniform(0.3, 0.7), amount)
            if amount - part < 300:
                part = min(amount, CASH_CAP)
            part = float(int(part / 50) * 50)
            agent = self.pop.n_accounts + ring.agents[int(self.rng.integers(len(ring.agents)))]

            def act(now: int, part: float = part, agent: int = agent) -> None:
                self._pay(
                    now, where, CASH_OUT, mule, agent, part, inc, MULE_HOP, ring.ring_id, hop,
                    reported,
                )  # fmt: skip

            self.engine.schedule(when, act)
            amount -= part
            when += self._delay(8 * MIN_MS, 0.6)

    # --- account takeover -----------------------------------------------------------------
    def account_takeover(self, t: int) -> None:
        rng, pop, drifted = self.rng, self.pop, self._drifted(t)
        victim = self._victim(t, 1500, richest_of=6)
        if victim is None:
            return
        inc = self._incident(t, ATO, self.cfg.labels.ato)
        if rng.random() < 0.12:  # remote-access app on the victim's own phone
            device, place = self._phone(victim, t), self._home(victim)
        else:
            device = pop.add_devices(1, emulator=bool(rng.random() < 0.1))[0]
            near = rng.random() < 0.5
            city = int(pop.city[victim]) if near else int(rng.integers(len(CITIES)))
            subnet = HOME_SUBNETS + MOBILE_SUBNETS + int(rng.integers(FRAUD_SUBNETS))
            place = (subnet, city, self._near(city))
        where = Session(
            device,
            *self._connect(*place),
            OTP if rng.random() < 0.7 else PIN,
            int(np.clip(rng.lognormal(np.log(50), 0.7), 5, 3600)),
            int(rng.poisson(0.9)),
        )
        when = t
        if drifted:
            # New tactic: a tiny payment registers the device, then the drain is slow and split.
            shop = pop.n_accounts + int(rng.choice(pop.online_merchants))
            self._pay(t, where, ECOM, victim, shop, self._uniform(20, 60), inc, ATO)
            where = Session(device, where.subnet, where.lat, where.lon, PIN, 90, 0)
            when = t + int(self._uniform(6, 24) * HOUR_MS)

        route = rng.random()
        ring = self._ring(t) if route < 0.65 else None
        steps = int(rng.integers(3, 7)) if drifted else int(rng.integers(1, 5))
        for _ in range(steps):
            share = self._uniform(0.12, 0.35) if drifted else self._uniform(0.15, 0.9)
            self.engine.schedule(
                when,
                lambda now, share=share: self._drain(  # type: ignore[misc]
                    now, where, victim, ring, route, share, inc
                ),
            )
            gap = self._uniform(1.5, 9) * HOUR_MS if drifted else self._uniform(1, 9) * MIN_MS
            when += int(gap)

    def _drain(
        self, t: int, where: Session, victim: int, ring: Ring | None, route: float, share: float,
        inc: Incident,
    ) -> None:  # fmt: skip
        if 0 <= inc.reported <= t:
            return  # the victim noticed and the account is locked
        pop, rng = self.pop, self.rng
        amount = share * self.engine.balance[victim]
        if ring is not None:
            self._to_mule(t, where, victim, ring, round(amount / 10) * 10.0, inc)
        elif route < 0.85:
            shop = pop.n_accounts + int(rng.choice(pop.online_merchants))
            self._pay(t, where, ECOM, victim, shop, amount, inc, ATO)
        else:
            agents = pop.agents_by_city[int(pop.city[victim])]
            agent = pop.n_accounts + int(rng.choice(agents))
            cash = min(float(int(amount / 50) * 50), CASH_CAP)
            self._pay(t, where, CASH_OUT, victim, agent, cash, inc, ATO)

    # --- authorised push payment scam -----------------------------------------------------
    def app_scam(self, t: int) -> None:
        """The victim pays willingly, from their own phone, home and habits."""
        rng = self.rng
        victim, ring = self._victim(t, 1000, richest_of=2), self._ring(t)
        if victim is None or ring is None:
            return
        inc = self._incident(t, APP_SCAM, self.cfg.labels.app_scam)
        where = Session(
            self._phone(victim, t),
            *self._connect(*self._home(victim)),
            BIOMETRIC if rng.random() < 0.5 else PIN,
            int(np.clip(rng.lognormal(np.log(150), 0.8), 10, 3600)),
            int(rng.poisson(0.08)),
        )

        def send(now: int) -> None:
            amount = self._uniform(0.08, 0.7) * self.engine.balance[victim]
            step = 100.0 if amount > 1000 else 50.0
            self._to_mule(now, where, victim, ring, round(amount / step) * step, inc)

        self.engine.schedule(t, send)
        if rng.random() < 0.35:
            self.engine.schedule(t + int(self._uniform(10, 150) * MIN_MS), send)

    # --- card testing ---------------------------------------------------------------------
    def card_testing(self, t: int) -> None:
        rng, pop, drifted = self.rng, self.pop, self._drifted(t)
        shops = [pop.n_accounts + int(s) for s in rng.choice(pop.online_merchants, 3)]
        bot = pop.add_devices(1, emulator=bool(rng.random() < 0.3))[0]
        city = int(rng.integers(len(CITIES)))
        subnet = HOME_SUBNETS + MOBILE_SUBNETS + int(rng.integers(FRAUD_SUBNETS))
        when = t
        for _ in range(int(rng.integers(3, 8))):
            victim = self._victim(t, 300, richest_of=1)
            if victim is None:
                continue
            inc = self._incident(t, CARD_TESTING, self.cfg.labels.card_testing)
            if drifted:
                bot = pop.add_devices(1)[0]
            where = Session(
                bot, *self._connect(subnet, city, self._near(city)),
                CVV if rng.random() < 0.8 else NO_AUTH, int(rng.integers(3, 45)), 0,
            )  # fmt: skip
            tests = int(rng.integers(2, 5)) if drifted else int(rng.integers(4, 13))
            for _ in range(tests):
                amount = self._uniform(20, 150) if drifted else self._uniform(5, 30)
                self._card(when, where, victim, shops[int(rng.integers(3))], amount, inc)
                gap = self._uniform(5, 60) * MIN_MS if drifted else self._uniform(4, 60) * 1000
                when += int(gap)
            if rng.random() < 0.4:  # the card works: one large purchase later
                later = when + int(self._uniform(1, 24) * HOUR_MS)
                share = self._uniform(0.2, 0.7)
                self._card(later, where, victim, shops[0], -share, inc)

    def _card(
        self, when: int, where: Session, victim: int, shop: int, amount: float, inc: Incident
    ) -> None:
        def act(now: int) -> None:
            if 0 <= inc.reported <= now:
                return
            value = amount if amount > 0 else -amount * self.engine.balance[victim]
            self._pay(now, where, ECOM, victim, shop, value, inc, CARD_TESTING)

        self.engine.schedule(when, act)
