"""Legitimate activity, generated in bulk as payment intents.

An intent becomes a payment only if the engine finds enough balance at that moment. A negative
amount means "this fraction of the balance available at that time".
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

from fraud_detection.common.schemas import (
    AUTH_METHODS,
    CARD_ECOM,
    CARD_POS,
    CHANNELS,
    P2P_INSTANT,
    WALLET_CASH_IN,
    WALLET_CASH_OUT,
)
from fraud_detection.simulator.config import DAY_MS, HOUR_MS, MIN_MS, SimulatorConfig
from fraud_detection.simulator.entities import (
    CITIES,
    CITY_LAT,
    CITY_LON,
    HOME_SUBNETS,
    MOBILE_SUBNETS,
    N_CONTACTS,
    N_FAVOURITES,
    FloatArray,
    IntArray,
    Population,
    locate_ip,
)

SALARY = -1  # credits the balance but is not a payment event
P2P, CASH_IN, CASH_OUT, ECOM, POS = (
    CHANNELS.index(c) for c in (P2P_INSTANT, WALLET_CASH_IN, WALLET_CASH_OUT, CARD_ECOM, CARD_POS)
)
BIOMETRIC, PIN, OTP, CVV, NO_AUTH = range(len(AUTH_METHODS))

# Relative activity per local hour: quiet at dawn, busy after work and late in the evening.
HOUR_WEIGHTS = np.array(
    [
        *(3.0, 1.8, 1.0, 0.6, 0.5, 0.6, 1.0, 2.0, 3.5, 4.5, 5.2, 5.6),
        *(6.0, 6.4, 6.4, 5.8, 5.4, 5.6, 6.2, 7.0, 7.4, 7.0, 6.0, 4.5),
    ]
)
P2P_CAP = 60_000.0
CASH_CAP = 15_000.0
CAFE_COMPUTERS = 200


@dataclass
class Intents:
    """Column arrays, one row per intent."""

    t: IntArray
    channel: IntArray
    payer: IntArray
    payee: IntArray
    amount: FloatArray
    device: IntArray
    subnet: IntArray
    lat: FloatArray
    lon: FloatArray
    auth: IntArray
    session: IntArray
    failed: IntArray

    def take(self, index: IntArray) -> Intents:
        return Intents(*(getattr(self, f.name)[index] for f in fields(self)))


def round_to(amount: FloatArray, step: float) -> FloatArray:
    return np.maximum(np.round(amount / step), 1.0) * step


class LegitGenerator:
    def __init__(self, cfg: SimulatorConfig, pop: Population, rng: np.random.Generator) -> None:
        self.cfg = cfg
        self.pop = pop
        self.rng = rng
        self.parts: list[tuple[IntArray, IntArray, IntArray, IntArray, FloatArray]] = []
        n = pop.n_accounts
        self.trip_from = np.full(n, cfg.horizon_ms + 1, dtype=np.int64)
        trips = np.flatnonzero(rng.random(n) < cfg.legit.trip_share)
        self.trip_from[trips] = (rng.random(len(trips)) * cfg.horizon_ms).astype(np.int64)
        self.trip_len = (rng.integers(2, 11, n) * DAY_MS).astype(np.int64)
        self.trip_city = rng.integers(0, len(CITIES), n)
        self.prefers_biometric = rng.random(n) < 0.55

    # --- time -----------------------------------------------------------------------------
    def _day_weights(self) -> FloatArray:
        """Friday is slower; the days after common paydays are busier."""
        dates = np.datetime64(self.cfg.start_date) + np.arange(self.cfg.days)
        weekday = (dates.astype("datetime64[D]").astype(np.int64) + 3) % 7  # Monday = 0
        dom = (dates - dates.astype("datetime64[M]")).astype(np.int64) + 1
        w = np.where(weekday == 4, 0.85, 1.0) * np.where((dom >= 26) | (dom <= 5), 1.2, 1.0)
        return np.asarray(w / w.sum(), dtype=np.float64)

    def times(self, n: int) -> IntArray:
        day = self.rng.choice(self.cfg.days, n, p=self._day_weights())
        return np.asarray(day * DAY_MS + self.time_of_day(n), dtype=np.int64)

    def time_of_day(self, n: int) -> IntArray:
        hour = self.rng.choice(24, n, p=HOUR_WEIGHTS / HOUR_WEIGHTS.sum())
        return np.asarray(hour * HOUR_MS + self.rng.integers(0, HOUR_MS, n), dtype=np.int64)

    def add(
        self, t: IntArray, channel: int, payer: IntArray, payee: IntArray, amount: FloatArray
    ) -> None:
        self.parts.append((t, np.full(len(t), channel, dtype=np.int64), payer, payee, amount))

    # --- behaviours -----------------------------------------------------------------------
    def generate(self) -> Intents:
        has_rent = self.rng.random(self.pop.n_accounts) < self.cfg.legit.rent_share
        self._income()
        self._regular_spending(has_rent)
        self._rent(has_rent)
        self._large_transfers()
        self._sellers()
        self._gamers()
        self._savings_groups()
        return self._finish()

    def _agent_near(self, city: IntArray) -> IntArray:
        out = np.empty(len(city), dtype=np.int64)
        for c, agents in enumerate(self.pop.agents_by_city):
            mask = city == c
            out[mask] = self.rng.choice(agents, int(mask.sum()))
        return out + self.pop.n_accounts

    def _income(self) -> None:
        pop, rng, days = self.pop, self.rng, self.cfg.days
        start = np.datetime64(self.cfg.start_date)
        dates = start + np.arange(days)
        dom = (dates - dates.astype("datetime64[M]")).astype(np.int64) + 1
        payday = rng.choice([1, 25, 26, 27, 28], pop.n_accounts)
        for d in range(days):
            who = np.flatnonzero(pop.salaried & (payday == dom[d]))
            t = d * DAY_MS + rng.integers(7 * HOUR_MS, 11 * HOUR_MS, len(who))
            self.add(t, SALARY, who, who, np.round(pop.income[who], 2))
        # Everyone else funds the wallet with cash, about four times a month.
        cash = np.flatnonzero(~pop.salaried)
        payer = np.repeat(cash, rng.poisson(4 * days / 30, len(cash)))
        amount = pop.income[payer] / 4 * rng.lognormal(-0.08, 0.4, len(payer))
        self.add(
            self.times(len(payer)),
            CASH_IN,
            payer,
            self._agent_near(pop.city[payer]),
            round_to(amount, 50),
        )

    def _regular_spending(self, has_rent: np.ndarray) -> None:
        pop, rng, lg = self.pop, self.rng, self.cfg.legit
        counts = rng.poisson(pop.rate * self.cfg.days)
        payer = np.repeat(np.arange(pop.n_accounts, dtype=np.int64), counts)
        t = self.times(len(payer))
        channel = rng.choice([POS, ECOM, P2P, CASH_OUT], len(payer), p=[0.42, 0.20, 0.28, 0.10])
        # Scale amounts so that an account spends roughly its income.
        budget = pop.income * np.where(has_rent, 0.55, 0.80)
        budget = np.where(pop.is_seller, budget / lg.seller_turnover, budget)
        base = (budget / (30 * pop.rate * 1.5))[payer]
        amount = base * rng.lognormal(-0.32, 0.8, len(payer))

        card = np.flatnonzero((channel == POS) | (channel == ECOM))
        online = channel[card] == ECOM
        merchant = pop.favourites[payer[card], rng.integers(0, N_FAVOURITES, len(card))]
        explore = rng.random(len(card)) < 0.25
        merchant[explore] = rng.integers(0, self.cfg.population.merchants, int(explore.sum()))
        wrong = online & ~pop.merchant_online[merchant]
        merchant[wrong] = rng.choice(pop.online_merchants, int(wrong.sum()))
        card_amount = np.round(amount[card] * pop.merchant_mult[merchant], 2)
        for code in (POS, ECOM):
            sel = channel[card] == code
            rows = card[sel]
            payee = merchant[sel] + pop.n_accounts
            self.add(t[rows], code, payer[rows], payee, card_amount[sel])
            if code == ECOM:
                self._repeat_purchases(t[rows], payer[rows], payee, card_amount[sel])

        out = np.flatnonzero(channel == CASH_OUT)
        cash = np.minimum(round_to(amount[out] * 3, 50), CASH_CAP)
        self.add(t[out], CASH_OUT, payer[out], self._agent_near(pop.city[payer[out]]), cash)

        p2p = np.flatnonzero(channel == P2P)
        # A few contacts get most transfers.
        slot = np.minimum(rng.geometric(0.3, len(p2p)) - 1, N_CONTACTS - 1)
        payee = pop.contacts[payer[p2p], slot]
        p2p_amount = amount[p2p] * 1.8
        rounded = rng.random(len(p2p)) < 0.7
        p2p_amount[rounded] = round_to(p2p_amount[rounded], 50)
        stranger = np.flatnonzero(rng.random(len(p2p)) < lg.stranger_p2p_share)
        sellers = np.flatnonzero(pop.is_seller)
        to_seller = rng.random(len(stranger)) < 0.6
        payee[stranger] = np.where(
            to_seller,
            rng.choice(sellers, len(stranger)),
            rng.integers(0, pop.n_accounts, len(stranger)),
        )
        big = stranger[rng.random(len(stranger)) < lg.big_stranger_share]
        p2p_amount[big] = -rng.uniform(0.25, 0.85, len(big))
        ok = payee != payer[p2p]
        self.add(t[p2p][ok], P2P, payer[p2p][ok], payee[ok], np.minimum(p2p_amount, P2P_CAP)[ok])

    def _repeat_purchases(
        self, t: IntArray, payer: IntArray, payee: IntArray, amount: FloatArray
    ) -> None:
        """Split baskets, forgotten items and extra top-ups, minutes after a purchase."""
        rng = self.rng
        first = np.flatnonzero(rng.random(len(t)) < self.cfg.legit.repeat_purchase_share)
        when = t[first]
        for _ in range(3):
            when = when + (3 * MIN_MS * rng.lognormal(0, 1.0, len(first))).astype(np.int64)
            value = np.round(amount[first] * rng.uniform(0.2, 1.2, len(first)), 2)
            self.add(when, ECOM, payer[first], payee[first], value)
            again = rng.random(len(first)) < 0.5
            first, when = first[again], when[again]

    def _rent(self, has_rent: np.ndarray) -> None:
        pop, rng = self.pop, self.rng
        who = np.flatnonzero(has_rent)
        rent = round_to(pop.income[who] * rng.uniform(0.18, 0.33, len(who)), 100)
        landlord = pop.contacts[who, N_CONTACTS - 1]
        day = rng.integers(0, 6, len(who))
        for month_start in range(0, self.cfg.days, 30):
            t = (month_start + day) * DAY_MS + self.time_of_day(len(who))
            self.add(t, P2P, who, landlord, np.minimum(rent, P2P_CAP))

    def _large_transfers(self) -> None:
        """Ordinary people also move large sums, sometimes to someone they never paid before."""
        pop, rng = self.pop, self.rng
        mean = self.cfg.legit.large_transfers_per_month * self.cfg.days / 30
        payer = np.repeat(np.arange(pop.n_accounts), rng.poisson(mean, pop.n_accounts))
        t = self.times(len(payer))
        share = round_to(pop.income[payer] * rng.uniform(0.1, 0.9, len(payer)), 50)
        cash = rng.random(len(payer)) < 0.3
        self.add(
            t[cash],
            CASH_OUT,
            payer[cash],
            self._agent_near(pop.city[payer[cash]]),
            np.minimum(share[cash], CASH_CAP),
        )
        t, payer, share = t[~cash], payer[~cash], share[~cash]
        payee = pop.contacts[payer, rng.integers(0, N_CONTACTS, len(payer))]
        first_time = rng.random(len(payer)) < 0.3
        payee[first_time] = rng.integers(0, pop.n_accounts, int(first_time.sum()))
        ok = payee != payer
        self.add(t[ok], P2P, payer[ok], payee[ok], share[ok])
        # Some receivers pass the money on: paying a supplier, a relative, or taking it as cash.
        ok &= rng.random(len(payer)) < self.cfg.legit.forward_share
        sender, amount = payee[ok], round_to(share[ok] * rng.uniform(0.5, 1.0, int(ok.sum())), 50)
        when = t[ok] + (40 * MIN_MS * rng.lognormal(0, 1.2, len(sender))).astype(np.int64)
        cash = rng.random(len(sender)) < 0.4
        self.add(
            when[cash],
            CASH_OUT,
            sender[cash],
            self._agent_near(pop.city[sender[cash]]),
            np.minimum(amount[cash], CASH_CAP),
        )
        sender, amount, when = sender[~cash], amount[~cash], when[~cash]
        to = pop.contacts[sender, rng.integers(0, N_CONTACTS, len(sender))]
        self.add(when, P2P, sender, to, amount)

    def _sellers(self) -> None:
        """Small traders. Strangers pay them, and they pay suppliers and couriers within minutes.

        Without looking at who else is involved, this is what a mule account does.
        """
        pop, rng, lg, days = self.pop, self.rng, self.cfg.legit, self.cfg.days
        sellers = np.flatnonzero(pop.is_seller)
        n = len(sellers)
        payer = np.repeat(sellers, rng.poisson(days / 7, n))
        self.add(
            self.times(len(payer)),
            CASH_OUT,
            payer,
            self._agent_near(pop.city[payer]),
            -rng.uniform(0.3, 0.8, len(payer)),
        )

        suppliers = sellers[rng.integers(0, n, (n, 5))]

        def pay_suppliers(t: IntArray, who: IntArray, amount: FloatArray) -> None:
            slot = np.minimum(rng.geometric(0.4, len(who)) - 1, 4)
            payee = suppliers[who, slot]
            unfamiliar = rng.random(len(who)) < 0.2
            payee[unfamiliar] = rng.choice(sellers, int(unfamiliar.sum()))
            ok = payee != sellers[who]
            self.add(t[ok], P2P, sellers[who][ok], payee[ok], np.minimum(amount[ok], P2P_CAP))

        # Orders: some regular customers, mostly people who found the shop online.
        shop = np.repeat(
            np.arange(n), rng.poisson(lg.orders_per_day * days * rng.lognormal(-0.32, 0.8, n))
        )
        regulars = rng.integers(0, pop.n_accounts, (n, 30))
        customer = regulars[shop, rng.integers(0, 30, len(shop))]
        fresh = rng.random(len(shop)) < 0.6
        customer[fresh] = rng.integers(0, pop.n_accounts, int(fresh.sum()))
        t = self.times(len(shop))
        price = round_to(lg.order_median * rng.lognormal(0, 1.0, len(shop)), 10)
        ok = (customer != sellers[shop]) & (price < 0.6 * pop.income[customer])
        t, shop, customer, price = t[ok], shop[ok], customer[ok], price[ok]
        self.add(t, P2P, customer, sellers[shop], price)

        at_once = rng.random(len(shop)) < lg.fulfil_share
        t, shop = t[at_once], shop[at_once]
        when = t + MIN_MS + (15 * MIN_MS * rng.lognormal(0, 1.0, len(t))).astype(np.int64)
        cost = round_to(price[at_once] * rng.uniform(0.65, 0.98, len(t)), 10)
        cash = rng.random(len(t)) < 0.3
        pay_suppliers(when[~cash], shop[~cash], cost[~cash])
        payer = sellers[shop[cash]]
        notes = np.minimum(round_to(cost[cash], 50), CASH_CAP)
        self.add(when[cash], CASH_OUT, payer, self._agent_near(pop.city[payer]), notes)

        # Restocking: several large payments in one sitting.
        trip = np.repeat(np.arange(n), rng.poisson(lg.restocks_per_month * days / 30, n))
        size = rng.integers(2, 5, len(trip))
        when = np.repeat(self.times(len(trip)), size)
        when = when + (rng.exponential(12 * MIN_MS, len(when))).astype(np.int64)
        pay_suppliers(when, np.repeat(trip, size), -rng.uniform(0.2, 0.6, len(when)))

    def _gamers(self) -> None:
        """Bursts of small digital purchases, which resemble card testing."""
        pop, rng = self.pop, self.rng
        gamers = np.flatnonzero(pop.is_gamer)
        sessions = np.repeat(gamers, rng.poisson(self.cfg.days / 6, len(gamers)))
        start = self.times(len(sessions))
        size = rng.integers(3, 10, len(sessions))
        digital = np.flatnonzero(np.array([m == "5816" for m in pop.merchant_mcc]))
        shop = rng.choice(digital, len(sessions))
        payer = np.repeat(sessions, size)
        first = np.repeat(np.cumsum(size) - size, size)
        step = np.arange(len(payer)) - first
        t = np.repeat(start, size) + step * rng.integers(20_000, 150_000, len(payer))
        prices = np.array([10.0, 15.0, 25.0, 30.0, 50.0, 100.0])
        amount = rng.choice(prices, len(payer))
        self.add(t, ECOM, payer, np.repeat(shop, size) + pop.n_accounts, amount)

    def _savings_groups(self) -> None:
        """Gam'eya: members pay an organiser within a day, who forwards the pot hours later."""
        pop, rng = self.pop, self.rng
        for _ in range(self.cfg.legit.savings_groups):
            organiser = int(rng.integers(pop.n_accounts))
            size = int(rng.integers(6, 12))
            members = np.unique(pop.contacts[organiser])[:size]
            quota = float(rng.choice([500, 1000, 1500, 2000]))
            quota = max(200.0, min(quota, round(0.12 * float(pop.income[members].min()), -2)))
            first = int(rng.integers(0, 28))
            for k, day in enumerate(range(first, self.cfg.days, 30)):
                t = day * DAY_MS + self.time_of_day(len(members))
                self.add(
                    t,
                    P2P,
                    members,
                    np.full(len(members), organiser),
                    np.full(len(members), quota),
                )
                payout = np.array([int(t.max()) + int(rng.uniform(0.3, 10) * HOUR_MS)])
                pot = np.array([quota * len(members)])
                winner = members[[k % len(members)]]
                self.add(payout, P2P, np.array([organiser]), winner, np.minimum(pot, P2P_CAP))

    def _other_devices(
        self,
        t: IntArray,
        channel: IntArray,
        payer: IntArray,
        payee: IntArray,
        device: IntArray,
    ) -> None:
        """Laptops, cleared browsers and kiosk phones: harmless devices that look unfamiliar."""
        pop, rng, lg = self.pop, self.rng, self.cfg.legit
        # One draw per person and three-hour block, so a browsing session keeps its device.
        block = payer * (self.cfg.days * 8) + t // (3 * HOUR_MS)
        _, session = np.unique(block, return_inverse=True)
        draw = rng.random(int(session.max()) + 1)[session]
        online = channel == ECOM
        browser = np.array(pop.add_devices(pop.n_accounts), dtype=np.int64)
        second = online & (draw < lg.other_browser_share)
        device[second] = browser[payer[second]]
        fresh = online & (draw > 1 - lg.fresh_browser_share)
        _, new_id = np.unique(session[fresh], return_inverse=True)
        fresh_ids = np.array(pop.add_devices(int(new_id.max()) + 1), dtype=np.int64)
        device[fresh] = fresh_ids[new_id]
        cafe_pc = np.array(pop.add_devices(CAFE_COMPUTERS), dtype=np.int64)
        seat = rng.integers(0, CAFE_COMPUTERS, int(session.max()) + 1)[session]
        in_cafe = rng.random(int(session.max()) + 1)[session] < lg.cafe_share
        in_cafe &= online & pop.is_gamer[payer]
        device[in_cafe] = cafe_pc[seat[in_cafe]]
        agent_phone = np.array(pop.add_devices(len(pop.merchant_mcc)), dtype=np.int64)
        cash = (channel == CASH_IN) | (channel == CASH_OUT)
        kiosk = cash & (rng.random(len(device)) < lg.kiosk_share)
        device[kiosk] = agent_phone[payee[kiosk] - pop.n_accounts]

    # --- context --------------------------------------------------------------------------
    def _finish(self) -> Intents:
        pop, rng = self.pop, self.rng
        t: IntArray = np.concatenate([part[0] for part in self.parts])
        channel: IntArray = np.concatenate([part[1] for part in self.parts])
        payer: IntArray = np.concatenate([part[2] for part in self.parts])
        payee: IntArray = np.concatenate([part[3] for part in self.parts])
        amount: FloatArray = np.concatenate([part[4] for part in self.parts])
        # Both sides must exist. Merchants opened before the simulation starts.
        opened = np.concatenate([pop.created, pop.merchant_created])
        exists = (t > opened[payer]) & (t > opened[payee])
        keep = np.flatnonzero((t >= 0) & (t < self.cfg.horizon_ms) & exists)
        t, channel, payer = t[keep], channel[keep], payer[keep]
        payee, amount = payee[keep], amount[keep]
        n = len(t)

        upgraded = t >= pop.new_device_from[payer]
        device = np.where(upgraded, pop.new_device[payer], pop.device[payer])
        self._other_devices(t, channel, payer, payee, device)
        recently_upgraded = upgraded & (t < pop.new_device_from[payer] + 2 * DAY_MS)

        away = (t >= self.trip_from[payer]) & (t < (self.trip_from + self.trip_len)[payer])
        city = np.where(away, self.trip_city[payer], pop.city[payer])
        lat = np.where(away, CITY_LAT[city], pop.lat[payer])
        lon = np.where(away, CITY_LON[city], pop.lon[payer])
        mobile = (rng.random(n) < 0.45) | away
        ip_lat, ip_lon = locate_ip(rng, city, mobile, lat, lon)
        in_store = channel == POS  # the terminal's own location, anywhere around town
        lat = np.where(in_store, lat + rng.normal(0, 0.07, n), ip_lat)
        lon = np.where(in_store, lon + rng.normal(0, 0.07, n), ip_lon)
        subnet = np.where(
            mobile,
            HOME_SUBNETS + rng.integers(0, MOBILE_SUBNETS, n),
            pop.home_subnet[payer],
        )
        auth = np.where(
            self.prefers_biometric[payer], BIOMETRIC, np.where(rng.random(n) < 0.8, PIN, OTP)
        )
        auth = np.where(recently_upgraded & (rng.random(n) < 0.6), OTP, auth)
        online = rng.choice([OTP, CVV, NO_AUTH], n, p=[0.45, 0.47, 0.08])
        auth = np.where(channel == ECOM, online, auth)
        auth = np.where(channel == POS, np.where(rng.random(n) < 0.7, PIN, NO_AUTH), auth)
        # Saved cards make online checkouts short.
        typical = np.where(channel == ECOM, 40.0, 95.0)
        session = np.clip(typical * rng.lognormal(0, 0.9, n), 3, 3600).astype(np.int64)
        failed = rng.poisson(np.where(recently_upgraded, 0.6, 0.08))

        # Physical card payments carry no app session, device or IP address.
        pos = channel == POS
        device[pos] = -1
        subnet[pos] = -1
        session[pos] = 0
        failed[pos] = 0

        intents = Intents(
            t, channel, payer, payee, amount, device, subnet, lat, lon, auth, session, failed
        )
        return intents.take(np.argsort(t, kind="stable"))
