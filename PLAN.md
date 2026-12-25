# Real-Time Instant-Payment & Mobile-Wallet Fraud Detection — Implementation Plan

> Review changes are listed in **§0** and applied in place below. Where §0 and the body disagree, §0 wins.

---

## 0. Review Notes (read first)

1. **No made-up numbers.** Every metric in §7 is a `TBD` placeholder until a real run produces it.
   Acceptance criteria that promised a specific *model gain* (e.g. "GNN +15 pp") are now *measurement
   tasks*: report the gain, whatever it is. Interviewers ask "how did you get this number?".
2. **Simulator circularity guard.** Because we design the data, we could tune it until the GNN wins.
   To prevent that: freeze `simulator v1` (config + code tag) **before** training any graph model, and
   never change it to improve a result. Any later change is `v2` and every model is re-run on it.
3. **External validity.** Add Phase 2b: re-run the tabular pipeline on **IEEE-CIS Fraud Detection**
   (real e-commerce data) and the graph layer on the **Elliptic** Bitcoin dataset. Synthetic results
   alone are weak evidence; this shows the methods hold on real data.
4. **Label-maturity gap, also at first training.** Do not label recent, still-unreported frauds as `0`
   (that is label noise). Train on events up to `T_train − 7 days` with labels as known at `T_train`;
   the same applies to the calibration window (labels as known at Day 59 → calibrate on events ≤ Day 52).
5. **Feature parity is exact.** No HyperLogLog and no RedisBloom (needs Redis Stack, not plain Redis).
   Use exact Sets / Sorted Sets in both backends, so `InMemoryBackend == RedisBackend` can hold.
6. **One graph refresh cadence.** Online graph/GNN features refresh on the **same cadence** used offline
   (default 1 min for both). A 10 s online refresh vs. 15 min offline snapshots is train/serve skew.
   The HITL instant update stays, as an explicit rule-layer flag outside the model.
7. **Thin slice first.** End of Phase 1 must include a minimal end-to-end path (simulator → features →
   LightGBM → FastAPI `/score`, no Kafka yet), so there is always something runnable.
8. **Realistic targets.** Simulator speed is not an acceptance criterion; the requirement is
   *bit-identical output for the same seed*. Latency is checked locally with Locust, not gated in CI
   (shared CI runners are noisy). CI only checks correctness.
9. **Currency.** Work in EGP throughout (the Egyptian instant-payment setting); cost constants live in
   `configs/decision_policy.yaml` and are documented as assumptions.
10. **PCA/encoders fitted on train only.** The GNN embedding PCA and any encoders are fitted on the
    training window and frozen into the model artifact.
11. **GPU for training, CPU for serving.** The dev laptop has an NVIDIA RTX 4050 Laptop GPU (6 GB VRAM),
    visible inside WSL2. GraphSAGE training and hyperparameter sweeps use it when present
    (`device = "cuda" if torch.cuda.is_available() else "cpu"`); training runs in the `uv` venv on WSL2
    directly, not in Docker, so no `nvidia-container-toolkit` is needed. Serving, the stream workers and
    every Docker image stay CPU-only (single-row scoring is faster on CPU than with a GPU transfer).
    The project must still run end to end on a CPU-only machine and in CI. GPU kernels are not always
    deterministic: seed everything, enable `torch.use_deterministic_algorithms(True, warn_only=True)`,
    and record the device in each run's metadata.
12. **Decisions made while building Phase 1.**
    - `transaction_id` is a 64-bit integer, not a UUID: smaller files and reproducible ids.
    - Polars replaces DuckDB as the offline engine. It covers the same work, including as-of joins.
    - Windows: train on days 15-42 (labels known on day 49), early stopping on 43-46 and calibration
      on 47-52 (labels known on day 59). Days 50-52 alone held too few frauds to calibrate.
    - The simulated period is Nov 2025 - Jan 2026, so Ramadan does not disturb the stationary test.
    - Two rounds of realism fixes happened before `simulator v1` was frozen, both after seeing model
      results. Round 1: a PR-AUC of 0.99 exposed artefacts (exact GeoIP, no harmless new devices,
      overused mule accounts). Round 2: 0.95 exposed honest users who were too quiet, so a mule stood
      out by its own volume alone. Both rounds made the problem harder.
13. **Realism criteria for freezing `simulator v1`.** Written before the round 2 changes and before any
    model saw the new data. They count honest look-alikes on days 15-74 and never use a model score.
    The limits are judgement calls, not measured statistics. If one fails, the simulator changes, not
    the limit. Once all pass, v1 is frozen whatever the models then score. `make realism` checks them.

    | Criterion | Limit |
    | :--- | ---: |
    | Days on which an account sends 20,000+ EGP in 2+ payments, one to a new payee: honest per mule | ≥ 10 |
    | Payments passing on 70%+ of 500+ EGP received in the last 30 min: honest per mule hop | ≥ 5 |
    | Days on which an account receives 5,000+ EGP from 3+ senders: honest per mule | ≥ 10 |
    | Payments of 1,000+ EGP from accounts younger than 90 days: honest per mule hop | ≥ 5 |
    | Online purchase bursts on a device new to the payer: honest per card-testing payment | ≥ 2 |
    | AUC of account age, and of KYC tier, for telling mules from other active senders | ≤ 0.70 |
    | AUC of the strongest single feature, for every fraud type | ≤ 0.95 |
    | Payments from or to accounts that are not open yet (a bug in earlier drafts) | 0 |
    | Payments (millions); fraud share; median balance growth from month 1 to 3 | 1.5-2.5; 0.3-1%; ≤ 1.5x |

    One later correction: a test found 279 frauds whose victim's account was not open yet. That was
    fixed after a first model run, because the data was wrong, and everything was regenerated.

    The criteria hold for the released data (seed 42). On four other seeds everything passed except
    account age, which was slightly over its 0.70 limit on two of them (0.72 and 0.71).

    No signal is added for the graph's benefit. If the graph does not help, that is the result.
14. **Main alert budget: 100 a day.** At 250, about twice the daily number of frauds, almost any decent
    model reaches the ceiling. The 250 column stays in the budget curve.
15. **Compare models over several seeds.** Between seeds 42, 1, 2, 3 and 4 the LightGBM baseline's recall
    at 100 alerts moved by about 5 points (standard deviation) before the drift and 4 after it. A single
    seed cannot show a small gain, so Phase 2 reports the paired difference between models over five.
16. **Phase 2 protocol, written before any graph model was trained.**
    - *Development* uses seeds 101 and 102 only, and only days 53-59: after every training and
      calibration window, before the test. Design choices never use the drift period.
    - *The comparison* runs once on seeds 42, 1, 2, 3 and 4. Any rerun after seeing it is disclosed.
    - *Primary measure:* recall at 100 alerts a day, Model 3 minus Model 1, for days 60-74 and days
      75-90 separately, as a paired mean over seeds with a 95% t-interval. Secondary: PR-AUC and recall
      by fraud type.
    - *Same recipe:* every LightGBM model has the same hyperparameters, windows and label cut-offs.
    - *Extra control, Model 1b:* tabular features plus plain counts of earlier fraud reports on the
      payer, payee, device and subnet. It shows how much of a gain needs a graph at all and how much a
      simple list of reported accounts would give.
    - *Stacking without leakage:* GraphSAGE scores on LightGBM's training days come from networks that
      did not train on those days (cross-fitting over four one-week blocks).
17. **Phase 2 choices, fixed on seeds 101 and 102 before the comparison was run.** Where this item
    disagrees with later sections, this item wins.
    - *GraphSAGE in plain PyTorch, not PyG.* Each payment samples a fixed number of recent links around
      its payer, payee and device, two steps out. Fixed shapes keep runs repeatable and make CPU and GPU
      agree, and there is one dependency less.
    - *Scores instead of embeddings.* LightGBM gets three GraphSAGE logits (payment, payer, payee), not
      16-number embeddings: the cross-fitting networks each learn their own axes, so embeddings from
      different networks cannot be mixed in one column.
    - *Refresh rates.* Link counts and GraphSAGE see the graph as of the last full minute. PageRank and
      distance to a reported account are refreshed hourly, not every minute.
    - *No Leiden communities.* Not tried. PageRank, distance and the share of reported neighbours already
      carry how close an account is to reported fraud.
    - *Size of the network.* Tried on days 53-59: one step instead of two (hybrid PR-AUC 0.949 against
      0.961) and 24 epochs instead of 12 (0.962 against 0.961). Kept two steps and 12 epochs.
    - *What to expect.* With two development seeds no difference at 100 alerts was clear: Model 3 minus
      Model 1 was +3.2 points, and Model 1 was already within 6 points of a perfect ranking.
18. **Phase 2 result** (`reports/phase2_graph.md`; the models were trained once, as item 16
    requires; scoring was repeated only to add the savings interval, with identical numbers).
    - *Primary measure:* Model 3 minus Model 1 is +2.9 points of recall [1.0, 4.8] for days 60-74 and
      +12.6 [10.2, 15.0] for days 75-90. Plain report counts (Model 1b) explain none of it.
    - *GraphSAGE itself* adds nothing clear before the drift (+0.3 [-0.8, 1.3]) and +5.7 [2.6, 8.9] after.
    - *Against it:* after the drift Model 3 saves 22,638 EGP a day less than Model 2 [12,313, 32,963],
      because it spends alerts on mule transfers instead of scam payments. This comparison was added
      after the results were seen, so it is a lead to test and not a confirmed finding.
    - *Consequence:* Phase 4 must rank alerts by expected loss and compare Models 2 and 3 on that, on
      development seeds first. Until then neither is declared the model to serve.
19. **Phase 2b protocol, written before either dataset was downloaded.** Where it disagrees with later
    sections, this item wins. The question: do the Phase 2 findings survive on data we did not design? A
    small, zero or negative gain is reported as it is.
    - *Elliptic has a published leak.* On 9 December 2026 its authors warned that columns f23-f94 (address
      history) and f131-f166 (transactions that later spend the outputs) contain information from after
      the transaction. We use f2-f22 only, and compute neighbour information ourselves from parents,
      the transactions whose outputs are being spent. f95-f130 (the dataset's own parent aggregates) are
      left out too: the notice does not say what they are built from. A model on all columns is reported
      once, marked as leaking, to show how much the leak is worth.
    - *Elliptic split:* fit on time steps 1-29, stop early and make all choices on 30-34, test once on
      35-42 and 43-49. A large dark market closed at step 43, which gives a natural change of tactics.
    - *Elliptic models:* E1 LightGBM on f2-f22; E2 adds ancestor counts and aggregates; E3 adds GraphSAGE
      over ancestors, with cross-fitted scores as in item 16. No feature uses labels of the same step.
      Transactions without a label can be neighbours but are not scored.
    - *IEEE-CIS split:* only the labelled file, by day: fit on days 1-90, stop early on 91-105, calibrate on
      106-120, choices on 121-135, test once on 136-182, each with a 7-day gap for labels where the
      next step uses them. The dataset has no report times, so this delay is our assumption.
    - *IEEE-CIS models:* I1 transaction fields and causal history of the card; I1b adds earlier reported
      frauds on the same card, device, e-mail domain and address; I2 adds features of the graph linking
      cards through shared devices and addresses. Vesta's own V columns are left out of these, because
      their construction is not documented; one model with them is reported for reference.
    - *Primary measure:* PR-AUC, E3 minus E1 and I2 minus I1, with a 95% interval from resampling whole time
      steps or days. Secondary: recall at a fixed number of alerts per step or day, and calibration.
      Each model is averaged over five training seeds. Elliptic has only 15 test steps, so its
      intervals will be wide.
    - *Licences:* Elliptic is CC BY-NC-ND 4.0; IEEE-CIS may be used for non-commercial purposes and not
      redistributed. Neither dataset, nor anything derived row by row from them, enters the repository.
20. **Phase 2b choices, fixed on the development periods before the test periods were scored.**
    - *IEEE-CIS labels follow a rule.* The organisers state that payments after a reported one are labelled
      fraud too when they share its account, e-mail or billing address. A model that knows the report
      therefore partly reads the rule: on days 121-135, 56% of payments on already reported cards are
      labelled fraud against 2.4% of the others. Report history gained +0.196 PR-AUC there on all
      payments and only +0.019 on cards without a known report. So I2 minus I1, the primary measure of
      item 19, would credit the graph with the rule. It is still reported, but the graph is judged on
      I2 minus I1b, and every result is repeated for cards without a known report.
    - *Shared devices added nothing* on those days (-0.000 PR-AUC). Links through address and e-mail together
      made it slightly worse and were dropped. 73% of the payments have no device data at all.
    - *A card* is its six card fields, billing region and the day its history starts (payment day minus D1),
      because the data has no card number.
    - *Elliptic control:* a network that sees no links was added, to separate the effect of the graph from
      that of a second model. Two layers and 200 epochs were kept; 1 or 4 layers, 400 epochs and more
      dropout were not clearly better.
    - *Training luck is large on Elliptic:* E3 ranged from 0.744 to 0.861 PR-AUC over five training seeds, so
      intervals resample the training seeds as well as the time periods.
21. **Phase 2b result: the graph gain of Phase 2 was not confirmed** (`reports/phase2b_elliptic.md`,
    `reports/phase2b_ieee.md`; test periods scored once).
    - *Elliptic, primary measure:* E3 minus E1 is -0.068 PR-AUC [-0.192, +0.010] for steps 35-42 and +0.013
      [+0.006, +0.026] for steps 43-49. The later gain is not due to links: the control without them is as
      good (E3 minus control -0.004 [-0.012, +0.001]). On development steps E3 had looked better by 0.094.
    - *IEEE-CIS, primary measure:* I2 minus I1 is +0.203 [+0.185, +0.222], but that is report history and the
      labelling rule of item 20. The graph's own part, I2 minus I1b, is -0.001 [-0.006, +0.003].
    - *The published Elliptic leak* is worth +0.168 PR-AUC [+0.101, +0.249] for steps 35-42.
    - *Limits:* neither dataset combines account-to-account transfers with dated reports, so neither tests
      the mule-chain features directly. No design was changed after seeing these numbers.
    - *Consequence:* the tabular model stays the default for serving. A graph model must earn its place in
      Phase 4, and no text about this project may state the simulator gain without this result beside it.
22. **Phase 3 design, tabular model only.** Written before building it. Where it disagrees with later
    sections, this item wins. The live graph worker waits until a graph model earns its place (item 21).
    - *State:* one Lua script in Redis reads everything known before the payment and then records it, in
      one atomic step. Windows, sums in piastres and distinct counts are exact.
    - *Retries:* the script remembers the state each transaction saw. The same request again gets the same
      answer and is not counted twice; the same id with other content is refused (409).
    - *A lost Redis must not look like quiet customers.* An empty Redis has no "ready" mark, and the
      API then answers 503 instead of scoring everybody as brand new.
    - *Late payments* (up to 10 minutes) see the window that belongs to their own time.
    - *Two entrances, one service:* `POST /v1/score` for a caller that waits, and a worker that reads
      `events.payments`. Both use the same scoring code and publish to `events.decisions`. A sink writes
      decisions to PostgreSQL. Messages can arrive twice; ids make the result the same.
    - *Explanations* (TreeSHAP) are computed by the sink for REVIEW and BLOCK only, off the hot path.
    - *Moved to Phase 4:* `events.labels`, together with analyst feedback, which is its first user.
      `events.auth` is dropped: the payment already carries the failed-login count.
    - *Parity test:* 1,000 consecutive payments give the same features from Redis and from the in-memory
      backend (absolute difference at most 1e-6), in CI too, against a real Redis.
    - *Latency:* 500 requests a second for 60 seconds, three runs, after a separate warm-up. Payments are
      consecutive ones from development seed 101, with 30 days of state behind them. Requests leave on a
      fixed schedule and latency counts from the scheduled time, so a stalled server cannot hide its
      queue. (Locust waits for answers and would.) Targets: p50 < 10 ms, p95 < 25 ms, p99 < 50 ms, no
      errors. The worst of the three runs is the one that counts. Generator and server share a laptop.
23. **Phase 3 result** (`reports/phase3_latency.md`). All acceptance criteria of item 22 are met.
    - *Parity:* no difference in 5,000 payments x 42 features on seed 101, bit for bit.
    - *Latency:* worst run p50 1.1, p95 2.4, p99 4.0 ms; no errors in 90,000 requests. One request in some short
      trial runs had failed before: the server closed idle connections after 5 seconds, just as one was
      reused. The server now keeps them for 75 seconds, and the generator drops closed ones.
    - *Changed after testing:* `events.payments` has one partition instead of three. Keyed by payer, a
      backlog reached the features out of order and 3,141 of 20,000 scores differed from training by more
      than 1e-5, without any crash. A payment needs the history of payer and payee, so no key is enough.
      With one partition none differ, also when worker and sink are killed half way.
    - *Limits:* one active worker, about 1,000 payments a second. A script's cost grows with one
      account's payments in 24 hours (at most 79 here); a real billing hub would need sums per time bucket.
      Repeats are recognised for one hour. The API answers even if Redpanda is down; it keeps up to 20,000
      unpublished decisions per process, counts what it drops, and loses them if it is killed.
24. **Phase 4 protocol for the alert budget and the graph decision.** Written before any policy or model was
    scored this way. Where it disagrees with later sections, this item wins.
    - *Policy:* each payment gets the cheapest of APPROVE, REVIEW and BLOCK by expected cost. REVIEW also
      pays a price for using scarce analyst time. The value of a review is what it saves over the better
      of the other two, and a payment is reviewed when that value is above the price.
    - *Price:* recomputed every minute from the past only. It is the price at which the last 7 days, from the
      same time of day on, would have used what is left of today's 100 reviews. No review is chosen with
      knowledge of later payments, unlike the "best 100 of the day" of Phases 1 and 2.
    - *Money, primary measure:* net EGP saved a day, counting each stolen pound once. Stopping the victim's
      payment saves it. Stopping a mule transfer saves only stolen money that still flows through it, followed
      payment by payment through the theft. Analysts stop 92% of reviewed fraud, BLOCK stops all of it.
      Review cost and friction for honest customers are subtracted.
    - *Money, second measure:* the counting of Phase 2, where mule transfers save nothing. Phase 2 already
      showed that GraphSAGE finds more mule transfers, so the new counting may favour it. That is why the
      old one stays as a check.
    - *Development:* seeds 101 and 102, days 53-59. Only three things are chosen there, by the primary
      measure: ranking by probability or by review value; whether automatic BLOCK is allowed; and which
      graph model (2 or 3) is the candidate. The 7 days and the one minute are not tuned.
    - *Confirmation:* once, on five new worlds (seeds 11-15), days 60-90. The seeds of Phase 2 have been
      seen and are not used. Recipe and hyperparameters are those of Phase 2.
    - *Decision rule:* the candidate is served only if, against the tabular model under the same policy,
      (1) the 95% t-interval of the primary difference over the five worlds is above zero, (2) the mean
      gain is at least 5% of what the tabular model saves, since a live graph service has a cost of its own, and
      (3) the mean of the second measure is not lower. Otherwise the tabular model stays.
    - *Either way* the public data of item 21 did not confirm a graph gain, and that stays next to the result.
25. **Phase 4 choices, fixed on seeds 101 and 102 before the confirmation was run.** Net EGP a day by the
    primary measure, seed 101 / seed 102:

    | Model | Probability | Review value | Review value + BLOCK |
    | :--- | ---: | ---: | ---: |
    | M1 tabular | 147,684 / 144,877 | 150,593 / 196,612 | 161,348 / 219,389 |
    | M2 graph features | 144,637 / 148,671 | 153,567 / 204,167 | 165,233 / 225,193 |
    | M3 GraphSAGE | 146,258 / 135,682 | 145,974 / 194,867 | 167,201 / 219,888 |

    - *Policy:* rank by review value, with automatic BLOCK. Reviewing the best 100 of the day in hindsight
      would save only 0.4% more for M1, so the live price loses little.
    - *Candidate:* Model 2 (mean 195,213 against 193,544 for Model 3 and 190,368 for Model 1). Its lead over
      the tabular model is 2.5% here, below the 5% that the rule asks for.
    - *BLOCK is not free:* it declines about 16 honest payments a day with Model 1, out of some 23,000. Their cost
      is an assumption in `configs/decision_policy.yaml`.
26. **Phase 4 result: the policy is confirmed, the graph model is not served** (`reports/phase4_policy.md`;
    seeds 11-15, scored once).
    - *Policy:* review value with BLOCK saves 27,825 EGP a day more than ranking by probability
      [17,485, 38,164], or 24%. Ranking alone gives 15,050 [7,151, 22,949] and BLOCK 12,774 [9,877, 15,672].
    - *Graph, by the rule of item 24:* (1) the gain of Model 2 is +6,828 [1,850, 11,806], above zero;
      (2) it is 4.7% of what the tabular model saves, below 5%; (3) the second measure gains too, +10,311.
      Condition 2 fails, so the tabular model stays. The threshold was a judgement and the miss is small,
      but moving it now would make it no threshold at all.
    - *Not part of the rule:* Model 2 declines 6 honest payments a day against 16. Model 3 shows no certain
      gain, +1,988 [-5,617, 9,593].
    - *Consequence:* no live graph worker is built. Reopening the question needs a new protocol and new worlds.
      The dashboard may still draw the payment network for an analyst, which needs no model.
    - *Live:* `budget_controller.py` sets the price with the function of the backtest. If it stops, its price
      expires after two minutes and a fixed price is used, which does not enforce the budget.
      Latency measured again with the price in the path: worst p99 4.3 ms, no errors in 90,000 requests.

27. **Design of the feedback loop and the dashboard.** Written before building them. Where it disagrees with
    later sections, this item wins.
    - *One place of truth.* A verdict is saved in PostgreSQL before the analyst sees it accepted. A separate
      program (`stream/feedback.py`) then publishes it to `events.labels` and copies the freezes to Redis. If
      Redpanda or Redis is away, or Redis loses its data, it catches up from PostgreSQL. No verdict is lost.
    - *What a fraud verdict does at once.* The analyst freezes the payer, the payee account, the device, or
      none of them. The scoring script reads the freezes in the same atomic step as the history, and any
      payment that touches one is blocked. This replaces the graph step of Phase 4 below, since no graph
      model is served (item 26). The model's score itself does not change.
    - *The victim is not the suspect.* The suggestion depends on the type of fraud: whoever was tricked into paying, or whose account or card
      was stolen, is never suggested. Merchants and cash-out agents cannot be frozen here: one click
      would stop hundreds of honest customers.
    - *Mistakes can be undone.* Verdicts are only ever added. The newest one counts, and it lifts the freezes
      of the one it replaces. If two analysts decide the same case, the second is told, not overwritten.
    - *Labels for retraining keep their origin.* Analysts only see payments the model already doubted, so
      their labels are not a fair sample. Each one stays linked to the decision, score, review value and price
      that chose it. A payment blocked by a freeze gets no label: calling it fraud would let the system
      confirm its own guesses. `reported_at` follows the clock of the payments, so replays work too.
    - *Queue:* open reviews by review value, the measure that chose them, not by probability times amount as
      written below. Automatic blocks are listed too, because about 16 a day hit honest customers.
    - *Clearing an honest payment is the common case* (about 7 of 8 reviews), so it takes one key, and the next
      case opens by itself.
    - *Reasons* are stated as facts in words ("4 accounts used this device in 24 hours"), with their weight. The
      network shows payments up to two steps away within 24 hours, and does not follow shops or agents further.
    - *A separate service:* the scoring API does not depend on PostgreSQL, so the analyst API is its own program.
      The dashboard only talks to that API. Neither has a login; both listen on this computer only.
    - *Acceptance, with real services:* (1) in a mule chain, confirming one transfer blocks the next one within
      2 seconds; (2) after Redis loses its data, the freezes come back by themselves; (3) without freezes,
      scores and decisions are what they were; (4) the latency targets of item 22 still hold.
    - *Not claimed:* how much money the freezes save. That needs its own protocol and new worlds.
28. **Result of item 27.** All four acceptance criteria are met.
    - *Loop:* `tests/test_feedback.py` runs it on real Redis, Redpanda and PostgreSQL, also after the freezes
      are deleted from Redis and after a verdict is changed. In a trial on seed 42 (days 60 and 61), 14 frauds
      were confirmed and each freeze was live after at most 0.25 s (median 0.17 s).
    - *Latency with the freeze check in the path:* worst run p50 1.3, p95 2.5, p99 3.5 ms; no errors in 90,000 requests.
    - *Changed after the trial:* card testing suggested freezing the payer and the device. The payer is the
      victim there: one customer's own payments were declined the next day. Only the device is suggested now.
    - *Changed from the plan:* Graphviz, which Streamlit draws by itself, instead of PyVis. No scenario badge:
      the model does not know the type of fraud, and guessing one would steer the analyst.
    - *Limits:* no login and no roles. A freeze stays until its verdict is changed. A held payment is only
      marked; sending or returning the money would be the job of the payment system.

29. **Protocol for drift detection and retraining.** Written before any drift signal was computed and before
    any model was retrained. Where it disagrees with Phase 5 in the body, this item wins.
    - *Question:* how much of the money lost to the tactic change on day 75 does automatic retraining win
      back, if it may use only what was known on each evening?
    - *Clock:* everything is decided at the end of a day T with labels reported by then. A new model serves
      from the start of the next day, and past scores needed for the review price are recomputed with it.
      The first model is the one served today, live from day 60.
    - *Signals to compare:* (a) PSI of the day's scores and of the 15 features with the largest gain,
      against days 53-59, with the limits of the body (score above 0.20 on 3 days in a row, or 3 features
      above 0.25); (b) the same for scores in the top 1% only, because fraud is about 0.5% of payments and
      may not move the whole distribution; (c) the share of reported frauds that the live system had
      reviewed or blocked, over the payments of the last 3 or 7 days, alarm at a relative drop of more
      than 10, 20 or 30% on 1 or 2 evenings in a row. The reference for (c) is days 53-59 read at the
      same age, so that the label delay is equal on both sides.
      Chosen: no false alarm on days 60-74 of either development world, then the shortest delay after
      day 75, then the simplest.
    - *Training recipes to compare*, all with the settings and number of trees of the first model, from day
      15 on: (a) *matured*, payments older than 7 days only; (b) *buffer*, all payments but unreported ones
      younger than 48 hours are left out; (c) *early frauds*, as (a) plus every fraud already reported from
      the last 7 days; (d) *delay-corrected*, all payments, where a fraud reported after only a few days
      stands for the similar ones not reported yet (weight 1 / share of reports that arrive by that age,
      measured on older labels). Also with recent days weighted more. The calibration curve comes from
      three-fold cross-fitting over blocks of days.
    - *Champion against Challenger:* the Challenger is trained without the last h days (h = 3 or 5) and both
      models decide those days. Reported thefts count as saved when stopped, every unreported payment counts
      as honest, and mule transfers earn nothing. The Challenger wins if it saves more money and does not
      block more than twice as many payments. The recipe is then trained once more with all days and goes
      live. This does not wait for matured labels, as the body asks: both models are judged by the same
      incomplete labels, and seven days of waiting would be half of the test period. Alternative to
      compare: two days of shadow scoring instead of the held-back days.
    - *Repeats:* while the alarm is on, a new attempt every 1, 2 or 3 days.
    - *Development* on seeds 101 and 102, days 60-90, by net EGP a day on days 75-90 against the full
      truth. Up to now these seeds were only used up to day 59. Differences below 1% go to the simpler or
      safer option.
    - *Test:* ten new worlds, seeds 21-30, simulated only after the choices are written down, scored once.
      Any rerun is disclosed. Arms: the first model for ever; retraining on alarm; retraining every 7 days
      without looking at any signal, same recipe and same contest.
    - *Primary measure:* net EGP a day on days 75-90 (each pound once), retraining on alarm minus the first
      model, paired over worlds with a 95% t-interval. The days before the alarm count too. Secondary: days
      83-90, days 60-74, victims' money only, honest payments blocked, recall at 100 a day.
    - *Retraining is kept switched on if* (1) the interval of the primary gain is above zero, (2) the mean
      gain is at least 5% of what the first model saves on those days, (3) days 60-74 do not lose more than
      1% on average, and (4) victims' money alone does not fall. Otherwise the alarm only informs people.
    - *Also reported:* false alarms before day 75, days until the alarm, attempts, rejected Challengers, and
      alarm against weekly schedule. If the schedule does as well, that is said plainly.
    - *Live part, accepted when* a replay over day 75 raises the alarm by itself, a retrained model is
      promoted without a restart, no request fails during the switch, every decision names the model that
      made it, a rejected Challenger changes nothing, and the previous model can be put back.
    - *Limits known now:* one kind of drift, designed by us and also used to choose the settings. Labels do
      not depend on the decisions, although in reality a blocked payment is never proven to be fraud. The
      verdicts of analysts are not used as extra labels, so real reports would arrive sooner.

30. **Choices for drift and retraining, fixed on seeds 101 and 102 before seeds 21-30 were simulated.** Net
    EGP a day on days 75-90, mean of the two worlds; the first model saves 101,439.
    - *Alarm:* less than 70% of the usual share of reported frauds was stopped over the last 3 days, on one
      evening. It rang on day 77 in both worlds and never before day 75, but narrowly: the largest earlier
      drop was 29%.
    - *The signals of the body do not work here.* PSI of the scores never passed 0.03, before or after the
      drift. PSI of the features was above 0.25 from day 60 on, because customer histories get longer. In the
      top 1% of scores it jumped between 0.04 and 7 before the drift. They are shown to people at most.
    - *Recipe:* delay-corrected, 117,441. Leaving out the last 48 hours gave 116,031, matured payments only
      113,106, early frauds without their honest neighbours 104,836. A weight of 3 on the last week helped
      none of them clearly.
    - *Contest:* 5 held-back days (118,289) against 3 (117,441) is a difference below 1%; five days are the
      safer proof and need fewer trainings. Two days of shadow scoring gave 114,701 at best. The interval
      between contests made no difference with five days; it is 3 days.
    - *Added rule:* no contest until the Champion is more than 5 days old. Before that, it would be judged on
      days it learned from, or meet a Challenger that knows no more than itself.
    - *What the contest cannot show:* on day 77 the Challenger has learned until day 72, so it wins without
      having seen the new tactics. The contest protects against a bad recipe; it does not prove that the
      model knows the new fraud. It did refuse all 14 Challengers of the worst recipe.
    - *How much is possible at all:* a model trained on the other world with all its reports, so one that
      knows the new tactics from day 75 on, saves 128,094. The chosen rules win back 63% of that gain here.

31. **Result of items 29 and 30: retraining stays switched on** (`reports/phase5_retraining.md`; ten new worlds,
    scored once, no rerun).
    - *Primary measure:* +11,167 EGP a day on days 75-90 [+3,290, +19,043], 12.7% of what the first model
      saves. All four conditions hold. Nine of ten worlds gain. On days 83-90 it is +16,773 [+7,785, +25,760].
      World 23 alone gained 55%; without it, the mean gain is 9.4%.
      Development had promised more (+16.6%), as tuned settings usually do.
    - *The alarm is not better than a calendar.* Retraining every 7 days gives +9,984 [+4,568, +15,400]; the
      difference between the two is +1,183 [-4,069, +6,435]. Both need about four contests per world.
    - *False alarms:* 20 of 150 evenings before day 75, in six of ten worlds, against none in development. The
      margin of one point there was luck. They cost no money: seven of the eight contests they caused
      were won, because a newer model is a little better anyway, and days 60-74 changed by +0.1%.
    - *Speed:* the first alarm after the drift came on day 75, 76 or 77 in every world. On the
      evening of day 75 the change was only hours old, so those two may be false alarms with good timing.
    - *A rule to test next, not to change now:* world 24 lost 2.3%. There the Challenger saved more money in
      three contests and was refused each time for blocking more than twice as many payments.
    - *Live:* a replay of world 42 over the drift raised the alarm on the evening of day 77. Training, contest
      and switch took 27 s. 24,671 requests at 100 a second went through it without an error, and every
      decision names its model. The amounts of the contest are those of the backtest to the last digit.
      `tests/test_retraining.py` checks that equality, a refused Challenger, the rollback and a crash
      between the log and the switch.
    - *Latency again,* because every decision now carries its features: worst run p50 1.2, p95 3.0, p99 4.7 ms
      (before: 1.3, 2.5, 3.5), no errors in 90,000 requests.
    - *Changed from the body:* no `/v1/reload`. With several processes such a call reaches only one, so each
      looks once a second at which model is live. After a rollback by a person nothing switches by itself
      until `make resume`.
    - *Found by the trial:* one payment with a wrong clock closed 15 days that had not happened yet. A day now
      needs 20 later payments to be over. The budget controller still trusts the newest payment.
    - *Limits:* the first days after a change stay expensive, because the fraud must be reported first. In
      reality blocked payments never get a label; here they do. The live system learns from reports and
      confirmed cases, the backtest from reports only.

32. **Monitoring and the demo: design and acceptance, written before either was built.**
    - *Two clocks, two sources.* Prometheus holds what the programs do now: rate, latency, errors, backlog.
      What happened to the money is read from PostgreSQL on the clock of the payments, because a replay
      runs days in minutes and a restart must not lose a day. So there are two Grafana dashboards,
      "Live scoring" and "Fraud and drift", and Grafana gets a role that can only read.
    - *PSI stays a picture, not an alarm* (item 30). The alarm is the share of reported frauds that were stopped.
    - *The demo is its own Compose project* with its own volumes and only local ports. It never touches the
      database or the data of `make live`. One image for all programs, CPU only, without PyTorch.
    - *What it shows.* World 42 from day 74 at 250 payments a second, a day in about 92 seconds. Transfers,
      cash-in and cash-out wait for an answer from the API; card payments arrive on the topic. The tactics
      change on day 75, and the system has to notice and retrain by itself.
    - *Acceptance.* From a copy that holds only what git holds, with nothing but Docker:
      (1) one command brings everything up, and the times of the first and of a later start are measured and
      published as they are; the plan's 90 seconds are kept as the target for a later start, since the first
      one has to simulate, train and load 73 days;
      (2) every Prometheus target is up, and every panel of both dashboards returns data;
      (3) the alarm comes by itself, the model is switched, both can be seen in Grafana, and no request fails;
      (4) stopping the worker raises an alert while the API keeps answering, and nothing is lost afterwards;
      (5) the development database is unchanged;
      (6) latency is measured again with metrics on, against the same targets as before;
      (7) the memory of the whole stack is measured and stated.
      CI builds the image and runs the start and check (2) on a machine that is not ours.

33. **Result of item 32: monitoring and the demo work; one question stayed open (item 36).** Checked with
    `scripts/check_demo.py`, which asks every target and runs every query of both dashboards.
    - (1) *Start:* from a copy that holds only what git holds, 3.5 minutes to build and 4 to prepare (without the
      download of the base images). A later start takes 16 seconds, against a target of 90.
    - (2) *Targets and panels:* all 7 targets up, all panels with data.
    - (3) *The story, played to day 90* at 500 payments a second: 399,294 payments sent and stored, 189,843
      requests, none failed. Alarms on day 77 and day 86, both Challengers won. The contest of day 77 has the amounts
      of the backtest. Of 108,226 payments compared, 48 had any feature value other than in the offline
      pipeline, because payments now arrive on two ways at once.
    - (4) *Worker stopped for 45 seconds:* two alerts, the API answered as before, 5,000 waiting payments worked off
      in about 15 seconds, none lost.
    - (5) *Development database:* unchanged, compared by checksum.
    - (6) *Latency with metrics on:* worst run p50 1.3, p95 3.0, p99 4.8 ms, no errors in 90,000 requests.
      **Open:** that measurement found 94,390 of 95,000 decisions on the topic. In 2 more runs of nearly that length and
      13 short ones nothing was missing. The load test now fails when it happens. Item 36 has the likely cause.
    - (7) *Memory:* about 4 GB for everything.
    - *Found on the way:* a replay that was stopped lost the 29 payments it was waiting for, and now sends whatever has no
      decision; the sink used a whole core for explanations, now a fifth; and with `restart: on-failure`, Docker revived half
      the demo after WSL had shut down, so nothing restarts by itself.
    - *Recording (section 7.1):* forgotten at first and added afterwards. `docs/demo.gif` shows 8 simulated days and one case. A
      withdrawal of 6,500 EGP that was only held for review in the run without an analyst was blocked in the run
      where an analyst had frozen the account 52 minutes earlier. The reviews of earlier days were settled with the
      simulator's truth beforehand, without freezes. The drift plot of section 7.1 came later still, see item 35.
    - *Changed from the body:* one image instead of three, no hourly PSI on 15 features (item 30 says why), and a Compose
      file of its own instead of a profile, so that the demo cannot touch the development data.

34. **Three measurements that sections 6.4 and 7.1 ask for and that were still missing.** Written before any of
    them was computed. They describe the system as it is. No model, price, budget or rule is changed because of
    them: the worlds were all used before, so a choice made on them would have no fair test left.
    - *Are the probabilities right?* The tabular model on the worlds of item 26 (seeds 11-15), days 60-74 and 75-90
      apart. Payments are grouped by predicted probability at 0.1, 0.5, 2, 5, 10, 20, 40, 60 and 80%, and in each group
      the predicted share is compared with the true one. Brier score, also as skill against always predicting the
      true base rate, because fraud is so rare that the plain score is always small. Everything twice: against all
      frauds, and against the ones that were ever reported, since the model can only learn from those.
    - *What do wrong probabilities cost?* The policy of item 25 is run again with probabilities corrected in
      hindsight, by isotonic regression on the truth of the same days. No live system could do that. It shows
      about how much there is to win from better calibration, and is not a result of the system.
    - *Money for each budget:* the same model, policy, costs and worlds, days 60-90, with 0, 25, 50, 100, 250, 500 and
      1000 reviews a day allowed. Net EGP saved a day, reviews really used, and the difference to 100 reviews, paired
      over worlds. The analysts are assumed to be equally good at every budget.
    - *Picture of the drift:* on the worlds of item 31 (seeds 21-30), day by day from 60 to 90: PSI of the first model's
      scores against days 53-59, and recall at 100 for the first model and for retraining on alarm, over all ten
      worlds together. The recall comes from the saved results of item 31 and is not computed again.

35. **Result of item 34, and what is left out for good.** `make measures plots`; `reports/probabilities_and_budget.md`,
    `docs/probabilities.png`, `docs/money_by_budget.png` and `docs/drift.png`.
    - *The probabilities are too low.* On days 60-74 they add up to 65% of all frauds and 97% of the reported ones,
      so the model has learned what it was shown. On days 75-90 it is 37% and 56%. Brier skill 0.65 and 0.25.
    - *Correcting them would cost money,* 9,732 EGP a day [3,778, 15,686], in all five worlds. That was not expected. The
      reason was looked for after the result was seen: counted payment by payment, as the cost engine does,
      the corrected probabilities are better (322,956 against 319,284). But the cost engine takes every mule
      transfer for new stolen money. Higher probabilities make it block 74 honest payments a day instead of 16 for money
      that is mostly counted already.
    - *Known weakness, to be tested on new worlds if ever:* the cost engine should count money that moves on only
      once. Better calibration makes sense only after that.
    - *Budget:* no analysts 121,757 EGP a day, 100 reviews 144,025, 250 reviews 146,920 (+2,895 [-214, +6,004]). At most 210
      payments a day are worth a review, so a larger budget is not used.
    - *Drift:* PSI of the scores stayed at or below 0.015 on every day of all ten worlds.
    - *Left out of the plan's body, with the reason:*
      dollar recall and precision for every model (section 6.4), because the net saving already weighs each fraud by its
      amount and each false alarm by its cost;
      a parameter search with Optuna, because every comparison here is between models with the same settings, and new
      settings would mean new worlds and all comparisons again;
      a timer for each case in the analyst's queue, because the simulator does not say how fast a case has to be
      answered, so any limit would be invented;
      Wasserstein distance, because PSI of the scores already showed that watching the whole distribution does not see
      this kind of fraud.

36. **The 610 missing decisions of item 33: a real fault, and very likely the cause.**
    - *Fault:* the Redis client opens at most 100 connections in each API process and refuses the next payment at once,
      with 503. At 500 payments a second, any stall of about 0.4 s or more reaches that limit.
    - *Why nobody saw it:* the load test threw away the result of its warm-up, and the command that ran it showed only
      some lines of the output.
    - *Reproduced:* Redis frozen for 1.6 s during the warm-up. No error in the measured part, all targets met, 9,266 of
      10,000 decisions on the topic, and 734 payments refused. Every payment that was answered was recorded.
    - *Not proven for the original run:* its logs and counters were deleted, and what would have stalled then is unknown.
    - *Fix:* a payment waits up to one second for a free connection. Refused payments with Redis frozen in the warm-up: 0.8 s,
      306 before and 0 after; 1.6 s, 734 before and 235 after. The 235 waited longer than the limit of one second, which stays:
      a caller should hear that the history is unavailable. The load test counts the warm-up and fails on any refusal.
    - *The other side:* with Redpanda frozen for 3 s, nothing was refused and all 10,000 decisions arrived.
    - *Latency after the fix:* worst run p50 1.2, p95 2.8, p99 4.3 ms, no errors in 90,000 requests, 95,000 of 95,000 decisions.

---

## 1. Opinionated Tech Stack

Every component is free, open-source, runs comfortably inside a single 16 GB RAM Windows 11 + WSL2 laptop, and avoids JVM/cluster bloat.

| Layer | Choice | One-Line Justification |
| :--- | :--- | :--- |
| **OS & Filesystem** | WSL2 Ubuntu 24.04 (`ext4` under `~/projects/fraud-detection`) | Native Linux POSIX performance and Docker bind-mount I/O without `/mnt/c` 9P filesystem bottlenecks. |
| **Container Runtime** | Native `docker-ce` + `docker-compose-plugin` inside WSL2 | Eliminates Docker Desktop RAM overhead (~2–3 GB saved) and licensing friction while running containers natively on the WSL2 kernel. |
| **Python & Packaging** | Python 3.12 + `uv` | Deterministic lockfiles (`uv.lock`) and 20–50x faster dependency resolution and Docker layer builds than Poetry/pip. |
| **Event Streaming** | **Redpanda** (single-node `--mode dev-container`, 512 MB cap) | 100% Kafka-protocol compatible C++ broker with zero ZooKeeper/JVM overhead and 2-second cold start. |
| **Stream Client** | `aiokafka` + `msgspec` | High-throughput async consumer/producer paired with C-extension zero-copy struct serialization (5–10x faster than Pydantic JSON). |
| **Online Feature & Graph Cache** | **Redis 7 (Alpine)** + Lua scripts | Atomic sub-2 ms sliding-window velocity updates (Sorted Sets / Hashes / Sets) and low-latency GraphSAGE embedding lookups. |
| **Operational & HITL Store** | **PostgreSQL 16 (Alpine)** + `psycopg` (v3 async) | ACID storage for entities, decision logs, the analyst review queue, and point-in-time `fraud_labels` feedback. |
| **Offline Analytical Engine** | **Polars** + Apache Parquet | In-process columnar engine to slice millions of simulated events on a laptop without Spark. |
| **Tabular Model & Calibration** | **LightGBM** + `scikit-learn` (`IsotonicRegression`) | Best-in-class tabular GBDT accuracy/speed, paired with isotonic probability calibration required for expected-cost math. |
| **Graph & GNN Layer** | **NetworkX / SciPy CSR** + **PyTorch Geometric (`GraphSAGE`)** (CUDA for training when available, CPU for nearline inference) | Lightweight structural centrality (PageRank, Leiden via `igraph`/`leidenalg`) plus inductive heterogeneous GNN embeddings; GPU speeds up training but is never required (§0.11). |
| **Hot-Path Model Inference** | **ONNX Runtime** (CPU, `intra_op_num_threads=1`) | Removes Python/LightGBM Gil/wrapper overhead, scoring single-row feature vectors in <1 ms p99 under concurrent load. |
| **Explainability** | `shap` (`TreeExplainer`) | Exact fast TreeSHAP feature attributions computed selectively on `REVIEW`/`BLOCK` decisions to preserve p99 latency. |
| **Serving API** | **FastAPI** + `uvicorn` (`uvloop` + `httptools`) | Async Python HTTP layer capable of >1,000 RPS and <25 ms p99 when backed by pipelined Redis and ONNX Runtime. |
| **Load Testing** | **Locust** | Python-native load generator allowing scripted payment traffic mixes and automated p99 SLA assertions in CI. |
| **Analyst Dashboard** | **Streamlit** + **PyVis** | Rapid pure-Python case queue UI with interactive HTML/JS 2-hop fraud-ring ego-graphs and human-in-the-loop action forms. |
| **Observability** | **Prometheus** + **Grafana** (declarative YAML/JSON) | Auto-provisioned real-time dashboards for p50/p95/p99 latency, alert budget burn, and custom hourly SciPy PSI drift gauges. |
| **Code Quality & CI** | `ruff` + `mypy` + `pytest` + **GitHub Actions** | Fast linting, strict static typing, point-in-time leakage tests, and containerized smoke tests on every push. |

---

## 2. Repository Layout

```text
~/projects/fraud-detection/
├── .github/
│   └── workflows/
│       └── ci.yml                      # Lint, mypy, leakage/parity unit tests, API latency smoke test
├── configs/
│   ├── simulator.yaml                  # Population sizes, seeds, fraud rates, delay & drift schedules
│   ├── features.yaml                   # Window durations (1m, 5m, 1h, 24h, 30d), decay half-lives
│   ├── model_lgbm.yaml                 # LightGBM & Optuna search space
│   ├── model_gnn.yaml                  # GraphSAGE dimensions, hops, micro-batch refresh cadence
│   └── decision_policy.yaml            # Cost matrix ($ values) and daily analyst alert budget (K=100)
├── deploy/
│   ├── docker/
│   │   ├── Dockerfile.api              # Minimal FastAPI + ONNX Runtime image
│   │   ├── Dockerfile.worker           # Stream consumer + PyG nearline graph updater + monitor
│   │   └── Dockerfile.dashboard        # Streamlit + PyVis UI image
│   ├── grafana/
│   │   ├── provisioning/               # Auto-wired Prometheus datasource & dashboard providers
│   │   └── dashboards/
│   │       ├── realtime_serving.json   # RPS, p50/p95/p99 latency, APPROVE/REVIEW/BLOCK split
│   │       └── drift_and_fraud.json    # Feature PSI, Score PSI, alert budget utilization, matured PR-AUC
│   ├── postgres/
│   │   └── init_schema.sql             # Entities, transactions, review_queue, fraud_labels DDL + indexes
│   └── prometheus/
│       └── prometheus.yml              # Scrape configs for api and worker metrics endpoints
├── data/                               # Git-ignored local artifacts
│   ├── raw/                            # Simulated 90-day Parquet event & ground-truth logs
│   ├── processed/                      # Point-in-time offline feature matrices (train/val/test)
│   └── registry/                       # Exported model.onnx, calibrator.pkl, reference_profile.json
├── src/
│   ├── common/
│   │   ├── schemas.py                  # msgspec Structs & Pydantic schemas for events/decisions
│   │   ├── config.py                   # Typed YAML config loader
│   │   └── logging.py                  # Structured JSON logging + Prometheus metric definitions
│   ├── simulator/
│   │   ├── clock.py                    # Seeded heapq discrete-event clock
│   │   ├── entities.py                 # Users, wallets/accounts, devices, merchants, geo-grid
│   │   ├── legit_agents.py             # Diurnal/weekly rhythms, payday spikes, organic travel/device churn
│   │   ├── fraud_agents.py             # ATO, Card Testing, 3-4 hop Mule Chains, APP Push-Payment Scams
│   │   ├── label_delay.py              # Scenario-specific chargeback/report delay distributions
│   │   ├── drift.py                    # Day-75 tactic shift controller (low-and-slow, split drains, device rotation)
│   │   └── runner.py                   # Offline 90-day batch generator + live Redpanda traffic replay mode
│   ├── features/
│   │   ├── state_backend.py            # Abstract StateBackend: InMemoryBackend (offline) & RedisBackend (online)
│   │   ├── lua/
│   │   │   └── atomic_velocity.lua     # Single-RTT Redis Sorted-Set/Hash/Set read-and-update script
│   │   ├── processor.py                # SINGLE SOURCE OF TRUTH: pure-Python online feature extraction
│   │   └── offline_replay.py           # Chronological stream replayer emitting point-in-time Parquet
│   ├── graph/
│   │   ├── builder.py                  # Temporal heterogeneous graph (Account, Device, Merchant) with reported_at guard
│   │   ├── structural.py               # Degree ratios, Personalized PageRank, Leiden communities, BFS fraud distance
│   │   ├── gnn_model.py                # PyG HeteroGraphSAGE architecture (16-d embedding + mule probability head)
│   │   └── gnn_trainer.py              # Temporal snapshot training & inductive cold-start fallback export
│   ├── models/
│   │   ├── rules_baseline.py           # Deterministic rule engine baseline (velocity/amount/new-device rules)
│   │   ├── train_lgbm.py               # Point-in-time dataset builder (respecting reported_at), Optuna, LightGBM
│   │   ├── calibrate.py                # Out-of-fold / validation Isotonic calibration
│   │   ├── export_onnx.py              # LightGBM -> ONNX compilation + parity assertion (<1e-5 diff)
│   │   └── evaluate.py                 # PR-AUC, Recall@Budget, $-Saved, cost curves, scenario & drift reports
│   ├── decisioning/
│   │   ├── cost_engine.py              # Expected-cost matrix + Lagrangian shadow-price alert budget controller
│   │   └── reason_codes.py             # TreeSHAP top-5 attribution -> human-readable analyst explanations
│   ├── serving/
│   │   ├── app.py                      # FastAPI lifespan, Redis pool, ONNX session, aiokafka producer
│   │   └── routes.py                   # POST /v1/score, POST /v1/feedback, GET /v1/cases, GET /health
│   ├── streaming/
│   │   ├── sink_consumer.py            # Redpanda -> Postgres batch writer (transactions & review_queue)
│   │   └── graph_worker.py             # Redpanda -> incremental sliding graph + 1-min micro-batch GraphSAGE -> Redis
│   ├── monitoring/
│   │   ├── drift.py                    # Hourly PSI & Wasserstein calculator + matured cohort PR-AUC tracker
│   │   └── retrain_trigger.py          # Automated policy check + Champion/Challenger retraining pipeline
│   └── dashboard/
│       ├── app.py                      # Streamlit case queue, SHAP waterfall, confirm/reject feedback loop
│       └── ring_viz.py                 # PyVis 2-hop interactive ego-graph builder
├── tests/
│   ├── test_no_leakage.py              # Proves future events & unreported labels have zero effect on past features
│   ├── test_feature_parity.py          # Proves InMemoryBackend == RedisBackend bit-for-bit on 1,000 random events
│   ├── test_cost_decisioning.py        # Verifies cost boundaries and alert-budget shadow price convergence
│   ├── test_api_integration.py         # End-to-end scoring + HITL feedback loop integration test
│   └── locustfile.py                   # 500 RPS load test asserting p99 < 50 ms
├── docker-compose.yml                  # One-command full stack orchestration (+ --profile demo live generator)
├── Makefile                            # Developer shortcuts: make simulate, make train, make up, make loadtest
├── pyproject.toml                      # uv dependencies, ruff, mypy, pytest settings
└── README.md                           # Architecture Mermaid diagrams, benchmark results table, demo GIF
```

---

## 3. Implementation Phases

### Phase 0: WSL2 Environment & Native Docker Bootstrap
* **Concrete Tasks**:
  1. Configure `%UserProfile%\.wslconfig` on Windows (`memory=12GB`, `processors=6`, `swap=4GB`) and enable `systemd=true` in `/etc/wsl.conf` inside Ubuntu 24.04 (`wsl --shutdown` to apply).
  2. Install native Docker Engine (`docker-ce`, `docker-ce-cli`, `containerd.io`, `docker-buildx-plugin`, `docker-compose-plugin`) via the official Ubuntu `apt` repository; add user to `docker` group.
  3. Install `uv` (`curl -LsSf https://astral.sh/uv/install.sh | sh`), create `~/projects/fraud-detection` on native `ext4`, initialize Python 3.12 virtual environment, and set up `ruff`, `mypy`, `pytest`, and base `docker-compose.yml` (Redpanda, Redis 7, Postgres 16).
  4. GPU setup for training: confirm `nvidia-smi` works inside WSL2 (Windows driver only; never install a Linux NVIDIA driver in WSL), and add PyTorch as a `uv` extra with two sources: `gpu` (CUDA wheels from the PyTorch index) for local training and `cpu` (CPU wheels) for Docker images and CI.
* **Deliverable**: Working Linux repository with `uv.lock`, passing CI linters, verified container networking, and a working CUDA-enabled training environment.
* **Acceptance Criteria**:
  * `pwd` resolves under `/home/<user>/projects/fraud-detection` (zero `/mnt/c` paths).
  * `docker compose up -d redpanda redis postgres` starts cleanly using `< 900 MB` total resident RAM (`docker stats`).
  * `uv run --extra gpu python -c "import torch; print(torch.cuda.is_available())"` prints `True` on the dev laptop, and `uv sync --extra cpu` works on a CPU-only machine.
* **Main Risks & Mitigations**:
  * *Risk*: WSL2 `vmmemWSL` consumes all host RAM during PyG/LightGBM training. *Mitigation*: Explicit `memory=12GB` ceiling in `.wslconfig` and container `mem_limit` caps in `docker-compose.yml`.

---

### Phase 1: Agent-Based Simulator, Label Delay, Drift & Tabular Baseline
* **Concrete Tasks**:
  1. Build the seeded discrete-event simulator (`src/simulator/`) for **25,000 users**, **30,000 accounts**, **32,000 devices**, and **2,500 merchants/cash-out agents** over **90 simulated days** (~2.0M transactions, ~1.0% fraud rate by count, ~3.8% by dollar volume).
  2. Encode organic friction (legitimate device upgrades at 1%/month, domestic travel with realistic velocity, occasional first-time P2P dinner splits/marketplace payees) so simple heuristics suffer realistic false positives.
  3. Implement the 4 fraudster agent classes (**ATO**, **Card Testing**, **3–4 Hop Mule Chains**, **Social-Engineering APP Scams**), scenario-dependent **label delay** (`reported_at = event_ts + delay`), and **Day-75 adversarial drift** (card-testing throttling, split ATO drains after a 6h cooling delay, burner-device rotation on mule rings).
  4. Build `InMemoryBackend` + `FeatureProcessor` (`src/features/processor.py`) and run chronological replay (`offline_replay.py`) to materialize point-in-time tabular features.
  5. Implement **Model 0 (Deterministic Rules Engine)** and **Model 1 (Tabular LightGBM + Isotonic Calibration)** trained strictly on Day 15–42 events (7-day maturity gap, §0.4) using only labels where `reported_at <= Day 49 23:59:59`.
* **Deliverable**: Reproducible 90-day Parquet dataset (`seed=42`), leakage test suite, and baseline evaluation report comparing Rules vs. Tabular LightGBM.
* **Acceptance Criteria**:
  * Running `make simulate SEED=42` twice produces identical SHA-256 Parquet checksums (runtime is reported, not gated).
  * Thin end-to-end slice works: simulator → `FeatureProcessor` → LightGBM → FastAPI `POST /v1/score` (no streaming yet).
  * `simulator v1` is tagged in git and frozen before Phase 2 starts.
  * `pytest tests/test_no_leakage.py` passes 100%: mutating future transactions or flipping `is_fraud_truth` on transactions whose `reported_at > event_ts` changes historical features by `0.0`.
  * Evaluation report compares Rules vs. Tabular LightGBM on Stationary Test (Days 60–74) with PR-AUC, Recall @ 100 alerts/day and a per-scenario breakdown, with bootstrap confidence intervals. The numbers are whatever the run produces; the per-scenario table shows where tabular features fall short.
* **Main Risks & Mitigations**:
  * *Risk*: Synthetic fraud patterns are too clean/separable, yielding unrealistic `0.99 PR-AUC` where LightGBM leaves nothing for the GNN to improve. *Mitigation*: Inject realistic noise—APP scam victims transact from their trusted home device/IP, and mule intermediate hops use normal-sized P2P amounts (`$150–$600`) indistinguishable from rent/bill splits without multi-hop flow topology.

---

### Phase 2: Heterogeneous Graph Features & Inductive GraphSAGE
* **Concrete Tasks**:
  1. Build temporal heterogeneous graph snapshots (`Account`, `Device`, `Merchant` nodes; `TRANSFERRED_TO`, `PAID_AT`, `USED_DEVICE` time-decayed edges) at 1-minute intervals (Leiden hourly, §0.6) using only transactions `< snapshot_ts` and fraud seed nodes with `reported_at < snapshot_ts`.
  2. Compute explicit structural features (`src/graph/structural.py`): 1h/24h fan-in/fan-out ratio, flow pass-through velocity (ratio of funds exiting within 30m of arrival), Leiden community reported-fraud rate, Personalized PageRank from known fraud seeds, and truncated 4-hop BFS distance to nearest reported fraud node.
  3. Implement and train a 2-layer inductive **PyG `HeteroGraphSAGE`** model (`src/graph/gnn_model.py`) with edge log-amount and recency encodings, outputting a scalar `gnn_mule_prob` and a 16-d bottleneck node embedding (`gnn_emb_00..15`), plus a deterministic cold-start self-loop embedding vector for unseen entities. Train on the GPU when available (6 GB VRAM: use PyG `NeighborLoader` mini-batches if full-graph training does not fit), export weights so CPU inference in `graph_worker.py` gives the same embeddings (checked in a test, `atol=1e-4`), and report training time on GPU vs. CPU in the README.
  4. Train **Model 2 (Tabular + Explicit Graph LightGBM)** and **Model 3 (Full Hybrid: Tabular + Explicit Graph + Payer/Payee GraphSAGE Embeddings + Payer-Payee Embedding Cosine Similarity)**; compile Model 3 to ONNX.
* **Deliverable**: Trained PyG `GraphSAGE` checkpoint, ONNX-exported Hybrid LightGBM model, and ablation benchmark across Models 0, 1, 2, and 3.
* **Acceptance Criteria**:
  * Ablation table (Models 0–3) reports the per-scenario recall difference of Model 3 vs. Model 1 at 100 alerts/day with confidence intervals, on the frozen `simulator v1` data. If the graph layer does not help, that is reported honestly, with an analysis of why.
  * Cold-start inference on unseen accounts executes cleanly without `NaN`s, and ONNX predictions match native LightGBM `predict_proba` within `1e-5` max absolute error.
* **Main Risks & Mitigations**:
  * *Risk*: Graph temporal leakage—computing PageRank or GNN message passing over a static full-period graph leaks future edges and unreported fraud labels. *Mitigation*: Strictly rolling causal graph snapshots during offline feature materialization (`edge.ts < snapshot_ts` and `fraud_seed.reported_at < snapshot_ts`) verified by temporal perturbation unit tests.

---

### Phase 2b: External Validation on Real Public Data
* **Concrete Tasks**:
  1. Run the Model 1 pipeline (temporal split, calibration, Recall@Budget, cost curves) on **IEEE-CIS Fraud Detection** (Kaggle) using its `TransactionDT` ordering.
  2. Run the graph pipeline (structural features + GraphSAGE) on the **Elliptic** Bitcoin dataset with its time-step split. Use only the columns that do not leak the future (§0.19).
* **Deliverable**: `reports/external_validation.md` with results next to the synthetic ones.
* **Acceptance Criteria**: Both runs reproducible from `make external`; results reported as-is.
* **Main Risk**: Datasets need a Kaggle account / manual download. *Mitigation*: Documented download step; data git-ignored.

---

### Phase 3: Redpanda Streaming, Online Feature Parity & <50 ms Serving API
* **Concrete Tasks**:
  1. Implement `RedisBackend` (`src/features/state_backend.py`) backed by `atomic_velocity.lua`, maintaining rolling ZSET windows, EWMA spend baselines, exact distinct-sender/device sets (no HyperLogLog, no Bloom filters), and device history under exact parity with `InMemoryBackend`.
  2. Build the Redpanda stream topology (`events.auth`, `events.payments`, `events.labels`, `events.decisions`) and two async workers:
     * `sink_consumer.py`: Persists scored transactions and high-risk `REVIEW` cases into PostgreSQL.
     * `graph_worker.py`: Maintains an in-memory 30-day sliding CSR/PyG graph fed by Redpanda, running 1-minute micro-batch 2-hop `GraphSAGE` inference on touched ego-graphs and PageRank/BFS refreshes (same 1-minute cadence as the offline snapshots; Leiden communities hourly in both) and pushing updated `[graph_feats, gnn_mule_prob, gnn_emb_00..15]` hashes into Redis.
  3. Build the FastAPI service (`POST /v1/score`): single pipelined Redis call (fetch payer/payee online state + cached graph embeddings + atomically record attempt) $\rightarrow$ `FeatureProcessor` $\rightarrow$ ONNX Runtime inference + Isotonic calibration $\rightarrow$ Cost Decision Engine $\rightarrow$ selective TreeSHAP (only on `REVIEW`/`BLOCK`) $\rightarrow$ async Redpanda publish.
  4. Write `tests/test_feature_parity.py` and `tests/locustfile.py`.
* **Deliverable**: Real-time streaming feature pipeline, nearline GNN embedding updater, FastAPI scoring microservice, and Locust benchmark report.
* **Acceptance Criteria**:
  * **100% Feature Parity**: Replaying 1,000 chronologically ordered transactions through `InMemoryBackend` vs. live `RedisBackend` produces identical feature vectors (`np.allclose(..., atol=1e-6)`).
  * **Latency SLA**: Under sustained **500 RPS** Locust load on WSL2, `POST /v1/score` achieves **p50 < 10 ms**, **p95 < 25 ms**, **p99 < 50 ms**, and **0% error rate**.
* **Main Risks & Mitigations**:
  * *Risk*: Synchronous TreeSHAP calculation or multi-key Redis round-trips push p99 above 50 ms. *Mitigation*: Consolidate all Redis reads/writes into one pipelined Lua call (~2 ms), pin ONNX `intra_op_num_threads=1` to eliminate OpenMP thread-pool contention across Uvicorn workers, and execute TreeSHAP *only* on the ~1.5% of traffic routed to `REVIEW` or `BLOCK`.

---

### Phase 4: Cost-Optimal Decisioning, Analyst Dashboard & HITL Feedback Loop
* **Concrete Tasks**:
  1. Implement the **Cost-Sensitive Decision Engine** (`src/decisioning/cost_engine.py`) selecting among `APPROVE`, `REVIEW`, and `BLOCK` using calibrated probability $\hat{p}$, transaction amount $A$, and a dynamically updated Lagrangian shadow price $\lambda_{\text{queue}}$ enforcing the **100 alerts/day** analyst budget.
  2. Build TreeSHAP-to-English reason code translation (`reason_codes.py`) mapping top feature contributions into analyst-friendly explanations with observed values.
  3. Build the **Streamlit Analyst Dashboard** (`src/dashboard/app.py`):
     * **Queue Tab**: Pending `REVIEW` cases sorted by Expected Fraud Loss ($\hat{p} \cdot A$) with SLA timers and scenario risk badges.
     * **Investigation View**: Transaction metadata, payer vs. payee baseline comparison, top-5 SHAP waterfall chart, and an embedded **PyVis interactive 2-hop fraud-ring graph** highlighting money-flow timing (`+4m`, `+11m`), shared devices, and cash-out hubs.
     * **HITL Action Panel**: `[Confirm Fraud — Block & Freeze]` / `[Approve Legitimate — Release]` buttons with typology selector.
  4. Wire `POST /v1/feedback`: inserts confirmed label into Postgres `fraud_labels` (`reported_at = NOW()`, `label_source = 'ANALYST_REVIEW'`) and emits `events.labels` to Redpanda so `graph_worker` immediately seeds Personalized PageRank / shortest-path-to-fraud and Redis blocklists the confirmed mule/device within `< 2 seconds`.
* **Deliverable**: Cost-optimal policy engine, interactive Streamlit investigation UI, and closed-loop real-time label propagation.
* **Acceptance Criteria**:
  * Cost-optimal amount-aware policy increases **Net Money Saved ($)** by `>= 12%` over a static probability threshold at the exact same 100 alerts/day budget.
  * Clicking `[Confirm Fraud]` on Hop 2 of an active mule chain in Streamlit updates the downstream beneficiary's `shortest_path_to_fraud` in Redis within `< 2 seconds`, causing Hop 3 (`WALLET_CASH_OUT`) to auto-transition from `APPROVE`/`REVIEW` to `BLOCK` in an automated integration test (`test_api_integration.py`).
* **Main Risks & Mitigations**:
  * *Risk*: PyVis freezes the browser if an ego-graph touches a super-node merchant (e.g., 5,000 edges to a telecom utility). *Mitigation*: Exclude high-degree verified `Merchant` nodes (`degree > 100`) as expansion pivots during 2-hop traversal—render them as leaf nodes without expanding their other customers.

---

### Phase 5: Drift Monitoring, Automated Retraining, Docker Compose & CI
* **Concrete Tasks**:
  1. Instrument FastAPI and stream workers with Prometheus metrics; build `monitoring/drift.py` to compute hourly **PSI** on the top 15 SHAP features, **PSI + Wasserstein distance** on model scores, daily alert-budget utilization, and **matured 7-day PR-AUC / Recall@Budget**, exporting all gauges to Prometheus.
  2. Author declarative Grafana provisioning (`deploy/grafana/`) for two zero-click dashboards (`realtime_serving.json` and `drift_and_fraud.json`).
  3. Implement `retrain_trigger.py`: triggers when Score PSI `> 0.20` (3 consecutive windows), `>= 3` top features exceed PSI `0.25`, or matured Recall@Budget drops `> 10%`. Runs Champion/Challenger retraining on the latest matured rolling window (`reported_at <= T_retrain`) and hot-swaps the ONNX artifact in `data/registry/` + signals FastAPI `/v1/reload` only if Challenger beats Champion in Net Money Saved on the recent matured holdout.
  4. Finalize single-command `docker-compose.yml` (including `--profile demo` running `simulator/runner.py --live --tps 30`), GitHub Actions CI workflow (`.github/workflows/ci.yml`), and portfolio `README.md` with architecture diagrams, benchmark tables, and recorded demo GIF.
* **Deliverable**: Self-contained containerized stack, Grafana monitoring suite, Champion/Challenger drift-recovery loop, green CI pipeline, and finished README.
* **Acceptance Criteria**:
  * Fresh clone + `docker compose --profile demo up --build -d` brings all 9 containers healthy within `90 seconds` with live metrics streaming in Grafana and cases populating in Streamlit.
  * When replaying the **Day-75 Adversarial Drift** window, the monitoring worker detects `PSI > 0.25`, triggers automated retraining, and the report shows the post-drift Recall@Budget of the static vs. retrained model on Days 83–90 (measured, not targeted).
  * GitHub Actions CI runs lint, type, unit, leakage and parity tests (no latency gate; latency is benchmarked locally with Locust and recorded in the README).
* **Main Risks & Mitigations**:
  * *Risk*: Retraining immediately after drift onset (e.g., Day 76) trains on mostly *unreported* drifted frauds because of label delay, teaching the Challenger that new attacks are legitimate! *Mitigation*: Enforce a **48-hour right-censoring buffer** on negative labels during retraining (exclude recent unconfirmed `APPROVE` transactions `< 48h` old from negatives while immediately including fast confirmed `ANALYST_REVIEW` and early-ATO `reported_at` positives).

---

## 4. Data Schema

### 4.1 Streaming Transaction Event (`events.payments` on Redpanda)
Serialized via `msgspec.Struct` (JSON UTF-8 wire format for easy inspection).

| Field | Type | Description |
| :--- | :--- | :--- |
| `transaction_id` | `BIGINT` | Unique idempotency & event identifier. |
| `event_ts` | `TIMESTAMPTZ` (ISO-8601 ms) | Exact transaction initiation timestamp (event time, never wall-clock processing time). |
| `channel` | `ENUM` | `P2P_INSTANT`, `WALLET_CASH_IN`, `WALLET_CASH_OUT`, `CARD_ECOM`, `CARD_POS`. |
| `payer_account_id` | `VARCHAR(36)` | Originating wallet/bank account ID. |
| `payer_user_id` | `VARCHAR(36)` | Originating customer ID. |
| `payee_id` | `VARCHAR(36)` | Destination `account_id` (for `P2P_INSTANT`) or `merchant_id` (for `CARD_*` / `WALLET_CASH_*`). |
| `payee_type` | `ENUM` | `ACCOUNT`, `MERCHANT`, `CASH_OUT_AGENT`. |
| `amount` | `NUMERIC(12,2)` | Transaction amount in EGP. |
| `currency` | `CHAR(3)` | ISO currency code (`EGP`). |
| `payer_balance_before` | `NUMERIC(12,2)` | Available wallet/account balance immediately prior to transaction. |
| `device_id` | `VARCHAR(36)` | Device fingerprint hash (`NULL` for physical `CARD_POS`). |
| `ip_address` | `INET` | Client IPv4/IPv6 address (`24`-bit subnet prefix extracted for features). |
| `ip_lat`, `ip_lon` | `FLOAT4`, `FLOAT4` | GeoIP resolved coordinates at transaction time. |
| `mcc` | `CHAR(4)` | Merchant Category Code (`4829` Wire/P2P, `6011` ATM/Cash-Out, `5816` Digital Goods, etc.). |
| `auth_method` | `ENUM` | `BIOMETRIC`, `PIN`, `OTP_SMS`, `CARD_CVV`, `NONE`. |
| `session_age_sec` | `INT4` | Seconds elapsed since `auth.login` event opened the current app session. |
| `failed_auth_count_15m` | `INT2` | Failed PIN/OTP attempts on this account in the preceding 15 minutes. |

### 4.2 PostgreSQL Entity, Decision & Point-in-Time Label Tables (`deploy/postgres/init_schema.sql`)

```sql
-- 1. Accounts / Mobile Wallets
CREATE TABLE accounts (
    account_id          VARCHAR(36) PRIMARY KEY,
    user_id             VARCHAR(36) NOT NULL,
    created_at          TIMESTAMPTZ NOT NULL,
    kyc_tier            SMALLINT NOT NULL,          -- 1: Basic Wallet, 2: Full ID, 3: Salary-Verified
    home_lat            REAL NOT NULL,
    home_lon            REAL NOT NULL,
    declared_monthly_inc NUMERIC(12,2),
    account_status      VARCHAR(16) NOT NULL DEFAULT 'ACTIVE' -- ACTIVE, FROZEN, BLOCKED
);

-- 2. Devices
CREATE TABLE devices (
    device_id           VARCHAR(36) PRIMARY KEY,
    os_family           VARCHAR(16) NOT NULL,       -- ANDROID, IOS, WEB
    is_emulator         BOOLEAN NOT NULL DEFAULT FALSE,
    first_seen_at       TIMESTAMPTZ NOT NULL
);

-- 3. Merchants & Cash-Out Agents
CREATE TABLE merchants (
    merchant_id         VARCHAR(36) PRIMARY KEY,
    mcc                 CHAR(4) NOT NULL,
    merchant_type       VARCHAR(16) NOT NULL,       -- MERCHANT, CASH_OUT_AGENT
    registered_at       TIMESTAMPTZ NOT NULL,
    city_lat            REAL NOT NULL,
    city_lon            REAL NOT NULL
);

-- 4. Scored Transactions & Decision Audit Log
CREATE TABLE transactions (
    transaction_id      UUID PRIMARY KEY,
    event_ts            TIMESTAMPTZ NOT NULL,
    channel             VARCHAR(20) NOT NULL,
    payer_account_id    VARCHAR(36) NOT NULL REFERENCES accounts(account_id),
    payee_id            VARCHAR(36) NOT NULL,
    payee_type          VARCHAR(16) NOT NULL,
    amount              NUMERIC(12,2) NOT NULL,
    payer_balance_before NUMERIC(12,2) NOT NULL,
    device_id           VARCHAR(36),
    ip_subnet_24        CIDR,
    ip_lat              REAL,
    ip_lon              REAL,
    mcc                 CHAR(4) NOT NULL,
    raw_lgbm_score      REAL NOT NULL,
    calibrated_prob     REAL NOT NULL,
    gnn_mule_prob       REAL NOT NULL,
    expected_cost_usd   NUMERIC(10,2) NOT NULL,
    decision            VARCHAR(12) NOT NULL,       -- APPROVE, REVIEW, BLOCK
    model_version       VARCHAR(32) NOT NULL,
    latency_ms          REAL NOT NULL
);
CREATE INDEX idx_txns_event_ts ON transactions (event_ts);
CREATE INDEX idx_txns_payer_ts ON transactions (payer_account_id, event_ts);
CREATE INDEX idx_txns_payee_ts ON transactions (payee_id, event_ts);

-- 5. Analyst Review Queue (populated when decision = 'REVIEW')
CREATE TABLE review_queue (
    transaction_id      UUID PRIMARY KEY REFERENCES transactions(transaction_id),
    queued_at           TIMESTAMPTZ NOT NULL,
    priority_loss_usd   NUMERIC(12,2) NOT NULL,     -- calibrated_prob * amount
    shap_reasons_json   JSONB NOT NULL,             -- Top-5 structured reason codes
    review_status       VARCHAR(16) NOT NULL DEFAULT 'PENDING', -- PENDING, CONFIRMED_FRAUD, FALSE_POSITIVE
    reviewed_at         TIMESTAMPTZ,
    analyst_notes       TEXT
);
CREATE INDEX idx_queue_pending_priority ON review_queue (review_status, priority_loss_usd DESC);

-- 6. Point-in-Time Fraud Labels Table (CRITICAL FOR LABEL-DELAY CORRECTNESS)
CREATE TABLE fraud_labels (
    label_id            BIGSERIAL PRIMARY KEY,
    transaction_id      UUID NOT NULL REFERENCES transactions(transaction_id),
    event_ts            TIMESTAMPTZ NOT NULL,       -- When the payment occurred
    reported_at         TIMESTAMPTZ NOT NULL,       -- When fraud/legit confirmation became KNOWN
    is_fraud            BOOLEAN NOT NULL,
    fraud_typology      VARCHAR(24),                -- ATO, CARD_TESTING, MULE_HOP, APP_SCAM, NULL
    label_source        VARCHAR(24) NOT NULL,       -- CHARGEBACK, VICTIM_REPORT, ANALYST_REVIEW, CUSTOMER_DISPUTE_FP
    CONSTRAINT chk_no_time_travel CHECK (reported_at >= event_ts)
);
CREATE INDEX idx_labels_reported_at ON fraud_labels (reported_at);
CREATE UNIQUE INDEX idx_labels_txn_source ON fraud_labels (transaction_id, label_source);
```

> **Simulator Ground-Truth Separation**: The simulator writes an evaluation-only `data/raw/ground_truth_eval.parquet` (`transaction_id`, `is_fraud_truth`, `fraud_scenario`, `ring_id`, `hop_index`). **No code under `src/features/`, `src/graph/`, `src/models/train_lgbm.py`, or `src/serving/` is permitted to import or read `ground_truth_eval.parquet`** (enforced via an AST import lint check in `tests/test_no_leakage.py`). Only `src/models/evaluate.py` reads it to score final predictions.

---

## 5. Feature Specification & Offline/Online Parity Architecture

### 5.1 Guaranteeing Zero Offline/Online Skew
1. **Groups A–D (40 Online Features)**: Implemented *once* in `FeatureProcessor.extract(event, entity_state) -> Float32Array` (`src/features/processor.py`).
   * **Strict `< event_ts` Invariant**: Both `InMemoryBackend` (used during offline chronological Parquet replay) and `RedisBackend` (used by FastAPI via `atomic_velocity.lua`) execute **Read-Before-Write**: rolling window sums/counts are read strictly over `[event_ts - window, event_ts)`, features are computed, and *only then* is the current transaction appended to state.
2. **Groups E–F (12 Nearline/Batch Graph & GNN Features)**:
   * **Online**: Asynchronously computed every **1 minute** (ego-graph `GraphSAGE`, local degree ratios, Personalized PageRank, 4-hop BFS fraud distance) and **hourly** (Leiden community fraud rate) by `graph_worker.py` and cached in Redis hash `graph:acct:{account_id}` with its `computed_at` timestamp. Only payer/payee interactions (e.g., `emb_cosine_sim`) are computed synchronously in `FeatureProcessor`.
   * **Offline**: Materialized at matching discrete causal checkpoints (`snapshot_ts` every 1 minute during replay; Leiden hourly) and joined to transactions via DuckDB `ASOF JOIN` (`txn.event_ts > graph_snap.snapshot_ts`), mimicking the exact staleness profile of the Redis cache in production.

### 5.2 Complete Grouped Feature List (52 Features)

| Group | Feature Name(s) | Mode (Cadence) | Fraud Signal Targeted |
| :--- | :--- | :--- | :--- |
| **A. Stateless Context (8)** | `amount_log1p`, `channel_id`, `mcc_risk_tier`, `auth_method_id` | **Online** (Sync) | Base risk across cash-out vs. POS vs. P2P. |
| | `balance_drain_ratio` (`amount / max(balance_before, 1)`) | **Online** (Sync) | **ATO**: sudden 75–99% account balance wipeout. |
| | `is_round_amount` (`amount % 50 == 0`), `sub_5_dollar_flag` | **Online** (Sync) | **APP Scam / Mule** round transfers; **Card Testing** micro-probes. |
| | `hour_sin`, `hour_cos`, `is_weekend` | **Online** (Sync) | Overnight 02:00–05:00 ATO drains vs. daytime organic norms. |
| **B. Payer Velocity & Baselines (14)** | `payer_txn_count_{1m, 5m, 1h, 24h}` (4 feats) | **Online** (Redis ZSET) | **Card Testing** high-frequency bursts & **ATO** split drains. |
| | `payer_amt_sum_{5m, 1h, 24h}` (3 feats) | **Online** (Redis ZSET) | Cumulative velocity spikes across split transfers. |
| | `payer_amt_vs_30d_ewma_ratio`, `payer_amt_zscore_30d` (2 feats) | **Online** (Redis Hash EWMA) | **APP Scam & ATO**: transfer 8–20x user's personal baseline. |
| | `payer_time_since_last_txn_sec` | **Online** (Redis Hash) | Automated sub-10-second bot pacing. |
| | `payer_inflow_last_30m_sum`, `pass_through_ratio_30m` (`amount / inflow_30m`) | **Online** (Redis ZSET) | **Mule Chain**: money leaves wallet within minutes of arriving! |
| | `payer_account_age_days`, `payer_kyc_tier` | **Online** (Redis Hash) | Newly opened burner/mule wallets (`age < 7d`, Tier 1). |
| **C. Device, Session & Geo (9)** | `is_new_device_for_payer`, `payer_device_tenure_hours` | **Online** (Redis Hash) | **ATO**: transaction immediately after binding an unseen device. |
| | `device_distinct_accounts_24h`, `ip_subnet_distinct_accounts_24h` | **Online** (Redis Set/ZSET) | **Mule Ring / ATO Farm**: 1 device or `/24` IP operating >2 wallets. |
| | `session_age_sec`, `failed_auth_count_15m` | **Online** (Sync / Redis) | **ATO**: credential stuffing/OTP guessing + instant rush to transfer. |
| | `geo_distance_from_home_km`, `impossible_travel_speed_kmh` | **Online** (Redis Hash) | **ATO**: login/payment 1,500 km away 10 minutes after prior event. |
| | `is_emulator` | **Online** (Redis Hash) | Scripted Android emulator farms. |
| **D. Payee / Beneficiary Risk (9)** | `is_first_time_payee_for_payer`, `payee_relationship_age_days` | **Online** (Redis Set) | **APP Scam & ATO**: almost 100% go to a newly added payee. |
| | `payee_inflow_txn_count_{1h, 24h}` (2 feats) | **Online** (Redis ZSET) | **APP Scam Collector / Mule Hub**: sudden inbound spike. |
| | `payee_distinct_senders_{1h, 24h}` (2 feats) | **Online** (Redis Set) | **APP Scam**: 5+ unrelated victims paying the same new account. |
| | `payee_inflow_amt_sum_24h`, `payee_account_age_days` | **Online** (Redis ZSET/Hash) | Young beneficiary account collecting high volume. |
| | `payee_cashout_ratio_24h` (`cashout_outflow / total_inflow`) | **Online** (Redis Hash) | **Mule Exit Node**: account converting P2P inflows straight to cash. |
| **E. Explicit Graph Structure (6)** | `payer_pagerank_fraud_seeded`, `payee_pagerank_fraud_seeded` | **Batch** (1m $\rightarrow$ Redis) | Proximity to confirmed fraud clusters via Personalized PageRank. |
| | `payer_dist_to_reported_fraud`, `payee_dist_to_reported_fraud` | **Batch** (1m + HITL instant) | Hop count (`1, 2, 3, 4, or 99`) to nearest `reported_at < now` fraud. |
| | `payee_community_fraud_rate`, `payee_in_out_degree_ratio_7d` | **Nearline/Batch** (hourly) | Leiden dense mule cluster membership & collector-vs-router role. |
| **F. GraphSAGE Representations (6+16)** | `payer_gnn_mule_prob`, `payee_gnn_mule_prob` | **Nearline** (1m $\rightarrow$ Redis) | Inductive 2-hop GNN probability of mule/scam participation. |
| | `payer_gnn_emb_pca_{0..7}`, `payee_gnn_emb_pca_{0..7}` (16 feats) | **Nearline** (1m $\rightarrow$ Redis) | Top-8 compressed structural/flow embeddings for payer and payee. |
| | `payer_payee_gnn_cosine_sim`, `payer_payee_gnn_l2_dist` | **Online** (Sync dot-product) | Structural anomaly when a normal user transacts into a mule neighborhood. |

### 5.3 How Tabular LightGBM and GraphSAGE Combine Within `< 50 ms` p99

```mermaid
flowchart LR
    subgraph HotPath["Synchronous Payment Hot Path (p99 < 22 ms)"]
        REQ["POST /v1/score"] --> REDIS[("Redis 7\n1-RTT Lua Pipeline\n(~2.0 ms)")]
        REDIS -->|"Velocity State +\nCached Graph/GNN Vectors"| FP["Shared FeatureProcessor\n+ Cosine Sim (~0.8 ms)"]
        FP --> ONNX["ONNX Runtime LightGBM\n+ Isotonic Calibrator (~1.0 ms)"]
        ONNX --> COST["Cost & Budget Engine\nAPPROVE / REVIEW / BLOCK"]
        COST -->|"Only if REVIEW/BLOCK (~1.5%)"| SHAP["TreeSHAP Top-5\n(~4.0 ms conditional)"]
    end

    subgraph Nearline["Asynchronous Nearline Stream (Off Critical Path)"]
        COST -.->|"aiokafka async"| RP[["Redpanda\nevents.payments / labels"]]
        RP --> GW["Graph Worker\n30d Sliding HeteroGraph"]
        GW -->|"Every 1m: GraphSAGE + PageRank/BFS\nHourly: Leiden"| REDIS
    end
```

* **Why this works**: Running 2–3 hop graph queries synchronously during `POST /v1/score` hits high-degree hubs and causes p99 tail spikes $> 300\text{ ms}$. Precomputing inductive `GraphSAGE` embeddings asynchronously on 1-minute micro-batches in `graph_worker.py` keeps the hot path to a constant-time $O(1)$ Redis lookup (`~2 ms`) while ensuring structural signals are never more than ~1 minute stale (identical staleness offline and online).
* **Mid-Chain Mule Circuit Breaker**: If `graph_worker.py` detects a 3-hop rapid pass-through chain completing *after* Hop 2 was approved, it writes an immediate `mule_hold_flag=1` and updates `dist_to_reported_fraud` on the Hop-3 recipient in Redis, guaranteeing the subsequent `WALLET_CASH_OUT` leg is blocked milliseconds later.

---

## 6. Experiment & Evaluation Protocol

### 6.1 Strict 90-Day Temporal Split & Label-Delay Censoring

```text
Day 01 ─────── Day 14 │ Day 15 ─────────────── Day 49 │ Day 50 ──── Day 59 │ Day 60 ────── Day 74 │ Day 75 ────────── Day 90
  [14d Feature/Graph  │   [Train Window: 35 Days]     │ [Val & Calibration]│  [Test Regime 1:     │  [Test Regime 2:
   Burn-In Warmup]    │   Cutoff T_train = Day 49 EOD │  Cost & λ Tuning   │   Stationary OOT]    │   Adversarial Drift
  (No model fitting)  │   y=1 ONLY IF reported_at<=49 │  y=1 IF rep<=Day59 │  (Ground-truth eval) │   + Retrain @ ~Day 82]
```

1. **Label-Delay Enforcement (with maturity gap)**: At $T_{\text{train}} = \text{Day 49 23:59:59}$, training *events* stop at Day 42 (a 7-day maturity gap), and `y_train = 1` **iff** `fraud_labels` has `is_fraud = TRUE AND reported_at <= T_train`. Frauds still unreported at the cutoff mostly fall in the excluded gap instead of becoming noisy `0` labels; the remaining censoring rate is measured and reported. Calibration uses events ≤ Day 52 with labels as known at Day 59.
2. **Zero-Leakage Verification**:
   * All velocity/EWMA aggregations use `[t - W, t)` (strictly excluding current transaction).
   * All graph features (`pagerank_fraud_seeded`, `dist_to_reported_fraud`, `community_fraud_rate`) and `GraphSAGE` training targets at snapshot $S$ only observe fraud seeds with `reported_at < S`.
3. **Evaluation Against True Ground Truth**: While *models and features* only ever see delayed `reported_at` labels, *offline benchmark scoring* (`evaluate.py`) on Test Regimes 1 and 2 evaluates predictions against complete `ground_truth_eval.parquet` so catching unreported mule hops is accurately rewarded (not penalized as a false positive!).

### 6.2 Four-Tier Ablation Ladder
Every model is evaluated under the identical cost matrix and **100 alerts/day** review budget:
* **Model 0 — Deterministic Rules Engine**: Industry-standard threshold rules (e.g., `BLOCK` if `failed_auth_15m >= 3 AND new_device AND amount > $500`; `REVIEW` if `txn_count_5m >= 5` or `first_time_payee AND amount > $1,000`).
* **Model 1 — Tabular LightGBM**: Trained on Groups A–D (40 online tabular features) + Isotonic calibration.
* **Model 2 — Tabular + Explicit Graph LightGBM**: Adds Group E (PageRank, BFS fraud distance, Leiden community fraud rate).
* **Model 3 — Full Hybrid (Tabular + Explicit Graph + GraphSAGE LightGBM)**: Adds Group F (inductive `GraphSAGE` embeddings, mule probability, and payer-payee cosine similarity).

### 6.3 Expected-Cost Math & Analyst Alert Budget ($K = 100\text{/day}$)
Using calibrated probability $p = \hat{P}(\text{fraud} \mid x)$ and transaction amount $A$. *The `$` constants below are illustrative placeholders; the real values are set in EGP in `configs/decision_policy.yaml` and documented as assumptions (see §0.9).*
* $C(\text{APPROVE} \mid p, A) = p \cdot (A + \$15.00)$ *(100% principal loss + `$15` dispute/chargeback fee)*
* $C(\text{REVIEW} \mid p, A, \lambda) = (\$4.50 + \lambda_{\text{queue}}) + (1 - p)(\$1.50 + 0.005A) + p(1 - 0.92)(A + \$15.00)$ *(`$4.50` analyst unit cost + shadow price $\lambda_{\text{queue}}$ + delay friction on good users + 8% analyst miss rate)*
* $C(\text{BLOCK} \mid p, A) = (1 - p)(\$12.00 + 0.03A)$ *(`$12` support/churn penalty + 3% lost lifetime/interchange value on false declines)*

The system selects $a^* = \arg\min_{a \in \{\text{APPROVE, REVIEW, BLOCK}\}} C(a \mid p, A, \lambda_{\text{queue}})$, where the Lagrangian dual shadow price $\lambda_{\text{queue}} \ge 0$ is solved via bisection on the validation/rolling 24h stream so $\mathbb{E}[\#\text{REVIEW}/\text{day}] = 100$.

### 6.4 Mandatory Evaluation Metrics (Zero "Accuracy" Reporting)
1. **PR-AUC** (with 95% stratified day-block bootstrap confidence intervals).
2. **Transaction Recall @ 100 Alerts/Day** and **Dollar Recall (Value Detection Rate) @ 100 Alerts/Day** ($\sum_{\text{caught}} A_i / \sum_{\text{all fraud}} A_i$).
3. **Precision @ 100 Alerts/Day** (analyst hit rate in the review queue).
4. **False Positive Decline Rate (FPDR)** on `BLOCK` decisions (target `< 0.15%` of legitimate transactions).
5. **Net Money Saved ($ / 30 days)** vs. No-Defense and vs. Rules Baseline (Fraud Dollars Prevented $-$ False-Decline Friction Costs $-$ Review Queue Friction & Analyst Labor Costs).
6. **Expected Cost Curve**: Total business cost ($/day) plotted across daily analyst alert budgets $K \in [50, 100, 250, 500, 1000]$.
7. **Scenario Breakdown Matrix**: Recall @ 100 alerts/day disaggregated across `ATO`, `CARD_TESTING`, `MULE_HOP_2_4`, and `APP_SCAM`.
8. **Adversarial Drift Resilience**: Metrics compared across Stationary (Days 60–74), Post-Drift Static Model (Days 75–82), and Post-Retrain Recovered Model (Days 83–90).

---

## 7. Portfolio Showcase (README / CV) & Stretch Goals

### 7.1 What to Feature Prominently in `README.md`
1. **Above-the-Fold 45-Second Demo GIF**:
   * *0–10s*: `docker compose --profile demo up -d` terminal boot + Grafana live dashboard showing live RPS, p99 latency and PSI drift gauges.
   * *10–28s*: Switch to Streamlit Analyst Queue $\rightarrow$ open high-value `EGP 18,500` P2P transfer flagged for `REVIEW` $\rightarrow$ show plain-English TreeSHAP waterfall + **interactive PyVis 2-hop graph** revealing a 3-hop mule chain funneling toward a cash-out agent.
   * *28–45s*: Click `[Confirm Fraud — Block & Freeze]` $\rightarrow$ live log pane shows Redpanda `events.labels` consumed in `< 1s` and the mule's final `EGP 17,900` `WALLET_CASH_OUT` automatically `BLOCK`ed.
2. **System Architecture Mermaid Diagram**: Showing the dual-speed real-time Redis/ONNX hot path (`<50 ms`) and nearline Redpanda/PyG GraphSAGE loop, plus the HITL feedback arc.
3. **Headline Ablation & Business Impact Table** (format your real run outputs like this):

| Model / Policy (Evaluated on OOT Stationary Test, $K=100$ reviews/day) | PR-AUC | Txn Recall @ Budget | Dollar Recall @ Budget | Mule-Hop Recall | Precision @ Queue | Net Saved vs. Rules ($/30d) | Serving p99 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M0: Deterministic Rules** | TBD | TBD | TBD | TBD | TBD | Baseline | TBD |
| **M1: Tabular LightGBM** | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| **M2: + Explicit Graph** | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| **M3: + GraphSAGE + Cost-Optimal Policy** | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

> Fill only from real runs (`make evaluate`), with confidence intervals. Add the Phase 2b real-data rows.

4. **Drift & Retraining Recovery Plot**: A two-panel matplotlib chart: Score PSI over time with the drift onset (Day 75) and the retraining point, and Recall@Budget for the static vs. retrained model. Numbers come from the run.

### 7.2 CV Bullet Templates (fill `[...]` only with measured results)
* *Built an end-to-end real-time fraud detection system for instant payments (Redpanda, Redis, FastAPI, ONNX Runtime) serving [N] RPS at [X] ms p99, with tested offline/online feature parity.*
* *Combined GraphSAGE embeddings and fraud-seeded PageRank with calibrated LightGBM to detect money-mule rings; measured [+X pp] mule-hop recall over a tabular baseline under label-delay-aware temporal splits, then tested the idea on two public datasets, where the gain was not confirmed, and reported it.*
* *Designed an expected-cost decision engine under a fixed analyst alert budget, an analyst console with SHAP reason codes and fraud-ring graphs, and drift-triggered retraining.*

### 7.3 High-Value Stretch Goals (Implement After Core Phases Pass)
1. **Asynchronous LLM Analyst Case Copilot**: Run a local quantized model (`Qwen2.5-3B-Instruct` via Ollama or structured API call) inside `sink_consumer.py` *only* for queued `REVIEW` cases (~100/day, zero hot-path latency impact) to synthesize raw JSON features, TreeSHAP attributions, and 2-hop ego-graph paths into a concise 3-bullet Suspicious Activity Report (SAR) brief in Streamlit.
2. **Epistemic-Uncertainty Active Learning Budget Split**: Reserve 90% of the daily analyst budget ($225$ cases) for highest Expected Value of Review ($\text{VoR}$), and allocate 10% ($25$ cases) via ensemble tree-variance exploration on high-amount `APPROVE`-borderline transactions to eliminate model blind spots and accelerate adaptation to novel scam tactics.
3. **Dynamic Step-Up Friction Action (`CHALLENGE_BIO`)**: Expand the 3-action cost matrix to 4 actions by adding an automated biometric/liveness step-up challenge (`$0.40` friction cost, catches 85% of ATOs, 0% of social-engineering APP scams where the victim themselves authenticates), demonstrating nuanced domain distinction between unauthorized ATO and authorized push-payment fraud.

---

## 8. Top Pitfalls & How This Plan Avoids Them

| # | Pitfall | How This Plan Eliminates It |
| :- | :--- | :--- |
| **1** | **Future Label Leakage (`is_fraud` Time Travel)**: Training on frauds that occurred before $T_{\text{train}}$ whose chargebacks actually arrived *after* $T_{\text{train}}$, inflating offline PR-AUC by 10–20%. | `fraud_labels` stores both `event_ts` and `reported_at`. Dataset builders enforce `reported_at <= cutoff_ts`, leaving in-flight unreported frauds labeled `0` at training time. |
| **2** | **Graph Temporal & Seed Leakage**: Computing PageRank, communities, or GNN message passing on the full static transaction graph leaks future edges and future fraud hubs into past transactions. | Causal rolling graph snapshots (`edge.event_ts < snapshot_ts` and `seed.reported_at < snapshot_ts`) joined via DuckDB `ASOF JOIN`, guarded by perturbation tests in `tests/test_no_leakage.py`. |
| **3** | **Offline/Online Train-Serve Skew**: Writing Pandas/SQL `rolling()` windows for training and rewriting approximate counters in Redis for serving causes silent threshold drift in production. | One shared `FeatureProcessor` class computes all 40 online features against an abstract `StateBackend` (`InMemoryBackend` offline, `RedisBackend` online), verified bit-for-bit (`1e-6`) by `test_feature_parity.py`. |
| **4** | **Current-Event Self-Inclusion**: Updating Redis velocity counters *before* reading features leaks the current transaction into its own baseline (e.g., `zscore` attenuated by itself). | Strict **Read-Before-Write** execution inside `atomic_velocity.lua` and `InMemoryBackend`: window queries strictly evaluate `[event_ts - W, event_ts)` prior to state mutation. |
| **5** | **GNN Neighborhood Explosion Blowing `<50 ms` p99**: Synchronous 2–3 hop SQL/graph queries hit high-degree merchants or hubs and stall FastAPI workers for hundreds of milliseconds. | Decoupled two-tier architecture: `graph_worker.py` updates inductive `GraphSAGE` embeddings every 1 min off the critical path; FastAPI reads precomputed embeddings from Redis in `O(1)` (~2 ms). |
| **6** | **Uncalibrated Probabilities in Expected-Cost Math**: Using `scale_pos_weight` or raw GBDT log-odds distorts probability magnitudes by 5–20x, causing cost-matrix formulas $p \cdot A$ to over-block wildly. | LightGBM trains with standard unweighted log-loss (`is_unbalance=False`) to preserve natural log-odds, followed by out-of-time **Isotonic Regression** calibration verified by Brier score & reliability curves. |
| **7** | **Synchronous TreeSHAP Starving CPU Under Load**: Computing SHAP attributions on 100% of `APPROVE` traffic burns ~80% of serving CPU. | ONNX Runtime (`intra_op_num_threads=1`) scores 100% of traffic in `<1 ms`; `TreeExplainer` runs *only* on the ~1.5% of requests classified as `REVIEW` or `BLOCK`. |
| **8** | **WSL2 Cross-OS Filesystem & Docker Desktop Bloat**: Keeping code under `/mnt/c/Users/...` slows Docker volume mounts and Parquet builds by 10–20x while Docker Desktop starves laptop RAM. | Phase 0 places the repo on native WSL2 `ext4` (`~/projects/fraud-detection`), caps WSL2 memory in `.wslconfig`, and runs lightweight native Linux `docker-ce` + Redpanda (512 MB cap). |

