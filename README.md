# Real-Time Fraud Detection for Instant Payments

Fraud detection for instant transfers and mobile wallets, built around the problems that make fraud
hard in practice: labels that arrive days late, fraudsters who change tactics, and a review team that
can only look at so many cases a day. Section 0 of [PLAN.md](PLAN.md) records the decisions, test protocols and
results, in the order they were made; the rest of that file is the original design, kept as an archive.

**Status:** complete: simulator, point-in-time features, baselines, graph features,
GraphSAGE, checks on two public datasets, live scoring over HTTP and Redpanda, the review budget, the
analyst dashboard, live feedback, drift detection with automatic retraining, monitoring, and a demo in Docker.

![Forty seconds of the running system: one command starts it, fraudsters change their tactics, a new model takes over, and an analyst freezes a mule account whose next withdrawal is blocked](docs/demo.gif)

*Recorded from [the demo below](#see-it-run) and sped up: 500 payments a second, simulated data. For the last scene the payments were
paused while the analyst decided, and the reviews of earlier days had been settled beforehand.*

## See it run

With nothing installed but Docker (Compose 2.24 or newer):

```bash
docker compose -f docker-compose.demo.yml up --build -d
```

This starts the whole system and sends it 250 payments a second, a simulated day every minute and a half. Fraudsters
change their tactics after the first day. The system is not told. About six minutes in, its alarm rings, and it
trains a new model, tests it against the old one and switches without a restart.

| | |
| :--- | :--- |
| Grafana: what the system does and what happens to the money | http://localhost:3000 |
| Dashboard for analysts, where you can judge cases yourself | http://localhost:8501 |
| Scoring API | http://localhost:8000/docs |

![Grafana: the share of frauds stopped falls after the change of tactics, and a new model goes into service](docs/grafana.jpg)

The first start took 8 minutes on a laptop, plus the time to download the base images: 3.5 to build, and 4 to
simulate 90 days, train the first model and load 73 days of history. Later starts take 16 seconds and begin the story again. It needs about 4 GB of
memory. Everything listens on your own computer only. `docker compose -f docker-compose.demo.yml down -v` removes it all.
On WSL2, keep a terminal open: WSL shuts down when nothing runs in it, and the demo with it.

## Results so far

**Does the payment graph help?** In our simulator yes, most of all after fraudsters change tactics. On two
public datasets [we could not confirm it](#on-data-we-did-not-design). In money it saved 4.7% more, less than
[the 5% we had asked for](#which-payments-should-an-analyst-see), so the live system runs without it.

### In the simulator

Mean over five simulated worlds (simulator v1), trained on days 15-42, **100 alerts per day**.
Brackets are 95% intervals of the paired difference to the tabular model.

| | Rules | Tabular LightGBM | + graph features | + GraphSAGE | Perfect ranking |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Recall, days 60-74 (same tactics) | 29.1% | 60.4% | 63.0% | 63.3%, **+2.9** [1.0, 4.8] | 66.4% |
| Recall, days 75-90 (tactics changed) | 4.8% | 45.2% | 52.0% | 57.8%, **+12.6** [10.2, 15.0] | 81.4% |
| PR-AUC, days 60-74 | 0.330 | 0.894 | 0.942 | 0.946 | 1 |
| PR-AUC, days 75-90 | 0.017 | 0.472 | 0.578 | 0.647 | 1 |
| Net saved per day, days 60-74 (EGP) | 60,980 | 123,818 | 135,036 | 122,643 | |
| Net saved per day, days 75-90 (EGP) | -4,968 | 56,352 | 72,379 | 49,741 | |

- **A plain list of reported accounts is not enough.** Adding only counts of earlier fraud reports
  changed recall by +0.0 and +0.5 points, both within noise. The gain comes from the graph.
- **GraphSAGE trades victims for mules.** After the change of tactics it catches 79% of mule transfers
  instead of 65%, but 38% of scam payments instead of 59%. Mule transfers move money that was already
  stolen, so our savings figure does not count them, and it falls by 22,638 EGP a day compared with
  graph features alone [12,313, 32,963]. That is why alerts are now
  [ranked by money](#which-payments-should-an-analyst-see).
- **How it was tested:** the measure, the seeds and the windows were
  [written down first](PLAN.md) (section 0, items 16 and 17), design choices used two other worlds,
  and the models for the five were trained once. The savings comparison was not in that protocol; it
  was added after seeing the results.

There are more frauds than alerts on most days, so even a perfect model cannot reach 100% recall. All
numbers: [phase2_graph.md](reports/phase2_graph.md) for this comparison and
[phase1_baseline.md](reports/phase1_baseline.md) for the baseline on seed 42.

### On data we did not design

The same questions on two public datasets, again with the protocol written first (PLAN.md section 0,
items 19 and 20) and the test periods scored once. PR-AUC, with 95% intervals of the difference:

| Dataset and test period | Without graph | With graph | Difference |
| :--- | ---: | ---: | ---: |
| Elliptic (Bitcoin), steps 35-42 | 0.746 | 0.678 | -0.068 [-0.192, +0.010] |
| Elliptic, steps 43-49, after a large dark market closed | 0.027 | 0.040 | +0.013 [+0.006, +0.026] |
| IEEE-CIS (card payments), days 136-182 | 0.678 | 0.677 | -0.001 [-0.006, +0.003] |

On IEEE-CIS both models also know each card's earlier fraud reports.

- **The graph gain did not carry over.** On Elliptic it made recall at 100 alerts worse before the
  market closed (-9.5 points [-20.7, -2.7]). The small gain afterwards is not the graph's either: a network
  that sees no links does as well, and every model is close to useless there. On IEEE-CIS, links
  between cards through shared devices and addresses added nothing.
- **These are not perfect tests of the idea.** Neither dataset has transfers between accounts together with
  dated fraud reports, which is what our graph uses. IEEE-CIS also comes with the publisher's own counts of
  linked cards and addresses, which the model without a graph sees too. So the simulator result is
  unconfirmed, not disproved, and we do not claim it would hold at a bank.
- **A leak worth 0.17 PR-AUC.** Elliptic's publishers warned in December 2026 that many of its columns contain
  the future. Using them raises PR-AUC from 0.746 to 0.914. We use only the columns they do not flag and
  leave out the dataset's own neighbour columns too.
- **A label rule that looks like skill.** On IEEE-CIS, knowing a card's earlier reports adds 0.205. But the
  organisers label linked payments after a report as fraud by rule. On cards without a known report
  the gain is 0.017.
- **What did carry over:** the tabular recipe. On IEEE-CIS it catches 48% of frauds with 100 alerts a day
  without using any reports, and its calibrated probabilities average 3.7% against a real rate of 3.4%.

Full tables: [phase2b_elliptic.md](reports/phase2b_elliptic.md) and
[phase2b_ieee.md](reports/phase2b_ieee.md).

### Which payments should an analyst see?

An analyst team can look at 100 payments a day. The usual way is to send the 100 most suspicious ones. We
send the ones where a review saves the most money, and block automatically where that is cheaper still.
A live system cannot wait for the end of the day to pick its best 100, so a review has a price that moves
during the day: it rises when the budget runs down too fast. It uses only past days.

Net EGP saved a day by the tabular model, on five new worlds used for nothing else, days 60-90:

| Policy | Net saved | Gain, 95% interval |
| :--- | ---: | ---: |
| Most suspicious first | 116,200 | |
| Most money saved first | 131,251 | +15,050 [+7,151, +22,949] |
| Most money saved first, with automatic blocking | 144,025 | +27,825 [+17,485, +38,164] |

![Money saved per day against the number of reviews allowed: 121,757 EGP without analysts, 144,025 with 100 reviews, and flat from 250 on](docs/money_by_budget.png)

- **A larger team would hardly pay.** Without any analyst, automatic blocking alone saves 121,757 EGP a day; 100
  reviews add 22,268 [+16,321, +28,215]. Allowing 250 adds 2,895 more, which is not certain
  [-214, +6,004]. Beyond that nothing changes, because only about 210 payments a day are worth a review.
- **The live price costs almost nothing.** Picking the best 100 with hindsight would save 0.2% more. No day
  went above 101 reviews.
- **The graph model just missed.** Graph features save 6,828 EGP a day more [+1,850, +11,806], a real
  gain of 4.7%. The rule written before the test asked for 5%, because a live graph service has a cost of
  its own. So the tabular model stays. With GraphSAGE added, no gain is certain (+1,988 [-5,617, +9,593]).
- **In favour of the graph:** it would also decline fewer honest payments, 6 a day instead of 16. That was not
  part of the rule, so it did not count.
- **Counting stolen money once.** The same stolen pound passes through six to ten mule transfers. The
  evaluation follows it from account to account, so stopping it twice is not paid twice.

The costs of reviewing, delaying and declining are [our assumptions](configs/decision_policy.yaml). Protocol:
PLAN.md section 0, items 24 and 25. Full table: [phase4_policy.md](reports/phase4_policy.md).

### Are the probabilities right?

The policy multiplies money by the probability of fraud, so that number has to mean something. It is too low:

![Predicted against real share of fraud: both periods lie above the diagonal, the one after the change of tactics much further](docs/probabilities.png)

- **The model expects what gets reported.** On days 60-74 its probabilities add up to 97% of the frauds that were ever
  reported, but only 65% of all frauds, because nobody reports the rest. After the change of tactics it is
  37% of all frauds.
- **Brier skill** (1 is perfect, 0 is no better than always predicting the average) is 0.65 before the change and 0.25
  after it.
- **Better probabilities would not save more here.** Corrected in hindsight with the truth, they would have cost 9,732 EGP a
  day [3,778, 15,686]. The policy weighs each payment alone, so it counts stolen money again each time a mule
  moves it on, and with higher probabilities it blocks 74 honest payments a day instead of 16. The low
  probabilities happen to hide that weakness of the policy.

This was measured last, on worlds used before, so no setting was changed because of it. Full table, with the budgets above:
[probabilities_and_budget.md](reports/probabilities_and_budget.md).

### When fraudsters change tactics

On day 75 account thieves, card testers and mules change their methods, and the model loses over half of what it
saved. Every evening the system compares how many of the lately reported frauds it had stopped with what is
usual. When that falls by 30%, it trains a **Challenger**. The Challenger has to save more money than the
live model, the **Champion**, on five days it has not seen; only then does it go live.

Net EGP saved a day after the change (days 75-90), on ten new worlds scored once:

| | Net saved | Gain, 95% interval |
| :--- | ---: | ---: |
| Never retrained | 87,592 | |
| Retrained on alarm | 98,759 | +11,167 [+3,290, +19,043] |
| Retrained every 7 days | 97,576 | +9,984 [+4,568, +15,400] |

![The drift of the scores stays near zero while the share of frauds found falls; with retraining it recovers](docs/drift.png)

- **Retraining helps, but it does not undo the damage.** Before the change the system saved 203,670 a day.
  The new frauds are harder in themselves, and nobody can learn from them before they are reported.
- **One world stands out.** Nine of ten gained and one lost 2.3%. World 23 alone gained 55%; without it, the mean
  gain is 9.4% instead of 12.7%.
- **The alarm is no better than a calendar.** The difference is +1,183 [-4,069, +6,435]. The alarm also rang
  without a reason on 20 of 150 evenings, although it never did in development. That cost no money,
  because a Challenger still has to win.
- **The usual drift alarm saw nothing.** PSI of the scores, the standard measure, stayed under 0.03 in
  development when 0.2 counts as drift: fraud is half a percent of payments, too little to move the
  whole distribution. PSI of the features rang all the time, because customer histories grow.
- **Late reports are corrected, not waited for.** A fraud reported after two days stands for the similar ones
  whose report is still on its way. In development this beat waiting a week for the labels, and beat adding
  early reports without a correction by far.
- **The contest matters.** It refused all 14 Challengers of the worst recipe, which would have blocked 3
  to 14 times as many payments.
- **Switching without a restart.** In a live replay over day 75, training, contest and switch took 27 s, and
  24,671 requests went through it without an error. One command puts the previous model back.

There is only one kind of drift here, and we designed it. Protocol, choices and result: PLAN.md section 0,
items 29 to 31. Full table: [phase5_retraining.md](reports/phase5_retraining.md).

### Live scoring

500 payments a second for 60 seconds, three runs, with 30 days of history in Redis:

| | p50 | p95 | p99 | Errors |
| :--- | ---: | ---: | ---: | ---: |
| Worst run | 1.2 ms | 2.8 ms | 4.3 ms | 0 of 90,000 in all runs |
| Target, set beforehand | < 10 ms | < 25 ms | < 50 ms | 0 |

Requests leave on a fixed schedule and the clock starts when each was due, so a stalled server cannot hide
its queue. Everything ran on one laptop, without a network in between ([details](reports/phase3_latency.md)).

- **What 610 missing decisions led to.** One earlier measurement found only 94,390 of 95,000 decisions on the topic. The API
  refused a payment at once when all its 100 connections to Redis were busy, instead of letting it wait, and the
  load test did not count refusals during its warm-up. Freezing Redis for 1.6 s in the warm-up gave the same picture:
  no error reported, 734 decisions missing, and exactly 734 payments refused. Nothing that was answered got
  lost. The logs of the first case are gone, so this is its likely cause, not a proven one. Payments now wait up to a second:
  a freeze of 0.8 s refuses none, 306 before.
- **The same features live as in training.** Over 5,000 payments after 10 days of history, all 210,000 values
  from Redis were bit-identical to the training pipeline's. A test in CI checks 1,000 payments.
- **A crash changes nothing.** With the stream worker and the database writer killed half way through
  20,000 payments, each payment was stored once, with the score of a run that never crashed.
- **What that test caught:** with payments split over three partitions by payer, one score in six was
  wrong whenever a backlog built up, even without a crash. A payment also depends on its *payee's* history,
  and no key keeps both together. Payments now share one partition. The price is a single active worker,
  which handles about 1,000 payments a second.
- **No history, no guess.** If Redis loses its data, the API answers 503. Otherwise every customer would
  look new.
- **The budget holds live too.** Over four simulated days sent through the real services, reviews came to
  104, 101, 100 and 99 a day. The first day had no history to set a price from and used a fixed one.

### What the analyst sees and changes

![The analyst dashboard: a queue, one open case with its reasons, and the payments around it](docs/dashboard.jpg)

This is a real case from a trial run: an account that sends three transfers within 12
minutes, from a device it never used, at 76 times its usual amount. All data is simulated.

- **Made for the common case.** About 7 in 8 reviews are honest payments. Clearing one takes a single key
  and the next case opens. A second press within a second is ignored, so no case is decided unseen.
- **Reasons as facts.** The model's features are turned into sentences, with how much each raised the score.
- **A verdict acts at once.** The analyst can freeze the accounts or the device behind a fraud. In a
  trial with 14 confirmed frauds, scoring knew within 0.25 s. A test in CI runs the whole loop on real services:
  confirm one transfer of a mule chain, and the next one is blocked.
- **No verdict is lost.** PostgreSQL holds the truth and a small program copies it to Redis and Redpanda. If
  Redis loses its data, the freezes come back by themselves.
- **Mistakes can be undone.** Verdicts are only added, and the newest counts. If two analysts answer the same
  case, the second is told.
- **What the trial caught:** for card testing, the dashboard first suggested freezing the payer. That is
  the victim, whose own small payments were then declined. It now suggests only the device.
- **Labels keep their origin.** Analysts only judge payments the model already doubted, so their labels are
  not a fair sample. Each stays linked to the score and price that chose it, for retraining to use.

How much money the freezes save has not been measured. There is no login: the dashboard and its API only
listen on your own computer.

### Watching it

- **Two clocks, two sources.** Prometheus knows what the programs do now. What happened to the money comes
  from PostgreSQL, on the clock of the payments, so a replay that runs a day in 90 seconds and a restart
  cannot distort it. Each has its own dashboard.
- **Eight alerts, each with a reason.** A program that is down or hangs, failed or slow answers, a backlog, lost
  decisions, a full Redis, and changed fraud. The rules have tests of their own in CI.
- **Tried by breaking it.** With the stream worker stopped for 45 seconds, two alerts rang, the API kept
  answering, and the 5,000 waiting payments were worked off in about 15 seconds after its return.
- **What the demo caught:** the program that writes decisions used a whole CPU core, because explaining a
  handful of payments woke up 20 threads each time. With one thread it uses a fifth.
- **CI starts the demo too,** on an empty machine, and checks that every panel of both dashboards shows data.

### How far to trust this

We designed the simulated data, so its numbers compare models with each other and do not predict
performance at a bank. Two earlier drafts of the simulator scored
0.99 and 0.95 because honest users were too easy to tell from fraudsters. The simulator was then
fixed against written [realism criteria](PLAN.md) (section 0.13, checked by `make realism`) that never
look at a model score, and frozen; the one later change corrected a data bug. The mule rings the graph
finds are also ones we designed, and its gain did not show up on public data.

## How it works

```mermaid
flowchart LR
    SIM["Simulator<br/>2.1M payments, 90 days"] --> TX[(payments)]
    SIM --> LB[(late fraud labels)]
    SIM --> GT[(ground truth)]
    TX --> FP["FeatureProcessor<br/>42 features"]
    TX --> G["Graph features + GraphSAGE<br/>33 features"]
    LB -->|"only after each report arrives"| G
    G --> TR
    FP --> TR["LightGBM + calibration"]
    LB -->|"only labels known<br/>at the training cut-off"| TR
    TR --> EV["Evaluation"]
    GT -->|"evaluation only"| EV
```

The live system:

```mermaid
flowchart LR
    CALLER["Caller that waits"] --> API["FastAPI /v1/score"]
    P[["Redpanda<br/>payments"]] --> W["Stream worker"]
    API <-->|"one atomic script:<br/>read history, then record"| R[("Redis")]
    W <--> R
    API --> D[["Redpanda<br/>decisions"]]
    W --> D
    D --> S["Sink<br/>adds SHAP reasons"] --> PG[("PostgreSQL")]
    PG --> B["Budget controller"] -->|"price of a review"| R
    PG --> T["Retrainer<br/>alarm, contest"] --> REG[("Model registry")]
    REG -->|"live model"| API & W
    PG <--> RA["Analyst API"] <--> UI["Dashboard<br/>Streamlit"]
    PG --> F["Feedback worker"] -->|"frozen accounts and devices"| R
    API & W -->|"metrics"| M["Prometheus<br/>alerts"] --> GR["Grafana"]
    PG -->|"read only"| GR
    F --> L[["Redpanda<br/>labels"]]
```

The API and the worker run the same code: features, LightGBM in ONNX Runtime, then approve, review or block
by expected cost.

- **Simulator:** 30,000 accounts with salaries, rent, contacts, sellers and savings circles
  (gam'eya), plus four frauds: account takeover, authorised push payment scams, card testing and
  mule chains. Small traders behave much like mules on purpose. Fraudsters change tactics on day 75.
- **No leakage:** a feature sees only what happened strictly before the payment. Tests change the
  future and check that past features stay identical.
- **Late labels:** each fraud is reported after a random delay, or never (about a third). Labels
  get at least 7 days to arrive before training or calibration uses them.
- **Graph:** accounts, merchants and devices linked by payments and logins. Features include PageRank from
  reported accounts, distance to them, how far money has already travelled that day, and shared devices.
  GraphSAGE reads the latest links two steps out and never sees an identity, so it can score
  an account it has never met. It sees the graph as of the last full minute, as a live system would.
- **Honest stacking:** GraphSAGE scores used to train LightGBM come from networks that did not train on
  those days.
- **One feature definition:** the offline pipeline and the live services share the same code; only the
  store behind it differs, and tests compare the two.
- **Retries are safe:** Redis remembers each transaction for an hour. The same request gets the same answer
  and counts once; a reused id with other content is refused.

## Where things are

| | |
| :--- | :--- |
| `src/fraud_detection/simulator` | the simulated world: accounts, payments, frauds and late reports |
| `src/fraud_detection/features` | the 42 features, with their state in memory or in Redis |
| `src/fraud_detection/graph` | graph features and GraphSAGE |
| `src/fraud_detection/models` | rules, LightGBM, evaluation, retraining and the model registry |
| `src/fraud_detection/decisioning` | costs, and the price of a review |
| `src/fraud_detection/serving`, `stream` | the scoring API, and the programs around Redpanda |
| `src/fraud_detection/review`, `monitoring` | the analyst API and dashboard; drift signals and metrics |
| `src/fraud_detection/external` | the checks on Elliptic and IEEE-CIS |
| `src/fraud_detection/common` | event types and settings that all of them share |
| `configs`, `deploy`, `scripts` | settings; Docker, Prometheus and Grafana; load test, charts and checks |
| `reports`, `docs`, `tests` | generated results; pictures; tests |

## Quick start (WSL2 / Linux)

```bash
make setup          # EXTRA=cpu on a machine without an NVIDIA GPU
make check          # ruff + mypy + pytest
make gpu-check      # shows whether PyTorch sees the GPU
make pipeline       # simulate -> features -> realism -> train -> evaluate -> export, about a minute
make hybrid         # graph features, GraphSAGE, the combined model and its ONNX export
make compare        # the five-world comparison above, about 20 minutes on a laptop GPU
make elliptic ieee  # the public datasets, once downloaded (see below)
make policies       # five new worlds, the review budget and the graph decision, about 20 minutes
make retraining     # ten new worlds, retraining after the change of tactics, about 45 minutes
make measures plots # after those two: probabilities, review budgets and the charts, under a minute
```

The live system, after `make pipeline`:

```bash
make up             # Redpanda, Redis and PostgreSQL in Docker; make down stops them
make load-state     # 60 days of payments into Redis, about two minutes
make live           # everything: scoring API on http://localhost:8000/docs, workers and the
                    # dashboard on http://localhost:8501
make replay         # in a second terminal: sends the payments after day 60, 30 a second
                    # to see a retraining: `make load-state LIVE_DAY=73`, `make live` and
                    # `make replay LIVE_DAY=73 TPS=800`; the alarm comes after about two minutes
make rollback       # the model before this one goes live again and stays until `make resume`
make demo           # the whole system in Docker, as above; demo-check tests it, demo-down stops it
make check-alerts   # tests of the alert rules
make load-test      # the latency table; first `make seeds SEEDS=101`
```

Training all five GraphSAGE networks takes about 2 minutes on an RTX 4050 laptop GPU. One epoch takes
4.2 s there and 30.9 s on the laptop's CPU (10 threads). Everything also runs without a GPU.

**Public datasets.** Neither may be redistributed, so they are not in this repository. Unpack them into
`data/external/`, which git ignores:

- `elliptic/`: the three CSV files of the
  [Elliptic Data Set](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) (CC BY-NC-ND 4.0).
- `ieee/`: `train_transaction.csv` and `train_identity.csv` from
  [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection/data)
  (non-commercial use, after accepting the competition rules).

## License

[MIT](LICENSE) for the code. The public datasets keep their own terms, given above.
