# Real-Time Fraud Detection for Instant Payments

Fraud detection for instant transfers and mobile wallets, built around the problems that make fraud
hard in practice: labels that arrive days late, fraudsters who change tactics, and a review team that
can only look at so many cases a day. See [PLAN.md](PLAN.md) for the full design.

**Status:** Phases 1, 2 and 2b are complete: simulator, point-in-time features, baselines, a scoring API,
graph features, GraphSAGE and checks on two public datasets. Next: streaming.

## Results so far

**Does the payment graph help?** In our simulator yes, most of all after fraudsters change tactics. On two
public datasets [we could not confirm it](#on-data-we-did-not-design).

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
  graph features alone [12,313, 32,963]. Ranking alerts by expected loss instead of probability is the
  next thing to try (Phase 4).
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
    TR --> API["FastAPI /v1/score"]
    FP -->|"same code"| API
    API --> D["approve / review / block<br/>by expected cost"]
```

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
- **One feature definition:** the offline pipeline and the API share the same code, and a test checks
  that their scores match exactly. The API serves the tabular model; live graph features come in Phase 3.

## Quick start (WSL2 / Linux)

```bash
make setup          # EXTRA=cpu on a machine without an NVIDIA GPU
make check          # ruff + mypy + pytest
make gpu-check      # shows whether PyTorch sees the GPU
make pipeline       # simulate -> features -> realism -> train -> evaluate, about a minute
make hybrid         # graph features, GraphSAGE, the combined model and its ONNX export
make compare        # the five-world comparison above, about 20 minutes on a laptop GPU
make elliptic ieee  # the public datasets, once downloaded (see below)
make serve          # scoring API on http://localhost:8000/docs
make up             # Redpanda, Redis, Postgres (used from Phase 3); make down stops them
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
