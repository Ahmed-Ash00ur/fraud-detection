# Real-Time Fraud Detection for Instant Payments

Fraud detection for instant transfers and mobile wallets, built around the problems that make fraud
hard in practice: labels that arrive days late, fraudsters who change tactics, and a review team that
can only look at so many cases a day. See [PLAN.md](PLAN.md) for the full design.

**Status:** Phase 1 is complete: simulator, point-in-time features, baselines and a scoring API.
Next: graph features and a GraphSAGE model for money-mule rings.

## Results so far

Simulator v1, seed 42, trained on days 15-42, **100 alerts per day**.

| | Rules | LightGBM | Perfect ranking |
| :--- | ---: | ---: | ---: |
| PR-AUC, days 60-74 (same tactics) | 0.383 | 0.894 | 1 |
| Recall, days 60-74 | 32.4% | 63.1% | 67.7% |
| PR-AUC, days 75-90 (fraudsters changed tactics) | 0.013 | 0.433 | 1 |
| Recall, days 75-90 | 4.7% | 42.5% | 80.5% |

There are more frauds than alerts on most days, so even a perfect model cannot reach 100% recall.
Confidence intervals, a breakdown by fraud type and other budgets are in
[reports/phase1_baseline.md](reports/phase1_baseline.md).

**Read these numbers with care.** The data is synthetic and we designed it, so they compare models
with each other and do not predict performance at a bank. Two earlier drafts of the simulator scored
0.99 and 0.95 because honest users were too easy to tell from fraudsters. The simulator was then
fixed against written [realism criteria](PLAN.md) (section 0.13, checked by `make realism`) that never
look at a model score, and frozen; the one later change corrected a data bug. Results also move from
seed to seed: over five seeds, PR-AUC was 0.89 ± 0.02 before the change of tactics and 0.47 ± 0.05
after it (mean ± standard deviation). Validation on public datasets is planned (Phase 2b).

## How it works

```mermaid
flowchart LR
    SIM["Simulator<br/>2.1M payments, 90 days"] --> TX[(payments)]
    SIM --> LB[(late fraud labels)]
    SIM --> GT[(ground truth)]
    TX --> FP["FeatureProcessor<br/>42 features"]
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
- **One feature definition:** the offline pipeline and the API share the same code, and a test checks
  that their scores match exactly.

## Quick start (WSL2 / Linux)

```bash
make setup          # EXTRA=cpu on a machine without an NVIDIA GPU
make check          # ruff + mypy + pytest
make gpu-check      # shows whether PyTorch sees the GPU
make pipeline       # simulate -> features -> realism -> train -> evaluate, about a minute
make serve          # scoring API on http://localhost:8000/docs
make up             # Redpanda, Redis, Postgres (used from Phase 3); make down stops them
```
