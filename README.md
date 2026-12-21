# Real-Time Fraud Detection for Instant Payments

Fraud detection for instant transfers and mobile wallets, with graph-based detection of money-mule
rings. See [PLAN.md](PLAN.md) for the full design.

**Status:** Phase 0 (environment and repository setup). No results yet; every number in this README
will come from a real, reproducible run.

## Quick start (WSL2 / Linux)

```bash
make setup          # local CUDA training env (use EXTRA=cpu on a machine without an NVIDIA GPU)
make check          # ruff + mypy + pytest
make gpu-check      # shows whether PyTorch sees the GPU
make up             # Redpanda, Redis, Postgres (waits until healthy)
make down
```
