# Phase 3: API latency

500 payments a second for 60 seconds, 3 runs after a 10-second warm-up. 2 API processes. Consecutive payments of a simulated world, with 30 days of history in Redis.
Milliseconds from the moment a request was due to be sent until its answer was read.

| Run | Rate | Errors | p50 | p95 | p99 | p99.9 | max | p50 in the API | p99 in the API |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 500/s | 0 of 30000 | 1.26 | 2.52 | 3.54 | 5.23 | 17.74 | 0.61 | 2.14 |
| 2 | 500/s | 0 of 30000 | 1.18 | 2.34 | 3.45 | 5.54 | 8.75 | 0.6 | 2.11 |
| 3 | 500/s | 0 of 30000 | 1.21 | 2.35 | 3.44 | 5.59 | 9.25 | 0.59 | 2.13 |
| target | | 0 | < 10 | < 25 | < 50 | | | | |

Worst run by p99: 3.54 ms. All targets met in every run: yes. Decisions published to Redpanda: 95000 of 95000.

Measured on x86_64 with 20 hardware threads under WSL2. The load generator, the API, Redis and Redpanda shared this one laptop, and nothing crossed a network, so these numbers describe the software, not a deployment.
