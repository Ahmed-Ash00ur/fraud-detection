# Phase 3: API latency

500 payments a second for 60 seconds, 3 runs after a 10-second warm-up. 2 API processes. Consecutive payments of a simulated world, with 30 days of history in Redis.
Milliseconds from the moment a request was due to be sent until its answer was read.

| Run | Rate | Errors | p50 | p95 | p99 | p99.9 | max | p50 in the API | p99 in the API |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 500/s | 0 of 30000 | 1.12 | 2.43 | 3.94 | 5.84 | 10.71 | 0.53 | 2.16 |
| 2 | 500/s | 0 of 30000 | 1.06 | 2.86 | 4.25 | 6.21 | 8.6 | 0.52 | 2.68 |
| 3 | 500/s | 0 of 30000 | 0.99 | 2.49 | 3.61 | 5.84 | 9.34 | 0.54 | 2.11 |
| target | | 0 | < 10 | < 25 | < 50 | | | | |

Worst run by p99: 4.25 ms. All targets met in every run: yes. Decisions published to Redpanda: 95000 of 95000.

Measured on x86_64 with 20 hardware threads under WSL2. The load generator, the API, Redis and Redpanda shared this one laptop, and nothing crossed a network, so these numbers describe the software, not a deployment.
