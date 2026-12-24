# Phase 3: API latency

500 payments a second for 60 seconds, 3 runs after a 10-second warm-up. 2 API processes. Consecutive payments of a simulated world, with 30 days of history in Redis.
Milliseconds from the moment a request was due to be sent until its answer was read.

| Run | Rate | Errors | p50 | p95 | p99 | p99.9 | max | p50 in the API | p99 in the API |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 500/s | 0 of 30000 | 1.16 | 2.79 | 4.62 | 7.5 | 11.9 | 0.55 | 2.95 |
| 2 | 500/s | 0 of 30000 | 1.2 | 3.0 | 4.7 | 6.81 | 14.94 | 0.56 | 3.12 |
| 3 | 500/s | 0 of 30000 | 1.08 | 2.69 | 4.36 | 6.64 | 9.73 | 0.54 | 2.65 |
| target | | 0 | < 10 | < 25 | < 50 | | | | |

Worst run by p99: 4.7 ms. All targets met in every run: yes. Decisions published to Redpanda: 95000 of 95000.

Measured on x86_64 with 20 hardware threads under WSL2. The load generator, the API, Redis and Redpanda shared this one laptop, and nothing crossed a network, so these numbers describe the software, not a deployment.
