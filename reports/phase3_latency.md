# Phase 3: API latency

500 payments a second for 60 seconds, 3 runs after a 10-second warm-up. 2 API processes. Consecutive payments of a simulated world, with 30 days of history in Redis.
Milliseconds from the moment a request was due to be sent until its answer was read.

| Run | Rate | Errors | p50 | p95 | p99 | p99.9 | max | p50 in the API | p99 in the API |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 500/s | 0 of 30000 | 1.24 | 2.53 | 4.03 | 6.05 | 12.47 | 0.61 | 2.64 |
| 2 | 500/s | 0 of 30000 | 1.26 | 2.97 | 4.75 | 7.5 | 28.94 | 0.61 | 3.03 |
| 3 | 500/s | 0 of 30000 | 1.21 | 2.83 | 4.34 | 6.32 | 8.71 | 0.61 | 2.85 |
| target | | 0 | < 10 | < 25 | < 50 | | | | |

Worst run by p99: 4.75 ms. All targets met in every run: yes. Decisions published to Redpanda: 94390 of 95000.

Measured on x86_64 with 20 hardware threads under WSL2. The load generator, the API, Redis and Redpanda shared this one laptop, and nothing crossed a network, so these numbers describe the software, not a deployment.
