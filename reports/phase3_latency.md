# Phase 3: API latency

500 payments a second for 60 seconds, 3 runs after a 10-second warm-up. 2 API processes. Consecutive payments of a simulated world, with 30 days of history in Redis.
Milliseconds from the moment a request was due to be sent until its answer was read.

| Run | Rate | Errors | p50 | p95 | p99 | p99.9 | max | p50 in the API | p99 in the API |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 500/s | 0 of 30000 | 1.11 | 2.37 | 3.99 | 6.05 | 7.8 | 0.52 | 2.43 |
| 2 | 500/s | 0 of 30000 | 1.05 | 2.34 | 3.87 | 5.9 | 9.27 | 0.5 | 2.32 |
| 3 | 500/s | 0 of 30000 | 1.09 | 2.21 | 3.64 | 5.61 | 9.84 | 0.53 | 2.21 |
| target | | 0 | < 10 | < 25 | < 50 | | | | |

Worst run by p99: 3.99 ms. All targets met in every run: yes. Decisions published to Redpanda: 95000 of 95000.

Measured on x86_64 with 20 hardware threads under WSL2. The load generator, the API, Redis and Redpanda shared this one laptop, and nothing crossed a network, so these numbers describe the software, not a deployment.
