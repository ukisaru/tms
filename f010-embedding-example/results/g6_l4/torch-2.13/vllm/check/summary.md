# stock vs stock + F010

torch 2.13.0+cu130 (git cf30153c4c131c8164ee7798e5022d810682e2cb), CUDA 13.0, Triton 3.7.1, vLLM 0.31.0, 143 requests
GPU before the first run: NVIDIA L4, 595.112.07, 900 MHz, 6251 MHz, 21.03 W, 43, 0 MiB

| | stock | stock + F010 | difference |
|---|---|---|---|
| KV cache (GiB) | [3.09] | [3.34] | +0.25 |
| max. concurrency | [11.64] | [12.59] | |
| peak activation at start-up (GiB) | [1.52] | [1.27] | |
| time, median of all timed generations (s) | 151.797 | 158.030 | +4.1% |
| graphs where F010 was applied | | [1] of [33] | |
| same first token as stock (per pair) | | [138] of 143 | |

all runs ok: True
