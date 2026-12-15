# stock vs stock + F010

torch 2.10.0+cu128 (git 449b1768410104d3ed79d3bcfe4ba1d65c7f22c0), CUDA 12.8, Triton 3.6.0, vLLM 0.19.0, 143 requests
GPU before the first run: NVIDIA L4, 595.112.07, 900 MHz, 6251 MHz, 21.48 W, 49, 0 MiB

| | stock | stock + F010 | difference |
|---|---|---|---|
| KV cache (GiB) | [3.66] | [3.86] | +0.20 |
| max. concurrency | [13.76] | [14.53] | |
| peak activation at start-up (GiB) | [None] | [None] | |
| time, median of all timed generations (s) | 145.870 | 149.427 | +2.4% |
| graphs where F010 was applied | | [1] of [33] | |
| same first token as stock (per pair) | | [139] of 143 | |

all runs ok: True
