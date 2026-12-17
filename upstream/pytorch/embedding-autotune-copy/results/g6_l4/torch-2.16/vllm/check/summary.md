# stock vs stock + F010

torch 2.16.0+cu132 (git 45d493881136f4234be1b6e5420c23fb308055ea), CUDA 13.2, Triton 3.9.0, vLLM 0.35.0, 143 requests
GPU before the first run: NVIDIA L4, 595.112.07, 900 MHz, 6251 MHz, 22.34 W, 46, 0 MiB

| | stock | stock + F010 | difference |
|---|---|---|---|
| KV cache (GiB) | [3.62] | [3.88] | +0.26 |
| max. concurrency | [11.76] | [12.0] | |
| peak activation at start-up (GiB) | [1.06] | [0.8] | |
| time, median of all timed generations (s) | 149.926 | 149.916 | -0.0% |
| graphs where F010 was applied | | [1] of [33] | |
| same first token as stock (per pair) | | [140] of 143 | |

all runs ok: True
