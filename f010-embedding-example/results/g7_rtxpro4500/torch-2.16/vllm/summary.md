# stock vs stock + F010

torch 2.16.0+cu132 (git 45d493881136f4234be1b6e5420c23fb308055ea), CUDA 13.2, Triton 3.9.0, vLLM 0.35.0, 143 requests
GPU before the first run: NVIDIA RTX PRO 4500 Blackwell Server Edition, 595.112.07, 180 MHz, 405 MHz, 17.52 W, 29, 0 MiB

| | stock | stock + F010 | difference |
|---|---|---|---|
| KV cache (GiB) | [12.03] | [12.28] | +0.25 |
| max. concurrency | [43.76] | [44.24] | |
| peak activation at start-up (GiB) | [1.06] | [0.81] | |
| time, median of all timed generations (s) | 99.135 | 99.166 | +0.0% |
| graphs where F010 was applied | | [1] of [33] | |
| same first token as stock (per pair) | | [138] of 143 | |

all runs ok: True
