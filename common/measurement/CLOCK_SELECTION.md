# How the clock is chosen

The clock value is a result, not a setting to copy. GPUs of the same generation differ in power limit, power draw, cooling and how strictly they follow a lock request. What carries over is how the value is found.

## Why a chosen clock at all

- Free-running time depends on boost, temperature and power.
- `nvidia-smi -lgc` reports success even when the GPU cannot hold the value under load. At idle the requested clock is shown.
- Once the power limit is reached, the clock drops in short bursts, and the GPU that drops can change from day to day even between boards of one model.
- Compute-bound prefill follows the clock one-to-one; memory-bound decode barely moves. So clock drops bias the ratio, not just the time.

## Procedure

1. Use the real measurement as the load (stock, same repetition settings, including how many processes run at once). A light load draws less power and hides the problem. Warm up until temperature is steady.
2. Step through supported clocks. At each one record SM clock, power, temperature and throttle reasons finely (100-200 ms; 1 s misses drops), on every board that will be used, for long enough to heat up (an hour was used for the final check on A10G).
3. Reject a clock if the lowest clock under load is below the request or any power or thermal throttle reason appears. Judge by the lowest value, never by the mean.
4. For the remaining clocks, compare the spread of repeated stock measurements, the spread across boards and drift between the first and second half. Lower the clock until the spread stops shrinking; take the highest clock on that plateau. Two points are not enough to see a plateau.
5. Set the acceptance tolerance to the lowest clock seen at that setting. Do not widen it to accept more runs.

Some GPUs settle below the requested clock without any throttling. For those, set `--allow-below` before the scan, from what is seen at a clock far from the power limit.

`precalibrate.py clock` runs this procedure.

Check both the throttle reason of each sample and the cumulative throttle counter, and validate the counter on your GPU: on A10G it grew about 20 s per 20 s load even far below the limit, so the sampled clock was used there instead.

## Reference: the values set on our machines

For reference only: the clock this policy led to on each of our machines, and what decided it.

| GPU | Power limit | Observed | Decided by | Clock |
|---|---|---|---|---|
| L4 | 72 W, not raisable | 1500 MHz: clock low in 13% of samples, 2.08% variation. 1200: 1.60%. 1000: up to 73.0 W in production load, drops to 885 MHz. 950 (960 actual): 79 C, drops to 915. 900: 900 held at 65-68 W on one board, 72.0 W on another with two boards active | Lowest clock under load and power headroom | 900 |
| A10G | 300 W | 1650 and above drop under load. 1635 and 1590 held with no throttle for 60 minutes (power up to 228 W). At 1590 the spread between boards and repeats was smaller (board medians 0.039% vs 0.068%) | Spread of stock | 1590 |
| RTX PRO 4500 Blackwell | 165 W | Runs 8-68 MHz below the request and moves by itself, even far from the limit. Power-cap reason active at 615 MHz and above, none at 600 on all four boards | No cap event, then stock spread at most 0.5% | 600 (570-592 observed) |

The A10G clock was chosen from two points. L4 has no plateau scan on record.

For your system, run the procedure and report your value, your power limit and the observed clock, temperature and power. Then compare the ratio to stock at that clock.
