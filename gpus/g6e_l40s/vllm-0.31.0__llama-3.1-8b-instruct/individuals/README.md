# Individuals

One folder per individual, named `001`, `002`, ...

| File | Content |
|---|---|
| `manifest.json` | ID, GPU, environment, model, hash of every file |
| `source/` | generated sources: first.py, middle.py, last.py (launch settings fixed) |
| `diff/` | difference from the stock sources of the same GPU |
| `knobs.json` | knob values (explanation) |
| `FACTORS.md` | why the individual is faster: factors, where, measured effect; GPU memory against stock |
| `factors.json` | IDs of the factors used, with their settings |
| `results.json` | measured values (speed and GPU memory), kind of measurement, conditions |
| `README.md` | summary |
