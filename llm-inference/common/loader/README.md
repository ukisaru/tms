# loader

Loads published generated sources into vLLM 0.31.0. No search, no settings: the saved sources replace the wrappers Inductor writes, matched by their input-shape assertions.

```bash
VENV=/opt/vllm   # the environment of ../environment/vllm-0.31.0/ENVIRONMENT.md
cp gen_sources_load.py gen_sources_load.pth "$VENV/lib/python3.12/site-packages/"
```

| Variable | Meaning |
|---|---|
| `GEN_SOURCES` | folder with `first.py`, `middle.py`, `last.py`: an individual's `source/` or a `stock/<sha12>/` |
| `GEN_OPS` | the runtime library of custom operators the sources call, `../runtime/<file>` named by the individual's `manifest.json` (`runtime_ops`); not needed for stock |
| `GEN_SOURCES_LOG` | substitution log (default `<GEN_SOURCES>/../load.log`) |

Unset `GEN_SOURCES` and the hook does nothing. A run counts only if the log shows 3 or more `subst` lines and no `nomatch` line. Remove the compile caches before every process, or Inductor may not load a wrapper at all.

Compile-time tuning on example inputs is off while `GEN_SOURCES` is set (the sources fix one launch setting per kernel, so that tuning would only take memory). Plain vLLM keeps it, so plain stock has less KV cache than stock sources through the loader.

Control: run the stock sources the same way (`GEN_SOURCES=<cell>/stock/<sha12>`). Their time must fall within the spread of plain vLLM; then the loader itself does not change time, and stock-sources vs individual-sources is the comparison.

The end-to-end runner is `../measurement/run_end_to_end.py`.
