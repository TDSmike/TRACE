# Contributing

For a bug report, include the command, Python and PyTorch versions, operating system, GPU and a small reproducible example. Remove private filenames, access tokens, robot recordings and identifying information before attaching logs.

Run the following from a checkout in an isolated Python environment.

```bash
python -m pip install -e '.[test]'
python -m pytest -q tests
python reproduction/table1_pi05/replay.py
python examples/quickstart.py
```

For model changes, test full-sequence and cached inference on the same inputs. For protocol changes, document the calibration split, threshold search and clock, add regression tests, and keep the historical replay comparable. CUDA Graph parity tests run when CUDA is available.

The static project page is served directly from `docs/`. Preview it using `python -m http.server 8000 --directory docs`. Test the task selector, both failure examples for the two-pot task, all three views and seeking to the alarm. See [rights and attribution](NOTICE.md) before contributing assets.
