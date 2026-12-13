# Skips and xfails

Run: `uv run pytest -q` (addopts include `-ra`, so skips/xfails would appear in the summary).

The suite has no skips or xfails (checked 2026-12-13; the pass count grows as audit tests are added, so it is not recorded here).

| test id | kind | reason |
|---|---|---|
| popsynth/test/test_contracts.py::test_reads_cosmogrb_population_file | conditional skip | skipped only when ~/coding/projects/cosmogrb is absent (the contract file lives there); runs on the program machine |
