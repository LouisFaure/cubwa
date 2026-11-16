# Development

```bash
uv sync --extra rapids-cu12
scripts/build_bwa.sh          # bwa 0.7.19 into .ref/bwa
tests/oracle/build.sh         # the stage oracle
scripts/make_test_data.sh     # test reference, reads, bwa alignments
uv run pytest
```

cubwa takes cubam from `../cubam` (a `uv` path source), so clone both side
by side. The tests need a GPU.

`scripts/make_test_data.sh` cuts 2.5 Mb of GRCh38 into a small reference
(set `GENOME` to your FASTA file), indexes it with bwa, simulates reads
with `tests/simulate.py`, and aligns them with bwa, into
`tests/data/generated`. `tests/oracle/stages` prints bwa's intermediate
results stage by stage (see {doc}`matching`).

To compare with bwa, run it with a fixed `-K`: bwa estimates insert sizes
per batch, and without `-K` the batch size depends on the number of threads.

## Docs

The docs build without a GPU:

```bash
uv run --only-group docs sphinx-build -W docs docs/_build/html
```

## Benchmarks

`benchmarks/make_bench_data.sh` builds the read sets,
`benchmarks/run_aligners.sh` runs bwa, Parabricks and cubwa on one set with
their peak memory, and `benchmarks/compare_sam.py` compares two outputs
field by field. `benchmarks/bench_stages.py` times each stage of cubwa.

## License

cubwa is GPL-3.0, as it ports code from bwa.
