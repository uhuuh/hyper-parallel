# Optimized SmolLM2 benchmark

Source: the retained 32-layer SmolLM2-360M experiment. Includes BNSD sparse-mode-3
attention, rounded RMSNorm, Triton SiLU/multiply, separate-parameter K/V projection
fusion, fused RoPE on layers 8–31, and chunked FP32 cross entropy.

## Run

The site launcher activates `/cache/hzk/rsi/dep/activate.sh`. Install this checkout
editable in that environment before first use: `python -m pip install -e . --no-deps --no-build-isolation`.

```bash
bash my/run.sh /cache/hzk/rsi/data/SmolLM2-360M 4 1 1024
bash my/run.sh /cache/hzk/rsi/data/SmolLM2-360M 36 9 4096 --fsdp 4 --devices 0,1,2,3 --recompute full
```

Arguments: local weights, global batch, micro batch, sequence length.
`--fsdp` determines process count; GBS must divide by MBS × FSDP with no remainder.
TP/CP/EP/PP remain one: this packaged optimized path has only been exercised with FSDP.
`--recompute off` is the single-die retained recipe default; `full` checkpoints every decoder layer.
Select physical dies with `--devices`; device selection is local to this launch.
Submit this command through the site's MCP queue when using its managed devices;
the queue automatically releases its idle placeholders.

Default input is seeded synthetic token rows, with all tokens supervised. Results
are workload benchmarks, not accuracy or convergence measurements. To reproduce
on a text corpus, add `--data /path/to/text.jsonl`; each document must have at least
seq+1 tokens and there must be at least max(128, GBS × steps) documents.

All run outputs go to subdirectories of `RSI_EXP_ROOT` or, by default,
`/cache/hzk/rsi/exp/日志_SmolLM2_便捷运行` for this checkout's location. `--output`
selects a new unused run directory. `train.log`, `recipe.yaml`, rank receipts,
`progress.json`, and `result.json` are saved there. Training failures return a
nonzero exit code and do not print a successful MFU.

## Metric and accuracy scope

Runs default to 30 updates and summarize updates 9–30. Global useful model FLOPs
are divided by each update's MAX rank time and the declared aggregate peak.
Causal attention uses S(S+1)/2 visible pairs; recompute, optimizer and communication
consume time but add no useful model FLOPs. `--peak-tflops 353` preserves the
historical comparison convention; set the independently verified per-die dense
BF16 peak explicitly for other hardware. This constant is not measured here.

The predecessor's first-step gradient test permitted global relative L2 2%,
per-parameter relative L2 5%, and absolute gradient difference 0.005. Its maximum
per-parameter relative error was about 3.01%. This package is **not** a precision
repair meeting a per-parameter 2% requirement. The launcher runs a performance
benchmark and does not replace independent numerical-equivalence validation.
