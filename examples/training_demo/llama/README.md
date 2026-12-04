# SmolLM2-360M on one Ascend die

This example uses the released 32-layer model through the generic HF-native builder.
The Llama materialization provider restores non-persistent rotary buffers; ordinary
unwrapped meta models also restore tied weights after materialization. No model math
or optimizer matrix boundaries are changed.

The optimized recipe uses Transformers native `flash_attention_2` on Ascend,
rounding-preserved RMSNorm and token-chunked FP32 cross-entropy without layer
recomputation. The loss retains the complete logits and supports first-order
gradients; it recomputes loss chunks during backward. It keeps FP32 initialization/master parameters,
BF16 forward parameters and FP32 gradient reduction. The Muon/AdamW configuration is
explicit in the recipe. Keep the same initial checkpoint and input ordering when
comparing configurations.

## Inputs and launch

Provide a JSONL file with a `text` field and at least 4097 tokenizer tokens in every
record. The benchmark selects each record's first complete window: 4096 input tokens
and 4096 labels already shifted by one token. It preserves independent physical rows,
without merging nine samples into one long sequence. This is a synthetic performance
workload convention, not a recommendation to discard data in pretraining.

From the repository root, after activating the environment:

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD/examples/training_demo/llama:$PWD/.agent/examples:$PYTHONPATH"
python -m torch.distributed.run --standalone --nproc-per-node=1 \
  --module examples.training_demo.train_text \
  examples/training_demo/llama/train_smollm2.yaml \
  --model.config_path=/path/to/SmolLM2-360M \
  --dataset.model_assets.tokenizer.pretrained_model_name_or_path=/path/to/SmolLM2-360M \
  --dataset.data_path=/path/to/train.jsonl
```

The workload is one die, sequence length 4096, global batch 36 and microbatch 9,
with four accumulated microbatches per update. Do not substitute packed online
collation when reproducing the physical shapes.

For repeated runs, prepare an optional cache outside the timed loop, then add
`--dataset.data_transform.pretokenized_path=/path/to/fixed-windows.pt` to the launch:

```bash
python examples/training_demo/llama/cache_tokens.py \
  --model-dir /path/to/SmolLM2-360M --jsonl /path/to/train.jsonl \
  --output /path/to/fixed-windows.pt
```

The transform verifies the document SHA256 against the cache and preserves the
same input/label rows. A missing cache entry fails instead of changing samples.
The example never generates a substitute training dataset.

## Validation and limitations

Precision checks enable deterministic algorithms and compare only the first step
against native PyTorch FSDP2. Performance runs separately disable full determinism
through `--training.enable_full_determinism=false`, run 30 steps without profiling,
and retain every step in the fixed 9–30 measurement window. A separate Level1 capture
covers at least two steps after warmup.

The validated software combination is Torch 2.9.0, torch_npu 2.9.0.post2,
Transformers 5.13.0 and CANN 9.0.0. The HF `flash_attention_2` path uses the installed
NPU integration; installing CUDA flash-attn is unnecessary. This example establishes
single-die execution only. TP/CP/EP scaling and long-run convergence are unmeasured.
Native DCP save/restore/resume was checked against uninterrupted execution,
including model, optimizer, scheduler, RNG and loader state. Tied-parameter HF
sharded export remains outside that check.

For useful-work MFU, derive GQA projection, MLP, vocabulary and causal attention
FLOPs from the actual row shapes. Exclude activation replay and optimizer work.
Report the chosen hardware-peak denominator, throughput and peak allocation alongside
MFU. Missing hardware arithmetic counters leave HFU unmeasured.
