# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Run the native trainer and record actual per-rank model work and elapsed time."""
import argparse
import json
import math
import os
from pathlib import Path

import torch
import hyper_parallel
from hyper_parallel.trainer.callbacks.base import Callback
from hyper_parallel.trainer.config.parser import parse_training_args
from hyper_parallel.trainer.text_trainer import TextTrainer


class Meter(Callback):
    """Observe complete updates without modifying training mathematics."""

    def __init__(self, trainer, output):
        super().__init__(trainer)
        self.output = output
        self.shapes = []
        self.rows = []

    def on_step_begin(self, state, **kwargs):
        self.shapes = []

    def on_micro_step_begin(self, state, micro_batch, **kwargs):
        values = micro_batch.loss_count_inputs() if hasattr(micro_batch, 'loss_count_inputs') else micro_batch
        self.shapes.append(list(values['input_ids'].shape))

    def on_step_end(self, state, loss, loss_dict, grad_norm, **kwargs):
        cfg = self.trainer.model.config
        tokens = sum(batch * seq for batch, seq in self.shapes)
        pairs = sum(batch * seq * (seq + 1) // 2 for batch, seq in self.shapes)
        hidden = cfg.hidden_size
        query = cfg.num_attention_heads * (getattr(cfg, 'head_dim', None) or hidden // cfg.num_attention_heads)
        kv = cfg.num_key_value_heads * (getattr(cfg, 'head_dim', None) or hidden // cfg.num_attention_heads)
        flops = (6 * cfg.num_hidden_layers * tokens * (hidden * (query + 2 * kv) + query * hidden)
                 + 18 * cfg.num_hidden_layers * tokens * hidden * cfg.intermediate_size
                 + 6 * tokens * hidden * cfg.vocab_size + 12 * cfg.num_hidden_layers * query * pairs)
        env = self.trainer.step_env_metrics
        metrics = self.trainer.step_train_metrics
        row = {'step': state.global_step, 'time_s': float(env['performance/step_time']),
               'model_tokens': tokens, 'model_flops': flops, 'microbatches': self.shapes,
               'loss': float(metrics['training/total_loss']),
               'grad_norm': float(metrics['training/grad_norm']),
               'peak_allocated_gib': float(env.get('memory/device_max_allocated_gb', 0))}
        if not all(math.isfinite(row[key]) for key in ('loss', 'grad_norm', 'time_s')):
            raise ValueError('Non-finite training metric')
        self.rows.append(row)
        with (self.output / 'steps.jsonl').open('a') as stream:
            stream.write(json.dumps(row) + '\n')


def main() -> None:
    """Execute one rank and persist its completion receipt."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--recipe', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    rank = int(os.environ.get('RANK', '0'))
    output = Path(args.output) / f'rank_{rank}'
    output.mkdir(parents=True)
    os.environ['HYPER_PARALLEL_MODEL_INTEGRATION_OUTPUT_DIR'] = str(output / 'integration')
    repo = Path(__file__).resolve().parents[1]
    if Path(hyper_parallel.__file__).resolve().parent != repo / 'hyper_parallel':
        raise ValueError('Imported HyperParallel is not this checkout; install it editable first')
    config = parse_training_args([args.recipe])
    trainer = TextTrainer(config)
    base = trainer.base
    meter = Meter(base, output)
    base._callbacks.append(meter)
    (output / 'resolved-config.json').write_text(json.dumps(config.to_dict(), default=str, indent=2) + '\n')
    classes = {}
    for module in base.model.modules():
        name = type(module).__name__
        classes[name] = classes.get(name, 0) + 1
    if classes.get('SwiGLUMLP') != 32 or classes.get('RotaryKVAttention') != 32:
        raise ValueError('Optimized module replacement is incomplete')
    trainer.train()
    if len(meter.rows) != config.training.train_iters:
        raise ValueError('Training did not complete all requested updates')
    (output / 'receipt.json').write_text(json.dumps({'status': 'passed', 'rank': rank,
        'world_size': base.world_size, 'steps': len(meter.rows), 'modules': classes,
        'hyper_parallel': hyper_parallel.__file__}, indent=2) + '\n')


if __name__ == '__main__':
    main()
