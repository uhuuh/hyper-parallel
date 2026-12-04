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
"""Launch the optimized SmolLM2 benchmark with explicit workload and FSDP controls."""
import argparse
import datetime
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import yaml


def arguments() -> argparse.Namespace:
    """Validate the launch contract before starting workers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights', type=Path)
    parser.add_argument('gbs', type=int)
    parser.add_argument('mbs', type=int)
    parser.add_argument('seq', type=int)
    parser.add_argument('--fsdp', type=int, default=1, help='Number of FSDP ranks / dies')
    parser.add_argument('--devices', help='Comma-separated physical device IDs; defaults to first FSDP dies')
    parser.add_argument('--recompute', choices=('off', 'full'), default='off')
    parser.add_argument('--steps', type=int, default=30)
    parser.add_argument('--peak-tflops', type=float, default=353,
                        help='Declared per-die peak; 353 is the historical reproduction convention')
    parser.add_argument('--data', type=Path, help='Optional JSONL text documents; otherwise seeded synthetic token rows')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if min(args.gbs, args.mbs, args.seq, args.fsdp) <= 0 or args.steps < 30:
        parser.error('Workload and FSDP must be positive; at least 30 steps are required')
    if args.gbs % (args.mbs * args.fsdp):
        parser.error('GBS must be divisible by MBS * FSDP')
    if not math.isfinite(args.peak_tflops) or args.peak_tflops <= 0:
        parser.error('Peak TFLOPS must be positive and finite')
    args.devices = args.devices or ','.join(map(str, range(args.fsdp)))
    devices = args.devices.split(',')
    if len(devices) != args.fsdp or len(set(devices)) != len(devices) or not all(x.isdigit() for x in devices):
        parser.error('Supply one distinct device ID per FSDP rank')
    if not (args.weights / 'config.json').is_file():
        parser.error('Weights must be a local Hugging Face model directory')
    return args


def summarize(output: Path, args: argparse.Namespace) -> dict:
    """Aggregate global useful work over the slowest rank at each complete update."""
    ranks = []
    for rank in range(args.fsdp):
        folder = output / f'rank_{rank}'
        receipt = json.loads((folder / 'receipt.json').read_text())
        rows = [json.loads(line) for line in (folder / 'steps.jsonl').read_text().splitlines()]
        if receipt['status'] != 'passed' or receipt['world_size'] != args.fsdp or len(rows) != args.steps:
            raise ValueError(f'Rank {rank} did not finish the declared workload')
        expected = [[args.mbs, args.seq]] * (args.gbs // (args.mbs * args.fsdp))
        if any(row['microbatches'] != expected or row['step'] != i + 1 for i, row in enumerate(rows)):
            raise ValueError(f'Rank {rank} executed a different workload')
        ranks.append(rows)
    window = [[rank[i] for rank in ranks] for i in range(8, 30)]
    seconds = math.fsum(max(row['time_s'] for row in rows) for rows in window)
    work = math.fsum(row['model_flops'] for rows in window for row in rows)
    tokens = sum(row['model_tokens'] for rows in window for row in rows)
    return {'mfu_percent': work / seconds / (args.fsdp * args.peak_tflops * 1e12) * 100,
            'mean_step_seconds': seconds / len(window), 'tokens_per_second_per_die': tokens / seconds / args.fsdp,
            'peak_allocated_gib': max(row['peak_allocated_gib'] for rank in ranks for row in rank),
            'window': [9, 30], 'world_size': args.fsdp, 'gbs': args.gbs, 'mbs': args.mbs, 'seq': args.seq,
            'recompute': args.recompute, 'peak_tflops_per_die': args.peak_tflops,
            'inputs': str(args.data) if args.data else 'seeded synthetic token rows',
            'precision_status': 'Performance benchmark; no independent numerical equivalence gate in this launcher.'}


def main() -> None:
    """Prepare data and configuration, run torchrun, then print audited MFU."""
    args = arguments()
    repo = Path(__file__).resolve().parents[1]
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    group = Path(os.environ.get('RSI_EXP_ROOT', str(repo.parents[1] / 'exp' / '日志_SmolLM2_便捷运行')))
    output = args.output or group / stamp
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ)
    env['ASCEND_RT_VISIBLE_DEVICES'] = args.devices
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['PYTHONPATH'] = str(repo) + os.pathsep + env.get('PYTHONPATH', '')
    for key, suffix in {'ASCEND_PROCESS_LOG_PATH': 'device_logs', 'ASCEND_CACHE_PATH': 'cache/cann',
                        'TRITON_CACHE_DIR': 'cache/triton', 'HF_HOME': 'cache/hf',
                        'XDG_CACHE_HOME': 'cache', 'TORCH_EXTENSIONS_DIR': 'cache/extensions'}.items():
        env[key] = str(output / suffix)
        Path(env[key]).mkdir(parents=True, exist_ok=True)
    state = {'status': 'preparing', 'command_args': vars(args), 'output': str(output)}
    progress = output / 'progress.json'
    progress.write_text(json.dumps(state, default=str, indent=2) + '\n')
    print(f'Experiment: {output}', flush=True)
    prepare = [sys.executable, '-m', 'my.prepare', '--weights', str(args.weights.resolve()),
               '--seq', str(args.seq), '--samples', str(max(128, args.gbs * args.steps)), '--output', str(output)]
    if args.data:
        prepare += ['--data', str(args.data.resolve())]
    try:
        subprocess.run(prepare, cwd=repo, env=env, check=True)
        config = yaml.safe_load((repo / 'my/recipe.yaml').read_text())
        config['model']['config_path'] = str(args.weights.resolve())
        config['dataset']['model_assets']['tokenizer']['pretrained_model_name_or_path'] = str(args.weights.resolve())
        config['dataset']['data_path'] = str(output / 'data.jsonl')
        config['dataset']['data_transform'].update(max_seq_len=args.seq, token_path=str(output / 'tokens.pt'))
        config['training'].update(global_batch_size=args.gbs, micro_batch_size=args.mbs,
                                  train_iters=args.steps, lr_scheduler_iters=args.steps)
        config['fsdp_config']['dp_shard_size'] = args.fsdp
        config['activation_checkpoint']['mode'] = args.recompute
        config['checkpoint']['checkpoint_dir'] = str(output / 'checkpoints')
        recipe = output / 'recipe.yaml'
        recipe.write_text(yaml.safe_dump(config, sort_keys=False))
        command = [sys.executable, '-m', 'torch.distributed.run', '--standalone',
                   f'--nproc-per-node={args.fsdp}', '-m', 'my.worker', '--recipe', str(recipe), '--output', str(output)]
        state.update(status='running', argv=command)
        progress.write_text(json.dumps(state, default=str, indent=2) + '\n')
        with (output / 'train.log').open('w') as log:
            subprocess.run(command, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        result = summarize(output, args)
        result['git_commit'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
        (output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
        state.update(status='completed', result=result)
        print(json.dumps(result, indent=2), flush=True)
        summary = (f"MFU={result['mfu_percent']:.4f}%  "
                   f"step={result['mean_step_seconds']:.6f}s  "
                   f"peak_allocated={result['peak_allocated_gib']:.3f}GiB  "
                   f"window=9-30  peak={args.peak_tflops:g}TFLOPS/die")
        with (output / 'train.log').open('a') as log:
            log.write("\nBENCHMARK_SUMMARY " + summary + "\n")
        print(summary, flush=True)
    except Exception as error:
        state.update(status='failed', error=str(error))
        raise
    finally:
        progress.write_text(json.dumps(state, default=str, indent=2) + '\n')


if __name__ == '__main__':
    main()
