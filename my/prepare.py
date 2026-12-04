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
"""Prepare explicit synthetic or user-supplied benchmark inputs."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer


def main() -> None:
    """Write token windows and their JSONL indices."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--seq', type=int, required=True)
    parser.add_argument('--samples', type=int, required=True)
    parser.add_argument('--data')
    args = parser.parse_args()
    out = Path(args.output)
    config = AutoConfig.from_pretrained(args.weights, local_files_only=True)
    if config.model_type != 'llama' or config.hidden_size != 960 or config.num_hidden_layers != 32:
        raise ValueError('This measured recipe supports full SmolLM2-360M only')
    if args.seq > config.max_position_embeddings:
        raise ValueError('Sequence exceeds the released model context length')
    if args.data:
        tokenizer = AutoTokenizer.from_pretrained(args.weights, local_files_only=True)
        windows = []
        with Path(args.data).open() as stream:
            for line in stream:
                ids = tokenizer.encode(json.loads(line)['text'], add_special_tokens=False)[:args.seq + 1]
                if len(ids) != args.seq + 1:
                    raise ValueError('Each input document must supply a complete sequence plus label token')
                windows.append(torch.tensor(ids, dtype=torch.long))
                if len(windows) == args.samples:
                    break
        if len(windows) < args.samples:
            raise ValueError(f'Dataset requires at least {args.samples} full documents')
        tokens = torch.stack(windows)
    else:
        generator = torch.Generator().manual_seed(42)
        tokens = torch.randint(3, config.vocab_size, (args.samples, args.seq + 1), generator=generator)
    torch.save(tokens, out / 'tokens.pt')
    with (out / 'data.jsonl').open('w') as stream:
        for index in range(args.samples):
            stream.write(json.dumps({'text': str(index)}) + '\n')


if __name__ == '__main__':
    main()
