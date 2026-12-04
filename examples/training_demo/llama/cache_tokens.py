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
"""Prepare reusable fixed token windows outside the timed training loop."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer


def main() -> None:
    """Tokenize local JSONL records without downloading model assets."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--jsonl", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    keys, windows = [], []
    with Path(args.jsonl).open() as stream:
        for line in stream:
            text = json.loads(line)["text"]
            values = tokenizer.encode(text, add_special_tokens=False)[:4097]
            if len(values) != 4097:
                raise ValueError("Every benchmark document needs a complete 4097-token window")
            keys.append(hashlib.sha256(text.encode()).hexdigest())
            windows.append(torch.tensor(values, dtype=torch.long))
    torch.save({"document_sha256": keys, "tokens": torch.stack(windows)}, args.output)


if __name__ == "__main__":
    main()
