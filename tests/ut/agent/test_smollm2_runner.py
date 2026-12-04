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
"""Check complete-rank timing and workload validation for the benchmark launcher."""
import argparse
import json
from pathlib import Path
import tempfile
import unittest

from my.run import summarize
from tests.common.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
class TestSmolRunner(unittest.TestCase):
    """Guard against average-rank timing and partial-run MFU reports."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.args = argparse.Namespace(fsdp=2, steps=30, gbs=4, mbs=1, seq=8,
                                       peak_tflops=1, recompute='full', data=None)
        for rank, seconds in [(0, 1.0), (1, 2.0)]:
            folder = self.root / f'rank_{rank}'
            folder.mkdir()
            (folder / 'receipt.json').write_text(json.dumps({'status': 'passed', 'world_size': 2}))
            rows = [{'step': step, 'time_s': seconds, 'model_flops': 1e12, 'model_tokens': 16,
                     'microbatches': [[1, 8], [1, 8]], 'peak_allocated_gib': 1} for step in range(1, 31)]
            (folder / 'steps.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))

    def test_uses_maximum_rank_time(self):
        result = summarize(self.root, self.args)
        self.assertEqual(result['mean_step_seconds'], 2.0)
        self.assertEqual(result['mfu_percent'], 50.0)

    def test_partial_rank_cannot_report_mfu(self):
        path = self.root / 'rank_1/steps.jsonl'
        path.write_text('\n'.join(path.read_text().splitlines()[:-1]) + '\n')
        with self.assertRaisesRegex(ValueError, 'did not finish'):
            summarize(self.root, self.args)

    def test_wrong_microbatch_is_rejected(self):
        self.args.seq = 16
        with self.assertRaisesRegex(ValueError, 'different workload'):
            summarize(self.root, self.args)
