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
"""Lazy model-owned module parity declarations for the native Llama path."""

import json
import subprocess
import sys
from pathlib import Path

from hyper_parallel.models.validation_spec import ModelValidationSpec, ModuleParityCase


def _run_final_modules(context):
    """Run independent oracles against modules selected from the actual Trainer build."""
    recipe = context.manifest.launcher.get("config")
    if not recipe:
        return {"status": "BLOCKED", "reason": "launcher.config must identify the production recipe"}
    output = context.evidence_store.path("module_parity/llama_final_modules/native_report.json")
    command = [sys.executable, "-m", "hyper_parallel.models.llama.adapter.native_module_parity",
               "--recipe", str(recipe), "--dtype", context.dtype,
               "--device", context.device, "--output", str(output)]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if not Path(output).is_file():
        return {"status": "FAIL", "command": command, "return_code": result.returncode,
                "stdout": result.stdout[-3000:], "stderr": result.stderr[-5000:]}
    report = json.loads(Path(output).read_text())
    return {"status": "PASS" if result.returncode == 0 and report["passed"] else "FAIL",
            "case": "llama_final_modules", "return_code": result.returncode,
            "report": str(output), "observations": report}


def get_validation_spec() -> ModelValidationSpec:
    """Declare FP32-first and production-dtype module validation without eager imports."""
    return ModelValidationSpec(module_cases=(ModuleParityCase(
        name="llama_final_modules", candidate_selector="<root>",
        execution="isolated_process", isolated_runner=_run_final_modules,
        required_dtypes=("float32", "bfloat16"),
    ),))
