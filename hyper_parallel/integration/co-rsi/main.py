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

"""先准备精度交付，再运行 Co-RSI 性能搜索。"""

import sys
import time
from pathlib import Path
from string import Template

import yaml

from corsi.kernel.recipe import ResolvedRecipe, normalize_recipe
from corsi.run.run_format import create_run
from library.common.orchestrators import BUILTINS

from alignment import PRODUCTS, prepare_alignment
from benchmark import EVIDENCE_PATH
from task import DEFAULT_TIMEOUT, OptimizationTask
from workflow import passed

ROOT = Path(__file__).resolve().parent
TEMPLATES = ROOT / "templates"
STOP_REASONS = {"mfu_target_screened", "deadline", "attempt_limit", "agent_delivery_failed"}


def _render(name, **values):
    return Template((TEMPLATES / name).read_text(encoding="utf-8")).substitute(values)


def _performance_recipe(task: OptimizationTask, directory: Path, source: Path, plan: dict,
                        started: float) -> ResolvedRecipe:
    adapter = source / PRODUCTS / "adapter.py"
    remaining = task.remaining(started)
    timeout = DEFAULT_TIMEOUT if remaining is None else remaining
    recipe = yaml.safe_load((TEMPLATES / "recipe.yaml").read_text(encoding="utf-8"))
    recipe["target"].update(source=str(source))
    recipe["target"]["adapter"]["config"] = {"command": [sys.executable, f"{PRODUCTS}/adapter.py"]}
    recipe["loop"].update(stage_timeout=timeout, total_timeout=remaining)
    evaluation = recipe["evaluation"]
    evaluation.update(execution_timeout=timeout, total_timeout=timeout)
    evaluation["benchmark"]["config"] = dict(
        task_file=task.input_paths["task_file"], adapter_file=str(adapter), plan=plan,
        timeout=timeout, evidence_root=str(directory / EVIDENCE_PATH), run_dir=str(directory),
    )
    flow = recipe["orchestrator"]
    # 显式预算下持续搜索，MFU 目标由最终 Test 验收；只有目标模式才提前停止。
    flow["config"] = {"target_mfu_percent": task.target_mfu_percent if remaining is None else None}
    prompts = dict(task.input_paths, plan_file=str(adapter.with_name("plan.json")))
    for role in ("diagnose", "optimize"):
        config = flow["operators"][role]["config"]
        config.update(timeout=timeout, objective=_render(f"{role}.md", **prompts))
        config["agent"] = dict(config["agent"], command=str(ROOT / "codex_cli.py"),
                               args=[str(directory / "prompts"), "{session_id}"])

    BUILTINS.setdefault("hf_mfu_performance", "workflow")
    return normalize_recipe(recipe, base_dir=task.output, components=False)


def main(argv: list[str] | None = None) -> int:
    """精度证据通过后才分配剩余预算给性能搜索。"""
    task = OptimizationTask.parse(argv)
    started = time.monotonic()
    task.archive()
    if task.time_budget_minutes is None:
        print("未指定时间预算，单阶段超时默认为 7 天。", flush=True)

    prompt = _render("align.md", **task.input_paths, evidence_contract=ROOT / "evidence.md",
                     plan_template=TEMPLATES / "plan.json")
    source, plan = prepare_alignment(task, prompt, started)

    directory = task.output / "run_performance"
    recipe = _performance_recipe(task, directory, source, plan, started)
    with create_run(recipe, run_dir=directory) as run:
        result = run.run()
        selected = result.get("selected_version")
        if not selected or result["reason"] not in STOP_REASONS:
            return 1
        return 0 if passed(run.audit(selected)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
