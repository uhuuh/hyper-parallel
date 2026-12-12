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

"""Co-RSI search policies and the training subprocess target."""

import os
import sys
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from corsi.adapters.targets.command import LocalCommandTarget
from corsi.contracts.benchmark import Task
from corsi.contracts.models import CachedRollout, OperatorContext, RolloutPlan, TrainTask, VersionSummary
from corsi.orchestration.context import OrchestrationContext
from corsi.substrate.configuration import fields
from library.common.operators.rollout.cached_failure_sampler import CachedFailureSampler
from library.common.orchestrators.default import DefaultOrchestrator


def passed(report: dict) -> bool:
    """Check that every planned evaluation completed successfully."""
    return report["complete"] and report["valid"] == report["planned"]


def normalize_config(config: dict) -> dict:
    """Resolve the optional search stop target."""
    return fields(config, {"target_mfu_percent": None})


def prepare(config: dict, **requirements) -> tuple:
    """Return the search configuration without additional artifacts."""
    return normalize_config(config), {}, False


class Orchestrator(DefaultOrchestrator):
    """Require a usable baseline before starting candidate search."""

    def run(self, ctx: OrchestrationContext) -> dict:
        """Run the default search with the MFU stopping and cache policies."""
        if not passed(ctx.runtime.evaluate("baseline", ctx.root, "val")):
            return ctx.runtime.finish(ctx.runtime.stop_reason() or "baseline_failed", [])
        return super().run(replace(ctx, runtime=PerformanceRuntime(ctx)))


class PerformanceRuntime:
    """Apply MFU stop and cached validation rules to the built-in search."""

    def __init__(self, ctx: OrchestrationContext):
        self.runtime = ctx.runtime
        self.target = ctx.config["target_mfu_percent"]
        self.agent_delivery_failed = False

    def __getattr__(self, name):
        return getattr(self.runtime, name)

    def rounds(self, method: str, start: int) -> Iterator[int]:
        """Stop the search after three consecutive delivery failures."""
        for index in self.runtime.rounds(method, start, limit=None):
            recent = [self.runtime.terminal(f"attempt-{step}") for step in range(max(0, index - 3), index)]
            if len(recent) == 3 and all(_delivery_failed(event) for event in recent):
                self.agent_delivery_failed = True
                return
            yield index

    def stop_reason(self) -> str | None:
        """Return the first applicable MFU or runtime stop reason."""
        if self.agent_delivery_failed:
            return "agent_delivery_failed"
        if self.target is not None:
            versions = self.runtime.version_state()["population"]
            if any(v.val_score >= self.target for v in self.runtime.versions(versions)):
                return "mfu_target_screened"
        return self.runtime.stop_reason()

    def gate_reports(self, attempt: str, parent: str, candidate: str) -> tuple[dict, dict]:
        """Evaluate the candidate using the parent's cached Val result."""
        parent_report = self.runtime.validation_report(parent)
        return self.runtime.gate_reports(attempt, parent, candidate, parent_report=parent_report)


def _delivery_failed(event: dict | None) -> bool:
    # Co-RSI 的终态只有通用 operator 类型，交付失败仍需从 reason 区分。
    return bool(event and event["status"] == "failed" and "Agent reported failed delivery" in event.get("reason", ""))


class ProfileRollout(CachedFailureSampler):
    """Reuse only successful Train profiles."""

    def plan_rollout(
        self, parent: VersionSummary, train_tasks: tuple[TrainTask, ...],
        cached_results: tuple[CachedRollout, ...], ctx: OperatorContext,
    ) -> RolloutPlan:
        """Filter unusable cache entries before planning the rollout."""
        ready = tuple(cache for cache in cached_results if passed(cache.report))
        return super().plan_rollout(parent, train_tasks, ready, ctx)


class TrainingCommandTarget(LocalCommandTarget):
    """Isolate the training interpreter from the controller's Python libraries."""

    def run_candidate(self, candidate: Path, snapshot_id: str, task: Task, *, timeout: float) -> dict:
        """Run the candidate with its training Python dependencies."""
        # Controller 和训练解释器可能使用不同的 Python 小版本。
        version = sys.version_info
        controller_paths = {f"python{version.major}.{version.minor}", f"python{version.major}{version.minor}.zip"}
        paths = os.environ.get("PYTHONPATH", "").split(os.pathsep)
        python_path = os.pathsep.join(
            path for path in paths if path and not controller_paths.intersection(Path(path).parts)
        )
        with patch.dict(os.environ, PYTHONPATH=python_path):
            return super().run_candidate(candidate, snapshot_id, task, timeout=timeout)
