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
"""Check final production modules against independent Transformers/PyTorch oracles."""

import argparse
import atexit
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from transformers.models.llama.modeling_llama import LlamaRMSNorm
from transformers.loss.loss_utils import ForCausalLMLoss

from hyper_parallel.trainer.config.parser import parse_training_args
from hyper_parallel.trainer.text_trainer import TextTrainer

_OWNER = None


def _close_group():
    if dist.is_initialized():
        dist.destroy_process_group()


def build_final_model(recipe_path: str):
    """Use the same TextTrainer construction, replacements, materialization and FSDP plan."""
    global _OWNER
    config = parse_training_args([recipe_path, "--model_integration.mode=off", "--training.train_iters=1"])
    _OWNER = TextTrainer(config)
    atexit.register(_close_group)
    return _OWNER.base.model


def _metric(name, left, right, *, max_abs, relative_l2, check_absolute=True):
    left, right = left.detach().float(), right.detach().float()
    difference = right - left
    absolute = difference.abs().max().item() if difference.numel() else 0.0
    relative = (difference.double().norm() / left.double().norm().clamp_min(1e-30)).item()
    finite = bool(torch.isfinite(left).all() and torch.isfinite(right).all())
    return {"name": name, "max_abs": absolute, "relative_l2": relative, "finite": finite,
            "limits": {"max_abs": max_abs if check_absolute else None, "relative_l2": relative_l2},
            "passed": finite and relative <= relative_l2 and (not check_absolute or absolute <= max_abs)}


def _norm_case(model, fqn, dtype, device):
    candidate = model.get_submodule(fqn)
    if candidate.weight.dtype != dtype:
        raise ValueError(f"{fqn} has dtype {candidate.weight.dtype}; expected {dtype}")
    hidden = candidate.weight.numel()
    epsilon = getattr(candidate, "eps", getattr(candidate, "variance_epsilon", None))
    reference = LlamaRMSNorm(hidden, eps=epsilon).to(device=device, dtype=dtype)
    reference.weight.data.copy_(candidate.weight.detach())
    x = torch.randn((9, 4096, hidden), device=device, dtype=dtype, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    upstream = torch.randn_like(x)
    captured = {}
    def capture(gradient):
        captured["weight"] = gradient.detach().clone()
    handle = candidate.weight.register_hook(capture)
    expected, actual = reference(x), candidate(y)
    (expected.float() * upstream.float()).sum().backward()
    (actual.float() * upstream.float()).sum().backward()
    handle.remove()
    bound = {"max_abs": 0.05, "relative_l2": 0.02} if dtype == torch.bfloat16 else {
        "max_abs": 0.0001, "relative_l2": 0.00001}
    metrics = [_metric("output", expected, actual, **bound),
               _metric("input_gradient", x.grad, y.grad, **bound),
               _metric("weight_gradient", reference.weight.grad, captured["weight"], check_absolute=False, **bound)]
    return {"module": fqn, "candidate_type": type(candidate).__module__ + "." + type(candidate).__name__,
            "reference_type": "transformers.models.llama.modeling_llama.LlamaRMSNorm",
            "input_shape": list(x.shape), "epsilon": epsilon, "metrics": metrics,
            "passed": all(row["passed"] for row in metrics)}


def _loss_case(trainer, dtype, device):
    candidate = trainer.base.loss_fn
    vocabulary = trainer.base.model.config.vocab_size
    x = torch.randn((1, 36864, vocabulary), device=device, dtype=dtype, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    labels = torch.randint(0, vocabulary, (1, 36864), device=device)
    labels[:, ::31] = -100
    expected = ForCausalLMLoss(x, labels, vocabulary, shift_labels=labels)
    actual = candidate(model_output=SimpleNamespace(logits=y), labels=labels)
    expected.backward()
    actual.backward()
    metrics = [_metric("loss", expected, actual, max_abs=0.00001, relative_l2=0.00001),
               _metric("all_logits_gradients", x.grad, y.grad, max_abs=0.000001, relative_l2=0.005)]
    return {"module": "trainer.loss_fn", "candidate_type": type(candidate).__module__ + "." + type(candidate).__name__,
            "reference_type": "transformers.loss.loss_utils.ForCausalLMLoss", "input_shape": list(x.shape),
            "labels_already_shifted": True, "ignored_targets_tested": True, "metrics": metrics,
            "execution": candidate.execution_stats(), "passed": all(row["passed"] for row in metrics)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    dtype = getattr(torch, args.dtype)
    config = parse_training_args([args.recipe, "--model_integration.mode=off", "--training.train_iters=1",
                                  "--training.enable_full_determinism=true"])
    # This is a module-level FP32 diagnostic, not a change to the production recipe.
    config.fsdp_config.mix_precision.param_dtype = args.dtype
    trainer = TextTrainer(config)
    model = trainer.base.model
    try:
        for module in model.modules():
            if callable(getattr(module, "unshard", None)):
                module.unshard()
        cases = [_norm_case(model, "model.layers.0.input_layernorm", dtype, args.device),
                 _norm_case(model, "model.norm", dtype, args.device),
                 _loss_case(trainer, dtype, args.device)]
        report = {"passed": all(case["passed"] for case in cases), "dtype": args.dtype,
                  "device": args.device, "recipe": args.recipe, "construction": "native TextTrainer final model",
                  "deterministic": torch.are_deterministic_algorithms_enabled(), "cases": cases}
        output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"passed": report["passed"], "cases": len(cases)}), flush=True)
        if not report["passed"]:
            raise RuntimeError("Final module parity failed")
    finally:
        _close_group()


if __name__ == "__main__":
    main()
