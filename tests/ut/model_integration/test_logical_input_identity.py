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

"""Generic logical-input identity contract tests."""
import unittest
from unittest import mock

import torch

from hyper_parallel.trainer.runtime.model_integration import (
    DisabledModelIntegrationSession,
    TrainerModelIntegrationSession,
)


class TestLogicalInputIdentity(unittest.TestCase):
    """Hash logical inputs while validating fields passed to the real forward."""

    @staticmethod
    def _session() -> TrainerModelIntegrationSession:
        session = TrainerModelIntegrationSession.__new__(TrainerModelIntegrationSession)
        session.mode = "runtime"
        session._observed_forward_fields = False
        session.validation_spec = None
        session.global_rank = 1
        session.input_identity = mock.Mock()
        return session

    def test_logical_identity_does_not_replace_forward_validation(self) -> None:
        """Changing a loss protocol must not conceal actual forward fields."""
        session = self._session()
        actual = {"converted_targets": torch.tensor([[1, 2]])}
        logical = {"labels": torch.tensor([[1, 2]])}
        loss = {"loss_mask": torch.ones(1, 2)}
        with mock.patch(
            "hyper_parallel.trainer.runtime.model_integration.validate_observed_forward_fields",
            return_value=[],
        ) as validate:
            session.record_batch(actual, loss, identity_model_inputs=logical)
        validate.assert_called_once_with(None, actual)
        session.input_identity.record.assert_called_once_with(logical, loss)

    def test_default_identity_uses_actual_inputs(self) -> None:
        """Existing callers preserve the original record_batch contract."""
        session = self._session()
        session._observed_forward_fields = True
        actual = {"input_ids": torch.tensor([[1, 2]])}
        session.record_batch(actual, {})
        session.input_identity.record.assert_called_once_with(actual, {})

    def test_disabled_session_accepts_optional_identity(self) -> None:
        """The optional evidence argument remains harmless when disabled."""
        DisabledModelIntegrationSession().record_batch({}, {}, identity_model_inputs={})
