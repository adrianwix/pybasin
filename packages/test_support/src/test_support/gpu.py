"""Execution targets and backend assertions for tests that run on CPU and GPU."""

import importlib.util
from enum import Enum
from typing import Any, Literal

import pytest
import torch

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA GPU",
)
requires_gpu_and_cuml = pytest.mark.skipif(
    not (torch.cuda.is_available() and importlib.util.find_spec("cuml") is not None),
    reason="requires a CUDA GPU with cuML installed",
)


class ExecutionTarget(Enum):
    """Device target for an accuracy-test pipeline."""

    CPU = "cpu"
    GPU = "cuda"

    @property
    def is_gpu(self) -> bool:
        """Whether this target exercises the CUDA pipeline."""
        return self is ExecutionTarget.GPU


CPU_AND_GPU_TARGETS = (
    pytest.param(ExecutionTarget.CPU, id="cpu"),
    pytest.param(
        ExecutionTarget.GPU,
        marks=[pytest.mark.gpu, requires_cuda],
        id="gpu",
    ),
)

CPU_AND_GPU_WITH_CUML_TARGETS = (
    pytest.param(ExecutionTarget.CPU, id="cpu"),
    pytest.param(
        ExecutionTarget.GPU,
        marks=[pytest.mark.gpu, requires_gpu_and_cuml],
        id="gpu",
    ),
)


def assert_predictor_used_backend(predictor: Any, expected: Literal["cpu", "gpu"]) -> None:
    """Assert that a fitted backend-neutral predictor used the expected backend.

    Works for both a bare backend-neutral predictor (``backend_`` set directly) and a
    ``TunedClusterer`` wrapping one (``backend_`` set on the fitted inner ``estimator_``).
    """
    backend_ = getattr(predictor, "backend_", None)
    if backend_ is None:
        inner = getattr(predictor, "estimator_", None)
        backend_ = getattr(inner, "backend_", None)
    assert backend_ == expected, (
        f"Expected predictor to resolve the {expected!r} backend, got backend_={backend_!r}."
    )
