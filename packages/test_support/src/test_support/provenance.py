"""Provenance recorded in every published test artifact."""

import platform
import subprocess
from collections.abc import Iterable
from datetime import date
from pathlib import Path
from typing import Any

import torch

from test_support.gpu import ExecutionTarget


def source_revision(project_root: Path, published_directories: Iterable[Path]) -> dict[str, Any]:
    """Commit checked out in the working tree and whether tracked source files differ from it.

    The published artifact directories are left out of the comparison, so artifacts written
    by an earlier session (for example the CPU run before the GPU run) do not mark the
    source as modified.

    :param project_root: Root of the git working tree.
    :param published_directories: Directories inside ``project_root`` that hold generated
        artifacts.
    :return: ``source_commit`` (full SHA of ``HEAD``) and ``source_tree_modified``.
    """
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=project_root, capture_output=True, text=True, check=True
    ).stdout.strip()
    excluded = [
        f":(exclude){directory.relative_to(project_root)}" for directory in published_directories
    ]
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no", "--", ".", *excluded],
        cwd=project_root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return {"source_commit": commit, "source_tree_modified": bool(status)}


def _cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def artifact_provenance(
    *, execution_target: ExecutionTarget, revision: dict[str, Any]
) -> dict[str, Any]:
    """Execution target, device, source revision and date recorded in every result JSON.

    :param execution_target: Target the recorded run used.
    :param revision: Result of :func:`source_revision`, taken before any artifact is written.
    :return: ``execution_target`` (``"cpu"`` or ``"cuda"``), ``device`` (CPU model or CUDA
        device name), the ``revision`` entries, and ``generated`` (ISO date).
    """
    return {
        "execution_target": execution_target.value,
        "device": (torch.cuda.get_device_name(0) if execution_target.is_gpu else _cpu_model()),
        **revision,
        "generated": date.today().isoformat(),
    }
