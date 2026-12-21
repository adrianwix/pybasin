import subprocess
from datetime import date
from pathlib import Path

import pytest
import torch
from test_support import ExecutionTarget, artifact_provenance, requires_cuda, source_revision


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q")
    (tmp_path / "source.py").write_text("x = 1\n")
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "record.json").write_text("{}\n")
    _git(tmp_path, "add", ".")
    _git(
        tmp_path,
        "-c",
        "user.name=test",
        "-c",
        "user.email=test@example.com",
        "commit",
        "-q",
        "-m",
        "initial",
    )
    return tmp_path


def test_source_revision_names_head_of_a_clean_tree(repo: Path) -> None:
    revision = source_revision(repo, [repo / "results"])

    assert revision == {
        "source_commit": _git(repo, "rev-parse", "HEAD"),
        "source_tree_modified": False,
    }


def test_source_revision_ignores_published_directories(repo: Path) -> None:
    (repo / "results" / "record.json").write_text('{"rewritten": true}\n')

    assert source_revision(repo, [repo / "results"])["source_tree_modified"] is False


def test_source_revision_flags_modified_source(repo: Path) -> None:
    (repo / "source.py").write_text("x = 2\n")

    assert source_revision(repo, [repo / "results"])["source_tree_modified"] is True


def test_cpu_provenance_records_target_device_revision_and_date() -> None:
    revision = {"source_commit": "abc", "source_tree_modified": False}

    provenance = artifact_provenance(execution_target=ExecutionTarget.CPU, revision=revision)

    assert provenance["execution_target"] == "cpu"
    assert isinstance(provenance["device"], str) and provenance["device"]
    assert provenance["source_commit"] == "abc"
    assert provenance["source_tree_modified"] is False
    assert provenance["generated"] == date.today().isoformat()


@pytest.mark.gpu
@requires_cuda
def test_gpu_provenance_names_the_cuda_device() -> None:
    provenance = artifact_provenance(
        execution_target=ExecutionTarget.GPU,
        revision={"source_commit": "abc", "source_tree_modified": False},
    )

    assert provenance["execution_target"] == "cuda"
    assert provenance["device"] == torch.cuda.get_device_name(0)
