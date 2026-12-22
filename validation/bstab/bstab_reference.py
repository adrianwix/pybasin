"""Fetch, verify and decode the bSTAB MATLAB results used as the external reference.

The reference files are the ``results.mat`` workspaces that bSTAB's ``main_*.m``
scripts save. Each one holds bSTAB's settings (``props``) and, per sample, the initial
condition and the label bSTAB assigned to it (``res_detail``). Parameter studies store
one ``res_detail`` table per parameter value.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import scipy.io  # pyright: ignore[reportMissingTypeStubs]

MANIFEST_PATH = Path(__file__).with_name("reference_manifest.json")

# odeset leaves a tolerance empty when the case does not set it; ode45 then uses these.
MATLAB_DEFAULT_RTOL = 1e-3
MATLAB_DEFAULT_ATOL = 1e-6


@dataclass(frozen=True)
class ReferenceManifest:
    """Pinned location and checksums of the bSTAB reference files.

    :ivar repository: GitHub ``owner/name`` of the bSTAB fork holding the results.
    :ivar branch: Branch the pinned commit was taken from.
    :ivar commit: Full commit SHA every file is downloaded from.
    :ivar sha256: Expected SHA-256 hex digest per repository-relative file path.
    """

    repository: str
    branch: str
    commit: str
    sha256: dict[str, str]

    def raw_url(self, path: str) -> str:
        """Return the download URL of ``path`` at the pinned commit."""
        return f"https://raw.githubusercontent.com/{self.repository}/{self.commit}/{path}"


@dataclass(frozen=True)
class ReferencePoint:
    """bSTAB's per-sample result at one parameter value.

    :ivar parameter: Value of the varied parameter, or ``None`` for a single-point study.
    :ivar initial_conditions: Initial conditions, shape ``(n_samples, n_states)``.
    :ivar labels: Label bSTAB assigned to each initial condition, shape ``(n_samples,)``.
    """

    parameter: float | None
    initial_conditions: np.ndarray
    labels: np.ndarray


@dataclass(frozen=True)
class ReferenceStudy:
    """One decoded bSTAB ``results.mat``.

    :ivar path: Repository-relative path of the source file.
    :ivar settings: bSTAB's model, sampling, integration and classification settings.
    :ivar points: Per-sample results, one entry per parameter value.
    """

    path: str
    settings: dict[str, Any]
    points: list[ReferencePoint]


def load_manifest(path: Path = MANIFEST_PATH) -> ReferenceManifest:
    """Read the pinned reference manifest."""
    data = json.loads(path.read_text())
    files = cast(dict[str, dict[str, Any]], data["files"])
    return ReferenceManifest(
        repository=str(data["repository"]),
        branch=str(data["branch"]),
        commit=str(data["commit"]),
        sha256={name: str(entry["sha256"]) for name, entry in files.items()},
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_reference_file(manifest: ReferenceManifest, path: str, cache_dir: Path) -> Path:
    """Return a local copy of ``path`` whose SHA-256 matches the manifest.

    A cached copy is reused when its checksum matches. Otherwise the file is downloaded
    from the pinned commit and rejected unless its checksum matches.

    :raises ValueError: If the downloaded file's checksum differs from the manifest.
    """
    expected = manifest.sha256[path]
    target = cache_dir / manifest.commit / path
    if target.exists() and _sha256(target) == expected:
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    with urllib.request.urlopen(manifest.raw_url(path), timeout=120) as response:
        partial.write_bytes(response.read())
    actual = _sha256(partial)
    if actual != expected:
        partial.unlink()
        raise ValueError(f"Checksum mismatch for {path}: expected {expected}, got {actual}")
    partial.replace(target)
    return target


def _field(struct: Any, name: str) -> Any:
    """Return field ``name`` of a MATLAB struct, or ``None`` when it is absent.

    Nested structs are unwrapped from their 1x1 array; other values are returned as
    stored.
    """
    if struct is None or name not in (struct.dtype.names or ()):
        return None
    value = struct[name]
    if value.dtype.names is not None:
        return value[0, 0]
    return value


def _value(entry: Any) -> Any:
    """Convert a MATLAB scalar, vector or string to a plain Python value."""
    if entry is None:
        return None
    array = np.asarray(entry)
    if array.size == 0:
        return None
    if array.dtype.kind == "U":
        return str(array.ravel()[0])
    flat = array.astype(float).ravel().tolist()
    return flat[0] if len(flat) == 1 else flat


def _or_default(value: Any, default: float) -> Any:
    return default if value is None else value


def _settings(props: Any) -> dict[str, Any]:
    model = _field(props, "model")
    roi = _field(props, "roi")
    ti = _field(props, "ti")
    clust = _field(props, "clust")
    options = _field(ti, "options")
    settings: dict[str, Any] = {
        "ode_params": _value(_field(model, "odeParams")),
        "n_samples": _value(_field(roi, "N")),
        "sampling_min": _value(_field(roi, "minLimits")),
        "sampling_max": _value(_field(roi, "maxLimits")),
        "sampling_pdf": _value(_field(roi, "samplingPDF")),
        "time_span": _value(_field(ti, "tSpan")),
        "steady_state_start": _value(_field(ti, "tStar")),
        "sampling_frequency": _value(_field(ti, "fs")),
        "time_stepper": _value(_field(ti, "timeStepper")),
        "rtol": _or_default(_value(_field(options, "RelTol")), MATLAB_DEFAULT_RTOL),
        "atol": _or_default(_value(_field(options, "AbsTol")), MATLAB_DEFAULT_ATOL),
        "classification_mode": _value(_field(clust, "clustMode")),
        "classification_method": _value(_field(clust, "clustMethod")),
    }
    ap_study = _field(props, "ap_study")
    if ap_study is not None:
        settings["study_mode"] = _value(_field(ap_study, "mode"))
        settings["study_parameter"] = _value(_field(ap_study, "ap"))
        settings["study_parameter_name"] = _value(_field(ap_study, "ap_name"))
    return settings


def _decode_detail(detail: Any) -> tuple[np.ndarray, np.ndarray]:
    """Split one ``res_detail`` cell table into initial conditions and labels.

    Columns of ``res_detail``: initial condition, features, label, classification
    error, bifurcation amplitudes.
    """
    n_samples = detail.shape[0]
    initial_conditions = np.stack([
        np.asarray(detail[i, 0], dtype=np.float64).ravel() for i in range(n_samples)
    ])
    labels = np.array([str(np.asarray(detail[i, 2]).ravel()[0]) for i in range(n_samples)])
    return initial_conditions, labels


def load_reference_study(mat_path: Path, source_path: str) -> ReferenceStudy:
    """Decode a bSTAB ``results.mat`` into settings and per-sample results.

    :param mat_path: Local path of the verified file.
    :param source_path: Repository-relative path, recorded for provenance.
    """
    data: dict[str, Any] = scipy.io.loadmat(  # pyright: ignore[reportUnknownMemberType]
        str(mat_path), variable_names=["props", "res_detail"], spmatrix=False
    )
    props = data["props"][0, 0]
    settings = _settings(props)
    res_detail = data["res_detail"]

    first_dtype: Any = getattr(res_detail.flat[0], "dtype", None)
    is_parameter_study = first_dtype == np.dtype(object)
    if not is_parameter_study:
        initial_conditions, labels = _decode_detail(res_detail)
        return ReferenceStudy(
            path=source_path,
            settings=settings,
            points=[ReferencePoint(None, initial_conditions, labels)],
        )

    ap_study = _field(props, "ap_study")
    parameter_values = np.asarray(_field(ap_study, "ap_values"), dtype=np.float64).ravel()
    details = list(res_detail.ravel())
    if len(details) != len(parameter_values):
        raise ValueError(
            f"{source_path}: {len(details)} result tables for {len(parameter_values)} "
            "parameter values"
        )
    points: list[ReferencePoint] = []
    for value, detail in zip(parameter_values, details, strict=True):
        initial_conditions, labels = _decode_detail(detail)
        points.append(ReferencePoint(float(value), initial_conditions, labels))
    return ReferenceStudy(path=source_path, settings=settings, points=points)
