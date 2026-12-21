# pyright: basic
"""MkDocs macros for TorrStack documentation.

The macros render committed case-study, benchmark, and calculator evidence and
load source snippets without executing experiments during a site build.
"""

# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pyright: reportUnknownVariableType=false, reportMissingTypeArgument=false

import ast
import html
import importlib.util
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from griffe import Docstring, Parser
from scipy import stats as scipy_stats

PROJECT_ROOT = Path(__file__).parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "results"
PYTHON_SOURCE_ROOTS = (
    PROJECT_ROOT / "packages" / "pybasin" / "src",
    PROJECT_ROOT / "packages" / "tstorch" / "src",
    PROJECT_ROOT / "packages" / "case_studies" / "src",
)
TSTORCH_REPORT_STORE = PROJECT_ROOT / "packages" / "tstorch" / "reports" / "store.json"
TSTORCH_FEATURE_SPECS = (
    PROJECT_ROOT / "packages" / "tstorch" / "tests" / "utils" / "feature_specs.py"
)


def _format_bs_with_se(bs: float, se: float) -> str:
    """Format basin stability with standard error."""
    return f"{bs:.5f} ± {se:.5f}"


def _format_bs_with_errors(bs: float, e_abs: float, e_rel: float) -> str:
    """Format basin stability with absolute and relative sampling errors."""
    return f"{bs:.5f} ± {e_abs:.5f} ({e_rel:.2%} relative)"


def _markdown_table_cell(value: str) -> str:
    """Normalize text for a Markdown table cell."""
    return value.replace("\n", " ").replace("|", "\\|").strip()


def _normalize_docstring_markdown(value: str) -> str:
    """Convert docstring inline-code markup into Markdown-friendly text."""
    return re.sub(r"\s+", " ", value.replace("``", "`")).strip()


def _split_default_from_description(description: str) -> tuple[str, str | None]:
    """Extract a trailing 'Defaults to ...' sentence from a field description."""
    match = re.search(r"\s+Defaults?\s+to\s+(.+)\.?$", description)
    if not match:
        return description, None
    default = match.group(1).rstrip(".").strip().strip("`")
    return description[: match.start()].rstrip("."), default


def _annotation_to_markdown(annotation: ast.expr) -> tuple[str, bool]:
    """Render a TypedDict field annotation and whether it is optional."""
    raw = ast.unparse(annotation)
    match = re.fullmatch(r"NotRequired\[(.+)\]", raw)
    if match:
        return match.group(1), True
    match = re.fullmatch(r"Required\[(.+)\]", raw)
    if match:
        return match.group(1), False
    return raw, False


def _resolve_python_object_source(dotted_path: str) -> tuple[Path, str]:
    """Resolve a dotted Python object path to a source file and class name."""
    module_path, _, class_name = dotted_path.rpartition(".")
    if not module_path or not class_name:
        raise ValueError(f"Expected a fully qualified class path, got {dotted_path!r}")

    relative_module = Path(*module_path.split(".")).with_suffix(".py")
    for root in PYTHON_SOURCE_ROOTS:
        candidate = root / relative_module
        if candidate.exists():
            return candidate, class_name
    raise FileNotFoundError(f"Could not find source for {dotted_path!r}")


def typed_dict_schema(dotted_path: str, heading_level: int = 3) -> str:
    """Render a compact Markdown schema for a TypedDict class.

    :param dotted_path: Fully qualified TypedDict class path.
    :param heading_level: Markdown heading level for the schema signature.
    :return: Markdown schema block.
    """
    source_path, class_name = _resolve_python_object_source(dotted_path)
    module_ast = ast.parse(source_path.read_text())
    class_node = next(
        node
        for node in module_ast.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )

    attr_descriptions: dict[str, str] = {}
    docstring = ast.get_docstring(class_node)
    if docstring:
        for section in Docstring(docstring).parse(Parser.google):
            if type(section).__name__ == "DocstringSectionAttributes":
                for attribute in section.value:
                    attr_descriptions[attribute.name] = _normalize_docstring_markdown(
                        attribute.description
                    )

    fields: list[tuple[str, str, bool, str, str | None]] = []
    for statement in class_node.body:
        if not isinstance(statement, ast.AnnAssign) or not isinstance(statement.target, ast.Name):
            continue
        field_name = statement.target.id
        rendered_type, optional = _annotation_to_markdown(statement.annotation)
        description, default = _split_default_from_description(
            attr_descriptions.get(field_name, "")
        )
        if optional and default is None:
            default = "optional"
        fields.append((field_name, rendered_type, optional, description, default))

    has_default = any(default is not None for _, _, _, _, default in fields)
    heading = "#" * heading_level
    lines = [
        f'<a id="{dotted_path}"></a>',
        "",
        f"{heading} {class_name}(TypedDict):",
        "",
    ]
    if has_default:
        lines.extend([
            "| Field | Type | Default | Description |",
            "| --- | --- | --- | --- |",
        ])
        for field_name, rendered_type, _, description, default in fields:
            lines.append(
                f"| `{field_name}` | `{rendered_type}` | `{default or '-'}`"
                f" | {_markdown_table_cell(description)} |"
            )
    else:
        lines.extend([
            "| Field | Type | Description |",
            "| --- | --- | --- |",
        ])
        for field_name, rendered_type, _, description, _ in fields:
            lines.append(
                f"| `{field_name}` | `{rendered_type}` | {_markdown_table_cell(description)} |"
            )
    return "\n".join(lines)


def api_object_heading(title: str, dotted_path: str, heading_level: int = 2) -> str:
    """Render a human-readable API heading with a linked source object path."""
    heading = "#" * heading_level
    escaped_path = html.escape(dotted_path, quote=True)
    return "\n".join([
        f'<a id="{escaped_path}"></a>',
        f"{heading} {title}",
        (
            f'<p class="doc-source-path"><a href="#{escaped_path}">'
            f"<code>{escaped_path}</code></a></p>"
        ),
    ])


def _tstorch_benchmark_helpers() -> Any:
    module_name = "pybasin_docs_tstorch_bench_store"
    if module_name in sys.modules:
        return sys.modules[module_name]
    module_path = PROJECT_ROOT / "scripts" / "benchmark" / "tstorch_bench_store.py"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import benchmark renderer from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _load_tstorch_domain_features() -> dict[str, list[str]]:
    tree = ast.parse(TSTORCH_FEATURE_SPECS.read_text())
    domain_features: dict[str, list[str]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        for key_node, value_node in zip(node.keys, node.values, strict=True):
            if not isinstance(key_node, ast.Constant) or not isinstance(key_node.value, str):
                continue
            if not isinstance(value_node, ast.List):
                continue
            features: list[str] = []
            for item in value_node.elts:
                if not isinstance(item, ast.Call):
                    continue
                if not isinstance(item.func, ast.Name) or item.func.id != "FeatureSpec":
                    continue
                if not item.args or not isinstance(item.args[0], ast.Constant):
                    continue
                if isinstance(item.args[0].value, str):
                    features.append(item.args[0].value)
            if features:
                domain_features[key_node.value] = features
    return domain_features


def _load_tstorch_tsfresh_support() -> dict[str, bool]:
    tree = ast.parse(TSTORCH_FEATURE_SPECS.read_text())
    support: dict[str, bool] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not isinstance(node.func, ast.Name) or node.func.id != "FeatureSpec":
            continue
        if not node.args or not isinstance(node.args[0], ast.Constant):
            continue
        feature_name = node.args[0].value
        if not isinstance(feature_name, str):
            continue
        supports_tsfresh = True
        for keyword in node.keywords:
            if keyword.arg != "supports_tsfresh":
                continue
            if isinstance(keyword.value, ast.Constant) and keyword.value.value is False:
                supports_tsfresh = False
        support[feature_name] = supports_tsfresh
    return support


def _tstorch_domain_title(domain: str) -> str:
    return domain.replace("_", " ").title()


def _tstorch_domain_slug(domain: str) -> str:
    return domain.replace("_", "-")


def _tstorch_status_mark(value: bool | None) -> str:
    if value is True:
        return "✓"
    if value is False:
        return "✗"
    return "?"


def _tstorch_accuracy_mark(
    feature: str, value: bool | None, tsfresh_support: dict[str, bool]
) -> str:
    if value is None and tsfresh_support.get(feature) is False:
        return "n/a"
    return _tstorch_status_mark(value)


def _tstorch_aggregate_status(section: dict[str, Any] | None, key: str) -> bool | None:
    if not section:
        return None
    values = [bool(entry[key]) for entry in section.values()]
    return all(values) if values else None


def _tstorch_feature_statuses(
    feature_data: dict[str, Any],
) -> tuple[bool | None, bool | None, bool | None]:
    return (
        _tstorch_aggregate_status(feature_data.get("precision"), "passed"),
        _tstorch_aggregate_status(feature_data.get("compile"), "compiled"),
        _tstorch_aggregate_status(feature_data.get("export"), "exported"),
    )


_TSTORCH_BENCHMARK_SUMMARY_VARIANTS = {
    "🧊": {
        "single trajectory": "single_trajectory_direct_call_uncompiled",
        "batched trajectory": "batched_trajectories_proxy_call_uncompiled",
        "batched trajectory + args": (
            "batched_trajectories_proxy_call_uncompiled_batched_arguments_count10"
        ),
    },
    "🔥": {
        "single trajectory": "single_trajectory_direct_call_compiled",
        "batched trajectory": "batched_trajectories_proxy_call_compiled",
        "batched trajectory + args": (
            "batched_trajectories_proxy_call_compiled_batched_arguments_count10"
        ),
    },
}


def _tstorch_speed_cell(
    helpers: Any, performance: dict[str, Any], variant: str, backend: str
) -> tuple[str, bool]:
    tstorch_cell = performance.get(variant, {}).get(backend)
    tsfresh_cell, _ = helpers.tsfresh_cell(performance, variant)
    if tstorch_cell is None or tsfresh_cell is None:
        return "-", False
    tstorch_mean = tstorch_cell["mean_ms"]
    tsfresh_mean = tsfresh_cell["mean_ms"]
    if tstorch_mean <= 0 or tsfresh_mean <= 0:
        return "-", False
    if tstorch_mean < tsfresh_mean:
        return f"{_tstorch_format_speedup(tsfresh_mean / tstorch_mean)} faster", True
    return f"{_tstorch_format_speedup(tstorch_mean / tsfresh_mean)} slower", False


def _tstorch_format_speedup(value: float) -> str:
    return f"{value:.2f}x"


def _tstorch_benchmark_summary_table(
    helpers: Any, store: dict[str, Any], features: list[str], backend: str
) -> list[str]:
    lines = [
        f"#### `{backend}`",
        "",
        '<div class="tstorch-benchmark-summary-table" markdown="1">',
        "",
        "<table>",
        "<thead>",
        "<tr>",
        "<th>feature (cold/warm)</th>",
        "<th>single trajectory</th>",
        "<th>batched trajectory</th>",
        "<th>batched trajectory and args</th>",
        "</tr>",
        "</thead>",
        "<tbody>",
    ]
    for feature in features:
        performance = store[feature].get("performance", {})
        for mode, variants in _TSTORCH_BENCHMARK_SUMMARY_VARIANTS.items():
            lines.append("<tr>")
            lines.append(f"<td><code>{html.escape(feature)}</code> {mode}</td>")
            cells = [
                _tstorch_speed_cell(helpers, performance, variants[column], backend)
                for column in variants
            ]
            for value, faster in cells:
                css_class = ' class="tstorch-faster-cell"' if faster else ""
                lines.append(f"<td{css_class}>{html.escape(value)}</td>")
            lines.append("</tr>")
    lines.extend([
        "</tbody>",
        "</table>",
        "",
        "</div>",
        "",
    ])
    return lines


def _tstorch_benchmark_summary(
    helpers: Any, store: dict[str, Any], features: list[str]
) -> list[str]:
    lines = [
        "### Benchmark Summary",
        "",
    ]
    lines.extend(_tstorch_benchmark_summary_table(helpers, store, features, "tstorch_cpu"))
    lines.extend(_tstorch_benchmark_summary_table(helpers, store, features, "tstorch_gpu"))
    lines.extend([
        '<p class="tstorch-benchmark-summary-hint">🧊 = uncompiled cold execution. 🔥 = compiled'
        " warmed execution. Values are tstorch speed relative to tsfresh; the one-round"
        " compile-cost row is excluded. The args column uses count=10.</p>",
        "",
    ])
    return lines


def _tstorch_benchmark_store() -> dict[str, Any]:
    helpers = _tstorch_benchmark_helpers()
    return helpers.load_store(TSTORCH_REPORT_STORE)


def _tstorch_benchmark_intro() -> list[str]:
    return [
        "## What is benchmarked",
        "",
        "These pages track tstorch feature calculators against tsfresh and against tracing"
        " requirements needed by `TorchFeatureExtractor` consumers.",
        "",
        "| Check | What it answers |",
        "| --- | --- |",
        "| Numerical accuracy | Does the tstorch feature match tsfresh on the canonical"
        " pybasin trajectories, including NaN behavior? |",
        "| `torch.compile(fullgraph=True)` | Can the feature trace as one full graph under"
        " `torch.compile`? |",
        "| `torch.export` | Can the feature be captured by `torch.export` with a dynamic batch"
        " dimension? |",
        "| Single-trajectory performance | How fast is a raw feature call on the canonical"
        " trajectories? |",
        "| Batched performance | How fast is a raw feature call or `TorchFeatureExtractor` call"
        " on 10,000 pendulum trajectories? |",
        "| Batched-argument performance | How performance changes when a parametrized feature"
        " receives 1, 5, or 10 parameter combinations in one extractor call. |",
        "",
        "A `?` means the result has not been recorded in `store.json` yet. Regenerate with"
        " `scripts/benchmark/benchmark-feature.sh --match <domain>[/<feature>]`.",
        "",
        "Numerical accuracy passes when `abs(diff) <= atol + rtol * abs(tsfresh)` and NaN"
        " positions match. The default tolerance is `atol=1e-4, rtol=1e-4`; feature rows"
        " show `-` for `atol` or `rtol` when that value uses the default.",
        "",
    ]


def tstorch_benchmark_overview() -> str:
    """Render the tstorch benchmark overview from the benchmark store."""
    helpers = _tstorch_benchmark_helpers()
    store = _tstorch_benchmark_store()
    domain_features = _load_tstorch_domain_features()
    tsfresh_support = _load_tstorch_tsfresh_support()
    lines = _tstorch_benchmark_intro()
    lines.extend(helpers.render_benchmark_inventory())
    lines.extend(helpers.render_performance_summary(store))
    lines.extend([
        "## Domains",
        "",
        "| domain | features | numerical accuracy | torch.compile | torch.export |",
        "| --- | ---: | --- | --- | --- |",
    ])
    for domain in sorted(domain_features):
        features = [feature for feature in domain_features[domain] if feature in store]
        precision_values: list[bool] = []
        compile_values: list[bool] = []
        export_values: list[bool] = []
        has_precision = has_compile = has_export = False
        for feature in features:
            precision, compiled, exported = _tstorch_feature_statuses(store[feature])
            if precision is not None or tsfresh_support.get(feature) is False:
                has_precision = True
                precision_values.append(True if precision is None else precision)
            if compiled is not None:
                has_compile = True
                compile_values.append(compiled)
            if exported is not None:
                has_export = True
                export_values.append(exported)
        lines.append(
            f"| [{_tstorch_domain_title(domain)}](details/{_tstorch_domain_slug(domain)}.md) | "
            f"{len(features)} | "
            f"{_tstorch_status_mark(all(precision_values) if has_precision else None)} | "
            f"{_tstorch_status_mark(all(compile_values) if has_compile else None)} | "
            f"{_tstorch_status_mark(all(export_values) if has_export else None)} |"
        )
    return "\n".join(lines)


def tstorch_benchmark_domain(domain: str) -> str:
    """Render one tstorch benchmark domain page from the benchmark store."""
    helpers = _tstorch_benchmark_helpers()
    store = _tstorch_benchmark_store()
    domain_features = _load_tstorch_domain_features()
    tsfresh_support = _load_tstorch_tsfresh_support()
    features = [feature for feature in domain_features.get(domain, []) if feature in store]
    lines = [
        "Benchmark definitions and data-set descriptions are on the"
        " [evaluation overview](../index.md).",
        "",
        "## Feature status",
        "",
        "| feature | numerical accuracy | torch.compile | torch.export |",
        "| --- | --- | --- | --- |",
    ]
    for feature in features:
        precision, compiled, exported = _tstorch_feature_statuses(store[feature])
        lines.append(
            f"| [`{feature}`](#{feature}) | "
            f"{_tstorch_accuracy_mark(feature, precision, tsfresh_support)} | "
            f"{_tstorch_status_mark(compiled)} | {_tstorch_status_mark(exported)} |"
        )
    lines.append("")
    lines.extend(_tstorch_benchmark_summary(helpers, store, features))

    for feature in features:
        lines.append(f"## `{feature}`")
        lines.append("")
        note = helpers.FEATURE_NOTES.get(feature)
        if note:
            lines.append(f"**Note:** {note}")
            lines.append("")
        precision = store[feature].get("precision")
        if precision:
            lines.extend(helpers.render_precision_table(precision))
            lines.append("")
        compile_section = store[feature].get("compile")
        if compile_section:
            lines.extend(helpers.render_compile_table(compile_section))
            lines.append("")
        export_section = store[feature].get("export")
        if export_section:
            lines.extend(helpers.render_export_table(export_section))
            lines.append("")
        performance = store[feature].get("performance")
        if performance:
            lines.extend(helpers.render_performance_table(performance))
            lines.append("")
    return "\n".join(lines)


def tstorch_numerical_summary() -> str:
    """Render numerical verification status by calculator domain."""
    store = _tstorch_benchmark_store()
    domain_features = _load_tstorch_domain_features()
    tsfresh_support = _load_tstorch_tsfresh_support()
    lines = [
        "The comparison uses the canonical pybasin trajectories and checks both finite"
        " values and NaN positions. A value passes when"
        " `abs(diff) <= atol + rtol * abs(tsfresh)`.",
        "",
        "| domain | recorded features | status |",
        "| --- | ---: | --- |",
    ]
    for domain in sorted(domain_features):
        features = [feature for feature in domain_features[domain] if feature in store]
        statuses: list[bool] = []
        for feature in features:
            precision, _, _ = _tstorch_feature_statuses(store[feature])
            if precision is not None or tsfresh_support.get(feature) is False:
                statuses.append(True if precision is None else precision)
        status = all(statuses) if statuses else None
        lines.append(
            f"| [{_tstorch_domain_title(domain)}](details/{_tstorch_domain_slug(domain)}.md)"
            f" | {len(statuses)} | {_tstorch_status_mark(status)} |"
        )
    return "\n".join(lines)


def tstorch_compile_export_summary() -> str:
    """Render compilation and export status by calculator domain."""
    store = _tstorch_benchmark_store()
    domain_features = _load_tstorch_domain_features()
    lines = [
        "Compilation is tested with `torch.compile(fullgraph=True)`. Export checks use a"
        " dynamic batch dimension so the captured program is useful beyond one fixed input.",
        "",
        "| domain | features | torch.compile | torch.export |",
        "| --- | ---: | --- | --- |",
    ]
    for domain in sorted(domain_features):
        features = [feature for feature in domain_features[domain] if feature in store]
        compile_values: list[bool] = []
        export_values: list[bool] = []
        for feature in features:
            _, compiled, exported = _tstorch_feature_statuses(store[feature])
            if compiled is not None:
                compile_values.append(compiled)
            if exported is not None:
                export_values.append(exported)
        lines.append(
            f"| [{_tstorch_domain_title(domain)}](details/{_tstorch_domain_slug(domain)}.md)"
            f" | {len(features)} |"
            f" {_tstorch_status_mark(all(compile_values) if compile_values else None)} |"
            f" {_tstorch_status_mark(all(export_values) if export_values else None)} |"
        )
    return "\n".join(lines)


def tstorch_performance_summary() -> str:
    """Render the cross-domain performance summary."""
    helpers = _tstorch_benchmark_helpers()
    return "\n".join(helpers.render_performance_summary(_tstorch_benchmark_store()))


def cpu_gpu_tabs(
    case_id: str,
    images: list[tuple[str, str]],
    gpu_images: list[tuple[str, str]] | None = None,
) -> str:
    """Render synced CPU/GPU result tabs for a case study.

    Uses Material for MkDocs' ``content.tabs.link`` feature: content tabs sharing the
    same title ("CPU"/"GPU") stay in sync with every other matching tab on the page --
    and site-wide, via localStorage -- so switching one switches all of them at once.

    :param case_id: The CPU ``comparison_table`` case id (e.g. ``"duffing_case1"``). The
        GPU variant is assumed to be ``f"{case_id}_gpu"``, matching the
        ``artifact_suffix="_gpu"`` convention the GPU-only integration tests write to.
    :param images: ``(alt_text, filename)`` pairs, filename relative to
        ``docs/assets/case_studies/`` for the CPU run. Unless ``gpu_images`` is given,
        GPU filenames are derived by inserting ``_gpu`` right after ``case_id`` in each
        CPU filename -- the CPU and GPU integration tests are written to request the
        same plots for a given case, so the two image lists normally stay in lockstep.
    :param gpu_images: Explicit override for the GPU tab's image list, for the rare case
        where it doesn't exactly mirror the CPU list (e.g. a plot failed to generate for
        that particular case). Defaults to the auto-derived list from ``images``.
    :return: Markdown for a synced CPU/GPU tabbed block.
    """
    gpu_case_id = f"{case_id}_gpu"

    def _render(tab_case_id: str, tab_images: list[tuple[str, str]]) -> str:
        lines = [comparison_table(tab_case_id), ""]
        for alt_text, filename in tab_images:
            lines.append(f"![{alt_text}](../assets/case_studies/{filename})")
            lines.append("")
        return "\n".join(lines).rstrip()

    def _indent(text: str) -> str:
        return "\n".join(f"    {line}" if line else "" for line in text.split("\n"))

    if gpu_images is None:
        gpu_images = [
            (alt_text, filename.replace(case_id, gpu_case_id, 1)) for alt_text, filename in images
        ]

    cpu_block = _indent(_render(case_id, images))
    gpu_block = _indent(_render(gpu_case_id, gpu_images))

    return f'=== "CPU"\n\n{cpu_block}\n\n=== "GPU"\n\n{gpu_block}'


def _format_mcc(value: Any) -> str:
    """Format an MCC that is NaN when one labeling has a single class."""
    mcc = float(value)
    return "n/a" if math.isnan(mcc) else f"{mcc:.4f}"


def _format_parameter(param_value: Any) -> str:
    if param_value is None:
        return "-"
    if isinstance(param_value, float):
        if param_value < 0.01:
            return f"{param_value:.1e}"
        return f"{param_value:.4f}".rstrip("0").rstrip(".")
    return str(param_value)


def _render_provenance(data: dict[str, Any]) -> str:
    """One line naming the execution target, device and source revision of an artifact."""
    provenance: dict[str, Any] | None = data.get("provenance")
    if not provenance:
        return (
            '!!! warning "Unknown provenance"\n'
            "    This artifact does not record where it was generated."
        )
    commit = str(provenance.get("source_commit", ""))[:12]
    modified = " with uncommitted changes" if provenance.get("source_tree_modified") else ""
    return (
        f"*Generated on {provenance.get('generated', '?')} with the "
        f"{provenance.get('execution_target', '?')} target on "
        f"{provenance.get('device', '?')}, from commit `{commit}`{modified}.*"
    )


def comparison_table(case_id: str) -> str:
    """Render a comparison table from a JSON artifact.

    Every table starts with the artifact's provenance. Records with paired comparisons
    against stored labels render the classification summary and a table with the
    pybasin and reference basin fractions, their sampling errors and the paired z-score
    against the test's limit; parameter sweeps add a parameter column, and mark the
    points whose GPU rerun the test records without asserting it, with the test's reason.
    Unsupervised tests add cluster quality metrics and purity. Records with published values render
    them in a separate table without a pass/fail verdict.

    :param case_id: Case identifier (e.g., "pendulum_case1", "pendulum_case2").
    :return: Markdown table string.
    """
    json_path = ARTIFACTS_DIR / f"{case_id}_comparison.json"

    if not json_path.exists():
        return f'!!! warning "Missing Data"\n    Comparison data not found: `{case_id}_comparison.json`\n    Run tests with `--generate-artifacts` to generate.'

    with open(json_path) as f:
        data: dict[str, Any] = json.load(f)

    records: list[dict[str, Any]] = data.get("parameter_results", [data])
    first_record = records[0] if records else data
    first_attractors = first_record.get("attractors", [])
    if first_attractors and "agreement_count" not in first_attractors[0]:
        return (
            '!!! warning "Artifact requires regeneration"\n'
            "    This result predates the paired basin-fraction artifact schema. "
            "Regenerate it on the recorded execution target."
        )

    parts = [_render_provenance(data)]
    if first_attractors:
        if "parameter_results" in data:
            parts.append(_render_parameter_sweep_table(data))
        elif "overall_agreement" in data:
            parts.append(_render_unsupervised_table(data))
        else:
            parts.append(_render_single_point_table(data))
    if any(record.get("published") for record in records):
        parts.append(_render_published_table(data, records))
    return "\n\n".join(parts)


def _render_published_table(data: dict[str, Any], records: list[dict[str, Any]]) -> str:
    """Render pybasin fractions next to published values, without a verdict."""
    reference_name = records[0].get("published_reference_name") or "Published"
    param_name: str = data.get("parameter_name", "Parameter")
    table_lines: list[str] = [
        f"| {param_name} | pybasin fraction | pybasin BS (e_abs) | {reference_name} | Difference |",
        "|---:|---|---|---:|---:|",
    ]
    for record in records:
        param_str = _format_parameter(record.get("parameter_value"))
        for i, published in enumerate(record.get("published", [])):
            table_lines.append(
                f"| {param_str if i == 0 else ''} | {published['quantity']} | "
                f"{_format_bs_with_se(published['actual_bs'], published['actual_e_abs'])} | "
                f"{published['published_bs']:.3f} | {published['difference']:+.3f} |"
            )
    return "\n".join(table_lines)


def _render_single_point_table(data: dict[str, Any]) -> str:
    """Render table for single-point comparison."""
    attractors: list[dict[str, Any]] = data.get("attractors", [])

    metrics: dict[str, Any] = data.get("classification_metrics") or {}
    macro_f1 = float(metrics.get("macro_f1", 0.0))
    mismatch_count = int(metrics.get("mismatch_count", 0))
    sample_count = int(metrics.get("sample_count", 0))
    mismatch_rate = float(metrics.get("mismatch_rate", 0.0))
    f1_per_class: dict[str, float] = metrics.get("f1_per_class", {})
    reference_name = data.get("reference_name", "Reference")
    sigma_limit = float(data["uncertainty_sigma_limit"])

    summary_lines: list[str] = [
        "**Overall Classification Quality:**",
        "",
        f"- Matthews Correlation Coefficient: {_format_mcc(metrics.get('matthews_corrcoef', 'nan'))}",
        f"- Macro F1: {macro_f1:.4f}",
        f"- Paired mismatches: {mismatch_count}/{sample_count} ({mismatch_rate:.2%})",
        f"- Paired z limit: {sigma_limit:.2f}",
        "",
    ]

    table_lines: list[str] = [
        f"| Attractor | F1 | pybasin BS (e_abs, e_rel) | {reference_name} BS (e_abs, e_rel) | z | Status |",
        "|-----------|---:|----------------------------|------------------------------------|---:|--------|",
    ]

    for a in attractors:
        actual_str = _format_bs_with_errors(a["actual_bs"], a["actual_e_abs"], a["actual_e_rel"])
        reference_str = _format_bs_with_errors(
            a["reference_bs"], a["reference_e_abs"], a["reference_e_rel"]
        )
        z_score = float(a["sampling_uncertainty_z_score"])
        status = "pass" if z_score <= sigma_limit else "fail"
        f1 = f1_per_class.get(str(a["label"]), 0.0)
        table_lines.append(
            f"| {a['label']} | {f1:.4f} | {actual_str} | {reference_str} | "
            f"{z_score:.2f} | {status} |"
        )

    return "\n".join(summary_lines + table_lines)


def _render_unsupervised_table(data: dict[str, Any]) -> str:
    """Render table for unsupervised clustering comparison."""
    attractors: list[dict[str, Any]] = data.get("attractors", [])

    n_found = data.get("n_clusters_found", 0)
    n_expected = data.get("n_clusters_expected", 0)
    agreement = data.get("overall_agreement", 0.0)
    ari = data.get("adjusted_rand_index", 0.0)
    metrics: dict[str, Any] = data.get("classification_metrics") or {}
    macro_f1 = float(metrics.get("macro_f1", 0.0))
    mismatch_count = int(metrics.get("mismatch_count", 0))
    sample_count = int(metrics.get("sample_count", 0))
    mismatch_rate = float(metrics.get("mismatch_rate", 0.0))
    f1_per_class: dict[str, float] = metrics.get("f1_per_class", {})
    reference_name = data.get("reference_name", "Reference")
    sigma_limit = float(data["uncertainty_sigma_limit"])

    summary_lines: list[str] = [
        "**Cluster Quality Metrics:**",
        "",
        f"- Clusters found: {n_found} (expected: {n_expected})",
        f"- Overall agreement: {agreement:.1%}",
        f"- Adjusted Rand Index: {ari:.4f}",
        f"- Matthews Correlation Coefficient: {_format_mcc(metrics.get('matthews_corrcoef', 'nan'))}",
        f"- Macro F1: {macro_f1:.4f}",
        f"- Paired mismatches: {mismatch_count}/{sample_count} ({mismatch_rate:.2%})",
        f"- Paired z limit: {sigma_limit:.2f}",
        "",
    ]

    table_lines: list[str] = [
        f"| Attractor | DBSCAN | Purity | F1 | pybasin BS (e_abs, e_rel) | {reference_name} BS (e_abs, e_rel) | z | Status |",
        "|-----------|--------|--------|---:|----------------------------|------------------------------------|---:|--------|",
    ]

    for a in attractors:
        actual_str = _format_bs_with_errors(a["actual_bs"], a["actual_e_abs"], a["actual_e_rel"])
        reference_str = _format_bs_with_errors(
            a["reference_bs"], a["reference_e_abs"], a["reference_e_rel"]
        )
        dbscan_label = a.get("dbscan_label", "-")
        purity_str = f"{a.get('purity', 0.0):.1%}"
        z_score = float(a["sampling_uncertainty_z_score"])
        status = "pass" if z_score <= sigma_limit else "fail"
        f1 = f1_per_class.get(str(a["label"]), 0.0)
        table_lines.append(
            f"| {a['label']} | {dbscan_label} | {purity_str} | {f1:.4f} | {actual_str} | "
            f"{reference_str} | {z_score:.2f} | {status} |"
        )

    return "\n".join(summary_lines + table_lines)


def _render_parameter_sweep_table(data: dict[str, Any]) -> str:
    """Render table for parameter sweep comparison as a single consolidated table."""
    parameter_results: list[dict[str, Any]] = data.get("parameter_results", [])

    param_name: str = data.get("parameter_name", "Parameter")

    mcc_values = [
        float((result.get("classification_metrics") or {}).get("matthews_corrcoef", "nan"))
        for result in parameter_results
    ]
    asserted_mcc = [
        mcc
        for result, mcc in zip(parameter_results, mcc_values, strict=True)
        if not result.get("gpu_exemption")
    ]
    defined_mcc = [mcc for mcc in asserted_mcc if not math.isnan(mcc)]
    header_lines: list[str] = []
    if defined_mcc:
        header_lines.append(f"**Average MCC = {sum(defined_mcc) / len(defined_mcc):.4f}**")
        if len(defined_mcc) < len(asserted_mcc):
            header_lines.append("")
            header_lines.append(
                "*MCC is undefined (n/a) where the labelings differ and one of them has a "
                "single class; those points are left out of the average.*"
            )
        if len(asserted_mcc) < len(mcc_values):
            header_lines.append("")
            header_lines.append(
                "*The average covers the asserted points only; the MCC of each point "
                "recorded without assertion is in its row.*"
            )
        header_lines.append("")
    limits = [
        float(result["uncertainty_sigma_limit"])
        for result in parameter_results
        if result.get("uncertainty_sigma_limit") is not None
    ]
    sigma_limit = limits[0] if limits else math.inf
    header_lines.append(
        f"**Paired z limit:** {sigma_limit:.2f}" if limits else "**Paired z limit:** none"
    )
    header_lines.append("")
    exemptions: dict[str, list[str]] = {}
    for result in parameter_results:
        if result.get("gpu_exemption"):
            exemptions.setdefault(str(result["gpu_exemption"]), []).append(
                _format_parameter(result.get("parameter_value"))
            )
    for reason, points in exemptions.items():
        header_lines.append(
            f"*Recorded, not asserted, at {param_name} = {', '.join(points)}: {reason}*"
        )
        header_lines.append("")

    table_lines: list[str] = [
        f"| {param_name} | Attractor | pybasin BS (e_abs, e_rel) | Reference BS (e_abs, e_rel) | F1 | MCC | z | Status |",
        "|-------------|-----------|----------------------------|-----------------------------|---:|----:|---:|--------|",
    ]

    for result, mcc in zip(parameter_results, mcc_values, strict=True):
        param_str = _format_parameter(result.get("parameter_value"))
        metrics = result.get("classification_metrics") or {}
        f1_per_class: dict[str, float] = metrics.get("f1_per_class", {})
        attractors: list[dict[str, Any]] = result.get("attractors", [])

        exempt = bool(result.get("gpu_exemption"))
        for i, a in enumerate(attractors):
            actual_str = _format_bs_with_errors(
                a["actual_bs"], a["actual_e_abs"], a["actual_e_rel"]
            )
            reference_str = _format_bs_with_errors(
                a["reference_bs"], a["reference_e_abs"], a["reference_e_rel"]
            )
            f1 = f1_per_class.get(str(a["label"]), 0.0)
            z_score = float(a["sampling_uncertainty_z_score"])
            if exempt:
                status = "not asserted"
            elif z_score <= sigma_limit:
                status = "pass"
            else:
                status = "fail"

            if i == 0:
                table_lines.append(
                    f"| {param_str} | {a['label']} | {actual_str} | {reference_str} | "
                    f"{f1:.4f} | {_format_mcc(mcc)} | {z_score:.2f} | {status} |"
                )
            else:
                table_lines.append(
                    f"| | {a['label']} | {actual_str} | {reference_str} | {f1:.4f} | | "
                    f"{z_score:.2f} | {status} |"
                )

    return "\n".join(header_lines + table_lines)


def load_snippet(spec: str) -> str:
    """Load a code snippet from a source file.

    :param spec: Specification in format "path/to/file.py::function_name". Path is
                 resolved relative to the project root and each entry in
                 ``PYTHON_SOURCE_ROOTS``, in that order.
    :return: Markdown-formatted code block with the extracted function.
    """
    try:
        file_path_str, func_name = spec.split("::")
    except ValueError:
        return f'!!! error "Invalid Format"\n    Expected format: `path/to/file.py::function_name`\n    Got: `{spec}`'

    file_path = None
    for root in (PROJECT_ROOT, *PYTHON_SOURCE_ROOTS):
        candidate = root / file_path_str
        if candidate.exists():
            file_path = candidate
            break

    if file_path is None:
        return f'!!! error "File Not Found"\n    Could not find file: `{file_path_str}`'

    try:
        source_code = file_path.read_text()
        tree = ast.parse(source_code)

        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == func_name:
                lines = source_code.splitlines()
                start_line = node.lineno - 1
                end_line = node.end_lineno if node.end_lineno else len(lines)

                function_code = "\n".join(lines[start_line:end_line])

                return f"```python\n{function_code}\n```"

        return f'!!! warning "Function Not Found"\n    Could not find function `{func_name}` in `{file_path_str}`'

    except SyntaxError as e:
        return f'!!! error "Syntax Error"\n    Failed to parse `{file_path_str}`: {e}'
    except Exception as e:
        return f'!!! error "Error"\n    Failed to load snippet: {e}'


BENCHMARK_RESULTS_DIR = PROJECT_ROOT / "benchmarks" / "end_to_end" / "results"
SOLVER_COMPARISON_RESULTS_DIR = PROJECT_ROOT / "benchmarks" / "solver_comparison" / "results"


SOLVER_IMPLEMENTATIONS: list[tuple[str, str, str]] = [
    ("MATLAB ode45", "cpu", "MATLAB ode45"),
    ("JAX/Diffrax", "cpu", "JAX (CPU)"),
    ("JAX/Diffrax", "cuda", "JAX (CUDA)"),
    ("torchdiffeq", "cpu", "torchdiffeq (CPU)"),
    ("torchdiffeq", "cuda", "torchdiffeq (CUDA)"),
    ("torchode", "cuda", "torchode (CUDA)"),
    ("Julia Ensemble", "cpu", "Julia (CPU)"),
    ("Julia Ensemble", "cuda", "Julia (GPU)"),
    ("scipy", "cpu", "scipy (CPU)"),
]


def _fmt_solver_cell(
    t: float, baseline_t: float | None, rank: int, is_baseline: bool = False
) -> str:
    """Format a solver table cell with optional speedup and rank styling.

    :param t: Time value in seconds.
    :param baseline_t: Baseline time for speedup calculation.
    :param rank: 1=bold (fastest), 2=italic (second fastest), 0=normal.
    :param is_baseline: If True, don't show speedup.
    :return: Formatted Markdown cell string.
    """
    if is_baseline:
        cell = f"{t:.3f}s"
    elif baseline_t is not None:
        cell = f"{t:.3f}s ({baseline_t / t:.3f}×)"
    else:
        cell = f"{t:.3f}s"
    if rank == 1:
        return f"**{cell}**"
    elif rank == 2:
        return f"*{cell}*"
    return cell


def solver_comparison_table() -> str:
    """Render solver comparison table from CSV data.

    Solvers as rows, N values as columns. Each non-baseline cell shows time and
    speedup relative to MATLAB ode45. Bold marks the fastest solver per column,
    italic marks the second fastest.

    :return: Markdown table string.
    """
    csv_path = SOLVER_COMPARISON_RESULTS_DIR / "solver_comparison.csv"

    if not csv_path.exists():
        return '!!! warning "Missing Data"\n    Solver comparison data not found. Run `uv run python benchmarks/solver_comparison/compare_all.py` to generate.'

    df = pd.read_csv(csv_path)

    solver_keys: list[tuple[str, str]] = [(s, d) for s, d, _ in SOLVER_IMPLEMENTATIONS]
    solver_labels: dict[tuple[str, str], str] = {
        (s, d): lbl for s, d, lbl in SOLVER_IMPLEMENTATIONS
    }
    baseline_solver, baseline_device = "MATLAB ode45", "cpu"

    n_values: list[int] = sorted(df["N"].unique().tolist())

    n_headers: list[str] = [f"N = {n:,}" for n in n_values]
    table_lines: list[str] = [
        "| Solver | " + " | ".join(n_headers) + " |",
        "|--------|" + "|".join(["--:" for _ in n_values]) + "|",
    ]

    times_grid: dict[tuple[str, str], dict[int, float | None]] = {}
    for solver, device in solver_keys:
        times_grid[(solver, device)] = {}
        for n in n_values:
            sub = cast(
                pd.DataFrame,
                df[(df["solver"] == solver) & (df["device"] == device) & (df["N"] == n)],
            )
            times_grid[(solver, device)][n] = (
                float(sub["mean_time"].iloc[0]) if len(sub) > 0 else None
            )

    ranks_per_n: dict[int, dict[tuple[str, str], int]] = {}
    for n in n_values:
        available: dict[tuple[str, str], float] = {}
        for key in solver_keys:
            t = times_grid[key][n]
            if t is not None:
                available[key] = t
        sorted_keys = sorted(available, key=lambda k: available[k])
        ranks_per_n[n] = {k: i + 1 for i, k in enumerate(sorted_keys)}

    for solver, device in solver_keys:
        is_baseline = solver == baseline_solver and device == baseline_device
        row_parts: list[str] = [solver_labels[(solver, device)]]
        for n in n_values:
            t = times_grid[(solver, device)][n]
            if t is None:
                row_parts.append("—")
            else:
                baseline_t = times_grid.get((baseline_solver, baseline_device), {}).get(n)
                rank = ranks_per_n[n].get((solver, device), 0)
                row_parts.append(_fmt_solver_cell(t, baseline_t, rank, is_baseline))
        table_lines.append("| " + " | ".join(row_parts) + " |")

    return "\n".join(table_lines)


def solver_matlab_speedup_table() -> str:
    """Render speedup vs MATLAB table from CSV data.

    Same layout as ``solver_comparison_table`` but only shows the speedup
    factor relative to MATLAB ode45 (no absolute times).

    :return: Markdown table string.
    """
    csv_path = SOLVER_COMPARISON_RESULTS_DIR / "solver_comparison.csv"

    if not csv_path.exists():
        return '!!! warning "Missing Data"\n    Solver comparison data not found.'

    df = pd.read_csv(csv_path)

    solver_keys: list[tuple[str, str]] = [(s, d) for s, d, _ in SOLVER_IMPLEMENTATIONS]
    solver_labels: dict[tuple[str, str], str] = {
        (s, d): lbl for s, d, lbl in SOLVER_IMPLEMENTATIONS
    }
    baseline_solver, baseline_device = "MATLAB ode45", "cpu"

    n_values: list[int] = sorted(df["N"].unique().tolist())

    n_headers: list[str] = [f"N = {n:,}" for n in n_values]
    table_lines: list[str] = [
        "| Solver | " + " | ".join(n_headers) + " |",
        "|--------|" + "|".join(["--:" for _ in n_values]) + "|",
    ]

    for solver, device in solver_keys:
        is_baseline = solver == baseline_solver and device == baseline_device
        row_parts: list[str] = [solver_labels[(solver, device)]]
        for n in n_values:
            sub = cast(
                pd.DataFrame,
                df[(df["solver"] == solver) & (df["device"] == device) & (df["N"] == n)],
            )
            if len(sub) == 0:
                row_parts.append("—")
                continue
            t = float(sub["mean_time"].iloc[0])
            if is_baseline:
                row_parts.append("*baseline*")
            else:
                baseline_sub = cast(
                    pd.DataFrame,
                    df[
                        (df["solver"] == baseline_solver)
                        & (df["device"] == baseline_device)
                        & (df["N"] == n)
                    ],
                )
                if len(baseline_sub) > 0:
                    baseline_t = float(baseline_sub["mean_time"].iloc[0])
                    speedup = baseline_t / t
                    direction = "faster" if speedup > 1 else "slower"
                    row_parts.append(f"{speedup:.3f}× {direction}")
                else:
                    row_parts.append("—")
        table_lines.append("| " + " | ".join(row_parts) + " |")

    return "\n".join(table_lines)


def benchmark_comparison_table() -> str:
    """Render benchmark comparison table from CSV data.

    Each non-MATLAB column shows time and speedup vs MATLAB, e.g. ``5.73s (2.8x)``.
    The fastest implementation per row is **bolded**. When the GPU wins, the best
    CPU-only option is also bolded so readers can identify the best no-GPU alternative.
    Prefers the all-tools CSV (generated with ``--all``) over the two-tool CSV.

    :return: Markdown table string.
    """
    csv_path_all = BENCHMARK_RESULTS_DIR / "end_to_end_comparison_all.csv"
    csv_path = BENCHMARK_RESULTS_DIR / "end_to_end_comparison.csv"

    if csv_path_all.exists():
        df = pd.read_csv(csv_path_all)
    elif csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        return '!!! warning "Missing Data"\n    Benchmark data not found. Run `bash scripts/generate_benchmark_plots.sh --all` to generate.'

    impl_order = ["MATLAB", "Python CPU", "Python CUDA", "Attractors.jl", "pynamicalsys"]
    present_impls = [impl for impl in impl_order if impl in df["implementation"].unique()]
    has_cuda = "Python CUDA" in present_impls

    table_lines: list[str] = [
        "| N | " + " | ".join(present_impls) + " |",
        "|--:|" + "|".join(["--:" for _ in present_impls]) + "|",
    ]

    cuda_won_any = False

    for n in sorted(df["N"].unique()):
        n_data = cast(pd.DataFrame, df[df["N"] == n])
        matlab_row = cast(pd.DataFrame, n_data[n_data["implementation"] == "MATLAB"])
        matlab_time = matlab_row["mean_time"].values[0] if len(matlab_row) > 0 else float("nan")

        # Collect times for present implementations
        row_times: dict[str, float] = {}
        for impl in present_impls:
            impl_row = cast(pd.DataFrame, n_data[n_data["implementation"] == impl])
            if len(impl_row) > 0:
                row_times[impl] = float(impl_row["mean_time"].values[0])

        winner = min(row_times, key=lambda x: row_times[x]) if row_times else None
        cuda_won = winner == "Python CUDA"
        if cuda_won:
            cuda_won_any = True
            # Best non-GPU, non-MATLAB option for readers without a GPU
            cpu_candidates = {
                k: v for k, v in row_times.items() if k not in ("Python CUDA", "MATLAB")
            }
            best_cpu = (
                min(cpu_candidates, key=lambda x: cpu_candidates[x]) if cpu_candidates else None
            )
        else:
            best_cpu = None

        cells: list[str] = [f"{n:,}"]
        for impl in present_impls:
            if impl not in row_times:
                cells.append("—")
                continue
            t = row_times[impl]
            if impl == "MATLAB":
                cell = f"{t:.2f}s"
            else:
                factor = matlab_time / t if t > 0 and not np.isnan(matlab_time) else float("nan")
                factor_str = f"{factor:.1f}×" if not np.isnan(factor) else "?"
                cell = f"{t:.2f}s ({factor_str})"

            if impl == winner or (cuda_won and impl == best_cpu):
                cell = f"**{cell}**"
            cells.append(cell)
        table_lines.append("| " + " | ".join(cells) + " |")

    result = "\n".join(table_lines)
    if cuda_won_any and has_cuda:
        result += (
            "\n\n*Bold marks the fastest per row. "
            "When the GPU wins, the best CPU-only option is also bolded — "
            "use it as the recommended alternative when no GPU is available.*"
        )
    return result


def benchmark_scaling_analysis() -> str:
    """Render scaling analysis summary from benchmark data, sorted fastest first.

    :return: Markdown summary string.
    """
    csv_path_all = BENCHMARK_RESULTS_DIR / "end_to_end_comparison_all.csv"
    csv_path = BENCHMARK_RESULTS_DIR / "end_to_end_comparison.csv"

    if csv_path_all.exists():
        df = pd.read_csv(csv_path_all)
    elif csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        return '!!! warning "Missing Data"\n    Benchmark data not found.'

    impl_order = ["MATLAB", "Python CPU", "Python CUDA", "Attractors.jl", "pynamicalsys"]
    implementations = [impl for impl in impl_order if impl in df["implementation"].unique()]

    rows: list[dict] = []

    for impl in implementations:
        impl_data = cast(pd.DataFrame, df[df["implementation"] == impl]).sort_values("N")
        if len(impl_data) < 3:
            continue

        n_vals = impl_data["N"].values.astype(float)
        t_vals = impl_data["mean_time"].values

        log_n = np.log(n_vals)
        log_t = np.log(t_vals)
        result = scipy_stats.linregress(log_n, log_t)
        alpha = result.slope
        alpha_ci = 1.96 * result.stderr
        r2 = result.rvalue**2

        if alpha < 0.15:
            complexity = "O(1)"
        elif abs(alpha - 1.0) < 0.15:
            complexity = "O(N)"
        elif abs(alpha - 2.0) < 0.15:
            complexity = "O(N²)"
        else:
            complexity = f"O(N^{alpha:.2f})"

        # Geometric mean of observed times as the sort key (lower = faster)
        geomean = float(np.exp(np.mean(np.log(t_vals))))

        rows.append({
            "impl": impl,
            "complexity": complexity,
            "alpha": alpha,
            "alpha_ci": alpha_ci,
            "r2": r2,
            "geomean": geomean,
        })

    rows.sort(key=lambda r: r["geomean"])

    results: list[str] = [
        "| Implementation | Scaling | Exponent α | R² |",
        "|----------------|---------|------------|-----|",
    ]
    for r in rows:
        results.append(
            f"| {r['impl']} | {r['complexity']} | {r['alpha']:.2f} ± {r['alpha_ci']:.2f} | {r['r2']:.3f} |"
        )

    return "\n".join(results)


BSTAB_VALIDATION_RESULTS = (
    PROJECT_ROOT / "validation" / "bstab" / "results" / "bstab_validation.json"
)


def _bstab_validation_results() -> dict[str, Any] | None:
    if not BSTAB_VALIDATION_RESULTS.exists():
        return None
    return json.loads(BSTAB_VALIDATION_RESULTS.read_text())


def _bstab_missing() -> str:
    return (
        '!!! warning "Missing Data"\n'
        "    `validation/bstab/results/bstab_validation.json` not found.\n"
        "    Run `validation/bstab/run_bstab_validation.py` to generate it."
    )


def _bstab_mcc_text(mcc: float | None) -> str:
    """Format a stored MCC; ``None`` marks an undefined MCC."""
    return "n/a" if mcc is None else f"{mcc:.4f}"


def bstab_validation_summary() -> str:
    """Render the per-case summary of the bSTAB validation suite.

    :return: Markdown with the pinned reference, the agreement criterion and one row per
        case.
    """
    data = _bstab_validation_results()
    if data is None:
        return _bstab_missing()
    reference = data["reference"]
    commit = reference["commit"]
    url = f"https://github.com/{reference['repository']}/tree/{commit}"
    lines = [
        f"Reference: [`{reference['repository']}@{commit[:7]}`]({url}) "
        f"(branch `{reference['branch']}`).",
        "",
        f"Criterion: {data['criterion']}",
        "",
        "| Case | Points | Samples | Lowest MCC | Disagreeing samples | Agrees | Run (date, source, device) |",
        "|------|--------|---------|------------|---------------------|--------|-----|",
    ]
    for case in data["cases"].values():
        points: list[dict[str, Any]] = case["points"]
        compared = [p for p in points if "error" not in p]
        samples = sum(p["n_samples"] for p in compared)
        mismatches = sum(p["mismatch_count"] for p in compared)
        mccs = [p["matthews_corrcoef"] for p in compared if p["matthews_corrcoef"] is not None]
        lowest = f"{min(mccs):.4f}" if mccs else "n/a"
        failed = sum(not p["passed"] for p in points)
        errored = len(points) - len(compared)
        verdict = "yes" if case["passed"] else f"no ({failed} of {len(points)} points)"
        if case.get("informational"):
            verdict = f"informational; {verdict}"
        if errored:
            verdict += f", integration failed at {errored}"
        env = case["environment"]
        run = f"{env['date'][:10]}, `{env['pybasin_source_commit'][:7]}`, {env['device']}"
        mismatch_text = f"{mismatches} ({mismatches / samples:.3%})" if samples else "-"
        lines.append(
            f"| {case['title']} | {len(points)} | {samples} | {lowest} | "
            f"{mismatch_text} | {verdict} | {run} |"
        )
    return "\n".join(lines)


def _bstab_settings_table(case: dict[str, Any]) -> list[str]:
    bstab = case["bstab_settings"]
    pybasin = case["pybasin_settings"]
    window = pybasin["saved_window"]
    return [
        "| Setting | bSTAB | pybasin |",
        "|---------|-------|---------|",
        f"| Integrator | `{bstab['time_stepper']}` | `{pybasin['solver']}` |",
        f"| Time span | {bstab['time_span']} | {pybasin['time_span']} |",
        f"| Steady state from | t = {bstab['steady_state_start']} | "
        f"{'saved window ' + str(window) if window else 'feature extractor time_steady'} |",
        f"| rtol / atol | {bstab['rtol']} / {bstab['atol']} | "
        f"{pybasin['rtol']} / {pybasin['atol']} |",
        f"| Output samples | fs = {bstab['sampling_frequency']} | {pybasin['saved_steps']} steps |",
        f"| Classification | {bstab['classification_mode']} | "
        f"{'unsupervised' if any('cluster_matching' in p for p in case['points']) else 'supervised'} |",
    ]


def bstab_validation_case(case_id: str) -> str:
    """Render the settings and per-point results of one bSTAB validation case.

    :param case_id: Case identifier from ``validation/bstab/bstab_cases.py``.
    :return: Markdown tables.
    """
    data = _bstab_validation_results()
    if data is None:
        return _bstab_missing()
    if case_id not in data["cases"]:
        return f'!!! warning "Missing Data"\n    No results for `{case_id}`.'
    case = data["cases"][case_id]
    points: list[dict[str, Any]] = case["points"]
    lines = _bstab_settings_table(case) + [""]
    if case.get("informational"):
        lines = [f'!!! note "Informational"\n    {case["informational"]}', ""] + lines

    if case["sweep"] is None:
        point = points[0]
        if "error" in point:
            lines.append(f"pybasin integration failed: `{point['error']}`")
            return "\n".join(lines)
        summary = (
            f"MCC {_bstab_mcc_text(point['matthews_corrcoef'])}, macro F1 "
            f"{point['macro_f1']:.4f}, {point['mismatch_count']} of {point['n_samples']} "
            "samples labelled differently"
        )
        if "adjusted_rand_index" in point:
            summary += f", adjusted Rand index {point['adjusted_rand_index']:.4f}"
        lines += [
            summary + ".",
            "",
            "| Attractor | bSTAB BS ± SE | pybasin BS ± SE | Difference | Paired z |",
            "|-----------|---------------|-----------------|-----------:|---------:|",
        ]
        for f in point["fractions"]:
            lines.append(
                f"| {f['label']} | {_format_bs_with_se(f['bstab'], f['bstab_se'])} | "
                f"{_format_bs_with_se(f['pybasin'], f['pybasin_se'])} | "
                f"{f['difference']:+.5f} | {f['paired_z']:.2f} |"
            )
        if "cluster_matching" in point:
            matching = ", ".join(f"{k} → {v}" for k, v in point["cluster_matching"].items())
            lines += ["", f"Cluster matching (pybasin → bSTAB): {matching}."]
        return "\n".join(lines)

    labels = sorted({f["label"] for p in points for f in p.get("fractions", [])})
    sweep_name = case["sweep"]["name"]
    header = f"| {sweep_name} | N | MCC | Mismatches | " + " | ".join(
        f"{label} bSTAB / pybasin" for label in labels
    )
    lines += [header + " |", "|" + "---|" * (4 + len(labels))]
    for p in points:
        if "error" in p:
            lines.append(
                f"| {p['parameter']:.6g} | {p['n_samples']} | integration failed ✗ | - | "
                + " | ".join("-" for _ in labels)
                + " |"
            )
            continue
        by_label = {f["label"]: f for f in p["fractions"]}
        cells = [
            f"{by_label[label]['bstab']:.4f} / {by_label[label]['pybasin']:.4f}"
            if label in by_label
            else "-"
            for label in labels
        ]
        mark = "" if p["passed"] else " ✗"
        lines.append(
            f"| {p['parameter']:.6g} | {p['n_samples']} | "
            f"{_bstab_mcc_text(p['matthews_corrcoef'])}{mark} | {p['mismatch_count']} | "
            + " | ".join(cells)
            + " |"
        )
    return "\n".join(lines)


def define_env(env: Any) -> None:
    """Define macros for mkdocs-macros-plugin.

    :param env: The macro environment.
    """
    env.macro(comparison_table, "comparison_table")
    env.macro(bstab_validation_summary, "bstab_validation_summary")
    env.macro(bstab_validation_case, "bstab_validation_case")
    env.macro(cpu_gpu_tabs, "cpu_gpu_tabs")
    env.macro(load_snippet, "load_snippet")
    env.macro(benchmark_comparison_table, "benchmark_comparison_table")
    env.macro(benchmark_scaling_analysis, "benchmark_scaling_analysis")
    env.macro(solver_comparison_table, "solver_comparison_table")
    env.macro(solver_matlab_speedup_table, "solver_matlab_speedup_table")
    env.macro(typed_dict_schema, "typed_dict_schema")
    env.macro(api_object_heading, "api_object_heading")
    env.macro(tstorch_benchmark_overview, "tstorch_benchmark_overview")
    env.macro(tstorch_benchmark_domain, "tstorch_benchmark_domain")
    env.macro(tstorch_numerical_summary, "tstorch_numerical_summary")
    env.macro(tstorch_compile_export_summary, "tstorch_compile_export_summary")
    env.macro(tstorch_performance_summary, "tstorch_performance_summary")
