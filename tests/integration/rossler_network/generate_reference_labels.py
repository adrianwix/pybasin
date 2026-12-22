"""Generate the stored pybasin labels for the Rössler network regression tests.

Run from the repository root with
``CUDA_VISIBLE_DEVICES='' uv run python -m tests.integration.rossler_network.generate_reference_labels``.
It runs the coupling-strength sweep of the tests on the CPU target over the stored initial
conditions and writes one column of labels per coupling strength.
"""

import pandas as pd  # pyright: ignore[reportMissingTypeStubs]
from case_studies.rossler_network.setup_rossler_network_system import MENCK_K_VALUES
from test_support import ExecutionTarget

from tests.integration.rossler_network.test_rossler_network import (
    REFERENCE_LABELS_CSV,
    reference_label_column,
    rossler_k_sweep,
)


def main() -> None:
    """Write the CPU labels of every sweep point to ``REFERENCE_LABELS_CSV``."""
    _, sweep_labels = rossler_k_sweep(ExecutionTarget.CPU)
    table = pd.DataFrame({
        reference_label_column(float(coupling)): labels
        for coupling, labels in zip(MENCK_K_VALUES, sweep_labels, strict=True)
    })
    table.to_csv(REFERENCE_LABELS_CSV, index=False)  # type: ignore[reportUnknownMemberType]


if __name__ == "__main__":
    main()
