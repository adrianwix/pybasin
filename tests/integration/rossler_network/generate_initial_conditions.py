"""Generate the shared initial-condition CSV for the Rössler network tests.

Run from the repository root with
``uv run python -m tests.integration.rossler_network.generate_initial_conditions``.
The rows are drawn on the CPU from the setup's sampling region with seed 42. The CPU
random stream of a seeded ``torch.Generator`` can change between PyTorch releases, so
rerunning this script with another PyTorch version may produce different rows; the
committed CSV, not this script, is the reference.
"""

from pathlib import Path

import numpy as np
from case_studies.rossler_network.rossler_network_topology import N_NODES
from case_studies.rossler_network.setup_rossler_network_system import (
    setup_rossler_network_system,
)

OUTPUT_PATH = Path(__file__).parent / "ground_truths" / "initial_conditions.csv"
SEED = 42
COORDINATE_COLUMNS = [
    *(f"x_{index}" for index in range(N_NODES)),
    *(f"y_{index}" for index in range(N_NODES)),
    *(f"z_{index}" for index in range(N_NODES)),
]


def main() -> None:
    """Sample the region once and save the float32 rows used by every target."""
    setup = setup_rossler_network_system(device="cpu")
    samples = setup["sampler"].sample(setup["n"], seed=SEED).cpu().numpy()
    assert samples.dtype == np.float32
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w") as output:
        output.write(",".join(COORDINATE_COLUMNS) + "\n")
        for row in samples:
            output.write(",".join(str(value) for value in row) + "\n")


if __name__ == "__main__":
    main()
