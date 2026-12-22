import torch

from case_studies.friction.friction_feature_extractor import FrictionFeatureExtractor
from case_studies.friction.friction_jax_ode import FrictionJaxODE, FrictionParams
from pybasin.predictors import KNeighborsClassifier
from pybasin.regions import BoxRegion
from pybasin.samplers import UniformRandomSampler
from pybasin.solvers import JaxSolver
from pybasin.template_integrator import TemplateIntegrator
from pybasin.types import SetupProperties


def setup_friction_system() -> SetupProperties:
    n = 5000

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Setting up friction system on device: {device}")

    params: FrictionParams = {
        "v_d": 1.5,  # Driving velocity
        "xi": 0.05,  # Damping ratio
        "musd": 2.0,  # Ratio static to dynamic friction coefficient
        "mud": 0.5,  # Dynamic coefficient of friction
        "muv": 0.0,  # Linear strengthening parameter
        "v0": 0.5,  # Reference velocity for exponential decay
    }

    ode_system = FrictionJaxODE(params)

    # Double precision: trajectories that settle into stick just before t_span's end reach
    # the discontinuous stick/slip switch there, and in float32 the adaptive step shrinks to
    # the time resolution near t = 500 and the solve stalls at the step limit. The sampler's
    # dtype carries through the solver, the template integration and the parameters.
    sampler = UniformRandomSampler(
        BoxRegion([-2.0, 0.0], [2.0, 2.0]), device=device, dtype=torch.float64
    )

    solver = JaxSolver(
        t_span=(0, 500),
        t_steps=500,
        t_eval=(400.0, 500.0),
        device=device,
        rtol=1e-8,
        atol=1e-6,
        cache_dir=".pybasin_cache/friction",
    )

    feature_extractor = FrictionFeatureExtractor(time_steady=400)

    classifier_initial_conditions = [
        [1.0, 1.0],
        [2.0, 2.0],
    ]

    classifier_labels = ["FP", "LC"]

    knn = KNeighborsClassifier(n_neighbors=1)

    template_integrator = TemplateIntegrator(
        template_y0=classifier_initial_conditions,
        labels=classifier_labels,
        ode_params=params,
    )

    return {
        "n": n,
        "ode_system": ode_system,
        "sampler": sampler,
        "solver": solver,
        "feature_extractor": feature_extractor,
        "estimator": knn,
        "template_integrator": template_integrator,
    }
