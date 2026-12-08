"""DR1 baseline chi2 through the Cobaya route."""
import os
from pathlib import Path

import numpy as np
import pytest

# chi2 of the CM2026 DR1 baseline (cup1d configs/cm2026/cm2026_base.yaml,
# lace_mpg) at the reference point of its generated Cobaya configuration
# (cup1d's initial point), computed with this route in December 2026. It agrees
# with cup1d's own reference (tests/test_dr1_tutorial.py, 676.977107) to 5e-8.
EXPECTED_CHI2 = 676.9770721141456


@pytest.mark.scientific
def test_dr1_baseline_chi2(tmp_path):
    import cup1d
    from cobaya.model import get_model
    from lace.configuration import get_data_path
    from lya_interface.configuration import load_configuration
    from lya_interface.fit_core import evaluate_point
    from lya_interface.from_cup1d import write_interface_config

    model_directory = get_data_path() / "GPmodels" / "CH24_mpgcen_gpr"
    if not model_directory.is_dir():
        message = f"missing the LaCE model bundle {model_directory}"
        if os.environ.get("LYA_REQUIRE_SCIENTIFIC_ASSETS") == "1":
            pytest.fail(message)
        pytest.skip(message)

    # generated from the native YAML, as scripts/config_from_cup1d.py does for
    # examples/dr1_cm2026_base_evaluate.yaml, so it always matches cup1d
    native = Path(cup1d.__file__).resolve().parents[1] / "configs/cm2026/cm2026_base.yaml"
    info = load_configuration(write_interface_config(native, tmp_path / "dr1_base.yaml"))
    point = {
        name: definition["ref"]
        for name, definition in info["params"].items()
        if isinstance(definition, dict) and "prior" in definition
    }

    with get_model(info) as model:
        result, _ = evaluate_point(model, point)
        posterior = model.logposterior(point)

    np.testing.assert_allclose(-2 * np.sum(posterior.loglikes), result.chi2_data)
    np.testing.assert_allclose(result.chi2_data, EXPECTED_CHI2, rtol=1e-6)
