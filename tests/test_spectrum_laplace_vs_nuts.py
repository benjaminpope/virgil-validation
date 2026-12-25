"""The identity behind design/spectrum_laplace_vs_nuts.yml, and the driver's estimator of it, on a linear Gaussian
problem with a closed form. The statistical runs are not in CI."""

import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.validates("evidence", roots=["mathematics"], kind="reference")


def test_the_evidence_gradient_identity_on_a_linear_gaussian_problem():
    spec = importlib.util.spec_from_file_location("spectrum_driver", ROOT / "scripts" / "spectrum_laplace_vs_nuts.py")
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    for seed in range(3):
        assert driver.linear_identity(seed) <= driver.criteria()["method"]["identity_tol"]
