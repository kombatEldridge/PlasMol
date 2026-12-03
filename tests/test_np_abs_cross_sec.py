"""NP cross-section driver: intensity normalization, incident face, logging restore, worker failure."""
import logging
import sys
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest

import plasmol.drivers.custom_drivers.np_abs_cross_sec as npx


def _params(radius=0.01, padding=0.005, center=(-0.05, 0.0, 0.0), size=(0.0, 0.1, 0.1)):
    return SimpleNamespace(
        nanoparticle_radius=radius, flux_padding=padding,
        plasmon_source_center=list(center), plasmon_source_size=list(size),
        log=None,
    )


def test_efficiency_uses_the_flux_face_area():
    """A particle that absorbs exactly the power falling on pi R^2 has Q_abs = 1.

    The incident flux is measured through a face of side 2(R + padding), so
    intensity = flux / (2(R + padding))^2. Dividing by (2R)^2 would give
    (R / (R + padding))^2 = 0.444 here.
    """
    params = _params()
    intensity = np.array([2.0, 3.0])
    r = params.nanoparticle_radius + params.flux_padding
    flux0 = intensity * (2 * r) ** 2
    sigma = np.pi * params.nanoparticle_radius ** 2
    abs_eff, scatt_eff = npx.efficiencies(params, flux0, -0.5 * intensity * sigma, intensity * sigma)
    np.testing.assert_allclose(abs_eff, 1.0)
    np.testing.assert_allclose(scatt_eff, 0.5)


@pytest.mark.parametrize(
    "center, size, expected",
    [
        ((-0.05, 0, 0), (0, 0.1, 0.1), ("x1", 1.0)),
        ((0.05, 0, 0), (0, 0.1, 0.1), ("x2", -1.0)),
        ((0, -0.05, 0), (0.1, 0, 0.1), ("y1", 1.0)),
        ((0, 0, 0.05), (0.1, 0.1, 0), ("z2", -1.0)),
    ],
)
def test_incident_face_follows_the_source_plane(center, size, expected):
    assert npx.incident_face(_params(center=center, size=size)) == expected


def test_incident_face_falls_back_to_x1_with_a_warning(caplog):
    with caplog.at_level(logging.WARNING, logger="main"):
        assert npx.incident_face(_params(center=(0, 0, 0), size=(0.1, 0.1, 0.1))) == ("x1", 1.0)
    assert "assuming a wave along +x" in caplog.text


def test_incident_intensity_is_positive_for_a_wave_along_minus_axis():
    np.testing.assert_allclose(npx.incident_intensity([-4.0], 0.5, sign=-1.0), [4.0])


def test_case_logging_restores_stdout_stderr_and_filters(monkeypatch):
    monkeypatch.setattr(npx, "setup_logging", lambda **kwargs: None)
    before = (sys.stdout, sys.stderr)
    filters_before = list(logging.getLogger().filters)
    with pytest.raises(RuntimeError, match="boom"):
        with npx._case_logging("EMPTY", None):
            assert sys.stdout is not before[0]
            raise RuntimeError("boom")
    assert (sys.stdout, sys.stderr) == before
    assert logging.getLogger().filters == filters_before


class _SyncExecutor:
    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def submit(self, fn, *args):
        future = Future()
        try:
            future.set_result(fn(*args))
        except Exception as e:  # noqa: BLE001 - mirror a worker failure
            future.set_exception(e)
        return future


def test_worker_failure_raises_a_clear_error(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    def fake_case(params, case, incident_flux_data=None):
        if case == "empty":
            return {"incident_flux_data": {}, "freqs": [1.0], "flux0": [1.0],
                    "incident_face": "x1", "incident_sign": 1.0}
        if case == "abs":
            raise ValueError("meep crashed")
        return np.array([0.1])

    monkeypatch.setattr(npx, "_run_one_case", fake_case)
    monkeypatch.setattr(npx, "ProcessPoolExecutor", _SyncExecutor)
    with pytest.raises(RuntimeError, match="ABS") as info:
        npx.run(_params())
    assert isinstance(info.value.__cause__, ValueError)
    assert not (tmp_path / "output_arrays.txt").exists()
