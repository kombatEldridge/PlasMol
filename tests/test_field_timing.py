"""The field acts on the step it belongs to, and a time-dependent field keeps each propagator's order.

A two-level nonlinear model in an orthonormal basis, driven by E(t) = 0.4 sin(1.3 t),
is propagated to t = 4 and compared with a tight ODE solution.
"""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from plasmol.quantum.propagation import propagation
from plasmol.quantum.propagators.magnus2 import propagate as propagate_magnus2
from plasmol.quantum.propagators.rk4_bm import GAUSS_NODES, propagate as propagate_rk4_bm

_H0 = np.array([[0.0, 0.4], [0.4, 0.7]], dtype=complex)
_SZ = np.diag([1.0, -1.0]).astype(complex)
_T = 4.0


def _field(t):
    return np.array([0.0, 0.0, 0.4 * np.sin(1.3 * t)])


def _fock(density, exc):
    strength = 0.0 if exc is None else float(np.asarray(exc)[2])
    shift = 0.35 * np.array(
        [[density[0, 0].real, 0.2 * density[0, 1]], [0.2 * density[1, 0], density[1, 1].real]],
        dtype=complex,
    )
    return _H0 + 0.5 * (shift + shift.conj().T) + strength * _SZ


class _MF:
    def __init__(self, coeff):
        self.mo_coeff = coeff

    def make_rdm1(self, mo_coeff=None, mo_occ=None):
        coeff = np.asarray(self.mo_coeff if mo_coeff is None else mo_coeff)
        mask = np.asarray(mo_occ) > 0
        cols = coeff[:, mask]
        return (cols * np.asarray(mo_occ)[mask]) @ cols.conj().T


class _Molecule:
    """Orthonormal basis, field-free stored Fock, as a fresh run starts."""

    is_open_shell = False

    def __init__(self, coeff, occ):
        self.mf = _MF(np.array(coeff, dtype=complex, copy=True))
        self.occ = np.asarray(occ, dtype=float)
        self.D_ao = self.mf.make_rdm1(mo_occ=self.occ)
        self.F_orth = _fock(self.D_ao, None)
        self.F_orth_field = np.zeros(3)
        self.F_orth_n12dt = self.F_orth.copy()
        self.molecule_pc_convergence = 1e-13
        self.molecule_max_iterations = 200
        self.builds = []

    def rotate_coeff_to_orth(self, coeff):
        return np.array(coeff, dtype=complex, copy=True)

    def rotate_coeff_away_from_orth(self, coeff):
        return np.array(coeff, dtype=complex, copy=True)

    def get_F_orth(self, D_ao, exc=None):
        self.builds.append(None if exc is None else np.array(exc, dtype=float))
        return _fock(np.asarray(D_ao), exc)


def _ground():
    _, vectors = np.linalg.eigh(_H0.real)
    return vectors.astype(complex)


@pytest.fixture(scope="module")
def reference_density():
    orb0 = _ground()[:, 0]

    def rhs(t, y):
        orb = y[:2] + 1j * y[2:]
        d = -1j * (_fock(np.outer(orb, orb.conj()), _field(t)) @ orb)
        return np.concatenate([d.real, d.imag])

    sol = solve_ivp(rhs, (0.0, _T), np.concatenate([orb0.real, orb0.imag]),
                    method="DOP853", rtol=1e-13, atol=1e-13)
    orb = sol.y[:2, -1] + 1j * sol.y[2:, -1]
    return np.outer(orb, orb.conj())


def _error(step, dt, reference):
    molecule = _Molecule(_ground(), [1.0, 0.0])
    for k in range(int(round(_T / dt))):
        step(molecule, k * dt, dt)
    orb = molecule.mf.mo_coeff[:, 0]
    assert np.linalg.norm(orb) == pytest.approx(1.0, abs=1e-12)
    return np.abs(np.outer(orb, orb.conj()) - reference).max()


def _ratio(step, reference, coarse=0.1):
    return _error(step, coarse, reference) / _error(step, coarse / 2, reference)


def _rk4_bm_nodes(m, t, dt):
    nodes = np.array([_field(t + c * dt) for c in GAUSS_NODES])
    propagate_rk4_bm(dt, m, _field(t), exc_nodes=nodes)


def _rk4_bm_next(m, t, dt):
    propagate_rk4_bm(dt, m, _field(t), exc_next=_field(t + dt))


def _rk4_bm_held(m, t, dt):
    propagate_rk4_bm(dt, m, _field(t))


def _magnus_next(m, t, dt):
    propagate_magnus2(200, dt, 1e-13, m, _field(t), exc_next=_field(t + dt))


def _magnus_held(m, t, dt):
    propagate_magnus2(200, dt, 1e-13, m, _field(t))


def test_rk4_bm_with_gauss_node_field_is_fourth_order(reference_density):
    assert _error(_rk4_bm_nodes, 0.05, reference_density) < 1e-8
    assert 14.0 < _ratio(_rk4_bm_nodes, reference_density) < 18.0


def test_rk4_bm_with_end_field_is_second_order(reference_density):
    assert 3.6 < _ratio(_rk4_bm_next, reference_density) < 4.4


def test_rk4_bm_holding_the_start_field_is_first_order(reference_density):
    """Documents why the driver passes the field inside the step."""
    assert 1.8 < _ratio(_rk4_bm_held, reference_density) < 2.2


def test_magnus2_with_end_field_is_second_order(reference_density):
    assert 3.6 < _ratio(_magnus_next, reference_density) < 4.4
    # Same order as before, and much smaller than holding E(t).
    assert _error(_magnus_next, 0.05, reference_density) < 0.05 * _error(_magnus_held, 0.05, reference_density)


def test_magnus2_rebuilds_a_stored_fock_with_another_field():
    """The first step of a fresh run must use F[D(0), E(0)], not the field-free Fock."""
    exc = np.array([0.0, 0.0, 0.3])
    lagged = _Molecule(_ground(), [1.0, 0.0])
    propagate_magnus2(200, 0.2, 1e-13, lagged, exc)
    assert np.array_equal(lagged.builds[0], exc)

    # Built by hand with the field already in it: same result.
    seeded = _Molecule(_ground(), [1.0, 0.0])
    seeded.F_orth = _fock(seeded.D_ao, exc)
    seeded.F_orth_field = exc.copy()
    propagate_magnus2(200, 0.2, 1e-13, seeded, exc)
    np.testing.assert_allclose(lagged.mf.mo_coeff, seeded.mf.mo_coeff, atol=1e-12)

    # The stored Fock now carries the field it was built with.
    np.testing.assert_allclose(lagged.F_orth_field, exc)
    nxt = np.array([0.0, 0.0, -0.1])
    propagate_magnus2(200, 0.2, 1e-13, seeded, exc, exc_next=nxt)
    np.testing.assert_allclose(seeded.F_orth_field, nxt)
    np.testing.assert_allclose(seeded.F_orth, _fock(seeded.D_ao, nxt), atol=1e-12)


def test_magnus2_split_retry_walks_the_field_across_the_halves(monkeypatch):
    from plasmol.quantum.propagators import magnus2 as mag

    seen = []

    def fake(molecule_max_iterations, dt, molecule_pc_convergence, molecule, exc, exc_end, failure_level):
        seen.append((dt, np.array(exc, dtype=float), np.array(exc_end, dtype=float)))
        if len(seen) == 1:
            raise mag.MagnusNotConverged("no")

    monkeypatch.setattr(mag, "_propagate_interval", fake)
    molecule = _Molecule(_ground(), [1.0, 0.0])
    mag.propagate(200, 0.1, 1e-12, molecule, np.array([0.0, 0.0, 1.0]), exc_next=np.array([0.0, 0.0, 3.0]))
    assert [row[0] for row in seen] == [0.1, 0.05, 0.05]
    np.testing.assert_allclose(seen[1][1:], [[0, 0, 1.0], [0, 0, 2.0]])
    np.testing.assert_allclose(seen[2][1:], [[0, 0, 2.0], [0, 0, 3.0]])


def test_propagation_passes_step_fields_only_to_propagators_that_take_them(monkeypatch):
    import importlib

    # plasmol.quantum re-exports the function under the module's name.
    module = importlib.import_module("plasmol.quantum.propagation")
    monkeypatch.setattr(module, "induced_dipole", lambda m: np.zeros(3))
    got = {}

    def takes_next(dt, molecule, exc, exc_next=None):
        got["next"] = exc_next

    def takes_neither(dt, molecule, exc):
        got["neither"] = True

    params = {"dt": 0.1, "has_core_hole": False, "current_time": 0.0}
    nxt = np.array([0.0, 0.0, 1.0])
    propagation(params, object(), np.zeros(3), takes_next, exc_next=nxt, exc_nodes=np.zeros((2, 3)))
    propagation(params, object(), np.zeros(3), takes_neither, exc_next=nxt, exc_nodes=np.zeros((2, 3)))
    assert got["next"] is nxt
    assert got["neither"] is True


def _source_params(source_type, propagator="rk4"):
    times = np.round(np.arange(0.0, 2.0 + 0.1, 0.1), 6)
    additional = {"wavelength": 0.5} if source_type == "pulse" else {}
    return SimpleNamespace(
        has_molecule_source=True, molecule_source_type=source_type,
        molecule_source_intensity=0.01, molecule_source_peak_time=1.0,
        molecule_source_width_steps=3, dt=0.1, times=times,
        molecule_source_component="z", molecule_source_additional_parameters=additional,
        molecule_propagator_str=propagator,
    )


def test_driver_gives_pulse_field_inside_the_step_and_holds_kicks():
    from plasmol.drivers.quantum import _within_step_fields
    from plasmol.quantum.sources import QUANTUMSOURCE

    params = _source_params("pulse")
    source = QUANTUMSOURCE(params)
    params.molecule_source_field = source.field
    exc_next, exc_nodes = _within_step_fields(params)
    np.testing.assert_allclose(exc_next[:-1], source.field[1:])
    np.testing.assert_allclose(exc_next[-1], source.field_at([params.times[-1] + 0.1])[0])
    # Classical rk4 freezes one Fock. It takes the end-of-step field, not Gauss nodes.
    assert exc_nodes is None

    params.molecule_propagator_str = "rk4_bm"
    exc_next, exc_nodes = _within_step_fields(params)
    assert exc_nodes.shape == (params.times.size, 2, 3)
    np.testing.assert_allclose(exc_nodes[7, 1], source.field_at([0.7 + GAUSS_NODES[1] * 0.1])[0])

    params.molecule_propagator_str = "magnus2"
    exc_next, exc_nodes = _within_step_fields(params)
    assert exc_next is not None and exc_nodes is None

    kick = _source_params("kick")
    kick.molecule_source_field = QUANTUMSOURCE(kick).field
    assert _within_step_fields(kick) == (None, None)
    assert _within_step_fields(SimpleNamespace(has_molecule_source=False)) == (None, None)


def test_pulse_field_at_matches_the_sampled_field():
    from plasmol.quantum.sources import QUANTUMSOURCE

    source = QUANTUMSOURCE(_source_params("pulse"))
    np.testing.assert_array_equal(source.field_at(source.times), source.field)
    with pytest.raises(ValueError, match="pulse"):
        QUANTUMSOURCE(_source_params("kick")).field_at([0.0])
