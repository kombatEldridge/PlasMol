"""MMUT bookkeeping: startup length, lagged orbitals, and the field in F(t)."""
import numpy as np
from scipy.linalg import expm

from plasmol.quantum.matrices import initialize_density_and_fock
from plasmol.quantum.propagators.step import propagate as propagate_step


def _orth(molecule):
    return molecule.rotate_coeff_to_orth(molecule.mf.mo_coeff)


def test_fresh_step_has_no_lagged_coefficients(h2_closed_shell_molecule):
    mol = h2_closed_shell_molecule
    mol.molecule_propagator_str = "step"
    mol.resumed_from_checkpoint = False
    initialize_density_and_fock(mol)
    assert mol.C_orth_ndt is None


def test_first_step_is_euler_and_includes_the_field(h2_closed_shell_molecule):
    """C(dt) = exp(-i dt F[D(0), E(0)]) C(0), and the lag saved is C(0)."""
    m = h2_closed_shell_molecule
    m.C_orth_ndt = None
    dt = m.dt
    field = np.array([0.0, 0.0, 0.08])
    C0 = np.array(_orth(m), copy=True)
    D0 = np.array(m.D_ao, copy=True)
    F_field = m.get_F_orth(D0, field)
    F_free = m.get_F_orth(D0)

    propagate_step(dt=dt, molecule=m, exc=field)

    got = _orth(m)
    assert np.allclose(got, expm(-1j * dt * F_field) @ C0, atol=1e-8)
    assert not np.allclose(got, expm(-1j * dt * F_free) @ C0, atol=1e-6)
    assert not np.allclose(got, expm(-1j * 2 * dt * F_field) @ C0, atol=1e-6)
    assert np.allclose(m.C_orth_ndt, C0, atol=1e-12)


def test_later_steps_leap_from_the_saved_lag(h2_closed_shell_molecule):
    """The second and third steps use exp(-i 2 dt F(t)) on C(t-dt), not on C(t)."""
    m = h2_closed_shell_molecule
    m.C_orth_ndt = None
    dt = m.dt
    field_1 = np.array([0.0, 0.0, 0.05])
    field_2 = np.array([0.0, 0.0, -0.03])
    C0 = np.array(_orth(m), copy=True)

    propagate_step(dt=dt, molecule=m, exc=np.zeros(3))
    C1 = np.array(_orth(m), copy=True)
    D1 = np.array(m.D_ao, copy=True)
    F1 = m.get_F_orth(D1, field_1)
    F1_free = m.get_F_orth(D1)

    propagate_step(dt=dt, molecule=m, exc=field_1)

    got = _orth(m)
    assert np.allclose(got, expm(-1j * 2 * dt * F1) @ C0, atol=1e-8)
    # The old update leaped from the orbitals it had just written.
    assert not np.allclose(got, expm(-1j * 2 * dt * F1) @ C1, atol=1e-6)
    # And it must be this step's field, not the Fock stored by the previous call.
    assert not np.allclose(got, expm(-1j * 2 * dt * F1_free) @ C0, atol=1e-6)
    assert np.allclose(m.C_orth_ndt, C1, atol=1e-8)

    C2 = np.array(got, copy=True)
    D2 = np.array(m.D_ao, copy=True)
    F2 = m.get_F_orth(D2, field_2)
    propagate_step(dt=dt, molecule=m, exc=field_2)
    assert np.allclose(_orth(m), expm(-1j * 2 * dt * F2) @ C1, atol=1e-8)
    assert np.allclose(m.C_orth_ndt, C2, atol=1e-8)


def test_restart_steps_from_the_current_orbitals(h2_closed_shell_molecule):
    """restart=True: C(t+dt) = exp(-i dt [F(t) + F~(t+dt)]/2) C(t), and the lag becomes C(t)."""
    m = h2_closed_shell_molecule
    m.C_orth_ndt = None
    dt = m.dt
    field = np.array([0.0, 0.0, 0.05])
    propagate_step(dt=dt, molecule=m, exc=np.zeros(3))
    C1 = np.array(_orth(m), copy=True)
    F1 = m.get_F_orth(np.array(m.D_ao, copy=True), field)
    C_pred = expm(-1j * dt * F1) @ C1
    D_pred = m.mf.make_rdm1(mo_coeff=m.rotate_coeff_away_from_orth(C_pred), mo_occ=m.occ)
    F_pred = m.get_F_orth(D_pred, field)

    propagate_step(dt=dt, molecule=m, exc=field, restart=True)

    assert np.allclose(_orth(m), expm(-1j * dt * 0.5 * (F1 + F_pred)) @ C1, atol=1e-8)
    assert np.allclose(m.C_orth_ndt, C1, atol=1e-12)


def _two_level_kick(dt, n, k0, kick, use_restart, propagator="step"):
    """Population difference of a nonlinear two-level model kicked at sample k0."""
    from plasmol.quantum.propagators.rk4_bm import propagate as propagate_rk4_bm

    h0 = np.array([[0.0, 0.4], [0.4, 0.7]], dtype=complex)
    sz = np.diag([1.0, -1.0]).astype(complex)

    def fock(D, exc):
        s = 0.0 if exc is None else float(np.asarray(exc)[2])
        shift = 0.35 * np.array([[D[0, 0].real, 0.2 * D[0, 1]], [0.2 * D[1, 0], D[1, 1].real]])
        return h0 + 0.5 * (shift + shift.conj().T) + s * sz

    class _M:
        def __init__(self):
            _, v = np.linalg.eigh(h0.real)
            self.mf = self
            self.mo_coeff = v.astype(complex)
            self.occ = np.array([1.0, 0.0])
            self.D_ao = self.make_rdm1(self.mo_coeff, self.occ)
            self.F_orth = fock(self.D_ao, None)
            self.C_orth_ndt = None
            self.molecule_pc_convergence = 1e-12
            self.molecule_max_iterations = 50

        def make_rdm1(self, mo_coeff=None, mo_occ=None):
            c = np.asarray(mo_coeff)[:, :1]
            return c @ c.conj().T

        def rotate_coeff_to_orth(self, c):
            return np.array(c, dtype=complex, copy=True)

        rotate_coeff_away_from_orth = rotate_coeff_to_orth

        def get_F_orth(self, D, exc=None):
            return fock(np.asarray(D), exc)

    m = _M()
    out = []
    previous = np.zeros(3)
    for k in range(n):
        field = np.array([0.0, 0.0, kick if k == k0 else 0.0])
        if propagator == "rk4_bm":
            propagate_rk4_bm(dt, m, field)
        else:
            restart = use_restart and k > 0 and bool(np.any(field != previous))
            propagate_step(dt, m, field, restart=restart)
        previous = field
        o = m.mo_coeff[:, 0]
        out.append(float(abs(o[0]) ** 2 - abs(o[1]) ** 2))
    return np.array(out)


def test_restart_around_a_kick_removes_the_nyquist_mode():
    """Leaping through a one-sample kick leaves the two leapfrog chains apart.

    The even/odd zigzag (distance of a sample from the mean of its neighbours)
    after the kick drops by more than 10x with restarts at the kick's on and
    off steps, and the trajectory moves closer to rk4_bm.
    """
    dt, n, k0, kick = 0.1, 400, 5, 0.05
    reference = _two_level_kick(dt, n, k0, kick, False, propagator="rk4_bm")
    leap = _two_level_kick(dt, n, k0, kick, use_restart=False)
    restarted = _two_level_kick(dt, n, k0, kick, use_restart=True)

    def zigzag(x):
        return np.abs(x[k0 + 3:-1] - 0.5 * (x[k0 + 2:-2] + x[k0 + 4:])).max()

    assert zigzag(restarted) < 0.1 * zigzag(leap)
    assert np.abs(restarted - reference).max() < 0.2 * np.abs(leap - reference).max()


def test_driver_restarts_step_where_a_kick_switches():
    from types import SimpleNamespace

    from plasmol.drivers.quantum import _step_restarts
    from plasmol.quantum.sources import QUANTUMSOURCE

    times = np.round(np.arange(0.0, 1.0 + 0.1, 0.1), 6)
    params = SimpleNamespace(
        has_molecule_source=True, molecule_source_type="kick", molecule_source_intensity=0.01,
        molecule_source_peak_time=0.3, molecule_source_width_steps=1, dt=0.1, times=times,
        molecule_source_component="z", molecule_source_additional_parameters={},
        molecule_propagator_str="step",
    )
    params.molecule_source_field = QUANTUMSOURCE(params).field
    assert np.flatnonzero(_step_restarts(params)).tolist() == [3, 4]
    # Same steps for a zero-intensity copy.
    params.molecule_source_intensity = 0.0
    assert np.flatnonzero(_step_restarts(params)).tolist() == [3, 4]
    # A kick at t = 0 restarts only when it switches off.
    params.molecule_source_peak_time = 0.0
    assert np.flatnonzero(_step_restarts(params)).tolist() == [1]
    params.molecule_source_intensity = 0.01

    params.molecule_propagator_str = "magnus2"
    assert _step_restarts(params) is None
    params.molecule_propagator_str = "step"
    params.molecule_source_type = "pulse"
    params.molecule_source_additional_parameters = {"wavelength": 0.5}
    params.molecule_source_field = QUANTUMSOURCE(params).field
    assert _step_restarts(params) is None
