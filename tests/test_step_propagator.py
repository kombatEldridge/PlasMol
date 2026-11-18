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
