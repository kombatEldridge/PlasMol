"""rk4_bm is a unitary fourth-order step, and the field acts on the step it is given."""
import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from plasmol.quantum.propagators.rk4_bm import propagate


class _MF:
    def __init__(self, coeff):
        self.mo_coeff = coeff

    def make_rdm1(self, mo_coeff=None, mo_occ=None):
        coeff = self.mo_coeff if mo_coeff is None else mo_coeff
        mask = np.asarray(mo_occ) > 0
        cols = np.asarray(coeff)[:, mask]
        weights = np.asarray(mo_occ)[mask]
        return (cols * weights) @ cols.conj().T


class _Molecule:
    """Orthogonal basis already, so AO and orthogonal coefficients are the same."""

    def __init__(self, coeff, occ, fock, fock_orth=None):
        self.mf = _MF(np.array(coeff, dtype=complex, copy=True))
        self.occ = np.asarray(occ, dtype=float)
        self._fock = fock
        self.D_ao = self.mf.make_rdm1(mo_coeff=self.mf.mo_coeff, mo_occ=self.occ)
        self.F_orth = np.array(self.D_ao if fock_orth is None else fock_orth, dtype=complex, copy=True)
        self.molecule_pc_convergence = 1e-12
        self.molecule_max_iterations = 30

    def rotate_coeff_to_orth(self, coeff):
        return np.array(coeff, dtype=complex, copy=True)

    def rotate_coeff_away_from_orth(self, coeff):
        return np.array(coeff, dtype=complex, copy=True)

    def get_F_orth(self, D_ao, exc=None):
        return self._fock(np.asarray(D_ao), exc)


def _electrons(molecule):
    return float(np.trace(molecule.D_ao).real)


def test_constant_fock_matches_expm_and_keeps_a_core_electron():
    """A 40 Ha orbital at dt = 0.05 must phase by exp(-i ε dt), not lose its norm."""
    energies = np.array([0.3, 40.0])
    fock = np.diag(energies).astype(complex)

    def fock_of(_density, _exc):
        return fock.copy()

    coeff = np.eye(2, dtype=complex)
    molecule = _Molecule(coeff, occ=[1.0, 1.0], fock=fock_of, fock_orth=np.zeros((2, 2)))
    dt = 0.05
    n_steps = 40
    for _ in range(n_steps):
        propagate(dt, molecule, exc=np.zeros(3))

    phase = np.exp(-1j * energies * dt * n_steps)
    expected = coeff * phase
    assert np.allclose(molecule.mf.mo_coeff, expected, atol=1e-10)
    assert np.allclose(np.linalg.norm(molecule.mf.mo_coeff, axis=0), 1.0)
    assert _electrons(molecule) == pytest.approx(2.0, abs=1e-12)
    # The degree-4 Taylor step multiplies the 40 Ha column by ~0.745 per step.
    taylor_norm = abs(sum((-1j * 40.0 * dt) ** k / math.factorial(k) for k in range(5)))
    assert taylor_norm ** n_steps < 1e-3


def test_field_of_this_call_drives_the_step():
    """Stored F_orth has no field. exc must still move the occupied orbital."""
    h0 = np.array([[0.2, 0.0], [0.0, 0.8]], dtype=complex)
    dipole = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)

    def fock_of(_density, exc):
        field = 0.0 if exc is None else float(np.asarray(exc)[2])
        return h0 + field * dipole

    occupied = np.array([1.0, 0.0], dtype=complex)
    coeff = np.eye(2, dtype=complex)
    coeff[:, 0] = occupied
    molecule = _Molecule(coeff, occ=[1.0, 0.0], fock=fock_of, fock_orth=h0)
    dt = 0.4
    propagate(dt, molecule, exc=np.array([0.0, 0.0, 2.0]))

    # Field-free evolution of an eigenstate only multiplies by a phase.
    # The stored Fock is that field-free matrix; a step that ignored exc
    # would keep this overlap at 1.
    field_free = expm(-1j * dt * h0) @ occupied
    overlap = abs(np.vdot(molecule.mf.mo_coeff[:, 0], field_free))
    assert overlap < 0.95
    assert _electrons(molecule) == pytest.approx(1.0, abs=1e-12)


def test_nonlinear_step_is_fourth_order_and_norm_preserving():
    h0 = np.array([[0.0, 0.4], [0.4, 0.7]], dtype=complex)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    exc = np.array([0.0, 0.0, 0.4])

    def fock_of(density, field):
        strength = 0.0 if field is None else float(np.asarray(field)[2])
        shift = 0.35 * np.array(
            [
                [density[0, 0].real, 0.2 * density[0, 1]],
                [0.2 * density[1, 0], density[1, 1].real],
            ],
            dtype=complex,
        )
        shift = 0.5 * (shift + shift.conj().T)
        return h0 + shift + strength * sz

    energies, vectors = np.linalg.eigh(h0.real)
    coeff0 = vectors.astype(complex)
    orb0 = coeff0[:, 0].copy()

    def rhs(_time, state):
        orbital = state[:2] + 1j * state[2:]
        density = np.outer(orbital, orbital.conj())
        derivative = -1j * (fock_of(density, exc) @ orbital)
        return np.concatenate([derivative.real, derivative.imag])

    total = 1.0
    solution = solve_ivp(
        rhs, (0.0, total), np.concatenate([orb0.real, orb0.imag]),
        method="DOP853", rtol=1e-12, atol=1e-12,
    )
    reference = solution.y[:2, -1] + 1j * solution.y[2:, -1]

    def error_at(dt):
        molecule = _Molecule(coeff0, occ=[1.0, 0.0], fock=fock_of, fock_orth=h0)
        for _ in range(int(round(total / dt))):
            propagate(dt, molecule, exc=exc)
        assert _electrons(molecule) == pytest.approx(1.0, abs=1e-12)
        assert np.linalg.norm(molecule.mf.mo_coeff[:, 0]) == pytest.approx(1.0, abs=1e-12)
        return np.linalg.norm(molecule.mf.mo_coeff[:, 0] - reference)

    coarse = error_at(0.1)
    fine = error_at(0.05)
    assert fine < 1e-8
    # Global error of a 4th-order method drops by 16 when the step is halved.
    assert 12.0 < coarse / fine < 22.0
