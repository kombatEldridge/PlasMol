"""Classical rk4 freezes one Fock for the four stages. It is not the matrix exponential."""
import math

import numpy as np
import pytest
from scipy.linalg import expm

from plasmol.quantum.propagators.rk4 import propagate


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

    def __init__(self, coeff, occ, fock, fock_orth=None, fock_field=None):
        self.mf = _MF(np.array(coeff, dtype=complex, copy=True))
        self.occ = np.asarray(occ, dtype=float)
        self._fock = fock
        self.calls = []
        self.D_ao = self.mf.make_rdm1(mo_coeff=self.mf.mo_coeff, mo_occ=self.occ)
        self.F_orth = np.array(self.D_ao if fock_orth is None else fock_orth, dtype=complex, copy=True)
        self.F_orth_field = None if fock_field is None else np.array(fock_field, dtype=float)

    def rotate_coeff_to_orth(self, coeff):
        return np.array(coeff, dtype=complex, copy=True)

    def rotate_coeff_away_from_orth(self, coeff):
        return np.array(coeff, dtype=complex, copy=True)

    def get_F_orth(self, D_ao, exc=None):
        self.calls.append((np.array(D_ao, copy=True), None if exc is None else np.array(exc, dtype=float, copy=True)))
        return self._fock(np.asarray(D_ao), exc)


def _taylor(coeff, fock, dt):
    """One classical RK4 step of dC/dt = -i F C with F frozen."""
    k1 = -1j * dt * (fock @ coeff)
    k2 = -1j * dt * (fock @ (coeff + 0.5 * k1))
    k3 = -1j * dt * (fock @ (coeff + 0.5 * k2))
    k4 = -1j * dt * (fock @ (coeff + k3))
    return coeff + (k1 / 6.0 + k2 / 3.0 + k3 / 3.0 + k4 / 6.0)


def test_constant_fock_matches_the_taylor_step_and_not_the_exponential():
    """A 40 Ha orbital at dt = 0.05 is the degree-4 polynomial, which loses its norm."""
    energies = np.array([0.3, 40.0])
    fock = np.diag(energies).astype(complex)

    def fock_of(_density, _exc):
        return fock.copy()

    coeff = np.eye(2, dtype=complex)
    molecule = _Molecule(coeff, occ=[1.0, 1.0], fock=fock_of, fock_orth=fock, fock_field=np.zeros(3))
    dt = 0.05
    propagate(dt, molecule, exc=np.zeros(3))

    expected = _taylor(coeff, fock, dt)
    assert np.allclose(molecule.mf.mo_coeff, expected, atol=1e-12)
    exact = coeff * np.exp(-1j * energies * dt)
    assert not np.allclose(molecule.mf.mo_coeff[:, 1], exact[:, 1], atol=1e-3)
    # The degree-4 Taylor factor for the 40 Ha column is well below 1.
    taylor_norm = abs(sum((-1j * 40.0 * dt) ** k / math.factorial(k) for k in range(5)))
    assert abs(molecule.mf.mo_coeff[1, 1]) == pytest.approx(taylor_norm, abs=1e-12)
    assert taylor_norm < 0.8


def test_field_of_this_call_drives_the_step():
    """A field-free stored Fock is rebuilt with exc before the stages."""
    h0 = np.array([[0.2, 0.0], [0.0, 0.8]], dtype=complex)
    dipole = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    exc = np.array([0.0, 0.0, 2.0])

    def fock_of(_density, field):
        strength = 0.0 if field is None else float(np.asarray(field)[2])
        return h0 + strength * dipole

    coeff = np.eye(2, dtype=complex)
    molecule = _Molecule(coeff, occ=[1.0, 0.0], fock=fock_of, fock_orth=h0, fock_field=np.zeros(3))
    dt = 0.4
    propagate(dt, molecule, exc=exc)

    driven = _taylor(coeff, h0 + 2.0 * dipole, dt)
    assert np.allclose(molecule.mf.mo_coeff, driven, atol=1e-12)
    # The first build is the frozen Fock, F[D(t), E(t)]. The second is the
    # Fock stored for the next step. The field was held, so both see exc.
    assert len(molecule.calls) == 2
    np.testing.assert_allclose(molecule.calls[0][1], exc)
    np.testing.assert_allclose(molecule.calls[1][1], exc)


def test_stored_fock_is_rebuilt_at_the_new_density_and_the_end_field():
    """Matching F_orth_field skips the start rebuild. The end Fock still uses D(t+dt)."""
    h0 = np.diag([0.2, 0.8]).astype(complex)
    dipole = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    exc = np.array([0.0, 0.0, 1.0])
    nxt = np.array([0.0, 0.0, -0.4])

    def fock_of(density, field):
        strength = 0.0 if field is None else float(np.asarray(field)[2])
        return h0 + strength * dipole + float(density[0, 0].real) * np.eye(2)

    coeff = np.eye(2, dtype=complex)
    start = fock_of(np.outer(coeff[:, 0], coeff[:, 0].conj()), exc)
    molecule = _Molecule(coeff, occ=[1.0, 0.0], fock=fock_of, fock_orth=start, fock_field=exc)
    propagate(0.2, molecule, exc=exc, exc_next=nxt)

    assert len(molecule.calls) == 1
    np.testing.assert_allclose(molecule.calls[0][1], nxt)
    # Not the density the step started from.
    assert not np.isclose(molecule.calls[0][0][0, 0].real, 1.0)
    np.testing.assert_allclose(molecule.F_orth_field, nxt)
    np.testing.assert_allclose(molecule.F_orth, fock_of(molecule.D_ao, nxt))
