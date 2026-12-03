# quantum/propagators/rk4.py
import numpy as np

def _field(exc):
    """Field as a float array; no field (None) is the zero field."""
    if exc is None:
        return np.zeros(3)
    return np.asarray(exc, dtype=float)


def _store_fock(molecule, exc):
    """Build F[D, E] from the current density and remember the field."""
    field = _field(exc)
    molecule.F_orth = molecule.get_F_orth(molecule.D_ao, field)
    molecule.F_orth_field = field
    return molecule.F_orth


def _fock_at_start(molecule, exc):
    """F[D(t), E(t)], reusing the stored matrix when it was built with ``exc``.

    A fresh run stores a field-free Fock. TIDES builds the initial Fock with
    the field already in it, so the first step rebuilds when ``exc`` is not zero.
    The density has not changed since that matrix was stored, so a matching
    field means the matrix is still the one this step should freeze.
    """
    field = _field(exc)
    built = getattr(molecule, "F_orth_field", None)
    if built is not None and np.array_equal(_field(built), field):
        return molecule.F_orth
    return _store_fock(molecule, field)


def propagate(dt, molecule, exc, exc_next=None):
    """
    Advance the orbitals one step with classical fourth-order Runge–Kutta.

    The same layout as ``rk4`` in TIDES (``src/tides/rt_integrators.py``): one
    Fock matrix is frozen for all four stages,

        k1 = -i dt F C
        k2 = -i dt F (C + k1/2)
        k3 = -i dt F (C + k2/2)
        k4 = -i dt F (C + k3)
        C(t+dt) = C + k1/6 + k2/3 + k3/3 + k4/6

    with F = F[D(t), E(t)]. The density is not rebuilt between stages. For a
    constant Hermitian Fock this is the degree-4 Taylor polynomial of
    exp(-i dt F), not the exponential, so an orbital does not keep its norm.

    TIDES moves the clock forward before it rebuilds the Fock, so the matrix
    stored for the next step is F[D(t+dt), E(t+dt)]. ``exc_next`` is that
    field. Without it, ``exc`` is held over the step (a kick, or a run that
    does not know the field one step ahead).
    """
    fock = _fock_at_start(molecule, exc)
    coeff = molecule.rotate_coeff_to_orth(molecule.mf.mo_coeff)

    k1 = -1j * dt * np.matmul(fock, coeff)
    k2 = -1j * dt * np.matmul(fock, coeff + 0.5 * k1)
    k3 = -1j * dt * np.matmul(fock, coeff + 0.5 * k2)
    k4 = -1j * dt * np.matmul(fock, coeff + k3)
    coeff_new = coeff + (k1 / 6.0 + k2 / 3.0 + k3 / 3.0 + k4 / 6.0)

    coeff_ao = molecule.rotate_coeff_away_from_orth(coeff_new)
    molecule.mf.mo_coeff = coeff_ao
    molecule.D_ao = molecule.mf.make_rdm1(mo_coeff=coeff_ao, mo_occ=molecule.occ)
    # The density changed, so this is a new Fock even when the field is held.
    _store_fock(molecule, exc if exc_next is None else exc_next)
