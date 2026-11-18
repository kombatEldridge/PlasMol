# quantum/propagators/step.py
import numpy as np
from scipy.linalg import expm


def _expm(F):
    if F.ndim == 3:
        return np.stack([expm(F[s]) for s in range(F.shape[0])])
    return expm(F)


def propagate(dt, molecule, exc):
    """
    Propagate molecular orbitals with the modified midpoint unitary transformation
    (MMUT) from https://doi.org/10.1039/B415849K.

    After the first interval the leap is

        C(t+dt) = exp(-i * 2 * dt * F(t)) C(t-dt)

    with F(t) built from the density and field at the time the step starts.
    C(t-dt) is ``C_orth_ndt``. This call replaces it with C(t), the orbitals
    the step started from, not with C(t+dt).

    At t = 0 there is no C(-dt). ``C_orth_ndt is None`` selects one exponential
    Euler step of length dt,

        C(dt) = exp(-i * dt * F(0)) C(0)

    and stores C(0) as the lag. Later steps use the 2*dt leap.

    Parameters:
    dt : float
        Time step size.
    molecule : object
        Molecule object with current state data.
    exc : np.ndarray
        External electric field at the current time step.

    Returns:
    None
    """
    # C(t). Captured before mo_coeff is overwritten; this becomes the next lag.
    C_orth = molecule.rotate_coeff_to_orth(molecule.mf.mo_coeff)
    # F(t), including the field for this step. The stored Fock was built with
    # the previous sample and must not be the generator.
    F_orth = molecule.get_F_orth(molecule.D_ao, exc)

    lagged = getattr(molecule, "C_orth_ndt", None)
    if lagged is None:
        U = _expm(-1j * dt * F_orth)
        C_orth_pdt = np.matmul(U, C_orth)
    else:
        U = _expm(-1j * 2 * dt * F_orth)
        C_orth_pdt = np.matmul(U, lagged)

    C_pdt = molecule.rotate_coeff_away_from_orth(C_orth_pdt)
    D_ao_pdt = molecule.mf.make_rdm1(mo_coeff=C_pdt, mo_occ=molecule.occ)
    # E(t+dt) is not known here. The stored Fock matches the updated density
    # and the field this step was given. The next call rebuilds F before using it.
    F_orth_pdt = molecule.get_F_orth(D_ao_pdt, exc)

    molecule.C_orth_ndt = np.array(C_orth, copy=True)
    molecule.mf.mo_coeff = C_pdt
    molecule.D_ao = D_ao_pdt
    molecule.F_orth = F_orth_pdt
