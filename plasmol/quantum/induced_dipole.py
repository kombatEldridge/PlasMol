# quantum/induced_dipole.py
import numpy as np

def induced_dipole(molecule):
    """
    Calculate the induced dipole moment of the molecule.

    Parameters:
    molecule : object
        Molecule object with current state.

    Returns:
    array-like
        Induced dipole moment.
    """
    if molecule.D_ao.ndim == 3:
        # Convert from (2, nmo, nmo) to (nmo, nmo)
        D_ao = molecule.D_ao.sum(axis=0)
        D_ao_0 = molecule.D_ao_0.sum(axis=0)
    else:
        D_ao = molecule.D_ao
        D_ao_0 = molecule.D_ao_0

    mu_arr = np.zeros(3)
    for i in range(3):
        mu_arr[i] = float((np.trace(molecule.mu[i] @ D_ao) - np.trace(molecule.mu[i] @ D_ao_0)).real)
    return mu_arr
