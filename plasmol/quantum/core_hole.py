# quantum/core_hole.py
"""Sudden core-hole density and neutral-MO occupation logging."""
import logging

import numpy as np

from plasmol.quantum.matrices import open_mo_occ_csv
from plasmol.utils.csv import update_csv

logger = logging.getLogger("main")


def remove_core_electrons(molecule, mo_removal_index_dict):
    """
    Sudden single/double core-hole: remove electrons from selected MOs without
    re-optimizing the SCF. Density is non-stationary; analysis uses neutral MOs.

    Parameters
    ----------
    molecule : MOLECULE
        Molecule whose SCF result is the neutral parent.
    mo_removal_index_dict : dict
        Map of 0-based MO index → number of electrons to remove (1 or 2).
    """
    mo_gs = molecule.mf.mo_coeff.copy()
    mf_gs = molecule.mf.copy()

    nmo = mo_gs.shape[-1]
    for mo_idx in mo_removal_index_dict:
        if mo_idx >= nmo:
            raise ValueError(
                f"MO index {mo_idx} is out of range (molecule has {nmo} MOs, 0-based)."
            )

    logger.debug("Before removing core electrons:")
    print_occ(molecule, 5)

    original_charge = molecule.mf.mol.charge
    original_spin = molecule.mf.mol.spin

    n_holes = sum(mo_removal_index_dict.values())
    if n_holes < 1:
        raise ValueError("mo_removal_index_dict must remove at least one electron.")

    molecule.mf.mol.charge = original_charge + n_holes
    if n_holes == 2:
        if len(mo_removal_index_dict) == 1:
            molecule.mf.mol.spin = original_spin  # closed-shell double hole
        else:
            molecule.mf.mol.spin = original_spin + 2  # one hole on each of two MOs (α,α)
    else:
        molecule.mf.mol.spin = original_spin + 1

    # dump_input=False skips printing the molecule input. 
    # parse_arg=False stops build from reading sys.argv and 
    # overwriting charge, spin, basis, and the other molecule settings.
    molecule.mf.mol.build(dump_input=False, parse_arg=False)

    if molecule.is_open_shell:
        setocc = [molecule.mf.mo_occ[0].copy(), molecule.mf.mo_occ[1].copy()]
        for mo, n_remove in mo_removal_index_dict.items():
            for spin_idx in range(n_remove):
                setocc[spin_idx][mo] = 0
    else:
        if len(mo_removal_index_dict) != 1 or n_holes != 2:
            raise ValueError(
                "Closed-shell (RKS) core-hole construction only supports a double "
                "hole on one MO (remove 2 electrons). Use SCH/two-site holes with "
                "an open-shell parent or let the driver force UKS."
            )
        setocc = np.asarray(molecule.mf.mo_occ, dtype=float).copy()
        for mo, n_remove in mo_removal_index_dict.items():
            setocc[mo] = 0.0

    dm_sudden = mf_gs.make_rdm1(mo_gs, setocc)
    molecule.mf.mo_coeff = mo_gs
    molecule.mf.mo_occ = setocc
    molecule._core_hole_dm0 = dm_sudden

    logger.debug("After sudden core-hole creation (no SCF re-optimization):")
    print_occ(molecule, 5)


def print_occ(molecule, n_print=30):
    if molecule.is_open_shell:
        logger.debug(f"{'MO':>4} | {'Eα (Ha)':>12} | {'occα':>5} | {'Eβ (Ha)':>12} | {'occβ':>5}")
        logger.debug("-" * 55)
        nmo = len(molecule.mf.mo_energy[0])
        for i in range(min(n_print, nmo)):
            logger.debug(f"{i+1:4d} | {molecule.mf.mo_energy[0][i]:12.5f} | "
                f"{molecule.mf.mo_occ[0][i]:5.1f} | "
                f"{molecule.mf.mo_energy[1][i]:12.5f} | "
                f"{molecule.mf.mo_occ[1][i]:5.1f}")
        return
    logger.debug(f"{'MO':>4} | {'E (Ha)':>12} | {'occ':>5}")
    logger.debug("-" * 36)
    nmo = len(molecule.mf.mo_energy)
    for i in range(min(n_print, nmo)):
        logger.debug(f"{i+1:4d} | {molecule.mf.mo_energy[i]:12.5f} | {molecule.mf.mo_occ[i]:5.1f}")


def _neutral_lumo_index(molecule):
    """
    0-based LUMO index of the neutral molecule (first virtual MO).

    For open-shell (UKS) takes the lower of the α/β first-virtual indices
    so the logged range covers both spin channels through LUMO+1.
    """
    if molecule.is_open_shell:
        occ_a = np.asarray(molecule.occ_neutral[0])
        occ_b = np.asarray(molecule.occ_neutral[1])
        virt_a = np.where(occ_a < 0.5)[0]
        virt_b = np.where(occ_b < 0.5)[0]
        if len(virt_a) == 0 and len(virt_b) == 0:
            return len(occ_a) - 1
        candidates = []
        if len(virt_a):
            candidates.append(int(virt_a[0]))
        if len(virt_b):
            candidates.append(int(virt_b[0]))
        return min(candidates)
    occ = np.asarray(molecule.occ_neutral)
    virt = np.where(occ < 0.5)[0]
    if len(virt) == 0:
        return len(occ) - 1
    return int(virt[0])


def setup_core_hole_mo_logging(molecule):
    """
    Log hole occupations for neutral MOs 0 .. LUMO+1 (inclusive).

    Plot selection is separate (``core_hole_watch_indices`` in the input file).
    """
    nmo = int(np.asarray(molecule.C).shape[-1])
    lumo = _neutral_lumo_index(molecule)
    max_log = min(lumo + 1, nmo - 1)  # one above LUMO, clipped to last MO
    molecule.core_hole_log_indices = list(range(0, max_log + 1))
    logger.debug(f"Neutral LUMO index={lumo}, logging MO indices 0..{max_log} (inclusive), nmo={nmo}.")

    filepath = getattr(molecule, 'core_hole_mo_occ_filepath', None)
    if not filepath:
        raise ValueError(
            "molecule.core_hole requires 'mo_occ_filepath' (CSV of time-dependent hole occupations)."
        )

    open_mo_occ_csv(molecule, filepath)


def mo_density_from_ao(molecule, D_ao=None):
    """Density in the frozen neutral MO basis.

    If D_ao is not supplied, the current D_ao stored in `molecule`
    will be used.

    Closed shell: one matrix, ``C† S D S C``, the total RKS density.
    Open shell: ``(2, nmo, nmo)``, alpha then beta, each in that spin's
    neutral orbitals. Off-diagonal entries are coherences between those
    orbitals. In the orbitals being propagated this matrix is diagonal.
    """
    S = molecule.S
    if D_ao is None:
        D_ao = molecule.D_ao

    def project(D_ao, C):
        return (C.conj().T @ S) @ D_ao @ (S @ C)

    if molecule.is_open_shell:
        return np.stack((
            project(D_ao[0], molecule.C[0]),
            project(D_ao[1], molecule.C[1]),
        ))
    D_mo = project(D_ao, molecule.C)
    return D_mo


def update_mo_occupations(molecule, current_time):
    """
    Hole occupations on the neutral MO basis (Fig. 8 convention).

    Closed-shell (RKS) uses Nascimento / NWChem closed-shell P (0 or 1):

        n_k^e(t) = (1/2) [C_n† S D_AO(t) S C_n]_{kk}
        h_k(t)   = n_k^neutral/2 - n_k^e(t)

    Open-shell (UKS) sums α+β (each already 0 or 1):

        n_k^e(t) = Σ_σ [C_σ† S D_σ(t) S C_σ]_{kk}
        h_k(t)   = n_k^{neutral,α+β} - n_k^e(t)

    Positive h_k is loss of electronic density; negative is gain.
    Singlet DCH is restricted; SCH / two-site holes are UKS.

    All MOs in ``core_hole_log_indices`` (0 through neutral LUMO+1) are written;
    ``core_hole_watch_indices`` only selects which series are plotted at the end.
    """
    D_mo = mo_density_from_ao(molecule)
    if molecule.is_open_shell:
        n_e = D_mo[0].diagonal().real + D_mo[1].diagonal().real
        n0 = np.asarray(molecule.occ_neutral[0]) + np.asarray(molecule.occ_neutral[1])
    else:
        n_e = 0.5 * D_mo.diagonal().real
        n0 = 0.5 * np.asarray(molecule.occ_neutral)
    
    values = (n0 - n_e)[molecule.core_hole_log_indices]
    update_csv(molecule.core_hole_mo_occ_filepath, current_time, None, None, None, *values)
