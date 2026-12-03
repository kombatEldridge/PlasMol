# quantum/core_hole.py
"""Core-hole initial density (sudden or MOM-relaxed) and neutral-MO occupation logging."""
import logging

import numpy as np

from plasmol.quantum.matrices import open_mo_occ_csv
from plasmol.utils.csv import update_csv

logger = logging.getLogger("main")


def remove_core_electrons(molecule, mo_removal_index_dict, mo_removal_spin_dict=None,
                          initial_state="sudden"):
    """
    Single/double core-hole: remove electrons from selected MOs.

    With ``initial_state="sudden"`` (default) the SCF is not re-optimized: the
    neutral MOs are kept and the listed spin orbitals are emptied. The density is
    non-stationary. With ``initial_state="relaxed"`` the ion is then re-optimized
    self-consistently with the maximum-overlap method (MOM / Delta-SCF), keeping
    the same spin orbitals empty, so the starting density is a stationary point of
    the ion's Kohn-Sham equations. Analysis always uses the neutral MOs.

    Parameters
    ----------
    molecule : MOLECULE
        Molecule whose SCF result is the neutral parent.
    mo_removal_index_dict : dict
        Map of 0-based MO index → number of electrons to remove (1 or 2).
    mo_removal_spin_dict : dict, optional
        Map of 0-based MO index → list of spin channels to empty (0 = α, 1 = β).
        Defaults to the legacy convention: 1 electron → α, 2 electrons → α and β.
        ``MOLECULE`` passes the parsed ``mo_removal_spin_dict`` from the input.
    initial_state : {"sudden", "relaxed"}, optional
        ``molecule.core_hole.initial_state``. ``"sudden"`` leaves the behavior
        exactly as before. ``"relaxed"`` calls ``_relax_core_hole`` after the
        sudden occupations are set; see that function for details.

    Notes
    -----
    ``mol.charge`` and ``mol.spin`` (N_α − N_β, PySCF convention) are derived from
    the occupations actually set, so they always match the propagated state.
    """
    if mo_removal_spin_dict is None:
        mo_removal_spin_dict = {
            mo: ([0] if n == 1 else [0, 1]) for mo, n in mo_removal_index_dict.items()
        }
    mo_removal_spin_dict = {int(mo): sorted(int(s) for s in chans)
                            for mo, chans in mo_removal_spin_dict.items()}
    if set(mo_removal_spin_dict) != set(int(k) for k in mo_removal_index_dict):
        raise ValueError(
            "mo_removal_spin_dict and mo_removal_index_dict must list the same MOs."
        )
    for mo, chans in mo_removal_spin_dict.items():
        if len(chans) != mo_removal_index_dict[mo] or len(set(chans)) != len(chans) \
                or any(s not in (0, 1) for s in chans):
            raise ValueError(
                f"Spin channels {chans} for MO {mo} do not match removing "
                f"{mo_removal_index_dict[mo]} electron(s)."
            )

    mo_gs = molecule.mf.mo_coeff.copy()
    mf_gs = molecule.mf.copy()

    nmo = mo_gs.shape[-1]
    for mo_idx in mo_removal_spin_dict:
        if mo_idx >= nmo:
            raise ValueError(
                f"MO index {mo_idx} is out of range (molecule has {nmo} MOs, 0-based)."
            )

    logger.debug("Before removing core electrons:")
    print_occ(molecule, 5)

    original_charge = molecule.mf.mol.charge

    n_holes = sum(len(chans) for chans in mo_removal_spin_dict.values())
    if n_holes < 1:
        raise ValueError("mo_removal_index_dict must remove at least one electron.")

    spin_name = ('α', 'β')
    if molecule.is_open_shell:
        setocc = [np.asarray(molecule.mf.mo_occ[0], dtype=float).copy(),
                  np.asarray(molecule.mf.mo_occ[1], dtype=float).copy()]
        for mo, chans in mo_removal_spin_dict.items():
            for s in chans:
                if setocc[s][mo] <= 0:
                    raise ValueError(
                        f"Cannot remove a {spin_name[s]} electron from MO {mo}: it is "
                        f"empty in the {spin_name[s]} channel of the parent state."
                    )
                setocc[s][mo] = 0.0
        n_alpha = float(setocc[0].sum())
        n_beta = float(setocc[1].sum())
    else:
        if len(mo_removal_spin_dict) != 1 or n_holes != 2:
            raise ValueError(
                "Closed-shell (RKS) core-hole construction only supports a double "
                "hole on one MO (remove 2 electrons). Use SCH/two-site holes with "
                "an open-shell parent or let the driver force UKS."
            )
        setocc = np.asarray(molecule.mf.mo_occ, dtype=float).copy()
        for mo in mo_removal_spin_dict:
            if setocc[mo] < 2:
                raise ValueError(
                    f"Cannot remove 2 electrons from MO {mo}: it holds {setocc[mo]:g}."
                )
            setocc[mo] = 0.0
        n_alpha = n_beta = float(setocc.sum()) / 2

    # Derive charge and spin from what was actually removed, so mol.nelec agrees
    # with the propagated occupations (PySCF: spin = N_alpha - N_beta).
    new_spin = int(round(n_alpha - n_beta))
    molecule.mf.mol.charge = original_charge + n_holes
    molecule.mf.mol.spin = new_spin

    # dump_input=False skips printing the molecule input. 
    # parse_arg=False stops build from reading sys.argv and 
    # overwriting charge, spin, basis, and the other molecule settings.
    molecule.mf.mol.build(dump_input=False, parse_arg=False)

    nelec = molecule.mf.mol.nelec
    if (int(round(n_alpha)), int(round(n_beta))) != tuple(int(x) for x in nelec):
        raise RuntimeError(
            f"Core-hole bookkeeping mismatch: occupations give (Nα, Nβ) = "
            f"({n_alpha:g}, {n_beta:g}) but mol.nelec = {nelec}."
        )
    removed = ', '.join(
        f"MO {mo} ({', '.join(spin_name[s] for s in chans)})"
        for mo, chans in mo_removal_spin_dict.items()
    )
    logger.info(
        f"Sudden core hole: removed {removed}; charge {original_charge} → "
        f"{molecule.mf.mol.charge}, Nα={n_alpha:g}, Nβ={n_beta:g}, "
        f"mol.spin (Nα−Nβ) = {new_spin}."
    )

    dm_sudden = mf_gs.make_rdm1(mo_gs, setocc)
    molecule.mf.mo_coeff = mo_gs
    molecule.mf.mo_occ = setocc
    molecule._core_hole_dm0 = dm_sudden

    logger.debug("After sudden core-hole creation (no SCF re-optimization):")
    print_occ(molecule, 5)

    if initial_state == "relaxed":
        _relax_core_hole(molecule, mf_gs, mo_gs, setocc, dm_sudden, mo_removal_spin_dict)
    elif initial_state != "sudden":
        raise ValueError(
            f"core-hole initial_state must be 'sudden' or 'relaxed', got {initial_state!r}."
        )


def _relax_core_hole(molecule, mf_gs, mo_gs, setocc, dm_sudden, mo_removal_spin_dict):
    """
    MOM / Delta-SCF relaxation of the core-ionized state (``initial_state: "relaxed"``).

    Starting from the sudden density, the ion (``molecule.mf.mol`` already carries
    the new charge and spin) is converged with ``pyscf.scf.addons.mom_occ`` using the
    neutral MOs and the sudden occupations as the reference, so the emptied core spin
    orbitals stay empty while every other orbital relaxes self-consistently.

    The relaxed orbitals are then reordered so PlasMol's occupation vector
    (``setocc``: the neutral occupations with the hole spin orbitals zeroed) builds
    the relaxed density: occupied relaxed orbitals fill the occupied slots in energy
    order, each hole slot gets the empty relaxed orbital that overlaps most with the
    neutral MO that was ionized, and the remaining virtuals fill the remaining slots
    in energy order. ``mf.mo_coeff``, ``mf.mo_energy`` and ``_core_hole_dm0`` are
    replaced; ``mf.mo_occ`` stays ``setocc``.

    Raises ``RuntimeError`` if MOM does not converge or the reordered orbitals do not
    reproduce the MOM density.
    """
    from pyscf import scf

    mf = molecule.mf
    open_shell = molecule.is_open_shell
    mf_rel = mf.copy()
    mf_rel.verbose = 0
    mf_rel.max_cycle = max(int(getattr(mf_rel, 'max_cycle', 50)), 200)
    mf_rel.conv_tol = min(float(getattr(mf_rel, 'conv_tol', 1e-9)), 1e-10)
    mf_rel = scf.addons.mom_occ(mf_rel, mo_gs, setocc)
    e_sudden = float(mf_rel.energy_tot(dm=dm_sudden))
    mf_rel.kernel(dm0=dm_sudden)
    if not mf_rel.converged:
        raise RuntimeError(
            "Relaxed core hole: MOM/Delta-SCF did not converge in "
            f"{mf_rel.max_cycle} cycles. Use initial_state 'sudden' or check the system."
        )
    e_relaxed = float(mf_rel.e_tot)
    dm_relaxed = np.asarray(mf_rel.make_rdm1())

    S = mf.get_ovlp()
    if open_shell:
        channels = [0, 1]
        C_rel, occ_rel, e_rel = mf_rel.mo_coeff, mf_rel.mo_occ, mf_rel.mo_energy
        C_ref, occ_tgt = mo_gs, setocc
        holes = {s: [mo for mo, chans in mo_removal_spin_dict.items() if s in chans] for s in channels}
    else:
        channels = [None]
        C_rel, occ_rel, e_rel = [mf_rel.mo_coeff], [mf_rel.mo_occ], [mf_rel.mo_energy]
        C_ref, occ_tgt = [mo_gs], [setocc]
        holes = {None: list(mo_removal_spin_dict)}

    C_new, e_new, hole_overlaps = [], [], []
    for k, s in enumerate(channels):
        C, occ, e = np.asarray(C_rel[k]), np.asarray(occ_rel[k]), np.asarray(e_rel[k])
        tgt = np.asarray(occ_tgt[k])
        order = np.argsort(e, kind='stable')
        occ_idx = [i for i in order if occ[i] > 0]
        vir_idx = [i for i in order if occ[i] <= 0]
        occ_slots = np.where(tgt > 0)[0]
        empty_slots = [i for i in np.where(tgt <= 0)[0]]
        if len(occ_idx) != len(occ_slots) or not np.allclose(
                np.sort(occ[occ_idx]), np.sort(tgt[occ_slots])):
            raise RuntimeError(
                "Relaxed core hole: MOM occupations do not match the core-hole "
                f"occupations (channel {s}): {np.sort(occ[occ_idx])} vs {np.sort(tgt[occ_slots])}."
            )
        Cn = np.empty_like(C)
        en = np.empty_like(e)
        Cn[:, occ_slots] = C[:, occ_idx]
        en[occ_slots] = e[occ_idx]
        pool = list(vir_idx)
        for h in holes[s]:
            ov = np.abs(C[:, pool].conj().T @ S @ np.asarray(C_ref[k])[:, h])
            j = int(np.argmax(ov))
            Cn[:, h] = C[:, pool[j]]
            en[h] = e[pool[j]]
            hole_overlaps.append((s, h, float(ov[j] ** 2)))
            pool.pop(j)
        rest_slots = [i for i in empty_slots if i not in holes[s]]
        Cn[:, rest_slots] = C[:, pool]
        en[rest_slots] = e[pool]
        C_new.append(Cn)
        e_new.append(en)

    if open_shell:
        C_new, e_new = np.stack(C_new), np.stack(e_new)
    else:
        C_new, e_new = C_new[0], e_new[0]
    dm_check = np.asarray(mf_gs.make_rdm1(C_new, setocc))
    if np.abs(dm_check - dm_relaxed).max() > 1e-8:
        raise RuntimeError("Relaxed core hole: reordered orbitals do not reproduce the MOM density.")

    mf.mo_coeff = C_new
    mf.mo_energy = e_new
    mf.mo_occ = setocc
    molecule._core_hole_dm0 = dm_relaxed
    molecule.core_hole_relaxed_energy = e_relaxed

    spin_sym = {0: 'α', 1: 'β', None: ''}
    ovs = ', '.join(f"MO {h}{spin_sym[s]} |<hole|neutral>|^2 = {o:.6f}" for s, h, o in hole_overlaps)
    if open_shell:
        n_a, n_b = float(np.sum(setocc[0])), float(np.sum(setocc[1]))
    else:
        n_a = n_b = float(np.sum(setocc)) / 2
    logger.info(
        f"Relaxed core hole (MOM/Delta-SCF) converged: E_sudden = {e_sudden:.10f} Ha, "
        f"E_relaxed = {e_relaxed:.10f} Ha, relaxation = "
        f"{(e_sudden - e_relaxed) * 27.211386245988:.4f} eV; Nα={n_a:g}, Nβ={n_b:g}; {ovs}."
    )
    logger.debug("After relaxed core-hole creation (MOM/Delta-SCF):")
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
