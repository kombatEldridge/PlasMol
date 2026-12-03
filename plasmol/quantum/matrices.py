# quantum/matrices.py
"""Generate the matricies necessary for the molecule.

Restores the molecule from a checkpoint if present.
    The checkpoint saves the orbitals after a step and labels them with the time
    that step started, so the orbitals are at ``checkpoint_time + dt``. It does
    not save ``F_orth``. The restored ``F_orth`` is F[D, E(checkpoint_time + dt)],
    the density and field at the time the orbitals are at, which is the Fock
    Magnus starts its next step from. ``F_orth_field`` records that field.
    RK4 and the step propagator rebuild the Fock from the density and the
    field of the call.

    Magnus keeps the saved midpoint Fock. The step propagator keeps ``C_orth_ndt``,
    the orthonormal coefficients one step behind the saved orbitals, or ``None``
    until the first step has run. A direction an absorption checkpoint never
    reached is built as a fresh start.
"""
import os
import logging
import numpy as np

from plasmol.utils.csv import init_csv

logger = logging.getLogger("main")


def _checkpoint_suffix(molecule):
    if not getattr(molecule, "has_absorption", False):
        return ""
    direction = getattr(molecule, "molecule_source_component", None)
    if not direction:
        return ""
    return f"_{direction}"


def _direction_has_checkpoint(molecule):
    """False for a new run, and for an absorption direction with no saved state."""
    if not molecule.resumed_from_checkpoint:
        return False
    direction = None
    if getattr(molecule, "has_absorption", False):
        direction = getattr(molecule, "molecule_source_component", None)
    skipped = getattr(molecule, "not_checkpointed_dirs", ())
    return direction not in skipped


def _field_at_restored_state(molecule, suffix):
    """Field sample one step after the checkpoint label, where the saved orbitals are.

    ``molecule_source_field`` matches ``times``. A checkpoint on the last
    sample has no later sample, and takes the last one (no step follows it).
    """
    checkpoint_time = float(molecule.values_from_checkpoint[f"checkpoint_time{suffix}"])
    times = np.asarray(molecule.times, dtype=float)
    matches = np.flatnonzero(np.isclose(times, checkpoint_time, rtol=0.0, atol=1e-12))
    if matches.size != 1:
        raise ValueError(
            f"Checkpoint time {checkpoint_time} au is not one sample on the time grid "
            f"({times[0]} .. {times[-1]} au, {times.size} samples)."
        )
    index = min(int(matches[0]) + 1, times.size - 1)
    return np.asarray(molecule.molecule_source_field[index], dtype=float)


def initialize_density_and_fock(molecule):
    """Set ``D_ao_0``, ``D_ao``, ``F_orth``, and the propagator extras.

    On resume, ``F_orth`` is built from the restored density and the field at
    ``checkpoint_time + dt``, the time the saved orbitals are at. Magnus and
    classical ``rk4`` start the next step from that matrix. ``rk4_bm`` and the
    step propagator do not use it: each rebuilds F from the field of the call.
    The midpoint Fock and the lagged step coefficients are copied from the
    checkpoint, not rebuilt. A fresh run builds a field-free Fock and leaves
    ``C_orth_ndt`` unset until the first step. ``F_orth_field`` is the field
    ``F_orth`` was built with; Magnus and ``rk4`` rebuild it when a step's
    field differs.
    """
    if _direction_has_checkpoint(molecule):
        suffix = _checkpoint_suffix(molecule)
        saved = molecule.values_from_checkpoint
        molecule.D_ao_0 = saved[f"D_ao_0{suffix}"]
        molecule.mf.mo_coeff = saved[f"mo_coeff{suffix}"]
        molecule.D_ao = molecule.mf.make_rdm1(mo_occ=molecule.occ)
        # The orbitals are at checkpoint_time + dt; the next step starts there,
        # so Magnus and classical rk4 need F[D(t+dt), E(t+dt)]. An uninterrupted
        # run holds the same matrix at that point. rk4_bm and the step
        # propagator rebuild from the call.
        field = _field_at_restored_state(molecule, suffix)
        molecule.F_orth = molecule.get_F_orth(molecule.D_ao, field)
        molecule.F_orth_field = field
        propagator = molecule.molecule_propagator_str
        if propagator == "magnus2":
            molecule.F_orth_n12dt = saved[f"F_orth_n12dt{suffix}"]
        elif propagator == "step":
            molecule.C_orth_ndt = saved[f"C_orth_ndt{suffix}"]
        return

    if (molecule.has_core_hole and getattr(molecule, "_core_hole_dm0", None) is not None):
        molecule.D_ao_0 = np.asarray(molecule._core_hole_dm0, dtype=np.complex128)
        molecule.D_ao = molecule.D_ao_0.copy()
    else:
        molecule.D_ao_0 = molecule.mf.make_rdm1(mo_occ=molecule.occ)
        molecule.D_ao = molecule.D_ao_0

    molecule.F_orth = molecule.get_F_orth(molecule.D_ao)
    molecule.F_orth_field = np.zeros(3)
    if molecule.molecule_propagator_str == "magnus2":
        molecule.F_orth_n12dt = molecule.F_orth
    elif molecule.molecule_propagator_str == "step":
        # No C(-dt) exists yet. propagate() takes one Euler step, then starts leaping.
        molecule.C_orth_ndt = None


def open_mo_occ_csv(molecule, filepath):
    """Keep a restored occupation CSV, or start one.

    A resumed run whose CSV was not in the checkpoint starts a new file and warns.
    """
    if molecule.resumed_from_checkpoint and os.path.exists(filepath):
        logger.debug(f"Resuming core-hole MO occupation tracking from existing {filepath}")
        return

    indices = molecule.core_hole_log_indices
    header = ["Timestamps (au)"] + [f"MO index {i}" for i in indices]
    init_csv(filepath, f"Time-dependent hole occupations (neutral MO basis) for MO indices: " f"{indices}", header=header,)
    if molecule.resumed_from_checkpoint:
        logger.warning("Resumed core-hole run but no mo_occ CSV was restored from the checkpoint; started a fresh occupation file at current time.")
    else:
        logger.debug(f"Core-hole MO occupation file initialized: {filepath}")
