"""Resume rebuilds the Fock with the field where the saved orbitals are, and keeps saved propagator state."""
import logging
from types import SimpleNamespace

import numpy as np
import pytest

from plasmol.quantum.matrices import initialize_density_and_fock, open_mo_occ_csv


def _arm_absorption_resume(mol, component, checkpoint_time, field_rows):
    mol.resumed_from_checkpoint = True
    mol.has_absorption = True
    mol.molecule_source_component = component
    mol.times = np.asarray([0.0, 0.5, 1.0], dtype=float)
    mol.molecule_source_field = np.asarray(field_rows, dtype=float)
    saved = {
        f"checkpoint_time_{component}": float(checkpoint_time),
        f"D_ao_0_{component}": np.array(mol.D_ao_0, copy=True),
        f"mo_coeff_{component}": np.array(mol.mf.mo_coeff, copy=True),
    }
    mol.values_from_checkpoint = saved
    return saved


def test_resume_uses_checkpoint_field_and_saved_propagator_state(h2_closed_shell_molecule):
    mol = h2_closed_shell_molecule
    # Along the bond, so the two samples cannot share a Fock with each other or with E = 0.
    field_at_checkpoint = np.array([0.0, 0.0, 0.05])
    field_next = np.array([0.0, 0.0, -0.2])
    saved = _arm_absorption_resume(
        mol,
        "z",
        0.0,
        [field_at_checkpoint, field_next, np.zeros(3)],
    )
    saved_midpoint = np.full_like(mol.F_orth, 3.0)
    saved_unsuffixed = np.full_like(mol.F_orth, 8.0)
    saved["F_orth_n12dt_z"] = saved_midpoint
    saved["F_orth_n12dt"] = saved_unsuffixed
    saved_step = mol.rotate_coeff_to_orth(mol.mf.mo_coeff) + 1.0
    saved["C_orth_ndt_z"] = saved_step

    mol.not_checkpointed_dirs = ()
    mol.molecule_propagator_str = "magnus2"
    initialize_density_and_fock(mol)

    f_checkpoint = mol.get_F_orth(mol.D_ao, field_at_checkpoint)
    f_next = mol.get_F_orth(mol.D_ao, field_next)
    f_free = mol.get_F_orth(mol.D_ao)
    # The saved orbitals are one step past the label, at times[1]; the next
    # step starts there, so the Fock carries that sample's field.
    assert np.allclose(mol.F_orth, f_next)
    np.testing.assert_allclose(mol.F_orth_field, field_next)
    assert np.linalg.norm(mol.F_orth - f_checkpoint) > 1e-4
    assert np.linalg.norm(mol.F_orth - f_free) > 1e-4
    assert mol.F_orth_n12dt is saved_midpoint
    assert not np.allclose(mol.F_orth_n12dt, saved_unsuffixed)
    assert not np.allclose(mol.F_orth_n12dt, mol.F_orth)

    mol.molecule_propagator_str = "step"
    initialize_density_and_fock(mol)
    assert mol.C_orth_ndt is saved_step
    assert not np.allclose(mol.C_orth_ndt, mol.rotate_coeff_to_orth(mol.mf.mo_coeff))


def test_uncheckpointed_absorption_direction_stays_fresh(h2_closed_shell_molecule):
    mol = h2_closed_shell_molecule
    fresh_density = np.array(mol.mf.make_rdm1(mo_occ=mol.occ), copy=True)
    saved = _arm_absorption_resume(
        mol,
        "y",
        0.0,
        [np.array([0.2, 0.0, 0.0]), np.zeros(3), np.zeros(3)],
    )
    sentinel = np.full_like(mol.D_ao_0, 9.0)
    saved["D_ao_0_y"] = sentinel
    saved["F_orth_n12dt_y"] = np.full_like(mol.F_orth, 4.0)
    mol.not_checkpointed_dirs = ["y"]
    mol.molecule_propagator_str = "magnus2"

    initialize_density_and_fock(mol)

    assert np.allclose(mol.D_ao_0, fresh_density)
    assert not np.allclose(mol.D_ao_0, sentinel)
    assert np.allclose(mol.F_orth, mol.get_F_orth(mol.D_ao))
    assert mol.F_orth_n12dt is mol.F_orth


def test_open_mo_occ_csv_resume_keeps_file_or_warns(tmp_path, caplog):
    existing = tmp_path / "kept.csv"
    original = "# kept\n\nTimestamps (au),MO index 0\n0.0,1.0\n"
    existing.write_text(original)
    molecule = SimpleNamespace(resumed_from_checkpoint=True, core_hole_log_indices=[0, 1])

    open_mo_occ_csv(molecule, str(existing))
    assert existing.read_text() == original

    missing = tmp_path / "fresh.csv"
    with caplog.at_level(logging.WARNING, logger="main"):
        open_mo_occ_csv(molecule, str(missing))
    text = missing.read_text()
    assert "MO index 0" in text
    assert "MO index 1" in text
    assert any("no mo_occ CSV" in rec.message for rec in caplog.records)
