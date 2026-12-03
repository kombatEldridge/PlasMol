"""Checkpoint embed, per-direction merge, and file restore."""
import json
import os
from types import SimpleNamespace

import numpy as np

from plasmol.utils.checkpoint import (
    final_checkpoint_path,
    _get_per_dir_checkpoint,
    _hidden_path,
    _visible_path,
    cleanup_checkpoint,
    init_checkpoint,
    log_checkpoint_preamble,
    merge_per_direction_checkpoints,
    restore_files_from_checkpoint,
    start_checkpointing,
    update_checkpoint,
)
from plasmol.utils.csv import init_csv, update_csv


def _item(value):
    if isinstance(value, np.ndarray) and value.shape == ():
        return value.item()
    return value


def _write_inputs(directory, tag):
    input_path = directory / f"{tag}_input.json"
    xyz_path = directory / f"{tag}.xyz"
    field_e = directory / f"{tag}_field_e.csv"
    field_p = directory / f"{tag}_field_p.csv"
    core = directory / f"{tag}_core.csv"
    input_path.write_text(json.dumps({
        "settings": {"dt": 0.1, "t_end": 1.0},
        "molecule": {"geometry": xyz_path.name, "basis": "sto3g"},
    }))
    xyz_path.write_text("1\nwater\nH 0.0 0.0 0.0\n")
    init_csv(str(field_e), "electric field")
    update_csv(str(field_e), 0.1, 1.0, 2.0, 3.0)
    init_csv(str(field_p), "polarization")
    update_csv(str(field_p), 0.1, 0.4, 0.5, 0.6)
    core.write_bytes(b"# core-hole\n\nTimestamps (au),MO index 0\n0.0,1.0\n")
    return {
        "input": input_path,
        "xyz": xyz_path,
        "field_e": field_e,
        "field_p": field_p,
        "core": core,
    }


def _params(directory, paths, propagator, checkpoint_name):
    return SimpleNamespace(
        checkpoint_filepath=checkpoint_name,
        input_file_path=str(paths["input"]),
        geometry_xyz_filepath=str(paths["xyz"]),
        has_absorption=False,
        molecule_spin=0,
        xyz=["x", "y", "z"],
        has_core_hole=True,
        core_hole_mo_occ_filepath=str(paths["core"]),
        field_e_filepath=str(paths["field_e"]),
        field_p_filepath=str(paths["field_p"]),
        propagator=propagator,
    )


def _molecule():
    return SimpleNamespace(
        D_ao_0=np.eye(2),
        mf=SimpleNamespace(mo_coeff=np.arange(4, dtype=float).reshape(2, 2)),
        F_orth_n12dt=np.array([[0.2, 0.1], [0.1, 0.3]]),
        C_orth_ndt=np.array([[0.4, 0.0], [0.0, 0.5]]),
    )


def test_update_checkpoint_embeds_bytes_and_propagator_matrix(tmp_path, monkeypatch):
    """Visible archive stores CSV bytes and only the active propagator matrix.

    A later update reloads the hidden init archive, not the visible file. Deleting
    field_e therefore does not keep the bytes published by the first update: the
    missing-file branch preserves the loaded placeholder (None). Init also
    pre-populates the unused propagator key as None, so magnus2 leaves
    C_orth_ndt empty and step leaves F_orth_n12dt empty.
    """
    monkeypatch.chdir(tmp_path)
    molecule = _molecule()

    magnus_paths = _write_inputs(tmp_path, "magnus")
    magnus = _params(tmp_path, magnus_paths, "magnus2", "checkpoint_magnus.npz")
    init_checkpoint(magnus)
    originals = {
        "field_e": magnus_paths["field_e"].read_bytes(),
        "field_p": magnus_paths["field_p"].read_bytes(),
        "core": magnus_paths["core"].read_bytes(),
    }
    update_checkpoint(magnus, molecule, 1.25)
    visible = tmp_path / "checkpoint_magnus.npz"
    data = np.load(visible, allow_pickle=True)
    try:
        assert float(_item(data["checkpoint_time"])) == 1.25
        assert bool(_item(data["updated_after_init"])) is True
        assert _item(data["field_e_content"]) == originals["field_e"]
        assert _item(data["field_p_content"]) == originals["field_p"]
        assert _item(data["core_hole_mo_occ_content"]) == originals["core"]
        assert np.allclose(data["F_orth_n12dt"], molecule.F_orth_n12dt)
        assert "C_orth_ndt" in data.files
        assert _item(data["C_orth_ndt"]) is None
    finally:
        data.close()

    step_paths = _write_inputs(tmp_path, "step")
    step = _params(tmp_path, step_paths, "step", "checkpoint_step.npz")
    init_checkpoint(step)
    update_checkpoint(step, molecule, 4.5)
    data = np.load(tmp_path / "checkpoint_step.npz", allow_pickle=True)
    try:
        assert np.allclose(data["C_orth_ndt"], molecule.C_orth_ndt)
        assert "F_orth_n12dt" in data.files
        assert _item(data["F_orth_n12dt"]) is None
    finally:
        data.close()

    os.remove(magnus_paths["field_e"])
    update_checkpoint(magnus, molecule, 2.5)
    data = np.load(visible, allow_pickle=True)
    try:
        assert float(_item(data["checkpoint_time"])) == 2.5
        assert _item(data["field_e_content"]) is None
        assert _item(data["field_p_content"]) == originals["field_p"]
        assert _item(data["core_hole_mo_occ_content"]) == originals["core"]
    finally:
        data.close()


def test_merge_per_direction_checkpoints_does_not_stomp_sibling_time(tmp_path, monkeypatch):
    """A placeholder sibling time inside another direction's archive is ignored."""
    monkeypatch.chdir(tmp_path)
    np.savez(
        ".checkpoint_x.npz",
        checkpoint_time_x=1.5,
        field_e_x_content=b"x",
        checkpoint_time_y=0.0,
    )
    np.savez(
        ".checkpoint_y.npz",
        checkpoint_time_y=2.5,
        field_e_y_content=b"y",
    )
    params = SimpleNamespace(xyz=["x", "y", "z"])
    assert merge_per_direction_checkpoints(params, "checkpoint.npz") is True

    for name in ("checkpoint.npz", ".checkpoint.npz"):
        data = np.load(tmp_path / name, allow_pickle=True)
        try:
            assert float(np.asarray(data["checkpoint_time_x"]).reshape(-1)[0]) == 1.5
            assert float(np.asarray(data["checkpoint_time_y"]).reshape(-1)[0]) == 2.5
            assert float(np.asarray(data["checkpoint_time_z"]).reshape(-1)[0]) == 0.0
            assert _item(data["field_e_x_content"]) == b"x"
            assert _item(data["field_e_y_content"]) == b"y"
        finally:
            data.close()


def test_restore_files_writes_core_hole_csv_and_keeps_checkpoint(tmp_path, monkeypatch):
    """Restore writes the core-hole CSV and records the archive without deleting it."""
    monkeypatch.chdir(tmp_path)
    paths = _write_inputs(tmp_path, "restore")
    params = _params(tmp_path, paths, "magnus2", "checkpoint.npz")
    init_checkpoint(params)
    update_checkpoint(params, _molecule(), 3.5)
    core_bytes = paths["core"].read_bytes()
    archive = str((tmp_path / "checkpoint.npz").resolve())

    os.remove(paths["core"])
    os.remove(paths["field_e"])
    os.remove(paths["field_p"])
    restored = restore_files_from_checkpoint(archive)

    payload = json.loads((tmp_path / restored["restored_input_filepath"]).read_text())
    assert payload["additional_parameters"]["checkpoint_filename_used"] == archive
    assert payload["molecule"]["geometry"].endswith("_restored.xyz")
    assert restored["restored_xyz_filepath"].endswith("_restored.xyz")
    assert (tmp_path / restored["restored_xyz_filepath"]).read_bytes() == paths["xyz"].read_bytes()
    assert paths["core"].read_bytes() == core_bytes
    assert os.path.isfile(archive)
    assert "resumed" not in restored
    assert set(restored) == {
        "restored_input_filepath",
        "restored_xyz_filepath",
        "checkpoint_path",
    }
    assert restored["checkpoint_path"] == archive


def test_hidden_path_puts_dot_on_file_name_only():
    """The hidden sibling keeps the folder, including ./ and absolute paths."""
    assert _hidden_path("checkpoint.npz") == ".checkpoint.npz"
    assert _hidden_path(".checkpoint.npz") == ".checkpoint.npz"
    assert _hidden_path("runs/na2/checkpoint.npz") == os.path.join("runs/na2", ".checkpoint.npz")
    assert _hidden_path("./checkpoint.npz") == os.path.join(".", ".checkpoint.npz")
    assert _hidden_path("/abs/dir/checkpoint.npz") == "/abs/dir/.checkpoint.npz"
    assert _visible_path("runs/na2/.checkpoint.npz") == os.path.join("runs/na2", "checkpoint.npz")
    assert _visible_path(".checkpoint.npz") == "checkpoint.npz"
    assert _get_per_dir_checkpoint("checkpoint.npz", "x") == ".checkpoint_x.npz"
    assert _get_per_dir_checkpoint("runs/na2/final.npz", "z") == os.path.join("runs/na2", ".final_z.npz")
    assert _get_per_dir_checkpoint("./checkpoint.npz", "y") == os.path.join(".", ".checkpoint_y.npz")


def test_checkpoint_in_subfolder_init_update_cleanup(tmp_path, monkeypatch):
    """A checkpoint path with a folder keeps its hidden and visible files in that folder."""
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "runs" / "na2"
    out.mkdir(parents=True)
    paths = _write_inputs(tmp_path, "sub")
    params = _params(tmp_path, paths, "magnus2", "runs/na2/checkpoint.npz")

    init_checkpoint(params)
    assert (out / ".checkpoint.npz").is_file()
    assert not (tmp_path / ".runs").exists()

    update_checkpoint(params, _molecule(), 1.0)
    data = np.load(out / "checkpoint.npz", allow_pickle=True)
    try:
        assert float(_item(data["checkpoint_time"])) == 1.0
    finally:
        data.close()

    cleanup_checkpoint(params)
    assert not (out / ".checkpoint.npz").exists()
    assert not any(name.endswith(".lock") for name in os.listdir(out))
    assert (out / "checkpoint.npz").is_file()


def test_init_checkpoint_rerun_uses_hidden_new_name_without_overwriting(tmp_path, monkeypatch):
    """A rerun moves to *_new, keeps any earlier *_new, and later updates find the init data."""
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "runs"
    out.mkdir()
    paths = _write_inputs(tmp_path, "rerun")
    np.savez(out / ".checkpoint.npz", marker=b"old")
    np.savez(out / ".checkpoint_new.npz", marker=b"older_rerun")

    params = _params(tmp_path, paths, "magnus2", "runs/checkpoint.npz")
    init_checkpoint(params)
    assert params.checkpoint_filepath == os.path.join("runs", "checkpoint_new_new.npz")
    assert (out / ".checkpoint_new_new.npz").is_file()
    for name, marker in ((".checkpoint.npz", b"old"), (".checkpoint_new.npz", b"older_rerun")):
        data = np.load(out / name, allow_pickle=True)
        try:
            assert _item(data["marker"]) == marker
        finally:
            data.close()

    update_checkpoint(params, _molecule(), 2.0)
    data = np.load(out / "checkpoint_new_new.npz", allow_pickle=True)
    try:
        assert float(_item(data["checkpoint_time"])) == 2.0
        assert "input_file_content" in data.files
    finally:
        data.close()


def test_init_checkpoint_unreadable_old_file_raises_without_renaming(tmp_path, monkeypatch):
    """A corrupt existing hidden checkpoint raises and leaves checkpoint_filepath alone."""
    monkeypatch.chdir(tmp_path)
    paths = _write_inputs(tmp_path, "bad")
    (tmp_path / ".checkpoint.npz").write_bytes(b"not an npz")
    params = _params(tmp_path, paths, "magnus2", "checkpoint.npz")
    import pytest
    with pytest.raises(RuntimeError):
        init_checkpoint(params)
    assert params.checkpoint_filepath == "checkpoint.npz"


def test_final_checkpoint_path_puts_prefix_on_file_name_only():
    assert final_checkpoint_path("checkpoint.npz") == "final-checkpoint.npz"
    assert final_checkpoint_path("runs/na2/checkpoint.npz") == os.path.join("runs", "na2", "final-checkpoint.npz")
    assert final_checkpoint_path("runs/checkpoint_new.npz") == os.path.join("runs", "final-checkpoint_new.npz")


def test_init_checkpoint_final_in_subfolder_writes_hidden_final_there(tmp_path, monkeypatch):
    """The final archive of runs/checkpoint.npz lives in runs/, not in a final-runs/ folder."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "runs").mkdir()
    paths = _write_inputs(tmp_path, "finalsub")
    params = _params(tmp_path, paths, "magnus2", "runs/checkpoint.npz")
    init_checkpoint(params)
    params.final_checkpoint_filepath = final_checkpoint_path(params.checkpoint_filepath)
    init_checkpoint(params, params.final_checkpoint_filepath)
    assert params.final_checkpoint_filepath == os.path.join("runs", "final-checkpoint.npz")
    assert (tmp_path / "runs" / ".final-checkpoint.npz").is_file()
    assert not (tmp_path / "final-runs").exists()


def test_init_checkpoint_final_rerun_renames_final_not_periodic(tmp_path, monkeypatch):
    """A leftover hidden final archive renames the final path; the periodic path is untouched."""
    monkeypatch.chdir(tmp_path)
    paths = _write_inputs(tmp_path, "finalrerun")
    np.savez(tmp_path / ".final-checkpoint.npz", marker=b"old_final")
    params = _params(tmp_path, paths, "magnus2", "checkpoint.npz")
    init_checkpoint(params)
    assert params.checkpoint_filepath == "checkpoint.npz"
    params.final_checkpoint_filepath = final_checkpoint_path(params.checkpoint_filepath)
    init_checkpoint(params, params.final_checkpoint_filepath)
    assert params.checkpoint_filepath == "checkpoint.npz"
    assert params.final_checkpoint_filepath == "final-checkpoint_new.npz"
    assert (tmp_path / ".checkpoint.npz").is_file()
    assert (tmp_path / ".final-checkpoint_new.npz").is_file()
    data = np.load(tmp_path / ".final-checkpoint.npz", allow_pickle=True)
    try:
        assert _item(data["marker"]) == b"old_final"
    finally:
        data.close()


def test_checkpoint_preamble_names_final_archive_in_same_folder(caplog):
    import logging
    params = SimpleNamespace(
        checkpoint_frequency_steps=10,
        checkpoint_frequency_time=None,
        dt=0.1,
        checkpoint_filepath=os.path.join("runs", "na2", "checkpoint.npz"),
    )
    with caplog.at_level(logging.INFO, logger="main"):
        log_checkpoint_preamble(params)
    text = caplog.text
    assert os.path.join("runs", "na2", "final-checkpoint.npz") in text
    assert "final-runs" not in text


def test_start_checkpointing_rerun_logs_renamed_paths(tmp_path, monkeypatch, caplog):
    """On a rerun the preamble names the *_new archives that are actually written, not the old ones."""
    import logging
    monkeypatch.chdir(tmp_path)
    paths = _write_inputs(tmp_path, "rerunlog")
    np.savez(tmp_path / ".checkpoint.npz", marker=b"old")
    np.savez(tmp_path / ".final-checkpoint.npz", marker=b"old_final")
    params = _params(tmp_path, paths, "magnus2", "checkpoint.npz")
    params.checkpoint_frequency_steps = 10
    params.checkpoint_frequency_time = None
    params.dt = 0.1
    with caplog.at_level(logging.INFO, logger="main"):
        start_checkpointing(params)
    assert params.checkpoint_filepath == "checkpoint_new.npz"
    assert params.final_checkpoint_filepath == "final-checkpoint_new.npz"
    info = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    snapshot_line = next(m for m in info if m.startswith("Will write a snapshot"))
    final_line = next(m for m in info if m.startswith("A final archive is written"))
    assert snapshot_line.endswith("to checkpoint_new.npz.")
    assert "to final-checkpoint_new.npz at the end" in final_line
