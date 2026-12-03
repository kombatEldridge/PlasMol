"""End-to-end checkpoint: full run vs half-run + resume must match the dipole."""
import json
import logging
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from plasmol.drivers.quantum import run as run_quantum
from plasmol.utils.checkpoint import final_checkpoint_path, init_checkpoint, restore_files_from_checkpoint
from plasmol.utils.csv import init_csv, read_field_csv, update_csv
from plasmol.utils.params import PARAMS

DT = 0.5
T_FULL = 4.0
T_HALF = 2.0


_PULSE = {
    "type": "pulse",
    "intensity": 0.01,
    "peak_time": 1.5,
    "width_steps": 2,
    "component": "z",
    "additional_parameters": {"wavelength": 0.3},
}


def _cfg(*, t_end, checkpoint=False, propagator="rk4", source=None):
    cfg = {
        "settings": {"dt": DT, "t_end": t_end},
        "molecule": {
            "geometry": [
                {"atom": "H", "coord": [0.0, 0.0, 0.0]},
                {"atom": "H", "coord": [0.0, 0.0, 1.4]},
            ],
            "geometry_units": "bohr",
            "charge": 0,
            "spin": 0,
            "basis": "sto3g",
            "xc": "pbe",
            "propagator": {"type": "rk4"},
            "source": {
                "type": "kick",
                "intensity": 0.001,
                "peak_time": 0.0,
                "width_steps": 1,
                "component": "z",
            },
        },
        "files": {
            "field_e_filepath": "field_e.csv",
            "field_p_filepath": "field_p.csv",
            "spectra_e_vs_p_filepath": "output.png",
        },
    }
    cfg["molecule"]["propagator"] = {"type": propagator}
    if source is not None:
        cfg["molecule"]["source"] = dict(source)
    if checkpoint:
        cfg["files"]["checkpoint"] = {
            "filepath": "checkpoint.npz",
            "frequency_steps": 1,
        }
    return cfg


def _write_input(directory, cfg, name="input.json"):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(json.dumps(cfg, indent=2))
    return path


def _arm_checkpointing(params):
    if not getattr(params, "has_checkpoint", False):
        return
    if params.resumed_from_checkpoint:
        params.checkpoint_filepath = (
            f"{Path(params.checkpoint_filepath).with_suffix('')}_new.npz"
        )
    init_checkpoint(params)
    params.checkpoint_written_after_init = False
    params.final_checkpoint_filepath = final_checkpoint_path(params.checkpoint_filepath)
    init_checkpoint(params, params.final_checkpoint_filepath)
    params.final_checkpoint_written_after_init = False


def _run_quantum(directory, json_path, monkeypatch):
    monkeypatch.chdir(directory)
    params = PARAMS(
        Namespace(input=str(json_path), verbose=0, log=None, checkpoint=None)
    )
    _arm_checkpointing(params)
    run_quantum(params)
    return params


def _load_p(directory):
    t, x, y, z = read_field_csv(str(directory / "field_p.csv"))
    return (
        np.asarray(t, dtype=float),
        np.asarray(x, dtype=float),
        np.asarray(y, dtype=float),
        np.asarray(z, dtype=float),
    )


@pytest.mark.parametrize(
    "propagator, source",
    [("rk4", None), ("magnus2", _PULSE), ("rk4", _PULSE), ("rk4_bm", _PULSE)],
    ids=["rk4-kick", "magnus2-pulse", "rk4-pulse", "rk4_bm-pulse"],
)
def test_split_checkpoint_resume_matches_full_response(tmp_path, monkeypatch, propagator, source):
    """
    1) Full RT-TDDFT to t_end.
    2) Same input stopped at t_end/2 with checkpointing (interrupted-run stand-in).
    3) Resume from (2) to the original t_end.

    Concatenating (2) with the new tail of (3) must reproduce (1)'s dipole.
    The pulse cases are still on at the split, so the field inside the step
    and Magnus's stored Fock must both carry over the resume.
    """
    monkeypatch.setattr(
        "plasmol.drivers.quantum.plot_e_p_fields", lambda *a, **k: None
    )

    full_dir = tmp_path / "full"
    half_dir = tmp_path / "half"
    resume_dir = tmp_path / "resume"

    full_json = _write_input(full_dir, _cfg(t_end=T_FULL, checkpoint=False, propagator=propagator, source=source))
    half_json = _write_input(half_dir, _cfg(t_end=T_HALF, checkpoint=True, propagator=propagator, source=source))

    _run_quantum(full_dir, full_json, monkeypatch)
    _run_quantum(half_dir, half_json, monkeypatch)

    ckpt = half_dir / "final-checkpoint.npz"
    assert ckpt.is_file(), "half-length run must write final-checkpoint.npz"

    resume_dir.mkdir()
    monkeypatch.chdir(resume_dir)
    restored = restore_files_from_checkpoint(str(ckpt.resolve()))
    restored_json = Path(restored["restored_input_filepath"])
    payload = json.loads(restored_json.read_text())
    payload["settings"]["t_end"] = T_FULL
    restored_json.write_text(json.dumps(payload, indent=2))

    _run_quantum(resume_dir, restored_json, monkeypatch)

    t1, x1, y1, z1 = _load_p(full_dir)
    t2, x2, y2, z2 = _load_p(half_dir)
    t3, x3, y3, z3 = _load_p(resume_dir)

    assert t2.size >= 2
    assert t2[-1] == pytest.approx(T_HALF)
    assert t1[-1] == pytest.approx(T_FULL)
    assert t3[-1] == pytest.approx(T_FULL)

    join = t2[-1]
    tail = t3 > join + 1e-12
    t_cat = np.concatenate([t2, t3[tail]])
    x_cat = np.concatenate([x2, x3[tail]])
    y_cat = np.concatenate([y2, y3[tail]])
    z_cat = np.concatenate([z2, z3[tail]])

    assert t_cat.shape == t1.shape, (
        f"concat time grid {t_cat.shape} != full run {t1.shape}"
    )
    np.testing.assert_allclose(t_cat, t1, atol=1e-12)
    np.testing.assert_allclose(x_cat, x1, rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(y_cat, y1, rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(z_cat, z1, rtol=1e-6, atol=1e-10)
    # The resumed CSV should already be the full trajectory.
    np.testing.assert_allclose(z3, z1, rtol=1e-6, atol=1e-10)
    # Half-run prefix must be a real (non-trivial) piece of the full dipole.
    assert np.linalg.norm(z1) > 0
    assert np.linalg.norm(z2) > 0

    # The restored incident field already held every sample of the half run.
    # Resume must not append those samples again.
    e1 = read_field_csv(str(full_dir / "field_e.csv"))
    e3 = read_field_csv(str(resume_dir / "field_e.csv"))
    np.testing.assert_allclose(e3[0], e1[0], atol=1e-12)
    assert len(e3[0]) == len(set(e3[0]))
    np.testing.assert_allclose(np.column_stack(e3[1:]), np.column_stack(e1[1:]), atol=1e-15)


def _patch_plots(monkeypatch):
    monkeypatch.setattr(
        "plasmol.drivers.quantum.plot_e_p_fields", lambda *a, **k: None
    )


def _checkpoint_time(path):
    with np.load(path, allow_pickle=True) as archive:
        return float(np.asarray(archive["checkpoint_time"]).reshape(-1)[0])


def _prepare_resume(directory, ckpt, t_end, monkeypatch):
    directory.mkdir()
    monkeypatch.chdir(directory)
    restored = restore_files_from_checkpoint(str(Path(ckpt).resolve()))
    restored_json = Path(restored["restored_input_filepath"])
    payload = json.loads(restored_json.read_text())
    payload["settings"]["t_end"] = t_end
    restored_json.write_text(json.dumps(payload, indent=2))
    params = PARAMS(
        Namespace(input=str(restored_json), verbose=0, log=None, checkpoint=None)
    )
    _arm_checkpointing(params)
    dipole = _load_p(directory)
    return params, dipole


def test_finished_quantum_checkpoint_run_sets_propagation_completed(tmp_path, monkeypatch):
    """A finished checkpointed loop sets the flag and keeps both archives.

    quantum.run does not call cleanup_checkpoint, so the visible periodic
    file (checkpoint.npz) is still there next to final-checkpoint.npz.
    """
    _patch_plots(monkeypatch)
    directory = tmp_path / "finished"
    # Two steps: t=0 does not checkpoint; t=dt writes the periodic archive.
    json_path = _write_input(directory, _cfg(t_end=1.0, checkpoint=True))
    monkeypatch.chdir(directory)
    params = PARAMS(
        Namespace(input=str(json_path), verbose=0, log=None, checkpoint=None)
    )
    assert getattr(params, "propagation_completed", False) is False
    _arm_checkpointing(params)
    assert run_quantum(params) is True
    assert params.propagation_completed is True
    assert (directory / params.checkpoint_filepath).is_file()
    assert (directory / "final-checkpoint.npz").is_file()
    assert params.checkpoint_filepath == "checkpoint.npz"
    assert params.final_checkpoint_filepath == "final-checkpoint.npz"


def test_quantum_early_stop_leaves_propagation_incomplete(tmp_path, monkeypatch, caplog):
    """Third propagation raises after one periodic write; the flag stays false.

    Kick at t=0 is the first propagation and is not checkpointed. The second
    call (t=dt) writes checkpoint.npz. The third raises, the error is logged
    and swallowed, and finally still writes final-checkpoint.npz.
    """
    _patch_plots(monkeypatch)
    calls = {"n": 0}

    def fake_propagation(_prop_params, _molecule, _exc, _propagator):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("step failed")
        return np.zeros(3)

    monkeypatch.setattr("plasmol.drivers.quantum.propagation", fake_propagation)
    t_end = 1.5
    directory = tmp_path / "early"
    json_path = _write_input(directory, _cfg(t_end=t_end, checkpoint=True))
    monkeypatch.chdir(directory)
    params = PARAMS(
        Namespace(input=str(json_path), verbose=0, log=None, checkpoint=None)
    )
    _arm_checkpointing(params)
    caplog.set_level(logging.ERROR, logger="main")
    assert run_quantum(params) is False
    assert params.propagation_completed is False
    assert calls["n"] == 3
    assert "An error occurred during simulation" in caplog.text
    assert (directory / "checkpoint.npz").is_file()
    assert (directory / "final-checkpoint.npz").is_file()
    t_p, _, _, _ = _load_p(directory)
    # Reached time of the second successful step, not t_end.
    assert t_p[-1] == pytest.approx(1.0)
    assert t_p[-1] != pytest.approx(t_end)
    assert t_p.size == 3


def test_absorption_resume_uses_that_direction_checkpoint_time(tmp_path, monkeypatch):
    """Resume clock is checkpoint_time_y, not checkpoint_time / checkpoint_time_x.

    times are dt=0.5 through 2.0, the same step as _cfg. checkpoint_time_y=1.0
    is times[2], so the +1 index appends incident rows at 1.5 and 2.0 only.
    Samples with current_time <= 1.0 are skipped; the one propagation is at
    t=1.5 and its dipole is stamped at times[4] = 2.0. There is no dipole at 1.5.

    The files start as a restored checkpoint leaves them: the incident field
    already holds every sample (plus a block repeated by an earlier resume),
    and the dipole CSV has a row past the checkpointed state. Resume trims
    both, so every timestamp appears once.
    """
    _patch_plots(monkeypatch)
    directory = tmp_path / "abs_clock"
    directory.mkdir()
    monkeypatch.chdir(directory)

    decimals = 1
    times = np.round(np.arange(0.0, T_HALF + DT, DT), decimals=decimals)
    assert list(times) == pytest.approx([0.0, 0.5, 1.0, 1.5, 2.0])
    field = np.array([
        [1.0, 10.0, 20.0],
        [2.0, 11.0, 21.0],
        [3.0, 12.0, 22.0],
        [4.0, 13.0, 23.0],
        [5.0, 14.0, 24.0],
    ])
    sentinel = np.array([4.0, 5.0, 6.0])
    pre_e = [(0.0, 100.0, 0.0, 0.0), (0.5, 101.0, 0.0, 0.0), (1.0, 102.0, 0.0, 0.0),
             (1.5, 103.0, 0.0, 0.0), (2.0, 104.0, 0.0, 0.0),
             (0.5, 201.0, 0.0, 0.0), (1.0, 202.0, 0.0, 0.0),
             (1.5, 203.0, 0.0, 0.0), (2.0, 204.0, 0.0, 0.0)]
    pre_p = [(0.0, 1.0, 0.0, 0.0), (0.5, 2.0, 0.0, 0.0), (1.0, 3.0, 0.0, 0.0),
             (2.0, 9.0, 0.0, 0.0)]

    init_csv("field_e.csv", "Electric Field intensity in atomic units")
    init_csv("field_p.csv", "Molecule's Polarizability Field intensity in atomic units")
    for row in pre_e:
        update_csv("field_e.csv", *row)
    for row in pre_p:
        update_csv("field_p.csv", *row)

    seen = {"n": 0}

    def fake_molecule(_params):
        molecule = SimpleNamespace()
        seen["molecule"] = molecule
        return molecule

    def fake_propagation(prop_params, molecule, exc, _propagator):
        seen["n"] += 1
        seen["called_with"] = molecule
        seen["time"] = prop_params["current_time"]
        seen["exc"] = np.asarray(exc, dtype=float).copy()
        return sentinel.copy()

    monkeypatch.setattr("plasmol.drivers.quantum.MOLECULE", fake_molecule)
    monkeypatch.setattr("plasmol.drivers.quantum.propagation", fake_propagation)

    params = SimpleNamespace(
        resumed_from_checkpoint=True,
        has_absorption=True,
        has_checkpoint=False,
        has_core_hole=False,
        molecule_source_component="y",
        molecule_rotation=None,
        time_rounding_decimals=decimals,
        dt=DT,
        times=times,
        molecule_source_field=field,
        values_from_checkpoint={
            "checkpoint_time_y": 1.0,
            "checkpoint_time_x": 5.0,
            "checkpoint_time": 5.0,
            "checkpoint_time_z": 0.0,
        },
        molecule_propagator_params={},
        molecule_propagator=None,
        field_e_filepath="field_e.csv",
        field_p_filepath="field_p.csv",
        spectra_e_vs_p_filepath="output.png",
    )
    run_quantum(params)

    assert seen["n"] == 1
    assert seen["called_with"] is seen["molecule"]
    assert seen["time"] == pytest.approx(1.5)
    np.testing.assert_allclose(seen["exc"], field[3])

    t_e, x_e, y_e, z_e = read_field_csv("field_e.csv")
    t_e = np.asarray(t_e, dtype=float)
    np.testing.assert_allclose(t_e, [0.0, 0.5, 1.0, 1.5, 2.0])
    assert t_e.size == len(set(np.round(t_e, decimals=decimals)))
    np.testing.assert_allclose(
        np.column_stack([x_e, y_e, z_e])[:3],
        [[100.0, 0.0, 0.0], [101.0, 0.0, 0.0], [102.0, 0.0, 0.0]],
    )
    np.testing.assert_allclose(np.column_stack([x_e, y_e, z_e])[3:], field[3:])

    t_p, x_p, y_p, z_p = read_field_csv("field_p.csv")
    t_p = np.asarray(t_p, dtype=float)
    np.testing.assert_allclose(t_p, [0.0, 0.5, 1.0, 2.0])
    assert t_p.size == len(set(np.round(t_p, decimals=decimals)))
    np.testing.assert_allclose(
        np.column_stack([x_p, y_p, z_p])[:3],
        [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
    )
    np.testing.assert_allclose(np.column_stack([x_p, y_p, z_p])[3], sentinel)


def test_resume_at_t_end_completes_and_past_t_end_does_not(tmp_path, monkeypatch, caplog):
    """Equal to the saved checkpoint time finishes; a shorter t_end does not.

    The incident-field resume index is outside the step try. When no sample is
    >= checkpoint_time, next() raises StopIteration before the loop can swallow
    its "past the t_end" ValueError.
    """
    _patch_plots(monkeypatch)
    half_dir = tmp_path / "half"
    half_json = _write_input(half_dir, _cfg(t_end=T_HALF, checkpoint=True))
    _run_quantum(half_dir, half_json, monkeypatch)
    ckpt = half_dir / "final-checkpoint.npz"
    assert ckpt.is_file()
    checkpoint_time = _checkpoint_time(ckpt)
    assert checkpoint_time > 0
    assert checkpoint_time < T_HALF

    equal_dir = tmp_path / "equal"
    params, before = _prepare_resume(equal_dir, ckpt, checkpoint_time, monkeypatch)
    assert run_quantum(params) is True
    assert params.propagation_completed is True
    after_t, after_x, after_y, after_z = _load_p(equal_dir)
    before_t, before_x, before_y, before_z = before
    assert after_t[-1] == pytest.approx(before_t[-1])
    assert after_t.size == before_t.size
    np.testing.assert_allclose(after_t, before_t)
    np.testing.assert_allclose(after_x, before_x)
    np.testing.assert_allclose(after_y, before_y)
    np.testing.assert_allclose(after_z, before_z)

    short_dir = tmp_path / "short"
    short_end = checkpoint_time - DT
    params, before = _prepare_resume(short_dir, ckpt, short_end, monkeypatch)
    caplog.set_level(logging.ERROR, logger="main")
    with pytest.raises(StopIteration):
        run_quantum(params)
    assert getattr(params, "propagation_completed", False) is False
    assert "past the t_end" not in caplog.text
    after_t, after_x, after_y, after_z = _load_p(short_dir)
    before_t, before_x, before_y, before_z = before
    assert after_t[-1] == pytest.approx(before_t[-1])
    assert after_t.size == before_t.size
    np.testing.assert_allclose(after_t, before_t)
    np.testing.assert_allclose(after_x, before_x)
    np.testing.assert_allclose(after_y, before_y)
    np.testing.assert_allclose(after_z, before_z)
