"""Classical SIMULATION callbacks that must not start a Meep run."""
from types import SimpleNamespace

import numpy as np
import pytest

from plasmol.classical.simulation import SIMULATION
from plasmol.utils import constants
from plasmol.utils.csv import init_csv, read_field_csv


def _bare_simulation(**overrides):
    sim = SIMULATION.__new__(SIMULATION)
    sim.t_end_meep = 1.0
    sim.dt_meep = 0.1
    sim.decay_stop = False
    sim.has_images = False
    sim.has_molecule = False
    sim.record_field_only = False
    sim.has_core_hole = False
    sim.verbose = 0
    sim.molecule = object()
    sim.probe_points = None
    for key, value in overrides.items():
        setattr(sim, key, value)
    return sim


def _attach_meep(sim, events):
    def _run(*args, **kwargs):
        events.append(("meep", args, kwargs))

    sim.simulation = SimpleNamespace(run=_run)
    return sim


def _callback_funcs(recorded):
    funcs = []
    for _kind, wrapped in recorded:
        funcs.extend(wrapped)
    return funcs


def test_simulation_run_writes_t0_core_hole_before_meep(monkeypatch):
    """has_core_hole writes the t=0 occupations before Meep's simulation.run."""
    calls = []

    def fake_occupations(molecule, time):
        calls.append((molecule, time))

    monkeypatch.setattr(
        "plasmol.classical.simulation.update_mo_occupations",
        fake_occupations,
    )

    molecule = object()
    with_hole = _attach_meep(
        _bare_simulation(has_core_hole=True, molecule=molecule),
        calls,
    )
    with_hole.run()
    assert calls[0] == (molecule, 0.0)
    assert calls[1][0] == "meep"
    assert [c for c in calls if not (isinstance(c, tuple) and c and c[0] == "meep")] == [
        (molecule, 0.0)
    ]

    calls.clear()
    without_hole = _attach_meep(
        _bare_simulation(has_core_hole=False, molecule=molecule),
        calls,
    )
    without_hole.run()
    assert calls == [("meep", calls[0][1], calls[0][2])]
    assert all(c[0] == "meep" for c in calls)


def _propagation_ready(tmp_path, name, field, has_core_hole):
    sim = SIMULATION.__new__(SIMULATION)
    sim.dt_meep = 0.2
    sim.time_rounding_decimals = 6
    sim.xyz = ["z", "x", "y"]
    sim.map_direction_to_digit = {"x": 0, "y": 1, "z": 2}
    sim.plasmon_tolerance_field_e = 1e-3
    sim.has_core_hole = has_core_hole
    sim.plasmol_molecule_position = (0.0, 0.0, 0.0)
    sim.measured_dipole_response = {comp: {} for comp in sim.xyz}
    sim.molecule = object()
    sim.molecule_propagator = object()
    sim.molecule_propagator_params = {}
    sim.field_e_filepath = str(tmp_path / f"{name}_e.csv")
    sim.field_p_filepath = str(tmp_path / f"{name}_p.csv")
    init_csv(sim.field_e_filepath, "electric field")
    init_csv(sim.field_p_filepath, "polarization")
    sim._get_electric_field = lambda _meep, _loc: dict(field)
    return sim


def test_call_propagation_threshold_dipole_step_and_csv_time(tmp_path, monkeypatch):
    """Sub-threshold E skips propagation unless a core hole forces the step."""
    t_meep = 1.0
    dipole = np.array([0.11, -0.22, 0.33])
    field = {"x": 1.0e-4, "y": -2.0e-4, "z": 3.0e-4}
    calls = []

    def fake_propagation(params, molecule, exc, propagator):
        calls.append((params, molecule, list(exc), propagator))
        return dipole

    monkeypatch.setattr("plasmol.classical.simulation.propagation", fake_propagation)
    meep = SimpleNamespace(meep_time=lambda: t_meep)
    scale = constants.convertTimeMeep2Atomic
    decimals = 6
    current_time = round(t_meep * scale, decimals)
    timestamp = round((t_meep + 0.2) * scale, decimals)
    step = round(t_meep / 0.2)

    skipped = _propagation_ready(tmp_path, "skip", field, has_core_hole=False)
    skipped._call_propagation(meep)
    assert calls == []
    assert all(bucket == {} for bucket in skipped.measured_dipole_response.values())
    t_p, x_p, y_p, z_p = read_field_csv(skipped.field_p_filepath)
    t_e, x_e, y_e, z_e = read_field_csv(skipped.field_e_filepath)
    assert t_p == pytest.approx([timestamp])
    assert [x_p[0], y_p[0], z_p[0]] == pytest.approx([0.0, 0.0, 0.0])
    assert t_e == pytest.approx([timestamp])
    assert [x_e[0], y_e[0], z_e[0]] == pytest.approx([field["x"], field["y"], field["z"]])
    assert timestamp != current_time

    forced = _propagation_ready(tmp_path, "hole", field, has_core_hole=True)
    forced._call_propagation(meep)
    assert len(calls) == 1
    params, molecule, exc, propagator = calls[0]
    assert params is forced.molecule_propagator_params
    assert params["current_time"] == current_time
    assert molecule is forced.molecule
    assert propagator is forced.molecule_propagator
    assert exc == [field[comp] for comp in forced.xyz]
    assert set(forced.measured_dipole_response["x"]) == {step + 1, step + 2}
    assert set(forced.measured_dipole_response["y"]) == {step + 1, step + 2}
    assert set(forced.measured_dipole_response["z"]) == {step + 1, step + 2}
    for comp, digit in forced.map_direction_to_digit.items():
        assert forced.measured_dipole_response[comp][step + 1] == pytest.approx(dipole[digit])
        assert forced.measured_dipole_response[comp][step + 2] == pytest.approx(dipole[digit])
    t_p, x_p, y_p, z_p = read_field_csv(forced.field_p_filepath)
    t_e, x_e, y_e, z_e = read_field_csv(forced.field_e_filepath)
    assert t_p == pytest.approx([timestamp])
    assert t_e == pytest.approx([timestamp])
    assert [x_p[0], y_p[0], z_p[0]] == pytest.approx(list(dipole))
    assert [x_e[0], y_e[0], z_e[0]] == pytest.approx([field["x"], field["y"], field["z"]])


def test_record_field_only_does_not_call_the_molecule(tmp_path, monkeypatch):
    """record_field_only logs E and never asks the molecule to propagate."""
    calls = []
    monkeypatch.setattr(
        "plasmol.classical.simulation.propagation",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    recorded = []

    def at_every(dt, *funcs):
        recorded.append(("every", funcs))
        return ("every", funcs)

    def at_beginning(*funcs):
        recorded.append(("begin", funcs))
        return ("begin", funcs)

    monkeypatch.setattr("plasmol.classical.simulation.mp.at_every", at_every)
    monkeypatch.setattr("plasmol.classical.simulation.mp.at_beginning", at_beginning)

    t_meep = 1.0
    decimals = 6
    field = {"x": 0.25, "y": -0.5, "z": 0.75}
    sim = _bare_simulation(
        dt_meep=0.2,
        time_rounding_decimals=decimals,
        record_field_only=True,
        has_molecule=False,
        plasmol_molecule_position=(0.0, 0.0, 0.0),
        field_e_filepath=str(tmp_path / "field_e.csv"),
        field_p_filepath=str(tmp_path / "field_p.csv"),
    )
    sim._get_electric_field = lambda _meep, _loc: dict(field)
    init_csv(sim.field_e_filepath, "electric field")
    sim._record_field_only(SimpleNamespace(meep_time=lambda: t_meep))

    assert calls == []
    assert not (tmp_path / "field_p.csv").exists()
    timestamp = round((t_meep + sim.dt_meep) * constants.convertTimeMeep2Atomic, decimals)
    t_e, x_e, y_e, z_e = read_field_csv(sim.field_e_filepath)
    assert t_e == pytest.approx([timestamp])
    assert [x_e[0], y_e[0], z_e[0]] == pytest.approx([field["x"], field["y"], field["z"]])

    events = []
    present = _attach_meep(
        _bare_simulation(
            dt_meep=0.2,
            record_field_only=True,
            has_molecule=False,
            plasmol_molecule_position=(0.0, 0.0, 0.0),
        ),
        events,
    )
    recorded.clear()
    present.run()
    funcs = _callback_funcs(recorded)
    assert present._record_field_only in funcs
    assert present._call_propagation not in funcs
    assert events and events[0][0] == "meep"

    recorded.clear()
    events.clear()
    molecule_run = _attach_meep(
        _bare_simulation(has_molecule=True, record_field_only=True),
        events,
    )
    molecule_run.run()
    funcs = _callback_funcs(recorded)
    assert molecule_run._record_field_only not in funcs
    assert molecule_run._call_propagation in funcs

    recorded.clear()
    events.clear()
    idle = _attach_meep(
        _bare_simulation(has_molecule=False, record_field_only=False),
        events,
    )
    idle.run()
    funcs = _callback_funcs(recorded)
    assert idle._record_field_only not in funcs
    assert idle._call_propagation not in funcs

    missing = _attach_meep(
        _bare_simulation(record_field_only=True, has_molecule=False, plasmol_molecule_position=None),
        events,
    )
    with pytest.raises(ValueError, match="record_field_only requires plasmol_molecule_position"):
        missing.run()
