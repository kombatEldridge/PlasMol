# tests/test_params.py
import copy
import json
import math
import pytest
import numpy as np
from argparse import Namespace
from plasmol.utils import constants
from plasmol.utils.params import PARAMS
from plasmol.quantum.sources import QUANTUMSOURCE

def test_minimal_json_parses_cleanly(minimal_params):
    """Basic sanity check on our minimal test JSON."""
    p = minimal_params
    assert p.dt == 0.5
    assert p.t_end == 5.0
    assert p.has_molecule is True
    assert p.has_plasmon is False
    assert p.has_molecule_source is True
    assert p.molecule_propagator_str == "rk4"
    assert p.molecule_source_type == "kick"
    assert p.molecule_source_component == "z"
    print("Minimal JSON parsed successfully!")


def test_minimal_params_has_required_attributes(minimal_params):
    """Make sure the most important objects were created."""
    p = minimal_params
    assert hasattr(p, "times")
    assert hasattr(p, "molecule_source_field")
    assert len(p.times) > 0
    assert p.molecule_source_field.shape == (len(p.times), 3)


def test_molecule_only_dt_is_not_conformed_to_meep(minimal_params):
    assert minimal_params.has_plasmon is False
    assert minimal_params.dt == 0.5


def test_plasmon_dt_is_conformed_to_meep_timestep(tmp_path):
    cfg = copy.deepcopy(BASE_CONFIG)
    cfg.pop("molecule", None)
    cfg["settings"]["dt"] = 0.1
    cfg["settings"]["t_end"] = 5000.0
    cfg["plasmon"].pop("molecule", None)
    cfg["plasmon"]["source"] = {
        "type": "gaussian",
        "center": [0, 0, 0],
        "size": [0.2, 0, 0],
        "component": "z",
        "additional_parameters": {"wavelength": 0.5},
    }
    params = PARAMS(make_bad_config(tmp_path, cfg, "plasmon_dt_conform.json"))

    courant = params.plasmon_courant
    expected_dt_meep = courant / params.plasmon_resolution
    expected_dt = expected_dt_meep * constants.convertTimeMeep2Atomic

    assert params.plasmon_resolution == 689
    assert math.isclose(params.dt_meep, expected_dt_meep)
    assert math.isclose(params.dt, expected_dt)
    assert math.isclose(params.dt_meep, courant / params.plasmon_resolution)
    assert round(params.t_end / params.dt) == 50000
    assert math.isclose(params.t_end, 50000 * params.dt)


def test_plasmon_only_parses_cleanly(plasmon_only_args):
    """Test that PARAMS correctly handles a plasmon-only simulation (no molecule)."""
    p = PARAMS(plasmon_only_args)
    assert p.has_plasmon is True
    assert p.has_molecule is False
    assert p.has_plasmon_source is True
    assert p.plasmon_cell_length == 0.2
    assert p.plasmon_pml_thickness == 0.02
    assert p.plasmon_surrounding_material_index == 1.0
    assert p.plasmon_source_type == "gaussian"
    assert hasattr(p, "plasmon_source_object")
    assert p.cell_volume is not None
    assert p.plasmon_symmetries is not None
    print("Plasmon-only config parsed and validated successfully!")


def test_geometry_xyz_path_relative_to_input_json(tmp_path):
    xyz_path = tmp_path / "Na.xyz"
    xyz_path.write_text("Na\n1\nNa 0.0 0.0 0.0\n")
    json_path = tmp_path / "tune.json"
    json_path.write_text(json.dumps({
        "settings": {"dt": 0.05, "t_end": 1.0, "driver": "tune"},
        "molecule": {
            "geometry": "Na.xyz",
            "geometry_units": "bohr",
            "charge": 0,
            "spin": 1,
            "basis": "sto3g",
            "xc": "pbe0",
        },
    }))

    params = PARAMS(Namespace(input=str(json_path), verbose=0, log=None, checkpoint=None))

    assert params.geometry_xyz_filepath == xyz_path.resolve()
    assert params.molecule_atoms == ["Na"]


def test_geometry_construction_angstrom_conversion(tmp_path):
    """Test _construct_geometry: Angstrom → Bohr conversion + correct coords string format."""
    json_content = {
        "settings": {"dt": 0.5, "t_end": 5.0},
        "molecule": {
            "geometry": [
                {"atom": "O", "coord": [0.0, 0.0, 0.0]},
                {"atom": "H", "coord": [0.0, 0.0, 1.0]}
            ],
            "geometry_units": "angstrom",
            "charge": 0,
            "spin": 0,
            "basis": "sto3g",
            "xc": "pbe",
            "source": {"type": "kick", "intensity": 0.001, "peak_time": 0.0, "width_steps": 1, "component": "z"},
            "files": {"field_e_filepath": "e.csv", "field_p_filepath": "p.csv", "spectra_e_vs_p_filepath": "spec.png"}
        }
    }
    json_path = tmp_path / "geo_angstrom.json"
    with open(json_path, "w") as f:
        json.dump(json_content, f)

    args = Namespace(input=str(json_path), verbose=0, log=None, checkpoint=None)
    params = PARAMS(args)

    assert params.molecule_atoms == ["O", "H"]
    assert params.molecule_geometry_units == "bohr"
    assert "1.889" in params.molecule_coords
    assert "O 0.0 0.0 0.0; H" in params.molecule_coords
    print("Geometry conversion (Angstrom → Bohr) successful")


def test_QUANTUMSOURCE_pulse_and_kick():
    """Test QUANTUMSOURCE for both 'pulse' and 'kick'."""
    times = np.linspace(0, 40, 401)
    # Pulse
    params_pulse = Namespace(
        times=times, dt=0.1, molecule_source_type="pulse",
        has_molecule_source=True,
        molecule_source_intensity=0.01, molecule_source_peak_time=10.0,
        molecule_source_width_steps=50, molecule_source_component="z",
        molecule_source_additional_parameters={"wavelength": 0.8}
    )
    ef = QUANTUMSOURCE(params_pulse)
    assert ef.field.shape == (len(times), 3)
    assert np.max(np.abs(ef.field[:, 2])) > 0.005

    # Kick
    params_kick = Namespace(
        times=times, dt=0.1, molecule_source_type="kick",
        has_molecule_source=True,
        molecule_source_intensity=0.05, molecule_source_peak_time=5.0,
        molecule_source_width_steps=1, molecule_source_component="x"
    )
    ef = QUANTUMSOURCE(params_kick)
    assert abs(ef.field[np.argmin(np.abs(times - 5.0)), 0] - 0.05) < 1e-10
    print("QUANTUMSOURCE pulse/kick generation correct")


# ====================== TESTS FOR EVERY PROTECTION IN _attribute_checks() ======================

BASE_CONFIG = {
    "settings": {
        "dt": 0.5,
        "t_end": 5.0
    },
    "molecule": {
        "geometry": [{"atom": "H", "coord": [0, 0, 0]}],
        "geometry_units": "bohr",
        "charge": 0,
        "spin": 0,
        "basis": "sto3g",
        "xc": "pbe",
        "source": {
            "type": "kick",
            "intensity": 0.001,
            "peak_time": 0,
            "width_steps": 1,
            "component": "z"
        },
    },
    "plasmon": {
        "simulation": {
            "cell_length": 0.2,
            "pml_thickness": 0.02,
            "surrounding_material_index": 1.0
        },
        "molecule": {
            "position": [0, 0, 0],
            "tolerance_field_e": 1e-12,
        },
    },
    "files": {
        "field_e_filepath": "e.csv",
        "field_p_filepath": "p.csv",
        "spectra_e_vs_p_filepath": "spec.png"
    },
}

def make_bad_config(tmp_path, config_dict, filename="bad_config.json"):
    """Helper: write the (possibly modified) config and return ready-to-use args."""
    json_path = tmp_path / filename
    with open(json_path, "w") as f:
        json.dump(config_dict, f, indent=2)
    return Namespace(input=str(json_path), verbose=0, log=None, checkpoint=None)


def _test_validation_error(tmp_path, modify_func, exc_type, match, filename=None):
    """One helper = zero duplication. 
    modify_func receives the full config dict and mutates it in place."""
    bad = copy.deepcopy(BASE_CONFIG)
    modify_func(bad)
    json_name = filename or "bad_config.json"
    args = make_bad_config(tmp_path, bad, json_name)
    with pytest.raises(exc_type, match=match):
        PARAMS(args)


def test_missing_dt_raises(tmp_path):
    _test_validation_error(tmp_path, lambda c: c["settings"].pop("dt"), ValueError, "Missing required parameter: 'dt'")


def test_missing_t_end_raises(tmp_path):
    _test_validation_error(tmp_path, lambda c: c["settings"].pop("t_end"), ValueError, "Missing required parameter: 't_end'")


def test_negative_dt_raises(tmp_path):
    _test_validation_error(tmp_path, lambda c: c["settings"].update({"dt": -0.1}), RuntimeError, "'dt' must be a positive value")


def test_negative_t_end_raises(tmp_path):
    _test_validation_error(tmp_path, lambda c: c["settings"].update({"t_end": -5.0}), RuntimeError, "'t_end' must be a positive value")


def test_dt_greater_than_t_end_raises(tmp_path):
    _test_validation_error(tmp_path, lambda c: c["settings"].update({"dt": 10.0}), RuntimeError, "'dt' cannot be larger than 't_end'")


def test_t_end_not_multiple_of_dt_raises(tmp_path):
    def _mod(c):
        c.pop("plasmon", None)
        c["settings"].update({"dt": 0.3})
    _test_validation_error(tmp_path, _mod, RuntimeError, "'t_end' must be a multiple of 'dt'")


def test_plasmon_tolerance_non_positive(tmp_path):
    def _mod(c):
        c["plasmon"]["molecule"]["tolerance_field_e"] = -1e-12
    _test_validation_error(tmp_path, _mod, ValueError, "plasmon_tolerance_field_e' must be a positive value")


def test_plasmon_cell_length_non_positive(tmp_path):
    _test_validation_error(tmp_path, lambda c: c["plasmon"]["simulation"].update({"cell_length": -0.2}), ValueError, "cell_length' must be a positive value")


def test_plasmon_pml_thickness_non_positive(tmp_path):
    _test_validation_error(tmp_path, lambda c: c["plasmon"]["simulation"].update({"pml_thickness": -0.02}), ValueError, "pml_thickness' must be a positive value")


def test_plasmon_surrounding_index_below_1(tmp_path):
    _test_validation_error(tmp_path, lambda c: c["plasmon"]["simulation"].update({"surrounding_material_index": 0.9}), ValueError, "surrounding_material_index' must be >= 1.0")


def test_plasmon_symmetries_odd_length(tmp_path):
    _test_validation_error(tmp_path, lambda c: c["plasmon"]["simulation"].update({"symmetries": ["Y", 1, "Z"]}), ValueError, "Invalid plasmon symmetry")


def test_plasmon_source_missing_required_fields(tmp_path):
    _test_validation_error(tmp_path, lambda c: c["plasmon"].update({"source": {"type": "gaussian"}}), ValueError, "Source requires")


def test_molecule_missing_required_fields(tmp_path):
    # special case — completely different base config
    bad = {"settings": {"dt": 0.5, "t_end": 5.0}, "molecule": {"geometry": [{"atom": "H", "coord": [0, 0, 0]}]}}
    args = make_bad_config(tmp_path, bad, "missing_mol_fields.json")
    with pytest.raises(ValueError, match="Molecule requires"):
        PARAMS(args)


def test_invalid_molecule_propagator(tmp_path):
    _test_validation_error(tmp_path, lambda c: c["molecule"].update({"propagator": {"type": "invalid"}}), ValueError, "Unsupported propagator")


def test_invalid_molecule_geometry_units(tmp_path):
    _test_validation_error(tmp_path, lambda c: c["molecule"].update({"geometry_units": "invalid"}), ValueError, "Invalid 'molecule_geometry_units'")


def _absorption_plasmon_config():
    return {
        "settings": {
            "dt": 0.05,
            "t_end": 2.0,
            "driver": {
                "name": "absorption",
                "polarization": "parallel",
                "spectrum_filepath": "spectrum.png",
            },
        },
        "plasmon": {
            "simulation": {"cell_length": 0.2, "pml_thickness": 0.05},
            "source": {
                "type": "gaussian",
                "center": [-0.04, 0, 0],
                "size": [0, 0.2, 0.2],
                "component": "z",
                "additional_parameters": {"frequency": 2.29, "fwidth": 2.08},
            },
            "nanoparticle": {"material": "Au_JC_visible", "radius": 0.025},
            "molecule": {"position": [0.02645, 0, 0]},
        },
        "molecule": {
            "geometry": [{"atom": "Na", "coord": [0.0, 0.0, 0.0]}],
            "geometry_units": "bohr",
            "basis": "sto3g",
            "xc": "pbe0",
        },
        "files": {"spectra_e_vs_p_filepath": "spectrum.png"},
    }


def test_absorption_with_plasmon(tmp_path):
    cfg = _absorption_plasmon_config()
    cfg["settings"]["driver"]["gamma"] = 0.01
    json_path = tmp_path / "absorption_plasmon.json"
    json_path.write_text(json.dumps(cfg))
    params = PARAMS(Namespace(input=str(json_path), verbose=0, log=None, checkpoint=None))
    assert params.driver_str == "absorption"
    assert params.has_plasmon is True
    assert params.has_absorption is True
    assert params.absorption_gamma == 0.01
    assert params.absorption_spectrum_filepath == "spectrum.png"
    assert params.absorption_polarization == "parallel"


def test_absorption_single_polarization_parses(tmp_path):
    cfg = _absorption_plasmon_config()
    cfg["settings"]["driver"] = {
        "name": "absorption",
        "polarization": "single",
        "spectrum_filepath": "spectrum_single.png",
    }
    json_path = tmp_path / "absorption_single.json"
    json_path.write_text(json.dumps(cfg))
    params = PARAMS(Namespace(input=str(json_path), verbose=0, log=None, checkpoint=None))
    assert params.absorption_polarization == "single"
    assert params.plasmon_source_component == "z"


def test_absorption_single_keeps_off_axis_geometry(tmp_path):
    cfg = _absorption_plasmon_config()
    cfg["plasmon"]["molecule"]["position"] = [0.04, 0.03, 0.0]
    cfg["settings"]["driver"] = {
        "name": "absorption",
        "polarization": "single",
        "spectrum_filepath": "spectrum_single.png",
    }
    json_path = tmp_path / "absorption_single_offaxis.json"
    json_path.write_text(json.dumps(cfg))
    params = PARAMS(Namespace(input=str(json_path), verbose=0, log=None, checkpoint=None))
    assert params.absorption_polarization == "single"
    assert params.plasmon_source_component == "z"


def test_absorption_single_requires_source_component(tmp_path):
    cfg = _absorption_plasmon_config()
    del cfg["plasmon"]["source"]["component"]
    cfg["settings"]["driver"] = {
        "name": "absorption",
        "polarization": "single",
        "spectrum_filepath": "spectrum_single.png",
    }
    json_path = tmp_path / "absorption_single_no_comp.json"
    json_path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="component"):
        PARAMS(Namespace(input=str(json_path), verbose=0, log=None, checkpoint=None))


def test_absorption_parallel_polarization_parses(tmp_path):
    cfg = _absorption_plasmon_config()
    cfg["settings"]["driver"]["gamma"] = 0.01
    cfg["settings"]["driver"]["spectrum_filepath"] = "spectrum_par.png"
    json_path = tmp_path / "absorption_par.json"
    json_path.write_text(json.dumps(cfg))
    params = PARAMS(Namespace(input=str(json_path), verbose=0, log=None, checkpoint=None))
    assert params.absorption_polarization == "parallel"
    assert params.has_absorption is True


def test_absorption_perpendicular_polarization_parses(tmp_path):
    cfg = _absorption_plasmon_config()
    cfg["settings"]["driver"].update({
        "gamma": 0.01,
        "spectrum_filepath": "spectrum_perp.png",
        "polarization": "perpendicular",
        "perp_component": "z",
    })
    json_path = tmp_path / "absorption_perp.json"
    json_path.write_text(json.dumps(cfg))
    params = PARAMS(Namespace(input=str(json_path), verbose=0, log=None, checkpoint=None))
    assert params.absorption_polarization == "perpendicular"
    assert params.absorption_perp_component == "z"


def test_absorption_parallel_requires_plasmon(tmp_path):
    cfg = {
        "settings": {"dt": 0.05, "t_end": 2.0, "driver": "absorption"},
        "molecule": {
            "geometry": [{"atom": "H", "coord": [0.0, 0.0, 0.0]}],
            "geometry_units": "bohr",
            "basis": "sto3g",
            "xc": "pbe0",
            "source": {"type": "kick", "intensity": 1e-4, "peak_time": 0.05, "width_steps": 1, "component": "z"},
        },
        "files": {"spectra_e_vs_p_filepath": "spectrum.png"},
        "additional_parameters": {
            "absorption": {
                "spectrum_filepath": "spectrum.png",
                "polarization": "parallel",
            }
        },
    }
    json_path = tmp_path / "absorption_par_no_plasmon.json"
    json_path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="requires a plasmon section"):
        PARAMS(Namespace(input=str(json_path), verbose=0, log=None, checkpoint=None))


def test_absorption_observables_default_cross_section(tmp_path):
    cfg = _absorption_plasmon_config()
    json_path = tmp_path / "abs_obs_default.json"
    json_path.write_text(json.dumps(cfg))
    params = PARAMS(Namespace(input=str(json_path), verbose=0, log=None, checkpoint=None))
    assert params.absorption_observables == ["cross_section"]


def test_absorption_observables_list_parses(tmp_path):
    cfg = _absorption_plasmon_config()
    cfg["settings"]["driver"]["observables"] = ["cross_section", "dissipative_power", "A_raw"]
    json_path = tmp_path / "abs_obs_all.json"
    json_path.write_text(json.dumps(cfg))
    params = PARAMS(Namespace(input=str(json_path), verbose=0, log=None, checkpoint=None))
    assert params.absorption_observables == ["cross_section", "dissipative_power", "A_raw"]


def test_absorption_observables_rejects_unknown(tmp_path):
    cfg = _absorption_plasmon_config()
    cfg["settings"]["driver"]["observables"] = ["extinction"]
    json_path = tmp_path / "abs_obs_bad.json"
    json_path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="Unknown absorption observable"):
        PARAMS(Namespace(input=str(json_path), verbose=0, log=None, checkpoint=None))


def test_absorption_kick_source_defaults_when_only_type_given(tmp_path):
    """Absorption allows molecule.source as just {\"type\": \"kick\"}; other fields default."""
    cfg = {
        "settings": {"dt": 0.05, "t_end": 2.0, "driver": "absorption"},
        "molecule": {
            "geometry": [{"atom": "H", "coord": [0.0, 0.0, 0.0]}],
            "geometry_units": "bohr",
            "basis": "sto3g",
            "xc": "pbe0",
            "source": {"type": "kick"},
        },
        "files": {"spectra_e_vs_p_filepath": "spectrum.png"},
        "additional_parameters": {
            "absorption": {"spectrum_filepath": "spectrum.png"},
        },
    }
    json_path = tmp_path / "absorption_kick_defaults.json"
    json_path.write_text(json.dumps(cfg))
    params = PARAMS(Namespace(input=str(json_path), verbose=0, log=None, checkpoint=None))
    assert params.molecule_source_type == "kick"
    assert params.molecule_source_intensity == 0.001
    assert params.molecule_source_peak_time == 0.0
    assert params.molecule_source_width_steps == 1
    assert params.molecule_source_component == "z"


def test_non_absorption_kick_still_requires_intensity(tmp_path):
    """Without the absorption driver, minimal {\"type\": \"kick\"} is still invalid."""
    cfg = {
        "settings": {"dt": 0.5, "t_end": 5.0},
        "molecule": {
            "geometry": [{"atom": "H", "coord": [0.0, 0.0, 0.0]}],
            "geometry_units": "bohr",
            "basis": "sto3g",
            "xc": "pbe",
            "source": {"type": "kick"},
        },
    }
    json_path = tmp_path / "non_absorption_minimal_kick.json"
    json_path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="Molecule source requires 'intensity'"):
        PARAMS(Namespace(input=str(json_path), verbose=0, log=None, checkpoint=None))


def test_absorption_parallel_omits_source_component(tmp_path):
    """Hybrid absorption chooses E from the NP–mol axis; JSON component is optional."""
    cfg = _absorption_plasmon_config()
    cfg["settings"]["driver"] = {
        "name": "absorption",
        "polarization": "parallel",
        "spectrum_filepath": "spectrum_par.png",
    }
    del cfg["plasmon"]["source"]["component"]
    json_path = tmp_path / "abs_par_no_comp.json"
    json_path.write_text(json.dumps(cfg))
    params = PARAMS(Namespace(input=str(json_path), verbose=0, log=None, checkpoint=None))
    assert params.absorption_polarization == "parallel"
    assert not hasattr(params, "plasmon_source_component")
    assert not hasattr(params, "plasmon_source_object")


def test_absorption_full_rejected_with_nanoparticle(tmp_path):
    cfg = _absorption_plasmon_config()
    cfg["settings"]["driver"]["polarization"] = "full"
    json_path = tmp_path / "abs_full_np.json"
    json_path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="not allowed with a nanoparticle"):
        PARAMS(Namespace(input=str(json_path), verbose=0, log=None, checkpoint=None))


def test_absorption_driver_with_plasmon_parses(tmp_path):
    """driver: absorption without an absorption{} block still selects the driver; spectrum path falls back to files."""
    cfg = _absorption_plasmon_config()
    cfg["settings"]["driver"]["spectrum_filepath"] = "spectrum.png"
    json_path = tmp_path / "absorption_plasmon.json"
    json_path.write_text(json.dumps(cfg))
    params = PARAMS(Namespace(input=str(json_path), verbose=0, log=None, checkpoint=None))
    assert params.driver_str == "absorption"
    assert params.has_plasmon is True
    assert params.has_absorption is True
    assert params.absorption_gamma == 0
    assert params.absorption_spectrum_filepath == "spectrum.png"


def test_checkpoint_disabled_for_absorption_plasmon_run(tmp_path):
    cfg = _absorption_plasmon_config()
    cfg["files"]["checkpoint"] = {"filepath": "ck.npz", "frequency_steps": 10}
    json_path = tmp_path / "absorption_plasmon_ckpt.json"
    json_path.write_text(json.dumps(cfg))
    params = PARAMS(Namespace(input=str(json_path), verbose=0, log=None, checkpoint=None))
    assert params.driver_str == "absorption"
    assert params.has_plasmon is True
    assert getattr(params, "has_checkpoint", False) is False
    assert not hasattr(params, "checkpoint_filepath")


def test_absorption_missing_spectrum_filepath(tmp_path):
    def _mod(c):
        c.pop("plasmon", None)
        c["files"] = {"field_e_filepath": "e.csv", "field_p_filepath": "p.csv"}
        c.setdefault("additional_parameters", {}).update({"absorption": {}})
    _test_validation_error(tmp_path, _mod, ValueError, "absorption driver requires 'spectrum_filepath'")


def test_checkpoint_missing_filepath(tmp_path):
    def _mod(c):
        c.pop("plasmon", None)
        c.setdefault("files", {})["checkpoint"] = {"frequency_steps": 100}
    _test_validation_error(tmp_path, _mod, ValueError, "Checkpointing requires 'filepath'")


def test_field_filepath_not_string(tmp_path):
    def _mod(c):
        c.pop("plasmon", None)
        c.setdefault("files", {})["field_e_filepath"] = ""
    _test_validation_error(tmp_path, _mod, ValueError, "Filepath for 'field_e_filepath' must be a non-empty string")


def test_plasmon_molecule_position_one_pixel_from_surface_passes(tmp_path):
    cfg = copy.deepcopy(BASE_CONFIG)
    # Hybrid run: field comes from Meep, not a molecular source.
    cfg["molecule"].pop("source", None)
    cfg["settings"]["dt"] = 0.1
    cfg["settings"]["t_end"] = 5000.0
    cfg["plasmon"]["molecule"] = {
        "position": [0.026451, 0.0, 0.0],
        "tolerance_field_e": 1e-12,
    }
    cfg["plasmon"]["nanoparticle"] = {
        "material": "Au_JC_visible",
        "radius": 0.025,
        "center": [0.0, 0.0, 0.0],
    }
    cfg["plasmon"]["source"] = {
        "type": "gaussian",
        "center": [0, 0, 0],
        "size": [0.2, 0, 0],
        "component": "z",
        "additional_parameters": {"wavelength": 0.5},
    }
    params = PARAMS(make_bad_config(tmp_path, cfg, "molecule_one_pixel.json"))
    assert params.plasmon_resolution == 689


def test_plasmon_molecule_position_wrong_length(tmp_path):
    def _mod(c):
        c["plasmon"]["molecule"]["position"] = [0, 0]
    _test_validation_error(tmp_path, _mod, ValueError, "Molecule position must be an array of three numbers")


def test_plasmon_molecule_position_non_numeric(tmp_path):
    def _mod(c):
        c["plasmon"]["molecule"]["position"] = [0, 0, "nan"]
    _test_validation_error(tmp_path, _mod, ValueError, "Invalid molecule position")


def test_plasmon_molecule_position_without_molecule(tmp_path):
    _test_validation_error(tmp_path, lambda c: c.pop("molecule", None), ValueError, "Molecule position properly specified .* but without 'molecule' section")


def test_plasmon_symmetries_invalid_axis(tmp_path):
    _test_validation_error(tmp_path, lambda c: c["plasmon"]["simulation"].update({"symmetries": ["Q", 1, "Z", -1]}), ValueError, "Invalid plasmon symmetry")


def test_plasmon_symmetries_invalid_phase(tmp_path):
    _test_validation_error(tmp_path, lambda c: c["plasmon"]["simulation"].update({"symmetries": ["Y", 2, "Z", -1]}), ValueError, "Invalid plasmon symmetry")


def _plasmon_symmetry_base():
    return {
        "settings": {"dt": 0.5, "t_end": 10.0},
        "plasmon": {
            "simulation": {
                "cell_length": 0.2,
                "pml_thickness": 0.02,
                "surrounding_material_index": 1.0,
                "symmetries": ["Y", 1, "Z", -1],
            },
            "source": {
                "type": "gaussian",
                "center": [0, 0, 0],
                "size": [0.2, 0, 0],
                "component": "z",
                "amplitude": 1.0,
                "is_integrated": True,
                "additional_parameters": {"wavelength": 0.5},
            },
        },
    }


def test_plasmon_symmetry_wrong_component_phase(tmp_path):
    bad = _plasmon_symmetry_base()
    bad["plasmon"]["simulation"]["symmetries"] = ["Z", 1]
    args = make_bad_config(tmp_path, bad, "bad_sym_phase.json")
    with pytest.raises(ValueError, match="requires phase=-1"):
        PARAMS(args)


def test_plasmon_symmetry_source_off_plane(tmp_path):
    bad = _plasmon_symmetry_base()
    bad["plasmon"]["source"]["center"] = [0, 0.01, 0]
    args = make_bad_config(tmp_path, bad, "bad_sym_source.json")
    with pytest.raises(ValueError, match="incompatible with plasmon source"):
        PARAMS(args)


def test_plasmon_symmetry_nanoparticle_off_plane(tmp_path):
    bad = _plasmon_symmetry_base()
    # X phase must match source component z (phase +1); offset NP off the X=0 plane.
    bad["plasmon"]["simulation"]["symmetries"] = ["X", 1]
    bad["plasmon"]["nanoparticle"] = {
        "material": "Au_JC_visible",
        "radius": 0.03,
        "center": [0.01, 0, 0],
    }
    args = make_bad_config(tmp_path, bad, "bad_sym_np.json")
    with pytest.raises(ValueError, match="incompatible with nanoparticle"):
        PARAMS(args)


def test_plasmon_symmetry_duplicate_axis(tmp_path):
    bad = _plasmon_symmetry_base()
    bad["plasmon"]["simulation"]["symmetries"] = ["Y", 1, "Y", -1]
    args = make_bad_config(tmp_path, bad, "bad_sym_dup.json")
    with pytest.raises(ValueError, match="duplicate axis"):
        PARAMS(args)


def test_plasmon_symmetry_suggestion_when_omitted(tmp_path, caplog):
    cfg = _plasmon_symmetry_base()
    cfg["plasmon"]["simulation"].pop("symmetries")
    json_path = tmp_path / "suggest_sym.json"
    json_path.write_text(json.dumps(cfg))
    import logging
    with caplog.at_level(logging.WARNING):
        PARAMS(Namespace(input=str(json_path), verbose=0, log=None, checkpoint=None))
    assert "compatible mirror symmetries detected" in caplog.text
    assert '"Y", 1, "Z", -1' in caplog.text


def test_plasmon_symmetry_warns_missing_plane(tmp_path, caplog):
    cfg = _plasmon_symmetry_base()
    cfg["plasmon"]["simulation"]["symmetries"] = ["Y", 1]
    json_path = tmp_path / "partial_sym.json"
    json_path.write_text(json.dumps(cfg))
    import logging
    with caplog.at_level(logging.WARNING):
        PARAMS(Namespace(input=str(json_path), verbose=0, log=None, checkpoint=None))
    assert "Detected compatible Z mirror symmetry" in caplog.text
    assert "Recommended complete symmetries list" in caplog.text
    assert '"Y", 1, "Z", -1' in caplog.text


def _plasmon_backprop_symmetry_base():
    cfg = _plasmon_symmetry_base()
    cfg["molecule"] = {
        "geometry": [{"atom": "Na", "coord": [0.0, 0.0, 0.0]}],
        "geometry_units": "bohr",
        "charge": 0,
        "spin": 0,
        "basis": "sto3g",
        "xc": "pbe",
        "propagator": {"type": "rk4"},
    }
    cfg["plasmon"]["molecule"] = {
        "position": [0, 0, 0],
        "tolerance_field_e": 1e-12,
        "back_propagation": True,
    }
    return cfg


def test_backpropagation_with_symmetries_raises(tmp_path):
    bad = _plasmon_backprop_symmetry_base()
    args = make_bad_config(tmp_path, bad, "backprop_sym.json")
    with pytest.raises(ValueError, match="Mirror symmetries cannot be used with back_propagation"):
        PARAMS(args)


def test_backpropagation_sym_override_warns(tmp_path, caplog):
    cfg = _plasmon_backprop_symmetry_base()
    cfg["plasmon"]["molecule"]["back_propagation_sym_override"] = True
    json_path = tmp_path / "backprop_sym_override.json"
    json_path.write_text(json.dumps(cfg))
    import logging
    with caplog.at_level(logging.WARNING):
        PARAMS(Namespace(input=str(json_path), verbose=0, log=None, checkpoint=None))
    assert "Back-propagation is enabled with mirror symmetries" in caplog.text


def test_backpropagation_off_axis_symmetries_raises_even_with_override(tmp_path):
    bad = _plasmon_backprop_symmetry_base()
    bad["plasmon"]["molecule"]["position"] = [0.01, 0.02, 0.0]
    bad["plasmon"]["molecule"]["back_propagation_sym_override"] = True
    args = make_bad_config(tmp_path, bad, "backprop_off_axis.json")
    with pytest.raises(ValueError, match="not on a coordinate axis"):
        PARAMS(args)


def test_plasmon_source_invalid_center(tmp_path):
    _test_validation_error(tmp_path,
        lambda c: c["plasmon"].update({"source": {"type": "gaussian", "center": [0, 0, "nan"], "size": [1, 1, 0], "component": "z", "additional_parameters": {"wavelength": 0.5}}}),
        ValueError, "Invalid plasmon source center")


def test_molecule_and_plasmon_source_conflict(tmp_path):
    _test_validation_error(tmp_path,
        lambda c: c["plasmon"].update({"source": {"type": "continuous", "center": [-0.04, 0, 0], "size": [0, 0.1, 0.1], "component": "z", "additional_parameters": {"wavelength": 0.5}}}),
        ValueError, "Source found in both plasmon and molecule sections")


def test_molecule_source_missing_intensity(tmp_path):
    def _mod(c):
        c.pop("plasmon", None)
        c["molecule"].update({"source": {"type": "kick", "peak_time": 0, "width_steps": 1, "component": "z"}})
    _test_validation_error(tmp_path, _mod, ValueError, "Molecule source requires 'intensity'")


def test_molecule_source_negative_peak_time(tmp_path):
    def _mod(c):
        c.pop("plasmon", None)
        c["molecule"]["source"].update({"peak_time": -1})
    _test_validation_error(tmp_path, _mod, ValueError, "peak_time must be a positive value")


def test_molecule_source_invalid_type(tmp_path):
    def _mod(c):
        c.pop("plasmon", None)
        c["molecule"]["source"].update({"type": "sine"})
    _test_validation_error(tmp_path, _mod, ValueError, "Molecule source must be of type 'pulse' or 'kick'")


def test_molecule_source_custom_shape_rejected(tmp_path):
    # QUANTUMSOURCE has no 'custom_shape' implementation (only a commented
    # template), so validation must reject it instead of failing in the driver.
    def _mod(c):
        c.pop("plasmon", None)
        c["molecule"]["source"].update({"type": "custom_shape"})
    _test_validation_error(tmp_path, _mod, ValueError, "must be of type 'pulse' or 'kick' and not 'custom_shape'")


def test_molecule_source_pulse_missing_frequency(tmp_path):
    def _mod(c):
        c.pop("plasmon", None)
        c["molecule"].update({"source": {"type": "pulse", "intensity": 0.01, "peak_time": 0, "width_steps": 50, "component": "z", "additional_parameters": {}}})
    _test_validation_error(tmp_path, _mod, ValueError, "Molecule source of type 'pulse' requires 'wavelength' or 'frequency'")


def test_checkpoint_missing_frequency(tmp_path):
    def _mod(c):
        c.pop("plasmon", None)
        c.setdefault("files", {})["checkpoint"] = {"filepath": "cp.npz"}
    _test_validation_error(tmp_path, _mod, ValueError, "Checkpointing requires 'frequency_steps' or 'frequency_time'")


def test_checkpoint_negative_frequency(tmp_path):
    def _mod(c):
        c.pop("plasmon", None)
        c.setdefault("files", {})["checkpoint"] = {"filepath": "cp.npz", "frequency_steps": -10}
    _test_validation_error(tmp_path, _mod, ValueError, "Checkpointing 'frequency_steps' must be a positive value")


def test_absorption_gamma_non_positive(tmp_path):
    def _mod(c):
        c.pop("plasmon", None)
        c.setdefault("additional_parameters", {}).update({"absorption": {"gamma": -0.01, "spectrum_filepath": "spec.png"}})
    _test_validation_error(tmp_path, _mod, ValueError, "Absorption 'gamma' must be a non-negative value")


def test_absorption_tau_non_positive(tmp_path):
    def _mod(c):
        c.pop("plasmon", None)
        c.setdefault("additional_parameters", {}).update({"absorption": {"gamma": 0.01, "spectrum_filepath": "spec.png", "tau": -0.1}})
    _test_validation_error(tmp_path, _mod, ValueError, "Absorption 'tau' must be a positive value")


def test_cap_missing_type_defaults_to_static(tmp_path):
    """cap_type defaults to 'static' when the cap block is present without type."""
    cfg = copy.deepcopy(BASE_CONFIG)
    cfg.pop("plasmon", None)
    cfg["molecule"]["cap"] = {"gam0": 1.0}
    params = PARAMS(make_bad_config(tmp_path, cfg, "cap_default_type.json"))
    assert params.has_cap is True
    assert params.cap_type == "static"


def test_cap_invalid_type(tmp_path):
    def _mod(c):
        c.pop("plasmon", None)
        c["molecule"]["cap"] = {"type": "invalid"}
    _test_validation_error(tmp_path, _mod, ValueError, "CAP 'type' must be 'static' or 'dynamic'")


def test_cap_gam0_non_positive(tmp_path):
    def _mod(c):
        c.pop("plasmon", None)
        c["molecule"]["cap"] = {"type": "static", "gam0": -1.0}
    _test_validation_error(tmp_path, _mod, ValueError, "CAP 'gam0' must be a positive value")


def test_cap_xi_negative(tmp_path):
    def _mod(c):
        c.pop("plasmon", None)
        c["molecule"]["cap"] = {"type": "dynamic", "xi": -0.1}
    _test_validation_error(tmp_path, _mod, ValueError, "CAP 'xi' must be a non-negative value")


def test_cap_eps0_negative(tmp_path):
    def _mod(c):
        c.pop("plasmon", None)
        c["molecule"]["cap"] = {"type": "dynamic", "eps0": -0.01}
    _test_validation_error(tmp_path, _mod, ValueError, "CAP 'eps0' must be a non-negative value")


def test_cap_clamp_non_positive(tmp_path):
    def _mod(c):
        c.pop("plasmon", None)
        c["molecule"]["cap"] = {"type": "static", "clamp": -10}
    _test_validation_error(tmp_path, _mod, ValueError, "CAP 'clamp' must be a positive value")


def test_nanoparticle_missing_required_fields(tmp_path):
    _test_validation_error(tmp_path, lambda c: c["plasmon"].update({"nanoparticle": {}}), ValueError, "Nanoparticle requires")


def test_nanoparticle_invalid_center(tmp_path):
    _test_validation_error(tmp_path,
        lambda c: c["plasmon"].update({"nanoparticle": {"material": "Au_JC_visible", "radius": 0.05, "center": [0, 0, "nan"]}}),
        ValueError, "Invalid nanoparticle center")


def test_images_missing_timesteps_between(tmp_path):
    _test_validation_error(tmp_path, lambda c: c["plasmon"].update({"images": {"additional_parameters": ["-Zc dkbluered"]}}), ValueError, "Images requires 'timesteps_between' attribute")


def test_comparison_missing_bases_or_xcs(tmp_path):
    def _mod(c):
        c.pop("plasmon", None)
        c["settings"]["driver"] = "comparison"
        c.setdefault("additional_parameters", {})["comparison"] = {"bases": ["sto3g"]}
    _test_validation_error(tmp_path, _mod, ValueError, "Comparison mode requires both 'bases' and 'xcs'")


def test_invalid_xc_functional(tmp_path):
    _test_validation_error(tmp_path,
        lambda c: (c.pop("plasmon", None), c["molecule"].update({"xc": "nonexistent_xc"})),
        ValueError, "Error checking xc functional")


def test_molecule_geometry_bad_format(tmp_path):
    _test_validation_error(tmp_path, lambda c: c["molecule"].update({"geometry": [{"atom": "H"}]}), ValueError, "Each geometry entry must be a dict with 'atom'")


def test_comparison_missing_bases(tmp_path):
    def _mod(c):
        c.pop("plasmon", None)
        c["settings"]["driver"] = "comparison"
        c.setdefault("additional_parameters", {})["comparison"] = {"xcs": ["pbe"]}
    _test_validation_error(tmp_path, _mod, ValueError, "Comparison mode requires both 'bases' and 'xcs'")


def test_comparison_invalid_lrc_parameter(tmp_path):
    def _mod(c):
        c.pop("plasmon", None)
        c["settings"]["driver"] = "comparison"
        c.setdefault("additional_parameters", {})["comparison"] = {
            "bases": ["sto3g"],
            "xcs": ["pbe0"],
            "lrc_parameters": {"pbe0": "not-a-number"},
        }
    _test_validation_error(
        tmp_path, _mod, ValueError, "Invalid comparison 'lrc_parameters'"
    )


def test_checkpoint_disabled_when_nanoparticle_present(tmp_path):
    """If nanoparticle present, has_checkpoint must be forced off so no checkpointing occurs."""
    cfg = copy.deepcopy(BASE_CONFIG)
    cfg["molecule"].pop("source", None)
    cfg["plasmon"]["molecule"]["position"] = [0.08, 0.0, 0.0]
    cfg["plasmon"]["nanoparticle"] = {"material": "Au_JC_visible", "radius": 0.05, "center": [0, 0, 0]}
    cfg["plasmon"]["source"] = {
        "type": "gaussian",
        "center": [0, 0, 0],
        "size": [0.2, 0, 0],
        "component": "z",
        "additional_parameters": {"wavelength": 0.5},
    }
    cfg["files"] = {"checkpoint": {"filepath": "ck.npz", "frequency_steps": 10}}
    json_path = tmp_path / "nano_ckpt.json"
    with open(json_path, "w") as f:
        json.dump(cfg, f, indent=2)
    args = Namespace(input=str(json_path), verbose=0, log=None, checkpoint=None)
    p = PARAMS(args)
    assert p.has_nanoparticle is True
    assert getattr(p, "has_checkpoint", False) is False
    assert not hasattr(p, "checkpoint_filepath")


def test_absorption_form_prefixes_directional_filepaths(tmp_path):
    cfg = {
        "settings": {
            "dt": 0.05,
            "t_end": 2.0,
            "driver": {
                "name": "absorption",
                "spectrum_filepath": "spectrum.png",
                "polarization": "full",
            },
        },
        "molecule": {
            "geometry": [{"atom": "H", "coord": [0.0, 0.0, 0.0]}],
            "geometry_units": "bohr",
            "basis": "sto3g",
            "xc": "pbe0",
            "source": {"type": "kick"},
        },
        "files": {
            "field_e_filepath": "e.csv",
            "field_p_filepath": "p.csv",
            "spectra_e_vs_p_filepath": "spec.png",
        },
    }
    json_path = tmp_path / "abs_dirs.json"
    json_path.write_text(json.dumps(cfg))
    p = PARAMS(Namespace(input=str(json_path), verbose=0, log=None, checkpoint=None))
    for direction in ("x", "y", "z"):
        assert getattr(p, f"field_e_{direction}_filepath") == f"{direction}_dir/e.csv"
        assert getattr(p, f"field_p_{direction}_filepath") == f"{direction}_dir/p.csv"
        assert getattr(p, f"spectra_e_{direction}_vs_p_{direction}_filepath") == f"{direction}_dir/spec.png"


def test_absorption_reference_only_recomputes_even_if_ref_exists(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "field_e_ref.csv").write_text("time,xx,yy,zz\n")
    cfg = {
        "settings": {
            "dt": 0.05,
            "t_end": 2.0,
            "driver": {
                "name": "absorption",
                "reference_only": True,
                "polarization": "full",
            },
        },
        "plasmon": {
            "simulation": {
                "cell_length": 0.2,
                "pml_thickness": 0.02,
                "surrounding_material_index": 1.0,
            },
            "source": {
                "type": "gaussian",
                "center": [0, 0, 0],
                "size": [0.2, 0, 0],
                "component": "z",
                "additional_parameters": {"wavelength": 0.5},
            },
            "molecule": {"position": [0, 0, 0]},
        },
        "molecule": {
            "geometry": [{"atom": "H", "coord": [0.0, 0.0, 0.0]}],
            "geometry_units": "bohr",
            "basis": "sto3g",
            "xc": "pbe0",
        },
    }
    json_path = tmp_path / "abs_ref_only.json"
    json_path.write_text(json.dumps(cfg))
    p = PARAMS(Namespace(input=str(json_path), verbose=0, log=None, checkpoint=None))
    assert p.absorption_reference_only is True
    assert p.absorption_use_existing_e_field_ref is False
    assert p.absorption_field_e_ref_filepath == "field_e_ref.csv"
    assert p.absorption_polarization == "full"


def test_checkpoint_frequency_time_becomes_steps(tmp_path):
    cfg = copy.deepcopy(BASE_CONFIG)
    cfg.pop("plasmon", None)
    cfg["files"]["checkpoint"] = {"filepath": "cp.npz", "frequency_time": 1.0}
    p = PARAMS(make_bad_config(tmp_path, cfg, "ckpt_time.json"))
    assert p.has_checkpoint is True
    assert p.checkpoint_frequency_time == 1.0
    assert p.checkpoint_frequency_steps == 2