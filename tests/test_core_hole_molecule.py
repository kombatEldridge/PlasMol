"""Sudden core-hole construction and MO occupation logging."""
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
from pyscf import dft

from plasmol.utils.params import PARAMS
from plasmol.quantum.core_hole import (
    update_mo_occupations,
    mo_density_from_ao,
    remove_core_electrons,
)
from plasmol.quantum.molecule import MOLECULE
from plasmol.quantum.propagation import propagation


def _h2_core_hole_params(tmp_path, mo_removal, occ_name="mo_occ.csv", **core_extra):
    cfg = {
        "settings": {
            "dt": 0.2,
            "t_end": 0.4,
            "driver": "quantum",
        },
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
                "intensity": 1e-4,
                "peak_time": 0.0,
                "width_steps": 1,
                "component": "z",
            },
            "core_hole": {
                "mo_removal_index_dict": mo_removal,
                "mo_occ_filepath": str(tmp_path / occ_name),
                **core_extra,
            },
        },
        "files": {
            "field_e_filepath": str(tmp_path / "e.csv"),
            "field_p_filepath": str(tmp_path / "p.csv"),
        },
    }
    jp = tmp_path / "ch.json"
    jp.write_text(json.dumps(cfg))
    return PARAMS(Namespace(input=str(jp), verbose=0, log=None, checkpoint=None))


def test_cartesian_increases_nao_for_d_functions(tmp_path):
    def _water(cart):
        cfg = {
            "settings": {
                "dt": 0.2,
                "t_end": 0.4,
                "driver": "quantum",
            },
            "molecule": {
                "geometry": [
                    {"atom": "O", "coord": [0.0, 0.0, 0.0]},
                    {"atom": "H", "coord": [0.0, 0.0, 1.8]},
                    {"atom": "H", "coord": [1.4, 0.0, -0.6]},
                ],
                "geometry_units": "bohr",
                "charge": 0,
                "spin": 0,
                "basis": "6-31g*",
                "xc": "pbe",
                "cartesian": cart,
                "propagator": {"type": "rk4"},
                "core_hole": {
                    "mo_removal_index_dict": {"0": 2},
                    "mo_occ_filepath": str(tmp_path / f"occ_{int(cart)}.csv"),
                },
            },
            "files": {
                "field_e_filepath": str(tmp_path / f"e_{int(cart)}.csv"),
                "field_p_filepath": str(tmp_path / f"p_{int(cart)}.csv"),
            },
        }
        jp = tmp_path / f"water_{int(cart)}.json"
        jp.write_text(json.dumps(cfg))
        return MOLECULE(PARAMS(Namespace(input=str(jp), verbose=0, log=None, checkpoint=None)))

    sph = _water(False)
    cart = _water(True)
    assert sph.mol.cart is False
    assert cart.mol.cart is True
    assert cart.mol.nao > sph.mol.nao


def test_grid_level_applied(tmp_path):
    params = _h2_core_hole_params(tmp_path, {"0": 2})
    params.molecule_grid_level = 2
    mol = MOLECULE(params)
    assert mol.mf.grids.level == 2


def test_dch_stays_rks_and_charge(tmp_path):
    params = _h2_core_hole_params(tmp_path, {"0": 2})
    mol = MOLECULE(params)
    assert isinstance(mol.mf, dft.rks.RKS)
    assert mol.is_open_shell is False
    assert mol.mf.mol.charge == 2
    # double hole on one MO keeps closed-shell spin for parent spin=0
    assert mol.mf.mol.spin == 0
    assert getattr(mol, "_core_hole_dm0", None) is not None
    occ = np.asarray(mol.mf.mo_occ)
    assert occ.ndim == 1
    assert occ[0] == 0


def test_sch_increments_spin(tmp_path):
    params = _h2_core_hole_params(tmp_path, {"0": 1}, "sch.csv")
    mol = MOLECULE(params)
    assert mol.mf.mol.charge == 1
    assert mol.mf.mol.spin == 1
    occ = np.asarray(mol.mf.mo_occ)
    assert occ[0][0] == 0
    assert occ[1][0] > 0  # beta still occupied for closed-shell parent


def test_out_of_range_mo_raises(tmp_path):
    params = _h2_core_hole_params(tmp_path, {"0": 2})
    mol = MOLECULE(params)
    nmo = np.asarray(mol.mf.mo_coeff).shape[-1]
    with pytest.raises(ValueError, match="out of range"):
        remove_core_electrons(mol, {nmo + 5: 1})


def test_mo_occ_csv_initialized_and_logged(tmp_path):
    params = _h2_core_hole_params(tmp_path, {"0": 2})
    mol = MOLECULE(params)
    path = Path(params.core_hole_mo_occ_filepath)
    assert path.exists()
    text = path.read_text()
    assert "Timestamps" in text
    assert "MO index 0" in text

    # one propagation step should append a row
    from plasmol.quantum.propagators.rk4 import propagate as propagate_rk4

    prop_params = dict(params.molecule_propagator_params)
    prop_params["current_time"] = 0.0
    prop_params["has_core_hole"] = True
    mu = propagation(prop_params, mol, [0.0, 0.0, 0.0], propagate_rk4)
    assert mu.shape == (3,)
    lines = [ln for ln in path.read_text().splitlines() if ln and not ln.startswith("#")]
    assert len(lines) == 2  # header + one data row
    # The row describes the advanced state, so it carries the time reached (dt).
    assert float(lines[1].split(",")[0]) == pytest.approx(params.dt)


def test_quantum_driver_stamps_hole_rows_with_reached_time(tmp_path, monkeypatch):
    from plasmol.drivers.quantum import run as run_quantum

    monkeypatch.setattr("plasmol.drivers.quantum.plot_e_p_fields", lambda *a, **k: None)
    monkeypatch.setattr(
        "plasmol.drivers.quantum.maybe_plot_core_hole_occupations", lambda *a, **k: None
    )
    params = _h2_core_hole_params(tmp_path, {"0": 2})
    monkeypatch.chdir(tmp_path)
    run_quantum(params)

    rows = [
        ln for ln in Path(params.core_hole_mo_occ_filepath).read_text().splitlines()
        if ln and not ln.startswith("#") and not ln.startswith("Timestamps")
    ]
    times = [float(r.split(",")[0]) for r in rows]
    # The sudden-hole state at 0, then the time each step reached: the driver's grid.
    assert times == pytest.approx(params.times.tolist())
    assert times[1] == pytest.approx(params.dt)
    # Same clock as the dipole file.
    p_times = [
        float(ln.split(",")[0])
        for ln in Path(params.field_p_filepath).read_text().splitlines()
        if ln and not ln.startswith("#") and not ln.startswith("Timestamps")
    ]
    assert p_times == pytest.approx(times)
    # The t = 0 row is the sudden hole itself: a full hole on MO 0, none elsewhere.
    first = [float(v) for v in rows[0].split(",")[1:]]
    assert first[0] == pytest.approx(1.0, abs=1e-10)
    assert all(abs(v) < 1e-10 for v in first[1:])


def test_update_mo_occupations_hole_on_target(tmp_path):
    params = _h2_core_hole_params(tmp_path, {"0": 2}, "hole.csv")
    mol = MOLECULE(params)
    assert mol.is_open_shell is False
    # Closed-shell DCH logs Nascimento P (0–1): emptied MO 0 starts near 1.
    update_mo_occupations(mol, 0.0)
    path = Path(params.core_hole_mo_occ_filepath)
    rows = [ln for ln in path.read_text().splitlines() if ln and not ln.startswith("#")]
    data = rows[-1].split(",")
    hole0 = float(data[1])
    assert hole0 == pytest.approx(1.0, abs=0.2)


def test_update_mo_occupations_sch_spin_sum(tmp_path):
    params = _h2_core_hole_params(tmp_path, {"0": 1}, "sch_hole.csv")
    mol = MOLECULE(params)
    assert mol.is_open_shell is True
    # UKS keeps the α+β electron count: a single hole on MO 0 starts near 1.
    update_mo_occupations(mol, 0.0)
    path = Path(params.core_hole_mo_occ_filepath)
    rows = [ln for ln in path.read_text().splitlines() if ln and not ln.startswith("#")]
    hole0 = float(rows[-1].split(",")[1])
    assert hole0 == pytest.approx(1.0, abs=0.2)


def _electron_count(mol, density=None):
    density = mol.D_ao if density is None else np.asarray(density)
    if density.ndim == 3:
        density = density.sum(axis=0)
    return float(np.trace(density @ mol.S).real)


def test_uks_double_hole_zeroes_both_spins(li_atom_molecule):
    mol = li_atom_molecule
    parent_occ = np.asarray(mol.mf.mo_occ).copy()
    # Li STO-3G doublet: 1s on both spins, 2s on alpha only.
    assert parent_occ[0, 0] == 1 and parent_occ[1, 0] == 1
    assert parent_occ[0, 1] == 1
    parent_spin = mol.mf.mol.spin

    remove_core_electrons(mol, {0: 2})

    occ = np.asarray(mol.mf.mo_occ)
    assert occ[0, 0] == 0
    assert occ[1, 0] == 0
    assert occ[0, 1] == 1
    assert mol.mf.mol.spin == parent_spin
    assert mol.mf.mol.charge == 2
    assert _electron_count(mol, mol._core_hole_dm0) == pytest.approx(1.0, abs=1e-8)


def test_sudden_dch_keeps_neutral_orbitals_and_energy(tmp_path, h2_closed_shell_molecule):
    neutral = h2_closed_shell_molecule
    mol = MOLECULE(_h2_core_hole_params(tmp_path, {"0": 2}, "sudden.csv"))
    assert isinstance(mol.mf, dft.rks.RKS)
    assert np.allclose(mol.mf.mo_coeff, mol.C)
    assert mol.mf.e_tot == pytest.approx(neutral.mf.e_tot)
    assert _electron_count(mol, mol._core_hole_dm0) == pytest.approx(0.0, abs=1e-8)


def test_rks_rejects_single_and_two_site_holes(tmp_path):
    # Four electrons: a two-site map sets spin to 2 and charge to 2, and H2
    # has no beta electron left, so mol.build dies before the RKS guard.
    cfg = {
        "settings": {"dt": 0.5, "t_end": 1.0, "driver": "quantum"},
        "molecule": {
            "geometry": [{"atom": "Be", "coord": [0.0, 0.0, 0.0]}],
            "geometry_units": "bohr",
            "charge": 0,
            "spin": 0,
            "basis": "sto3g",
            "xc": "pbe",
            "propagator": {"type": "rk4"},
            "source": {
                "type": "kick",
                "intensity": 1e-4,
                "peak_time": 0.0,
                "width_steps": 1,
                "component": "z",
            },
        },
        "files": {
            "field_e_filepath": str(tmp_path / "e.csv"),
            "field_p_filepath": str(tmp_path / "p.csv"),
        },
    }
    jp = tmp_path / "be_rks.json"
    jp.write_text(json.dumps(cfg))
    mol = MOLECULE(PARAMS(Namespace(input=str(jp), verbose=0, log=None, checkpoint=None)))
    assert mol.is_open_shell is False
    occ_before = np.asarray(mol.mf.mo_occ).copy()
    electrons_before = _electron_count(mol)
    charge, spin = mol.mf.mol.charge, mol.mf.mol.spin

    for removal in ({0: 1}, {0: 1, 1: 1}):
        with pytest.raises(ValueError, match="only supports a double hole"):
            remove_core_electrons(mol, removal)
        assert np.array_equal(np.asarray(mol.mf.mo_occ), occ_before)
        assert _electron_count(mol) == pytest.approx(electrons_before)
        # The guard raises after charge and spin are bumped. Put them back so
        # the next removal still sees the neutral parent.
        mol.mf.mol.charge = charge
        mol.mf.mol.spin = spin
        mol.mf.mol.build(False, False)


def test_two_site_hole_clears_alpha_only_and_projects_per_spin(tmp_path):
    # Be has four electrons, so charge +2 and spin +2 still has a non-negative
    # beta count. Li does not: mol.build rejects spin 3 with one electron left.
    cfg = {
        "settings": {"dt": 0.2, "t_end": 0.4, "driver": "quantum"},
        "molecule": {
            "geometry": [{"atom": "Be", "coord": [0.0, 0.0, 0.0]}],
            "geometry_units": "bohr",
            "charge": 0,
            "spin": 0,
            "basis": "sto3g",
            "xc": "pbe",
            "propagator": {"type": "rk4"},
            "source": {
                "type": "kick",
                "intensity": 1e-4,
                "peak_time": 0.0,
                "width_steps": 1,
                "component": "z",
            },
            "core_hole": {
                "mo_removal_index_dict": {"0": 1, "1": 1},
                "mo_occ_filepath": str(tmp_path / "be_occ.csv"),
            },
        },
        "files": {
            "field_e_filepath": str(tmp_path / "e.csv"),
            "field_p_filepath": str(tmp_path / "p.csv"),
        },
    }
    jp = tmp_path / "be.json"
    jp.write_text(json.dumps(cfg))
    mol = MOLECULE(PARAMS(Namespace(input=str(jp), verbose=0, log=None, checkpoint=None)))

    occ = np.asarray(mol.mf.mo_occ)
    assert mol.is_open_shell is True
    assert mol.mf.mol.charge == 2
    assert mol.mf.mol.spin == 2
    assert occ[0, 0] == 0 and occ[0, 1] == 0
    assert occ[1, 0] == 1
    projected = mo_density_from_ao(mol)
    nmo = occ.shape[-1]
    assert projected.shape == (2, nmo, nmo)
    assert projected[0].diagonal().real[0] == pytest.approx(0.0, abs=1e-8)
    assert projected[0].diagonal().real[1] == pytest.approx(0.0, abs=1e-8)
    assert projected[1].diagonal().real[0] == pytest.approx(1.0, abs=1e-8)
    assert _electron_count(mol) == pytest.approx(2.0, abs=1e-8)


def _dipole_rows(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        if not line or line.startswith("#") or line.startswith("Timestamps"):
            continue
        rows.append([float(v) for v in line.split(",")])
    return rows


def test_zero_source_skips_propagation_unless_core_hole_or_drive_already_fired(tmp_path, monkeypatch):
    from plasmol.drivers.quantum import run as run_quantum

    calls = []

    def _fake_propagation(params, molecule, exc, propagator):
        calls.append(np.asarray(exc, dtype=float).copy())
        return np.array([0.0, 0.0, 1.0])

    monkeypatch.setattr("plasmol.drivers.quantum.propagation", _fake_propagation)
    monkeypatch.setattr("plasmol.drivers.quantum.plot_e_p_fields", lambda *a, **k: None)
    monkeypatch.setattr(
        "plasmol.drivers.quantum.maybe_plot_core_hole_occupations", lambda *a, **k: None
    )

    def _run(folder, field, core_hole):
        calls.clear()
        work = tmp_path / folder
        work.mkdir()
        params = _h2_core_hole_params(work, {"0": 2}, "mo_occ.csv")
        params.has_core_hole = core_hole
        if field is None:
            field = np.zeros((len(params.times), 3))
        params.molecule_source_field = np.asarray(field, dtype=float)
        monkeypatch.chdir(work)
        run_quantum(params)
        return params, list(calls)

    params, made = _run("none", None, False)
    n_steps = len(params.times) - 1
    zeros = np.zeros((len(params.times), 3))
    assert made == []
    dipole = _dipole_rows(params.field_p_filepath)
    assert [row[3] for row in dipole] == pytest.approx([0.0] * len(dipole))

    params, made = _run("hole", zeros, True)
    assert len(made) == n_steps
    dipole = _dipole_rows(params.field_p_filepath)
    assert [row[3] for row in dipole] == pytest.approx([0.0] + [1.0] * (len(dipole) - 1))
    occ_times = [row[0] for row in _dipole_rows(params.core_hole_mo_occ_filepath)]
    assert occ_times == pytest.approx([0.0])

    kick = np.array(zeros, copy=True)
    kick[0, 2] = 1e-3
    params, made = _run("kick", kick, False)
    assert len(made) == n_steps
    dipole = _dipole_rows(params.field_p_filepath)
    assert [row[3] for row in dipole] == pytest.approx([0.0] + [1.0] * (len(dipole) - 1))
