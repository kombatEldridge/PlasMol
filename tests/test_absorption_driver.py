"""Absorption driver routing: finished flag, worker errors, reference and single-pol."""
from concurrent.futures import Future
from types import SimpleNamespace

import pytest

from plasmol.drivers.custom_drivers.absorption.driver import run
from plasmol.drivers.custom_drivers.absorption.workers import run_quantum_with_prefix


class _InProcessExecutor:
    """Stand-in for ProcessPoolExecutor. submit() runs in this process.

    A spawned worker would not see monkeypatches. Context-manager use matches
    ``with ProcessPoolExecutor(...) as executor`` in the absorption driver.
    """

    def __init__(self, max_workers=None):
        self.max_workers = max_workers

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def submit(self, fn, *args, **kwargs):
        future = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except BaseException as exc:
            future.set_exception(exc)
        return future


def _molecule_params():
    return SimpleNamespace(
        has_plasmon=False,
        has_checkpoint=True,
        absorption_polarization="full",
        absorption_reference_only=False,
        checkpoint_filepath="checkpoint.npz",
        final_checkpoint_filepath="final-checkpoint.npz",
        absorption_tau=10.0,
        time_rounding_decimals=1,
        propagation_completed=False,
    )


def _install_executor(monkeypatch):
    monkeypatch.setattr(
        "plasmol.drivers.custom_drivers.absorption.driver.ProcessPoolExecutor",
        _InProcessExecutor,
    )


def _assert_prefix_returns_runner_flag(monkeypatch):
    """The real wrapper returns run_quantum's bool unchanged."""
    monkeypatch.setattr(
        "plasmol.drivers.custom_drivers.absorption.workers.setup_logging",
        lambda *args, **kwargs: None,
    )
    for flag in (True, False):
        monkeypatch.setattr(
            "plasmol.drivers.custom_drivers.absorption.workers.run_quantum",
            lambda params_copy, flag=flag: flag,
        )
        got = run_quantum_with_prefix(SimpleNamespace(
            verbose=0,
            log=None,
            molecule_source_component="z",
        ))
        assert got is flag


def _drive_molecule(monkeypatch, results, merge_ok):
    """Molecule-only run with stubbed copies, workers, damping, and merge."""
    post_calls = []
    single_calls = []
    damp_calls = []
    merge_calls = []
    queued = list(results)

    def setup(_params):
        return [
            SimpleNamespace(
                molecule_source_component=component,
                field_e_filepath=f"{component}_dir/field_e.csv",
                field_p_filepath=f"{component}_dir/field_p.csv",
            )
            for component in ("x", "y", "z")
        ]

    def worker(_params_copy):
        return queued.pop(0)

    def merge(_params, path):
        merge_calls.append(path)
        return merge_ok

    def damp(path, tau, decimals, label="polarizability"):
        damp_calls.append((path, tau, decimals, label))
        return path

    monkeypatch.setattr(
        "plasmol.drivers.custom_drivers.absorption.driver.set_up_params_copy_molecule",
        setup,
    )
    monkeypatch.setattr(
        "plasmol.drivers.custom_drivers.absorption.driver.run_quantum_with_prefix",
        worker,
    )
    monkeypatch.setattr(
        "plasmol.drivers.custom_drivers.absorption.driver.merge_per_direction_checkpoints",
        lambda *args, **kwargs: True,
    )
    monkeypatch.setattr(
        "plasmol.drivers.custom_drivers.absorption.driver.merge_final_checkpoints",
        merge,
    )
    monkeypatch.setattr(
        "plasmol.drivers.custom_drivers.absorption.driver.apply_tau_damping",
        damp,
    )
    monkeypatch.setattr(
        "plasmol.drivers.custom_drivers.absorption.driver.absorption_post_process",
        lambda *args, **kwargs: post_calls.append((args, kwargs)),
    )
    monkeypatch.setattr(
        "plasmol.drivers.custom_drivers.absorption.driver.absorption_post_process_single",
        lambda *args, **kwargs: single_calls.append((args, kwargs)),
    )
    _install_executor(monkeypatch)
    params = _molecule_params()
    returned = run(params)
    return params, returned, post_calls, single_calls, damp_calls, merge_calls


def test_absorption_finished_flag_requires_every_direction_and_merged_archive(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _assert_prefix_returns_runner_flag(monkeypatch)

    params, returned, post_calls, single_calls, _damp, merge_calls = _drive_molecule(
        monkeypatch, [True, True, True], True,
    )
    assert returned is None
    assert params.propagation_completed is True
    assert merge_calls == ["final-checkpoint.npz"]
    assert len(post_calls) == 1
    assert single_calls == []

    # A soft False is not an exception: the flag stays false and the spectrum still runs.
    params, returned, post_calls, _single, _damp, merge_calls = _drive_molecule(
        monkeypatch, [True, False, True], True,
    )
    assert returned is None
    assert params.propagation_completed is False
    assert len(post_calls) == 1
    assert merge_calls == ["final-checkpoint.npz"]

    params, returned, _post, _single, _damp, merge_calls = _drive_molecule(
        monkeypatch, [True, True, True], False,
    )
    assert returned is None
    assert params.propagation_completed is False
    assert merge_calls == ["final-checkpoint.npz"]

    # None is ignored, so an empty success list is not success even if merge returns True.
    params, returned, _post, _single, _damp, merge_calls = _drive_molecule(
        monkeypatch, [None, None, None], True,
    )
    assert returned is None
    assert params.propagation_completed is False
    assert merge_calls == ["final-checkpoint.npz"]


def test_absorption_worker_exception_does_not_finish_or_write_a_spectrum(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    post_calls = []
    merge_calls = []

    def setup(_params):
        return [
            SimpleNamespace(
                molecule_source_component=component,
                field_e_filepath=f"{component}_dir/field_e.csv",
                field_p_filepath=f"{component}_dir/field_p.csv",
            )
            for component in ("x", "y", "z")
        ]

    def worker(params_copy):
        if params_copy.molecule_source_component == "y":
            raise RuntimeError("y-dir failed")
        return True

    monkeypatch.setattr(
        "plasmol.drivers.custom_drivers.absorption.driver.set_up_params_copy_molecule",
        setup,
    )
    monkeypatch.setattr(
        "plasmol.drivers.custom_drivers.absorption.driver.run_quantum_with_prefix",
        worker,
    )
    monkeypatch.setattr(
        "plasmol.drivers.custom_drivers.absorption.driver.merge_per_direction_checkpoints",
        lambda *args, **kwargs: True,
    )
    def merge(_params, path):
        merge_calls.append(path)
        return True

    def damp(*_args, **_kwargs):
        raise AssertionError("damping ran")

    monkeypatch.setattr(
        "plasmol.drivers.custom_drivers.absorption.driver.merge_final_checkpoints",
        merge,
    )
    monkeypatch.setattr(
        "plasmol.drivers.custom_drivers.absorption.driver.apply_tau_damping",
        damp,
    )
    monkeypatch.setattr(
        "plasmol.drivers.custom_drivers.absorption.driver.absorption_post_process",
        lambda *args, **kwargs: post_calls.append(args),
    )
    monkeypatch.setattr(
        "plasmol.drivers.custom_drivers.absorption.driver.absorption_post_process_single",
        lambda *args, **kwargs: post_calls.append(args),
    )
    _install_executor(monkeypatch)
    params = _molecule_params()
    with pytest.raises(RuntimeError, match="y-dir failed"):
        run(params)
    assert params.propagation_completed is not True
    assert post_calls == []
    assert merge_calls == ["final-checkpoint.npz"]


def _routing_stubs(monkeypatch):
    calls = {"ref": [], "plasmol": [], "quantum": [], "merge_e": [], "damp": [], "post": [], "single": []}

    def ref(params_copy):
        calls["ref"].append(params_copy.field_e_filepath)
        return True

    def plasmol(params_copy):
        calls["plasmol"].append(params_copy.plasmon_source_component)
        return True

    def quantum(params_copy):
        calls["quantum"].append(params_copy.molecule_source_component)
        return True

    def merge_e(*args):
        calls["merge_e"].append(args)

    def damp(path, *_args, **_kwargs):
        calls["damp"].append(path)
        return path

    monkeypatch.setattr(
        "plasmol.drivers.custom_drivers.absorption.driver.run_reference_with_prefix",
        ref,
    )
    monkeypatch.setattr(
        "plasmol.drivers.custom_drivers.absorption.driver.run_plasmol_with_prefix",
        plasmol,
    )
    monkeypatch.setattr(
        "plasmol.drivers.custom_drivers.absorption.driver.run_quantum_with_prefix",
        quantum,
    )
    monkeypatch.setattr(
        "plasmol.drivers.custom_drivers.absorption.driver.merge_reference_e_fields",
        merge_e,
    )
    monkeypatch.setattr(
        "plasmol.drivers.custom_drivers.absorption.driver.apply_tau_damping",
        damp,
    )
    monkeypatch.setattr(
        "plasmol.drivers.custom_drivers.absorption.driver.absorption_post_process",
        lambda *args, **kwargs: calls["post"].append(args),
    )
    monkeypatch.setattr(
        "plasmol.drivers.custom_drivers.absorption.driver.absorption_post_process_single",
        lambda *args, **kwargs: calls["single"].append((args, kwargs)),
    )
    monkeypatch.setattr(
        "plasmol.drivers.custom_drivers.absorption.driver.merge_per_direction_checkpoints",
        lambda *args, **kwargs: True,
    )
    monkeypatch.setattr(
        "plasmol.drivers.custom_drivers.absorption.driver.merge_final_checkpoints",
        lambda *args, **kwargs: True,
    )
    _install_executor(monkeypatch)
    return calls


def _reference_params(*, has_plasmon):
    return SimpleNamespace(
        xyz=["x", "y", "z"],
        has_plasmon=has_plasmon,
        has_checkpoint=True,
        has_molecule_position=True,
        absorption_polarization="full",
        absorption_reference_only=True,
        absorption_field_e_ref_filepath="field_e_ref.csv",
        checkpoint_filepath="checkpoint.npz",
        final_checkpoint_filepath="final-checkpoint.npz",
    )


def _parallel_params():
    """x-aligned NP–molecule axis: resolve_parallel_component returns 'x'."""
    return SimpleNamespace(
        xyz=["x", "y", "z"],
        plasmol_molecule_position=[0.03, 0.0, 0.0],
        nanoparticle_center=[0.0, 0.0, 0.0],
        has_nanoparticle=True,
        has_molecule_position=True,
        has_plasmon=True,
        has_checkpoint=True,
        absorption_perp_component=None,
        absorption_use_existing_e_field_ref=False,
        absorption_polarization="parallel",
        absorption_reference_only=False,
        absorption_tau=5.0,
        time_rounding_decimals=1,
        plasmon_source_component="z",
        plasmon_source_center=[-0.04, 0.0, 0.0],
        plasmon_source_size=[0.0, 0.2, 0.2],
        plasmon_cell_length=0.2,
        plasmon_pml_thickness=0.05,
        field_e_filepath="field_e.csv",
        field_p_filepath="field_p.csv",
        spectra_e_vs_p_filepath="output.png",
        field_e_x_filepath="x_dir/field_e.csv",
        field_e_y_filepath="y_dir/field_e.csv",
        field_e_z_filepath="z_dir/field_e.csv",
        field_p_x_filepath="x_dir/field_p.csv",
        field_p_y_filepath="y_dir/field_p.csv",
        field_p_z_filepath="z_dir/field_p.csv",
        spectra_e_x_vs_p_x_filepath="x_dir/out.png",
        spectra_e_y_vs_p_y_filepath="y_dir/out.png",
        spectra_e_z_vs_p_z_filepath="z_dir/out.png",
        checkpoint_filepath="checkpoint.npz",
        final_checkpoint_filepath="final-checkpoint.npz",
    )


def test_absorption_run_routes_reference_only_and_single_pol(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    calls = _routing_stubs(monkeypatch)

    with pytest.raises(ValueError, match="reference_only"):
        run(_reference_params(has_plasmon=False))
    assert calls["ref"] == []
    assert calls["merge_e"] == []
    assert calls["post"] == []
    assert calls["single"] == []

    ref_params = _reference_params(has_plasmon=True)
    assert run(ref_params) is None
    assert calls["ref"] == [
        "x_dir/field_e_ref.csv",
        "y_dir/field_e_ref.csv",
        "z_dir/field_e_ref.csv",
    ]
    assert calls["plasmol"] == []
    assert calls["quantum"] == []
    assert calls["merge_e"] == [(
        "x_dir/field_e_ref.csv",
        "y_dir/field_e_ref.csv",
        "z_dir/field_e_ref.csv",
        "field_e_ref.csv",
    )]
    assert calls["damp"] == []
    assert calls["post"] == []
    assert calls["single"] == []

    parallel = _parallel_params()
    assert parallel.has_checkpoint is True
    assert run(parallel) is None
    assert parallel.has_checkpoint is False
    assert calls["plasmol"] == ["x"]
    assert len(calls["single"]) == 1
    args, kwargs = calls["single"][0]
    assert args[1] == "x"
    assert calls["post"] == []
