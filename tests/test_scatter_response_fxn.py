"""scatter_response_fxn saves and loads the same pickle names (case-sensitive filesystems)."""
import pickle

import pytest

import plasmol.drivers.custom_drivers.scatter_response_fxn as srf


@pytest.mark.parametrize("pol", ["X", "Y", "x"])
@pytest.mark.parametrize("with_np", [True, False])
def test_saved_pickle_is_found_by_the_loader(tmp_path, monkeypatch, pol, with_np):
    monkeypatch.setattr(srf, "PICKLE_DIR", str(tmp_path))
    name = srf.pickle_filename(pol, with_np)
    assert name == name.lower()
    (tmp_path / name).write_bytes(pickle.dumps({"probe": [(0.0, 1.0, 2.0, 3.0)]}))
    assert srf.load_pickle(srf.pickle_filename(pol.upper(), with_np)) == {"probe": [(0.0, 1.0, 2.0, 3.0)]}


def test_pickle_names_are_distinct():
    names = {srf.pickle_filename(p, n) for p in "XY" for n in (True, False)}
    assert names == {"field_data_x_np.pkl", "field_data_y_np.pkl",
                     "field_data_x_vac.pkl", "field_data_y_vac.pkl"}


def test_run_loads_what_the_cases_saved(tmp_path, monkeypatch):
    """The four case files, written by the case runner, are what run() reads back."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(srf, "PICKLE_DIR", str(tmp_path))
    seen = {}

    def fake_case(params, pol_label, with_nanoparticle):
        name = srf.pickle_filename(pol_label, with_nanoparticle)
        (tmp_path / name).write_bytes(pickle.dumps({"p0": [(0.0, 1.0, 1.0, 1.0), (0.1, 0.5, 0.5, 0.5)]}))
        return name

    class _Sync:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def submit(self, fn, *args):
            from concurrent.futures import Future
            future = Future()
            future.set_result(fn(*args))
            return future

    monkeypatch.setattr(srf, "_run_one_case", fake_case)
    monkeypatch.setattr(srf, "ProcessPoolExecutor", _Sync)
    monkeypatch.setattr(srf, "plot_raw_fields", lambda *a: seen.setdefault("plotted", a))
    srf.run(object())
    x_np, y_np, x_vac, y_vac = seen["plotted"][:4]
    assert set(x_np) == {"p0"} and set(y_vac) == {"p0"}
