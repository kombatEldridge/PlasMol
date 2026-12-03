"""Core-hole occupation plots: amplitude filter and the params wrapper."""
import inspect
import os
from types import SimpleNamespace

import matplotlib
import pytest

matplotlib.use("Agg")

from matplotlib.axes import Axes

from plasmol.utils.plotting import (
    maybe_plot_core_hole_occupations,
    plot_core_hole_mo_occupations,
)


_OCC_CSV = """\
# core-hole MO occupations
# synthetic series for the amplitude filter

Timestamps (au),MO index 0,MO index 1,MO index 2
0.0,0.0,0.0,0.0
1.0,0.0,0.5,0.2
"""


def test_core_hole_plot_watch_order_and_strict_amplitude(tmp_path, monkeypatch):
    """Indices are filtered with a strict amplitude cutoff and the CSV is left alone."""
    csv_path = tmp_path / "core_hole_mo_occ.csv"
    csv_path.write_text(_OCC_CSV)
    before = csv_path.read_bytes()
    plotted = []
    real_plot = Axes.plot

    def spy(self, *args, **kwargs):
        plotted.append(args)
        return real_plot(self, *args, **kwargs)

    monkeypatch.setattr(Axes, "plot", spy)
    plot_core_hole_mo_occupations(
        str(csv_path),
        output_image_path=str(tmp_path / "occupations"),
        indices=[2, 1, 0],
        filter_by_amplitude=True,
        amplitude_threshold=0.2,
    )
    assert len(plotted) == 1
    y_values = [float(value) for value in plotted[0][1]]
    assert y_values == pytest.approx([0.0, 0.5])
    assert csv_path.read_bytes() == before

    with pytest.raises(ValueError, match="not found"):
        plot_core_hole_mo_occupations(
            str(csv_path),
            output_image_path=str(tmp_path / "missing_mo"),
            indices=[99],
        )
    assert csv_path.read_bytes() == before


def test_maybe_plot_core_hole_passes_watch_indices_and_default_threshold(tmp_path, monkeypatch):
    """The wrapper forwards watch indices and uses 0.2 when the threshold attribute is absent."""
    assert inspect.signature(plot_core_hole_mo_occupations).parameters["amplitude_threshold"].default == 0.6

    calls = []

    def fake_plot(*args, **kwargs):
        calls.append((args, kwargs))

    monkeypatch.setattr("plasmol.utils.plotting.plot_core_hole_mo_occupations", fake_plot)

    csv_path = tmp_path / "core_hole_mo_occ.csv"
    csv_path.write_text(_OCC_CSV)
    missing = tmp_path / "absent.csv"

    maybe_plot_core_hole_occupations(SimpleNamespace(
        has_core_hole=False,
        core_hole_mo_occ_filepath=str(csv_path),
        core_hole_watch_indices=[1],
    ))
    maybe_plot_core_hole_occupations(SimpleNamespace(
        has_core_hole=True,
        core_hole_mo_occ_filepath=str(missing),
        core_hole_watch_indices=[1],
    ))
    assert calls == []

    params = SimpleNamespace(
        has_core_hole=True,
        core_hole_mo_occ_filepath=str(csv_path),
        core_hole_watch_indices=[1],
        core_hole_filter_by_amplitude=True,
    )
    assert not hasattr(params, "core_hole_amplitude_threshold")
    maybe_plot_core_hole_occupations(params)
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args == (str(csv_path),)
    assert kwargs["indices"] == [1]
    assert kwargs["filter_by_amplitude"] is params.core_hole_filter_by_amplitude
    assert kwargs["amplitude_threshold"] == 0.2
    assert kwargs["output_image_path"] == os.path.splitext(str(csv_path))[0]


# --- E/P field plot: skip E when it is identically zero -------------------

import numpy as np

from plasmol.utils import plotting
from plasmol.utils.csv import init_csv, update_csv


def _write_fields(tmp_path, e_amplitude):
    e_path = str(tmp_path / "field_e.csv")
    p_path = str(tmp_path / "field_p.csv")
    init_csv(e_path, "electric field")
    init_csv(p_path, "polarization")
    for t in np.arange(0.0, 1.0, 0.1):
        update_csv(e_path, t, 0.0, 0.0, e_amplitude * np.sin(t))
        update_csv(p_path, t, 0.1 * t, 0.2 * t, 0.3 * t)
    return e_path, p_path


@pytest.mark.parametrize("e_amplitude, n_axes", [(0.0, 3), (1e-3, 6)])
def test_plot_e_p_fields_skips_zero_electric_field(tmp_path, monkeypatch, e_amplitude, n_axes):
    e_path, p_path = _write_fields(tmp_path, e_amplitude)
    figures = []
    monkeypatch.setattr(plotting, "_save_or_show", lambda fig, path: figures.append(fig))

    plotting.plot_e_p_fields([(e_path, "E"), (p_path, "P")], output_image_path="out")

    assert len(figures) == 1
    axes = figures[0].axes
    assert len(axes) == n_axes
    titles = [ax.get_title() for ax in axes if ax.get_title()]
    if e_amplitude == 0.0:
        assert titles == ["P"]
    else:
        assert titles == ["E", "P"]
