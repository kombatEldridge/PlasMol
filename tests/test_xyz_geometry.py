"""XYZ geometry files: standard, header-style (Na.xyz), header-less, commas, and clear errors."""
from types import SimpleNamespace

import pytest

from plasmol.utils.params_helpers.common import construct_geometry, parse_xyz

WATER = [("O", [0.0, 0.0, 0.0]), ("H", [0.0, 0.76, 0.59]), ("H", [0.0, -0.76, 0.59])]


def _write(tmp_path, text, name="mol.xyz"):
    path = tmp_path / name
    path.write_text(text)
    return path


def _pairs(atoms):
    return [(a["atom"], a["coord"]) for a in atoms]


WATER_LINES = "O 0 0 0\nH 0 0.76 0.59\nH 0 -0.76 0.59\n"


@pytest.mark.parametrize(
    "text",
    [
        "3\nwater\n" + WATER_LINES,                     # standard
        "3\n\n" + WATER_LINES,                          # standard, blank comment
        "3\nH 9 9 9 looks like an atom\n" + WATER_LINES,  # comment that parses as an atom
        "3\n" + WATER_LINES,                            # count, no comment line
        WATER_LINES,                                    # no header at all
        "water\n3\n\n" + WATER_LINES,                   # name, count, blank (Na.xyz style)
        "\n\n3\nwater\n" + WATER_LINES + "\n\n",        # leading/trailing blank lines
        "3\nwater\nO,0,0,0\nH, 0, 0.76, 0.59\nH\t0\t-0.76\t0.59\n",  # commas and tabs
        "3\r\nwater\r\n" + WATER_LINES.replace("\n", "\r\n"),          # CRLF
        "3\nwater\n8 0 0 0\n1 0 0.76 0.59\n1 0 -0.76 0.59\n",           # atomic numbers
    ],
    ids=["standard", "blank-comment", "atom-like-comment", "no-comment", "no-header",
         "name-count-blank", "blank-padding", "commas-tabs", "crlf", "atomic-numbers"],
)
def test_parse_xyz_layouts(tmp_path, text):
    assert _pairs(parse_xyz(_write(tmp_path, text))) == WATER


def test_na_xyz_as_in_the_d1_job(tmp_path):
    # Byte for byte the job's Na.xyz: name, count, blank line, one atom.
    path = _write(tmp_path, "Na\n1\n\nNa    0.00000000    0.00000000    0.00000000\n", "Na.xyz")
    assert _pairs(parse_xyz(path)) == [("Na", [0.0, 0.0, 0.0])]


def test_extra_columns_are_ignored_and_first_frame_is_used(tmp_path, caplog):
    text = "1\nframe 1\nNa 0 0 0 0.5\n1\nframe 2\nNa 1 1 1\n"
    assert _pairs(parse_xyz(_write(tmp_path, text))) == [("Na", [0.0, 0.0, 0.0])]
    assert "ignored" in caplog.text


@pytest.mark.parametrize(
    "text, message",
    [
        ("", "empty"),
        ("water\n\n", "no atom lines"),
        ("3\nwater\nO 0 0 0\nH 0 0.76 0.59\n", "declares 3 atoms"),
        ("2\nwater\nO 0 0 0\nH 0 zero 0.59\n", "line 4"),
        ("water\n2\nO 0 0 0\nH 0 0.76 0.59\nH 0 -0.76 0.59\n", "declares 2 atoms but has 3"),
        ("O 0 0 0\nH 0 0.76\n", "line 2"),
        ("0\nnothing\n", "declares 0 atoms"),
    ],
    ids=["empty", "no-atoms", "short", "bad-number", "header-count-mismatch", "short-line", "zero"],
)
def test_parse_xyz_errors_name_the_problem(tmp_path, text, message):
    with pytest.raises(ValueError, match=message):
        parse_xyz(_write(tmp_path, text))


def test_construct_geometry_from_xyz_keeps_every_atom(tmp_path):
    path = _write(tmp_path, "3\n\n" + WATER_LINES)
    params = SimpleNamespace(_resolve_geometry_path=lambda g: path)
    atoms, coords, units = construct_geometry(params, str(path), "bohr")
    assert atoms == ["O", "H", "H"]
    assert coords == "O 0.0 0.0 0.0; H 0.0 0.76 0.59; H 0.0 -0.76 0.59"
    assert units == "bohr"
    assert params.geometry_xyz_filepath == path
