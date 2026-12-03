"""CSV helpers used by field and MO-occupation logging."""
from plasmol.utils.csv import init_csv, read_field_csv, update_csv


def test_init_and_update_csv(tmp_path):
    path = tmp_path / "f.csv"
    init_csv(str(path), "unit test comment", header=["Timestamps (au)", "X Values", "Y Values", "Z Values"])
    update_csv(str(path), 0.0, 1.0, 2.0, 3.0)
    update_csv(str(path), 0.1, 1.1, 2.1, 3.1)
    text = path.read_text()
    assert "Timestamps (au)" in text
    lines = [ln for ln in text.splitlines() if ln and not ln.startswith("#")]
    # blank line after comments then header + 2 data
    assert any("1.0" in ln or "1" in ln for ln in lines)
    assert len(lines) >= 3


def test_update_csv_other_columns(tmp_path):
    path = tmp_path / "mo.csv"
    init_csv(str(path), "mo occ", header=["Timestamps (au)", "MO index 0", "MO index 1"])
    update_csv(str(path), 0.0, None, None, None, 2.0, 0.1)
    lines = [ln for ln in path.read_text().splitlines() if ln and not ln.startswith("#")]
    assert "2.0" in lines[-1]


def test_truncate_csv_drops_late_and_repeated_rows(tmp_path):
    from plasmol.utils.csv import truncate_csv

    path = tmp_path / "field.csv"
    init_csv(str(path), "Electric Field intensity in atomic units")
    # A full run to 1.5, then an earlier resume that appended 1.0 and 1.5 again.
    for t, value in [(0.0, 0.0), (0.5, 1.0), (1.0, 2.0), (1.5, 3.0), (1.0, 20.0), (1.5, 30.0)]:
        update_csv(str(path), t, value, 0.0, 0.0)
    header_before = path.read_text().split("Timestamps")[0]

    assert truncate_csv(str(path), 1.0, decimals=2) == 3
    t, x, _, _ = read_field_csv(str(path))
    assert t == [0.0, 0.5, 1.0]
    assert x == [0.0, 1.0, 2.0]
    assert path.read_text().split("Timestamps")[0] == header_before
    # Idempotent, and a timestamp within rounding of t_max is kept.
    assert truncate_csv(str(path), 1.0 - 1e-4, decimals=2) == 0
    assert truncate_csv(str(tmp_path / "missing.csv"), 1.0) is None
