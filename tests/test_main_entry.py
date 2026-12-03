import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _console_script_target():
    try:
        import tomllib
    except ModuleNotFoundError:  # Python < 3.11
        tomllib = pytest.importorskip("tomli")
    with open(ROOT / "pyproject.toml", "rb") as f:
        return tomllib.load(f)["project"]["scripts"]["plasmol"]


def test_console_script_target_exists():
    """pyproject's `plasmol` script must point at a callable that exists."""
    target = _console_script_target()
    module_name, func_name = target.split(":")
    module = __import__(module_name, fromlist=[func_name])
    assert callable(getattr(module, func_name))


def test_importing_main_does_not_run_it(monkeypatch):
    """Importing plasmol.main (the console script and worker processes do) must not run the CLI.

    With no input file on argv, running the CLI would exit with a usage error.
    """
    import importlib
    import plasmol.main as entry
    monkeypatch.setattr(sys, "argv", ["plasmol"])
    importlib.reload(entry)
    assert callable(entry.main)


def test_main_describe_exits_zero(monkeypatch):
    import plasmol.main as entry
    monkeypatch.setattr(sys, "argv", ["plasmol", "--describe"])
    with pytest.raises(SystemExit) as exc:
        entry.main()
    assert exc.value.code == 0


def test_main_normal_run_uses_module_level_params(monkeypatch, tmp_path):
    """A run with an input file must call the module-level PARAMS.

    An import of PARAMS inside the --describe branch makes the name local to
    main() for every path. The describe branch then never assigns it, and a
    normal run raises UnboundLocalError before the simulation starts.
    """
    import plasmol.main as entry

    cfg = tmp_path / "job.json"
    cfg.write_text("{}")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["plasmol", str(cfg)])
    monkeypatch.setattr(entry, "setup_logging", lambda *args, **kwargs: None)
    called = {}

    def fake_params(args):
        called["input"] = args.input
        raise SystemExit(0)

    monkeypatch.setattr(entry, "PARAMS", fake_params)
    with pytest.raises(SystemExit) as exc:
        entry.main()
    assert exc.value.code == 0
    assert called["input"] == str(cfg)
