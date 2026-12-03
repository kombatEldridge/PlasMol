"""Shared utilities for params_helpers (not a has_* section gate)."""
import math
import re
import logging
from pathlib import Path

import numpy as np
from pyscf.data.elements import ELEMENTS
from pyscf.dft import libxc

logger = logging.getLogger("main")


def driver_sets_plasmon_source_component(params):
    """True when the selected driver overwrites ``plasmon.source.component`` per run.

    Hybrid absorption ``full`` / ``parallel`` / ``perpendicular`` pick E themselves.
    ``polarization: single`` keeps the JSON source as given, so component is required.
    ``scatter_response_fxn`` rebuilds X- and Y-polarized sources itself.
    """
    name = getattr(params, 'driver_str', None)
    if name == 'absorption' and getattr(params, 'has_plasmon', False):
        pol = getattr(params, 'absorption_polarization', 'full') or 'full'
        if str(pol).lower().strip() == 'single':
            return False
        return True
    if name == 'scatter_response_fxn':
        return True
    return False


def get_nested_value(d, path):
    cur = d
    for key in path:
        if isinstance(cur, dict) and key in cur:
            cur = cur[key]
        else:
            return None
    return cur


def check_xc(params, func_name: str, omega: float = None):
    try:
        raw = func_name
        # PySCF compound mixes (e.g. "0.20*HF + 0.80*PBE, PBE") are not Libxc names.
        if "*" in raw or ("," in raw and "HF" in raw.upper()):
            logger.debug(f"Using PySCF compound xc '{raw}' without Libxc RSH check.")
            return
        func_name = func_name.upper()
        if "{TUNE}" in func_name:
            func_name = func_name.replace("{TUNE}", "0.4")
        derived_omega, _, _ = libxc.rsh_coeff(func_name)
        if omega == "tune":
            if derived_omega == 0:
                raise ValueError(f"Functional '{func_name}' is not a range-separated hybrid (RSH); cannot tune lrc_parameter.")
            return
        if omega is not None and derived_omega == 0:
            raise ValueError(f"Functional '{func_name}' is not a range-separated hybrid (RSH) so lrc_parameter will be ignored.")
        if omega is not None:
            if not math.isclose(omega, derived_omega, rel_tol=1e-9):
                logger.warning(f"Functional '{func_name}' has a default lrc_parameter of {derived_omega}, but {omega} was provided. Using the given value will override the default.")
        if omega is None and derived_omega > 0:
            logger.debug(f"Functional '{func_name}' is a range-separated hybrid (RSH) with default lrc_parameter = {derived_omega}.")
            params.molecule_lrc_parameter = derived_omega
    except Exception as e:
        raise ValueError(f"Error checking xc functional '{func_name}': {e}")


def _builtin_media(materials):
    """Names on ``meep.materials`` that are already a ``Medium``."""
    import meep as mp
    return {
        name: value
        for name, value in vars(materials).items()
        if not name.startswith("_") and isinstance(value, mp.Medium)
    }


def _rollback_material_module(materials, media_snapshot, names_before):
    """Undo a custom-material file that failed the name check."""
    for name in list(vars(materials)):
        if name.startswith("_") or name in names_before:
            continue
        delattr(materials, name)
    for name, old in media_snapshot.items():
        setattr(materials, name, old)


def _resolve_material_file(material_file, input_path):
    path = Path(material_file)
    if not path.is_absolute():
        base = Path(input_path).resolve().parent if input_path else Path.cwd()
        path = (base / path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Custom material file not found: {path}")
    return path


def _exec_material_file(path):
    import importlib.util
    module_name = "plasmol_user_material_" + str(abs(hash(str(path))))
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load custom material file '{path}'.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)


def load_meep_material(material_str, material_file=None, input_path=None):
    """Return a Meep ``Medium``.

    With no ``material_file``, ``material_str`` is a name in ``meep.materials``.
    With a file, that file is executed first and must assign
    ``meep.materials.<material_str>``. The name has to be new: it cannot be a
    built-in ``Medium``, and the file cannot replace any built-in ``Medium``.
    """
    import importlib
    import meep as mp

    materials = importlib.import_module("meep.materials")
    if not material_file:
        try:
            medium = getattr(materials, material_str)
        except AttributeError as e:
            raise ImportError(
                f"Material '{material_str}' not found in meep.materials. "
                f"Check spelling/case or available materials."
            ) from e
        if not isinstance(medium, mp.Medium):
            raise TypeError(
                f"meep.materials.{material_str} is not a Medium."
            )
        return medium

    reserved = _builtin_media(materials)
    if material_str in reserved:
        known = ", ".join(sorted(reserved))
        raise ValueError(
            f"Custom material '{material_str}' already exists in meep.materials. "
            f"Use a name that is not one of: {known}."
        )

    path = _resolve_material_file(material_file, input_path)
    names_before = set(vars(materials))
    try:
        _exec_material_file(path)
    except Exception:
        _rollback_material_module(materials, reserved, names_before)
        raise

    replaced = [
        name for name, old in reserved.items()
        if getattr(materials, name, None) is not old
    ]
    if replaced:
        _rollback_material_module(materials, reserved, names_before)
        raise ValueError(
            "Custom material file "
            f"'{path}' replaces built-in meep.materials "
            f"{', '.join(sorted(replaced))}. "
            "Choose a name that is not already a Meep material."
        )

    try:
        medium = getattr(materials, material_str)
    except AttributeError as e:
        _rollback_material_module(materials, reserved, names_before)
        raise ImportError(
            f"Custom material file '{path}' did not set meep.materials.{material_str}."
        ) from e
    if not isinstance(medium, mp.Medium):
        _rollback_material_module(materials, reserved, names_before)
        raise TypeError(
            f"meep.materials.{material_str} from '{path}' is not a Medium."
        )
    logger.info(f"Loaded custom material '{material_str}' from {path}")
    return medium


def resolve_geometry_path(params, geometry: str) -> Path:
    path = Path(geometry)
    if not path.is_absolute():
        path = (Path(params.input_file_path).resolve().parent / path).resolve()
    return path


_XYZ_SEPARATORS = re.compile(r"[,\s]+")


def _xyz_tokens(line):
    return [token for token in _XYZ_SEPARATORS.split(line.strip()) if token]


def _xyz_atom(line):
    """``{"atom", "coord"}`` for an atom line, or None if the line is not one.

    An atom line is an element symbol (or atomic number) and three numbers,
    separated by spaces, tabs, or commas. Extra columns after z are ignored.
    """
    tokens = _xyz_tokens(line)
    if len(tokens) < 4:
        return None
    symbol = tokens[0]
    try:
        coord = [float(x) for x in tokens[1:4]]
    except ValueError:
        return None
    if not all(math.isfinite(x) for x in coord):
        return None
    if symbol.isdigit():
        z = int(symbol)
        if not 1 <= z < len(ELEMENTS):
            return None
        symbol = ELEMENTS[z]
    elif not symbol[0].isalpha():
        return None
    return {"atom": symbol, "coord": coord}


def _xyz_count(line):
    tokens = _xyz_tokens(line)
    if len(tokens) == 1 and tokens[0].isdigit():
        return int(tokens[0])
    return None


def parse_xyz(path):
    """Read the atoms of an XYZ file as ``[{"atom": str, "coord": [x, y, z]}, ...]``.

    Accepted layouts:

    - Standard XYZ: the atom count, a comment line (may be blank or look like
      anything), then that many atom lines. Only the first frame is read.
    - A header of non-atom lines (a name, an atom count, blank lines, in any
      order) followed by the atom lines, e.g. ``Na`` / ``1`` / blank / atoms.
    - Atom lines only, with no header.

    An atom line is an element symbol or atomic number and x, y, z, separated
    by spaces, tabs, or commas. Raises ``ValueError`` naming the file and line
    when a line in the atom block cannot be read or the count does not match.
    """
    with open(path) as f:
        lines = [line.rstrip("\r\n") for line in f]
    numbered = [(n, line) for n, line in enumerate(lines, start=1) if line.strip()]
    if not numbered:
        raise ValueError(f"XYZ file '{path}' is empty.")

    first_n, first_line = numbered[0]
    declared = _xyz_count(first_line)
    if declared is not None:
        if declared == 0:
            raise ValueError(f"XYZ file '{path}' declares 0 atoms on line {first_n}.")
        # Standard XYZ: the raw line after the count is the comment, even if blank.
        after = [(n, line) for n, line in enumerate(lines, start=1) if n > first_n + 1 and line.strip()]
        atoms = []
        for n, line in after[:declared]:
            atom = _xyz_atom(line)
            if atom is None:
                raise ValueError(
                    f"XYZ file '{path}', line {n}: expected 'element x y z', got {line.strip()!r}."
                )
            atoms.append(atom)
        if len(atoms) < declared:
            # The count may be followed directly by the atoms, with no comment line.
            comment_atom = _xyz_atom(lines[first_n]) if first_n < len(lines) else None
            if comment_atom is None or len(atoms) != declared - 1:
                raise ValueError(
                    f"XYZ file '{path}' declares {declared} atoms on line {first_n} "
                    f"but {len(atoms)} atom lines follow the comment line."
                )
            atoms.insert(0, comment_atom)
        elif len(after) > declared:
            logger.warning(
                f"XYZ file '{path}': read the {declared} atoms declared on line {first_n}; "
                f"lines from {after[declared][0]} on are ignored."
            )
        return atoms

    # Header of non-atom lines, then the atoms.
    header_count = None
    atom_lines = []
    for n, line in numbered:
        atom = _xyz_atom(line)
        if atom is not None:
            atom_lines.append(atom)
            continue
        if atom_lines:
            raise ValueError(
                f"XYZ file '{path}', line {n}: expected 'element x y z', got {line.strip()!r}."
            )
        count = _xyz_count(line)
        if count is not None:
            if header_count is not None:
                raise ValueError(f"XYZ file '{path}', line {n}: a second atom count in the header.")
            header_count = count

    if not atom_lines:
        raise ValueError(f"XYZ file '{path}' has no atom lines ('element x y z').")
    if header_count is not None and header_count != len(atom_lines):
        raise ValueError(
            f"XYZ file '{path}' declares {header_count} atoms but has {len(atom_lines)} atom lines."
        )
    return atom_lines


def construct_geometry(params, geometry, units):
    """
    Post-process molecule geometry:
    - Accepts either:
        1. List of dicts: [{"atom": "O", "coord": [x,y,z]}, ...]
        2. String path to a .xyz file (see ``parse_xyz`` for the layouts read)
    - Validates input
    - Converts to Bohr units
    - Builds the exact coords string expected by the simulator
    """
    atoms = []
    coords_bohr = {}

    if isinstance(geometry, str):
        path = params._resolve_geometry_path(geometry)
        geometry = parse_xyz(path)
        params.geometry_xyz_filepath = path

    if not isinstance(geometry, list):
        raise ValueError("geometry must be a list of dicts or a path to a .xyz file.")

    for idx, entry in enumerate(geometry, start=1):
        if not isinstance(entry, dict) or 'atom' not in entry or 'coord' not in entry:
            raise ValueError("Each geometry entry must be a dict with 'atom' (str) and 'coord' (list of 3 floats).")

        atom = entry['atom']
        coord = entry['coord']

        if len(coord) != 3:
            raise ValueError(f"Coords for atom {atom} must have exactly 3 numbers.")

        atoms.append(atom)
        label = f"{atom}{idx}"
        coords_bohr[label] = np.array(coord, dtype=float)

    # Convert to Bohr if input was in Ångstroms
    if units.lower().startswith('angstrom'):
        factor = 1.8897259886
        coords_bohr = {label: xyz * factor for label, xyz in coords_bohr.items()}
        units = "bohr"

    # Build the exact string format PySCF wants
    coords_str = ""
    for i, atom in enumerate(atoms):
        x, y, z = coords_bohr[f"{atom}{i+1}"]
        coords_str += f" {atom} {x} {y} {z}"
        if i < len(atoms) - 1:
            coords_str += ";"

    return atoms, coords_str.strip(), units


