"""params_helpers/has_core_hole.py — gate `has_core_hole`.
"""

import logging

logger = logging.getLogger("main")

_CORE_HOLE_SECTION_KEYS = frozenset({
    'mo_removal_index_dict',
    'mo_occ_filepath',
    'watch_indices',
    'filter_by_amplitude',
    'amplitude_threshold',
    'initial_state',
})

# Allowed values of molecule.core_hole.initial_state (see quantum/core_hole.py).
CORE_HOLE_INITIAL_STATES = ('sudden', 'relaxed')


_SPIN_ALIASES = {
    'alpha': 0, 'a': 0, 'α': 0, 'up': 0,
    'beta': 1, 'b': 1, 'β': 1, 'down': 1,
}
_SPIN_NAMES = ('alpha', 'beta')


def _parse_spin_label(raw, key):
    """Map one spin label ('alpha'/'a'/'beta'/'b', case-insensitive) to 0 or 1."""
    if isinstance(raw, str):
        idx = _SPIN_ALIASES.get(raw.strip().lower())
        if idx is not None:
            return idx
    raise ValueError(
        f"Core-hole 'mo_removal_index_dict' spin label {raw!r} for MO {key} is not "
        "recognized. Use 'alpha' (or 'a') or 'beta' (or 'b')."
    )


def _coerce_mo_removal_index_dict(mo_dict):
    """Parse the JSON mapping into electron counts and spin channels.

    Each value may be:
      * an integer 1 or 2 (legacy): 1 → remove the α electron,
        2 → remove both the α and β electrons;
      * a spin label, "alpha"/"a" or "beta"/"b": remove one electron of that spin;
      * a list of distinct spin labels, e.g. ["alpha", "beta"]: remove one
        electron of each listed spin.

    Returns
    -------
    counts : dict[int, int]
        {MO index: electrons removed (1 or 2)}.
    spins : dict[int, list[int]]
        {MO index: sorted spin channels removed (0 = α, 1 = β)}.
    """
    if mo_dict is None:
        raise ValueError(
            "Core-hole requires 'mo_removal_index_dict' on molecule.core_hole "
            "(dict mapping 0-based MO index → electrons to remove, e.g. {\"0\": 2}, "
            "{\"0\": \"beta\"}, or {\"0\": [\"alpha\", \"beta\"]})."
        )
    if not isinstance(mo_dict, dict) or len(mo_dict) == 0:
        raise ValueError(
            "Core-hole 'mo_removal_index_dict' must be a non-empty dictionary "
            "mapping MO indices to 1, 2, a spin label, or a list of spin labels."
        )

    counts = {}
    spins = {}
    for raw_key, raw_val in mo_dict.items():
        try:
            key = int(raw_key)
        except (TypeError, ValueError) as e:
            raise ValueError(
                f"Core-hole 'mo_removal_index_dict' key {raw_key!r} must be an integer "
                f"0-based MO index, got {type(raw_key).__name__}."
            ) from e
        if key < 0:
            raise ValueError(
                f"Core-hole 'mo_removal_index_dict' key {key} must be a non-negative 0-based MO index."
            )
        if key in counts:
            raise ValueError(
                f"Core-hole 'mo_removal_index_dict' has duplicate MO index {key}."
            )

        if isinstance(raw_val, bool):
            raise ValueError(
                f"Core-hole 'mo_removal_index_dict' value for MO {key} must be 1, 2, "
                f"a spin label, or a list of spin labels, got {raw_val!r}."
            )
        if isinstance(raw_val, str):
            channels = [_parse_spin_label(raw_val, key)]
        elif isinstance(raw_val, (list, tuple)):
            if len(raw_val) not in (1, 2):
                raise ValueError(
                    f"Core-hole 'mo_removal_index_dict' spin list for MO {key} must have "
                    f"1 or 2 entries, got {list(raw_val)!r}."
                )
            channels = [_parse_spin_label(v, key) for v in raw_val]
            if len(set(channels)) != len(channels):
                raise ValueError(
                    f"Core-hole 'mo_removal_index_dict' spin list for MO {key} repeats a "
                    f"spin ({list(raw_val)!r}); an MO holds at most one electron per spin."
                )
        else:
            try:
                val = int(raw_val)
            except (TypeError, ValueError) as e:
                raise ValueError(
                    f"Core-hole 'mo_removal_index_dict' value for MO {key} must be 1, 2, "
                    f"a spin label, or a list of spin labels, got {raw_val!r}."
                ) from e
            if val != raw_val or val not in (1, 2):
                raise ValueError(
                    f"Core-hole 'mo_removal_index_dict' value for MO {key} must be 1 or 2, got {raw_val!r}."
                )
            channels = [0] if val == 1 else [0, 1]

        spins[key] = sorted(channels)
        counts[key] = len(channels)
    return counts, spins


def describe_removal(spins):
    """Human-readable form of {MO: [spin channels]}, e.g. 'MO 0 (α, β)'."""
    sym = ('α', 'β')
    return ', '.join(
        f"MO {mo} ({', '.join(sym[s] for s in chans)})" for mo, chans in spins.items()
    )


def check(params):
    """Check that parameters for this section are consistent and free of errors.

    Validate required fields, types/ranges, and cross-parameter constraints so
    that invalid input is rejected before any derived objects are built.
    """

    self = params
    is_survey = getattr(self, 'driver_str', None) == 'core_hole'
    if not is_survey and not getattr(self, 'has_core_hole', False):
        return

    section = getattr(self, 'core_hole_dict', None)
    if isinstance(section, dict):
        unknown = sorted(k for k in section if k not in _CORE_HOLE_SECTION_KEYS)
        if unknown:
            raise ValueError(
                f"Unknown key(s) in molecule.core_hole: {unknown}. "
                f"Allowed: {sorted(_CORE_HOLE_SECTION_KEYS)}."
            )

    coerced, coerced_spins = _coerce_mo_removal_index_dict(
        getattr(self, 'mo_removal_index_dict', None)
    )

    initial_state = getattr(self, 'core_hole_initial_state', None)
    if initial_state is None:
        initial_state = 'sudden'
    if not isinstance(initial_state, str) or \
            initial_state.strip().lower() not in CORE_HOLE_INITIAL_STATES:
        raise ValueError(
            f"molecule.core_hole.initial_state must be one of "
            f"{list(CORE_HOLE_INITIAL_STATES)}, got {initial_state!r}."
        )
    self.core_hole_initial_state = initial_state.strip().lower()
    self.mo_removal_index_dict = coerced
    self.mo_removal_spin_dict = coerced_spins

    if is_survey:
        # Survey driver: report atom and shell contributions and exit. Do not ionize.
        if getattr(self, 'core_hole_mo_occ_filepath', None):
            logger.warning(
                "The core_hole driver only surveys MO atom and shell contributions. "
                "molecule.core_hole.mo_occ_filepath is ignored; use driver "
                "'quantum' or 'absorption' for sudden SCH/DCH."
            )
        if self.core_hole_initial_state != 'sudden':
            logger.warning(
                "The core_hole driver does not ionize; "
                "molecule.core_hole.initial_state is ignored."
            )
        self.has_core_hole = False
        self.force_open_shell = False
        logger.info(
            f"Core-hole MO contribution survey: will report atom and shell contributions "
            f"for MOs {list(coerced.keys())} and exit before propagation."
        )
        return

    if len(coerced) not in (1, 2):
        raise ValueError(
            "Core-hole 'mo_removal_index_dict' must contain one or two MO indices "
            "(one MO with 2 e⁻ → DCH; two MOs with 1 e⁻ each → two SCH; "
            "one MO with 1 e⁻ → SCH). Use driver 'core_hole' to survey more MOs."
        )
    n_holes = sum(coerced.values())
    if n_holes not in (1, 2):
        raise ValueError(
            f"Core-hole 'mo_removal_index_dict' must remove 1 or 2 electrons total, got {n_holes}."
        )
    if len(coerced) == 2 and any(v != 1 for v in coerced.values()):
        raise ValueError(
            "When two MOs are listed in 'mo_removal_index_dict', each value must be 1 "
            "(one electron removed from each MO)."
        )
    if len(coerced) == 1 and n_holes == 2:
        mode = "double hole on one MO (DCH)"
    elif len(coerced) == 1 and n_holes == 1:
        mode = "single hole on one MO (SCH)"
    else:
        mode = "single hole on each of two MOs"
    # SCH / two-site holes need α/β channels. A singlet DCH ({i: 2})
    # stays restricted, matching NWChem DFT/RT-TDDFT (no odft, mult 1).
    parent_open = getattr(self, 'molecule_spin', 0) != 0
    removal_str = describe_removal(coerced_spins)
    if mode == "double hole on one MO (DCH)" and not parent_open:
        self.force_open_shell = False
        logger.debug(
            f"Core-hole mode: {removal_str} ({mode}); closed-shell (RKS) propagation."
        )
    else:
        self.force_open_shell = True
        logger.debug(
            f"Core-hole mode: {removal_str} ({mode}); forcing open-shell (UKS) calculation."
        )
    logger.info(f"Core-hole electrons to remove: {removal_str}.")
    logger.info(
        f"Core-hole initial state: {self.core_hole_initial_state}"
        + (" (neutral MOs, holes emptied, no re-SCF)."
           if self.core_hole_initial_state == 'sudden'
           else " (MOM/Delta-SCF re-optimized ion, holes kept empty).")
    )

    watch = getattr(self, 'core_hole_watch_indices', None)
    if watch is not None:
        if not isinstance(watch, list) or len(watch) == 0:
            raise ValueError(
                "Core-hole 'watch_indices' must be a non-empty list of 0-based MO "
                "indices to plot, or omitted to plot all logged MOs."
            )
        coerced_watch = []
        for raw in watch:
            try:
                idx = int(raw)
            except (TypeError, ValueError) as e:
                raise ValueError(
                    f"Core-hole 'watch_indices' entry {raw!r} must be an integer "
                    f"0-based MO index."
                ) from e
            if idx < 0:
                raise ValueError(
                    f"Core-hole 'watch_indices' entry {idx} must be a non-negative "
                    f"0-based MO index."
                )
            coerced_watch.append(idx)
        self.core_hole_watch_indices = coerced_watch
        logger.debug(f"Core-hole plot MO indices (watch_indices): {coerced_watch}")

    if not getattr(self, 'core_hole_mo_occ_filepath', None):
        raise ValueError(
            "molecule.core_hole requires 'mo_occ_filepath' for sudden SCH/DCH "
            "(CSV of time-dependent hole occupations)."
        )


def form(params):
    """Build derived attributes and objects for this section.

    Turn validated parameters into runtime values (e.g. Meep/quantum objects,
    path strings, flags) used by the rest of the simulation.
    """

    return

