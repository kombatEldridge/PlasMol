# Core-Hole Dynamics (SCH / DCH)

Sudden single and double core-hole initial conditions are a **molecule** feature: put a `molecule.core_hole` block on a `quantum`, `absorption`, or `plasmol` run. PlasMol ionizes the listed MOs without re-SCF, propagates with the usual RT-TDDFT stack, and tracks hole occupations on the **neutral** MO basis.

The dedicated **`core_hole` driver** does **not** propagate. It only surveys each listed MO by PySCF atom index and shell (`1s`, `2p`, …) so you can choose which orbital to ionize, then exits.

The name is **`core_hole`**, not “DCH”: the same subsection covers **SCH** (single core-hole), **DCH** (double core-hole on one MO), and two simultaneous single holes on different MOs.

## Motivation

Core-ionized states are the starting point for X-ray spectroscopies and many pump–probe scenarios. PlasMol builds a **sudden** core hole from a neutral ground-state SCF, freezes the neutral MO basis for analysis, and propagates the open-shell density in time—optionally under an external field—while logging which orbitals carry the hole.

## Sudden approximation

1. **Neutral SCF** — Closed- or open-shell DFT on the user geometry (charge/spin as given).
2. **Freeze neutral MOs** — Store neutral coefficients and occupations as the projection basis for later analysis.
3. **Remove electrons without re-SCF** — For each entry in `mo_removal_index_dict`, zero the requested number of electrons (1 or 2) on that MO index (0-based) using a maximum-overlap / `mom_occ` style occupation set.
4. **Adjust charge and spin** on the PySCF molecule object and rebuild. A singlet DCH stays restricted (RKS); SCH and two-site holes switch to UKS.
5. **Propagate** with the usual RT-TDDFT stack (default Magnus2). The density is **not** re-optimized after ionization; the initial condition is intentionally non-stationary.

This is the default, `"initial_state": "sudden"`. Set `"initial_state": "relaxed"` to start from the self-consistent ion instead (next section).

## Initial state: `sudden` or `relaxed`

`molecule.core_hole.initial_state` chooses the density the propagation starts from.

| Value | Initial density |
| ----- | --------------- |
| `"sudden"` (default) | Neutral MOs with the listed spin orbitals emptied, no re-SCF. Not stationary: the remaining electrons respond to the hole during the propagation. Unchanged from earlier versions. |
| `"relaxed"` | After the sudden step, the ion (new charge and spin) is re-optimized with the maximum-overlap method (MOM / ΔSCF, `pyscf.scf.addons.mom_occ`), starting from the sudden density with the neutral MOs as the reference. The emptied core spin orbitals stay empty; every other orbital relaxes. The result is a stationary point of the ion's Kohn–Sham equations, so with no field the density should stay constant apart from numerical drift. |

For `"relaxed"`, PlasMol reorders the relaxed orbitals so the core-hole occupation vector (the neutral occupations with the hole spin orbitals set to 0) builds the relaxed density: each hole index gets the empty relaxed orbital that overlaps most with the neutral MO that was ionized. The log reports the sudden and relaxed energies, the relaxation energy, $N_\alpha$, $N_\beta$, and that overlap. The run stops with an error if MOM does not converge in 200 cycles (`conv_tol` is the smaller of the SCF value and $10^{-10}$). Hole occupations are still logged on the neutral MOs, so the $t=0$ row of a relaxed run is not exactly 0 or 1: it shows how far the relaxed orbitals are from the neutral ones.

A relaxed run with no field is a control: any growth in its dipole or hole occupations comes from numerical noise being amplified, not from the sudden-ionization breathing. Add a weak `molecule.source` kick to seed it deliberately.

On a checkpoint resume the relaxation is recomputed while the molecule is built, then replaced by the saved orbitals, as for the sudden state.

`molecule.charge` and `molecule.spin` are the molecule **before** the hole, not the ion the hole produces. PlasMol runs the SCF on those values, then changes charge and spin itself. A double core hole on sodium starts from neutral Na, so the input is `"charge": 0` and `"spin": 1` (one unpaired 3s electron). Do not put the Na²⁺ charge (`2`) in the `molecule` block: that would converge the dication and then remove two more electrons.

The table is what PlasMol sets after the removal, for a parent of spin $S_0$:

| Mode | `mo_removal_index_dict` | Charge after the hole | Spin after the hole |
| ------ | ------------------------- | -------- | ------ |
| SCH | `{i: 1}` | $+1$ | $S_0 + 1$ |
| DCH (one MO) | `{i: 2}` | $+2$ | $S_0$ (closed double hole) |
| Two SCH | `{i: 1, j: 1}` | $+2$ | $S_0 + 2$ |

A singlet DCH (`{i: 2}` on a spin-0 parent) stays **closed-shell (RKS)**, which is what stock NWChem DFT / RT-TDDFT does for `mult 1` without `odft`. SCH and two-site holes **force UKS** so α/β channels can describe the unpaired hole.

## JSON: `molecule.core_hole`

Production SCH/DCH is enabled by the subsection, not by the driver name. Use `"driver": "quantum"` (field-free or with a molecule source), `"absorption"` (spectra, including hybrid NP+molecule), or omit the driver on a molecule-only / hybrid input.

```json
{
  "settings": {
    "dt": 0.05,
    "t_end": 200,
    "driver": "quantum"
  },
  "molecule": {
    "geometry": [{"atom": "C", "coord": [0.0, 0.0, 0.0]}, {"atom": "O", "coord": [0.0, 0.0, 1.13]}],
    "geometry_units": "angstrom",
    "charge": 0,
    "spin": 0,
    "basis": "6-311G*",
    "xc": "PBE0",
    "propagator": {
      "type": "magnus2"
    },
    "core_hole": {
      "mo_removal_index_dict": {"0": 2},
      "mo_occ_filepath": "mo_occ.csv",
      "watch_indices": [21, 22, 23, 24],
      "filter_by_amplitude": false,
      "amplitude_threshold": 0.2
    }
  },
  "files": {
    "field_e_filepath": "field_e.csv",
    "field_p_filepath": "field_p.csv",
    "spectra_e_vs_p_filepath": "output.png"
  }
}
```

| Key | Description |
| ----- | ------------- |
| `mo_removal_index_dict` | **Required.** Map of 0-based MO index → electrons to remove: `1` (the α electron), `2` (both), a spin label (`"alpha"`/`"a"` or `"beta"`/`"b"`), or a list of one or two labels (`["alpha", "beta"]`). JSON keys may be strings. |
| `mo_occ_filepath` | **Required** for propagation. CSV of time-dependent hole occupations. Absorption copies write this file next to that direction's field CSVs (`x_dir/`, `fields/`, …). |
| `watch_indices` | Optional list of MO indices to include in the final plot (logging always covers 0 … LUMO+1). |
| `filter_by_amplitude` | If true, plot only MOs whose peak-to-peak hole amplitude exceeds the threshold. |
| `amplitude_threshold` | Amplitude cutoff (default 0.2). |
| `initial_state` | `"sudden"` (default) or `"relaxed"` (MOM/ΔSCF-relaxed ion with the same spin orbitals empty). See [Initial state](#initial-state-sudden-or-relaxed). Ignored by the survey driver. |

A molecule source is optional for field-free DCH: omitted `molecule.source` is a zero field. Hybrid runs still use the Meep field at the molecule; RT-TDDFT is called even when $|\mathbf{E}|$ is below `tolerance_field_e` so the hole can evolve with no plasmon drive.

Older inputs that put these keys on `settings.driver` (including `core_hole_mo_occ_filepath`) or under `additional_parameters` are rewritten onto `molecule.core_hole` with a warning.

## Hole occupation logging

After each RT-TDDFT step the driver projects the current density onto the **neutral** MOs and records the hole occupation $h_k(t)$. The row at $t = 0$ is the sudden-hole state before any step, so its occupations are exact 0 or 1 in the neutral basis. Every later row is stamped with the time the propagated state reached, the same clock as the dipole file: the first propagated row is at $t = \Delta t$.

**Closed-shell (singlet DCH).** PySCF’s RKS density is the total density (occupations 0 or 2). The logged number is the Nascimento / NWChem closed-shell $P$ (occupations 0 or 1):

$$
n_k(t)=\tfrac12\bigl[C_n^\dagger S\,D_{\mathrm{AO}}(t)\,S\,C_n\bigr]_{kk},\qquad
h_k(t)=\tfrac12 n_k^{(0)}-n_k(t).
$$

A double hole on MO 0 starts near $h_0\approx 1$.

**Open-shell (SCH / two-site holes).** Each spin is already 0 or 1; the log is the α+β sum, so a single hole starts near $h\approx 1$.

The final PNG is written next to `mo_occ_filepath` (same basename).

A field-free run writes an all-zero `field_e.csv`. In that case the `spectra_e_vs_p_filepath` plot shows only the induced dipole, one panel per component, instead of the field-vs-dipole pair.

## Survey driver (`settings.driver: "core_hole"`)

The `core_hole` driver always runs the MO-contribution survey and **exits** (no ionization, no time loop). List candidate MOs in `molecule.core_hole.mo_removal_index_dict` (electron counts are ignored; more than two MOs are allowed):

```json
{
  "settings": {
    "dt": 0.05,
    "t_end": 1.0,
    "driver": "core_hole"
  },
  "molecule": {
    "geometry": [{"atom": "C", "coord": [0.0, 0.0, 0.0]}, {"atom": "O", "coord": [0.0, 0.0, 1.13]}],
    "geometry_units": "angstrom",
    "charge": 0,
    "spin": 0,
    "basis": "sto3g",
    "xc": "pbe0",
    "core_hole": {
      "mo_removal_index_dict": {"0": 2, "1": 2, "2": 2}
    }
  }
}
```

PlasMol builds the **neutral** molecule and prints a Mulliken weight for each PySCF shell on each atom (angular components of that shell summed). Shells at or below 1% are omitted. The same rows are written to `mo_survey.txt` (`mo_index`, `atom_index`, `element`, `shell`, `contribution_percent`). Then switch `driver` to `quantum` or `absorption` and add `mo_occ_filepath` for the production run.

## Checkpointing

Molecule-only quantum (and molecule-only absorption) core-hole runs support the usual [checkpoint](checkpointing.md) machinery. The MO-occupation CSV is embedded in the checkpoint NPZ so restarts restore both the electronic state and the occupation history. Hybrid plasmon runs cannot be checkpointed.

## Implementation map

| Piece | Location |
| ------- | ---------- |
| Survey driver | `plasmol/drivers/custom_drivers/core_hole.py` |
| Sudden ionization | `remove_core_electrons` in `plasmol/quantum/core_hole.py` (when `molecule.core_hole` is set) |
| Relaxed initial state | `_relax_core_hole` in `plasmol/quantum/core_hole.py` (`initial_state: "relaxed"`) |
| MO logging | `update_mo_occupations`, `setup_core_hole_mo_logging` in `plasmol/quantum/core_hole.py` |
| Validation | `PARAMS` / `has_core_hole` when `molecule.core_hole` is present |
| Plotting | `maybe_plot_core_hole_occupations` from quantum / plasmol / absorption workers |

## See also

- [Auger decay](auger_decay.md) — why this propagation cannot refill a core hole
- [Usage](usage.md) — full parameter tables
- [Checkpointing](checkpointing.md) — snapshots and resume
- [Tutorials](tutorials.md) — walkthroughs
- [Theory & Methodology](methodology.md) — hybrid FDTD–RT-TDDFT loop
