# Quantum driver

`driver: "quantum"` (or molecule-only input)

## Purpose

**Real-time TDDFT** of an isolated molecule driven by an analytic field (kick or pulse). No Meep.

## When to use

- Field-driven molecular dynamics of the density (not spectrum post-processing — use [absorption](absorption.md) for spectra)
- Checkpointed long pure-quantum runs

## Required JSON

| Section | Role |
| --------- | ------ |
| `settings` | `dt`, `t_end` |
| `molecule` | Geometry, basis, xc, propagator, **source** (optional for field-free `molecule.core_hole`) |
| `molecule.core_hole` | Optional sudden SCH/DCH + hole-occupation CSV |
| `files` | Field CSVs, optional checkpoint |

Molecule source requires full kick/pulse fields (unlike Fourier minimal kick defaults).

## Typical outputs

- `field_e.csv` / `field_p.csv` — drive and induced dipole
- `field_e_vs_p.png` (or `spectra_e_vs_p_filepath`) — E vs μ plot; only μ when the field is zero at every time (e.g. a field-free core hole)
- Optional `checkpoint.npz` during the run. A successful finish keeps `final-checkpoint.npz` and removes the periodic snapshot.

## Template

Copy and edit:

```bash
cp templates/template-quantum.json my_run.json
python -m plasmol.main my_run.json -vv -l run.log
```

Source (repo path): `templates/template-quantum.json`

## See also

- [All drivers](index.md)
- [Usage](../usage.md) — parameter reference
- [Checkpointing](../checkpointing.md) — snapshots and resume
