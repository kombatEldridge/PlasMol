---
orphan: true
---

# Scatter response function driver

`driver: "scatter_response_fxn"`

## Purpose

Chen2010-style **scatter response** workflow: multiple polarized FDTD runs (with/without NP) and probe-point field recording for λ-dependent response analysis.

## When to use

- Reproducing multi-pol / vacuum-vs-NP classical response maps
- Collecting probe-point time series for offline post-processing

## Required JSON

| Section | Role |
| --------- | ------ |
| `settings.driver` | `{"name": "scatter_response_fxn", "probe_points": [...]}` |
| `plasmon` | Cell, source, optional NP |
| `probe_points` | List of `[x,y,z]` (μm) sample locations |

## Typical outputs

- `field_data_{x,y}_{np,vac}.pkl` — probe-point time series for each polarization, with and without the NP
- `dielectric_slice_*.png` — dielectric map of each case
- Plots of the raw fields (`raw_{pol}_fields.png`) and the response (`lambda_chen2010_fig1.png`) in `output/`

## Template

Copy and edit:

```bash
cp templates/template-scatter_response_fxn.json my_run.json
python -m plasmol.main my_run.json -vv -l run.log
```

Source (repo path): `templates/template-scatter_response_fxn.json`

## See also

- [Other Drivers](other.md)
- [All drivers](index.md)
- [Usage](../usage.md) — parameter reference
