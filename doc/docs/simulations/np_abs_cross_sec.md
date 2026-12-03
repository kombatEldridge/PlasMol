---
orphan: true
---

# NP absorption cross-section driver

`driver: "np_abs_cross_sec"`

## Purpose

Classical **absorption, scattering, and extinction** efficiencies for a spherical nanoparticle using Meep flux boxes (Mie-type diagnostics).

## When to use

- NP plasmon resonance scans without a molecule
- Comparing materials / radii / host indices

## Required JSON

| Section | Role |
| --------- | ------ |
| `settings.driver` | `{"name": "np_abs_cross_sec", ...}` |
| `plasmon` | Cell, broadband source, nanoparticle |
| Driver keys | `n_flux_freqs`, `flux_padding`, optional `line_fit` |
| `additional_parameters` | Optional `decay_stop` / `decay_threshold` |

## Typical outputs

- `output_arrays.txt` — columns `Wavelengths`, `Abs`, `Scatt` (efficiencies)
- `abs_scatt_efficiencies.png` — absorption and scattering efficiency spectra
- `plasmon_multi_peak_fit.png` — multi-peak Lorentzian fit, only with `"line_fit": true`

Efficiencies are cross sections divided by $\pi R^2$. The incident intensity is the flux through the face of the flux box that the source wave enters, divided by that face's area $(2(R+p))^2$, where $p$ is `flux_padding`.

## Template

Copy and edit:

```bash
cp templates/template-np_abs_cross_sec.json my_run.json
python -m plasmol.main my_run.json -vv -l run.log
```

Source (repo path): `templates/template-np_abs_cross_sec.json`

## See also

- [Other Drivers](other.md)
- [All drivers](index.md)
- [Usage](../usage.md) — parameter reference
