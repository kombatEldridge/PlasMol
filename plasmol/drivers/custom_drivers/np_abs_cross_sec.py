# drivers/custom_drivers/np_abs_cross_sec.py
import copy
import logging
import sys
from contextlib import contextmanager
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
from pathlib import Path

import matplotlib.pyplot as plt
import meep as mp
import numpy as np

from plasmol.classical.simulation import SIMULATION
from plasmol.classical.sources import MEEPSOURCE
from plasmol.drivers.custom_drivers.absorption.source_face import source_face_normal_index
from plasmol.utils.logging import setup_logging

logger = logging.getLogger("main")


class PrefixFilter(logging.Filter):
    """Adds a prefix to every log record from that child process."""
    def __init__(self, prefix: str):
        super().__init__()
        self.prefix = prefix

    def filter(self, record):
        record.msg = f"[{self.prefix}] {record.msg}"
        return True


def flux_box_half_width(params):
    """Half the edge of the flux box: nanoparticle radius plus ``flux_padding``."""
    return getattr(params, 'nanoparticle_radius') + getattr(params, 'flux_padding')


def incident_face(params):
    """Flux face the incident plane wave enters through, and the sign of its flux.

    The source plane's zero-size axis is the propagation axis. A source on the
    negative side of the box sends the wave along +axis, through face ``<axis>1``
    with positive flux; a source on the positive side sends it through ``<axis>2``
    with negative flux. Falls back to ``x1`` (+x) with a warning when the source
    is not a plane on one side.
    """
    size = getattr(params, 'plasmon_source_size', None)
    center = getattr(params, 'plasmon_source_center', None)
    axis = None
    if size is not None and center is not None:
        try:
            axis = source_face_normal_index(size)
        except ValueError:
            axis = None
    if axis is None or float(np.asarray(center, dtype=float).reshape(3)[axis]) == 0.0:
        logger.warning(
            "Could not tell the incident direction from the plasmon source "
            f"(center={center}, size={size}); assuming a wave along +x through face x1."
        )
        return "x1", 1.0
    name = "xyz"[axis]
    if float(np.asarray(center, dtype=float).reshape(3)[axis]) < 0:
        return f"{name}1", 1.0
    return f"{name}2", -1.0


def incident_intensity(flux0, half_width, sign=1.0):
    """Incident intensity: flux through one face of the box divided by that face's area (2 r)^2."""
    return sign * np.asarray(flux0, dtype=float) / (2.0 * half_width) ** 2


def efficiencies(params, flux0, scatt_flux, abs_flux, sign=1.0):
    """Absorption and scattering efficiencies, cross section over pi R^2."""
    intensity = incident_intensity(flux0, flux_box_half_width(params), sign)
    radius = getattr(params, 'nanoparticle_radius')
    scatt_cross_section = np.divide(scatt_flux, intensity)
    np_abs_cross_section = np.divide(abs_flux, intensity)
    scatt_eff = scatt_cross_section * (-1) / (np.pi * radius ** 2)
    abs_eff = np_abs_cross_section / (np.pi * radius ** 2)
    return abs_eff, scatt_eff


@contextmanager
def _case_logging(label, log_file):
    """Prefix log records with the case and send print output to the log, for this block only."""
    from plasmol.utils.logging import PRINTLOGGER
    setup_logging(verbose=1, log_file=log_file)
    root = logging.getLogger()
    prefix_filter = PrefixFilter(label)
    root.addFilter(prefix_filter)
    saved = (sys.stdout, sys.stderr)
    sys.stdout = PRINTLOGGER(root, logging.INFO)
    sys.stderr = PRINTLOGGER(root, logging.WARNING)
    try:
        yield root
    finally:
        sys.stdout, sys.stderr = saved
        root.removeFilter(prefix_filter)


def _run_one_case(params, case: str, incident_flux_data=None):
    label = case.upper()
    with _case_logging(label, getattr(params, 'log', None)):
        return _run_one_case_body(params, case, incident_flux_data)


def _run_one_case_body(params, case, incident_flux_data):
    label = case.upper()
    logger = logging.getLogger()
    logger.info(f"Starting {label} simulation...")
    
    nfrq = getattr(params, 'n_flux_freqs')
    p = copy.deepcopy(params)

    # Recreate plasmon NP
    r = flux_box_half_width(p)
    if not case == "empty":
        mat_name = p.nanoparticle_dict["material"]
        p.nanoparticle_material = p._load_meep_material(mat_name)
        p.nanoparticle = mp.Sphere(
            radius=getattr(p, 'nanoparticle_radius'),
            center=mp.Vector3(*getattr(p, 'nanoparticle_center')),
            material=p.nanoparticle_material
        )
        logger.info(f"Nanoparticle geometry recreated")
    
    # Recreate plasmon source
    freq = getattr(p, 'plasmon_source_additional_parameters').get('frequency')
    fwidth = getattr(p, 'plasmon_source_additional_parameters').get('fwidth')
    
    p.plasmon_source_object = MEEPSOURCE(
        source_type=getattr(p, 'plasmon_source_type').lower().strip(),
        source_center=getattr(p, 'plasmon_source_center'),
        source_size=getattr(p, 'plasmon_source_size'),
        component=getattr(p, 'plasmon_source_component'),
        is_integrated=getattr(p, 'plasmon_source_is_integrated'),
        **{k: v for k, v in getattr(p, 'plasmon_source_additional_parameters', {}).items()}
    )

    sim = SIMULATION(p)

    # Define the six flux boxes
    boxes = {}
    for name, center, size in [
        ("x1", mp.Vector3(x=-r), mp.Vector3(0, 2*r, 2*r)),
        ("x2", mp.Vector3(x=+r), mp.Vector3(0, 2*r, 2*r)),
        ("y1", mp.Vector3(y=-r), mp.Vector3(2*r, 0, 2*r)),
        ("y2", mp.Vector3(y=+r), mp.Vector3(2*r, 0, 2*r)),
        ("z1", mp.Vector3(z=-r), mp.Vector3(2*r, 2*r, 0)),
        ("z2", mp.Vector3(z=+r), mp.Vector3(2*r, 2*r, 0)),
    ]:
        boxes[name] = sim.simulation.add_flux(freq, fwidth, nfrq, mp.FluxRegion(center=center, size=size))

    # --- Case-specific logic ---
    if case == "empty":
        incident_flux_data = {}
        sim.run()
        face, sign = incident_face(p)
        freqs = mp.get_flux_freqs(boxes[face])
        flux0 = mp.get_fluxes(boxes[face])
        for name, flux_region in boxes.items():
            incident_flux_data[name] = sim.simulation.get_flux_data(flux_region)
        return {"incident_flux_data": incident_flux_data, "freqs": freqs, "flux0": flux0,
                "incident_face": face, "incident_sign": sign}
    elif case == "scatt":
        for k, b in boxes.items():
            sim.simulation.load_minus_flux_data(b, incident_flux_data[k])
        sim.run()
        scatt_fluxes = {}
        for name, _ in boxes.items():
            scatt_fluxes[name] = mp.get_fluxes(boxes[name])
        scatt_flux = (
            np.asarray(scatt_fluxes["x1"])
            - np.asarray(scatt_fluxes["x2"])
            + np.asarray(scatt_fluxes["y1"])
            - np.asarray(scatt_fluxes["y2"])
            + np.asarray(scatt_fluxes["z1"])
            - np.asarray(scatt_fluxes["z2"])
        )
        return scatt_flux
    elif case == "abs":
        sim.run()
        abs_fluxes = {}
        for name, _ in boxes.items():
            abs_fluxes[name] = mp.get_fluxes(boxes[name])
        abs_flux = (
            np.asarray(abs_fluxes["x1"])
            - np.asarray(abs_fluxes["x2"])
            + np.asarray(abs_fluxes["y1"])
            - np.asarray(abs_fluxes["y2"])
            + np.asarray(abs_fluxes["z1"])
            - np.asarray(abs_fluxes["z2"])
        )
        return abs_flux


def run(params):
    logger.info("===== Starting NP Absorption Driver =====")

    results = {}

    # 1. Run empty simulation
    empty_result = _run_one_case(params, "empty")
    incident_flux_data = empty_result["incident_flux_data"]

    # 2. Run scattering + absorption in parallel
    with ProcessPoolExecutor(max_workers=2) as executor:
        future_scatt = executor.submit(_run_one_case, params, "scatt", incident_flux_data)
        future_abs   = executor.submit(_run_one_case, params, "abs", incident_flux_data)

        failures = {}
        for future in as_completed([future_scatt, future_abs]):
            case = "scatt" if future == future_scatt else "abs"
            try:
                results[case] = future.result()
                logger.info(f"{case.upper()} run completed")
            except Exception as e:
                logger.error(f"{case.upper()} run failed: {e}")
                failures[case] = e

    if failures:
        names = ", ".join(sorted(case.upper() for case in failures))
        raise RuntimeError(
            f"NP cross-section run(s) failed: {names}. No cross sections were written."
        ) from next(iter(failures.values()))

    face = empty_result.get("incident_face", "x1")
    sign = empty_result.get("incident_sign", 1.0)
    logger.info(f"Incident intensity from flux face {face}, area (2 x {flux_box_half_width(params)})^2.")
    abs_eff, scatt_eff = efficiencies(params, empty_result["flux0"], results["scatt"], results["abs"], sign)

    wavelengths = 1/np.asarray(empty_result["freqs"])
    combined_array = np.column_stack((wavelengths, abs_eff, scatt_eff))
    output_filename = 'output_arrays.txt'
    np.savetxt(output_filename, combined_array, delimiter='\t', header='Wavelengths\tAbs\tScatt', comments='')

    data = pd.read_csv(output_filename, delimiter='\t')
    wavelengths = data["Wavelengths"] * 1000
    abs_eff = data["Abs"]
    scatt_eff = data["Scatt"]
    plt.figure(figsize=(10, 6))
    plt.plot(wavelengths, abs_eff, label='Absorption Efficiency')
    plt.plot(wavelengths, scatt_eff, label='Scattering Efficiency')
    plt.plot(wavelengths, abs_eff + scatt_eff, label='Total Efficiency')
    plt.xlabel('Wavelength (nm)')
    plt.ylabel('Efficiency')
    plt.title('Absorption and Scattering Efficiencies')
    plt.legend()
    plt.grid(True)
    plt.savefig('abs_scatt_efficiencies.png')
    plt.close()

    logger.info(f"Arrays saved to {output_filename}")

    if not getattr(params, 'line_fit', True):
        logger.info("Absorption cross section driver finished.")
        return

    # 'Abs', 'Scatt', or 'Ext'
    fit_quantity = 'Abs'
    prominence = 0.05
    energy_range_ev = (1.0, 6.0)

    print(f"Loading CSV: {output_filename}")
    df = pd.read_csv(output_filename, sep='\t')

    wavelength_um = df['Wavelengths'].values
    abs_cross = df['Abs'].values
    scatt_cross = df['Scatt'].values

    energy_ev = 1.23984193 / wavelength_um

    if fit_quantity == 'Abs':
        spectrum = abs_cross
        label = 'Absorption Cross-Section'
    elif fit_quantity == 'Scatt':
        spectrum = scatt_cross
        label = 'Scattering Cross-Section'
    elif fit_quantity == 'Ext':
        spectrum = abs_cross + scatt_cross
        label = 'Extinction (Abs + Scatt)'

    mask = (energy_ev >= energy_range_ev[0]) & (energy_ev <= energy_range_ev[1])
    energy_ev = energy_ev[mask]
    spectrum = spectrum[mask]

    print(f"Fitting {label}")

    peaks_idx, _ = find_peaks(spectrum, prominence=prominence * spectrum.max(), distance=8)
    peak_energies = energy_ev[peaks_idx]

    print(f"Detected {len(peak_energies)} peak(s) at: {peak_energies.round(3)} eV")

    def multi_lorentzian(x, *params):
        offset = params[-1]
        y = offset
        for i in range(0, len(params)-1, 3):
            E0, gamma, A = params[i:i+3]
            y += A * (gamma**2) / ((x - E0)**2 + (gamma/2)**2)
        return y

    p0 = []
    for E_guess in peak_energies:
        p0.extend([E_guess, 0.18, spectrum.max() * 0.7])
    p0.append(0.0)  # offset

    popt, _ = curve_fit(multi_lorentzian, energy_ev, spectrum,
                        p0=p0, bounds=(0, np.inf), maxfev=10000)

    peaks = []
    for i in range(0, len(popt)-1, 3):
        E, gamma, A = popt[i:i+3]
        peaks.append((E, gamma, A))

    peak_list = []
    for E, gamma, A in peaks:
        lambda_nm = 1239.84193 / E
        peak_list.append((E, gamma, A, lambda_nm))

    peak_list.sort(key=lambda x: x[3])

    print("=== ALL FITTED PEAKS ===")
    print("Peak |   E (eV)   |  λ (nm)   |   γ (eV)   |   Amp    |   gamma_p_eV")
    print("-" * 70)

    for idx, (E, gamma, A, lambda_nm) in enumerate(peak_list):
        print(f"{idx:4d} | {E:8.4f}   | {lambda_nm:7.1f}   | {gamma:8.4f}   | {A:8.4f} | {gamma:8.4f} ")

    print("-" * 70)

    plt.figure(figsize=(11, 6))
    plt.plot(energy_ev, spectrum, 'b-', label=f'Raw {label}', lw=2)

    x_fit = np.linspace(energy_ev.min(), energy_ev.max(), 2000)
    y_fit = multi_lorentzian(x_fit, *popt)
    plt.plot(x_fit, y_fit, 'k--', label='Total fit', lw=2.2)

    offset = popt[-1]
    for idx, (E, gamma, A, lambda_nm) in enumerate(peak_list):
        y_comp = A * (gamma**2) / ((x_fit - E)**2 + (gamma/2)**2)
        plt.plot(x_fit, y_comp + offset, '--', lw=1.6,
                label=f'Peak {idx} (λ={lambda_nm:.0f} nm)')

    plt.xlabel('Energy (eV)')
    plt.ylabel(label + ' (arb. units)')
    plt.title(f'Au NP Plasmon Fit — {Path(output_filename).stem}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('plasmon_multi_peak_fit.png', dpi=400)
    plt.close()

    logger.info("Absorption cross section driver finished.")
