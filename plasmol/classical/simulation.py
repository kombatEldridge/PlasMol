import os
import logging
import meep as mp
import numpy as np
from pathlib import Path
from plasmol.utils import constants
from plasmol.utils.csv import update_csv, init_csv
from plasmol.quantum.core_hole import update_mo_occupations
from plasmol.quantum.propagation import propagation
from plasmol.classical.meep_verbosity import meep_io_context, meep_quiet_run

FIELD_COMPONENT_MAP = {"x": mp.Ex, "y": mp.Ey, "z": mp.Ez}

class SIMULATION:
    def __init__(self, params):
        # set all key values that are in params as key values for self
        for key, value in params.__dict__.items():
            setattr(self, key, value)
        
        self.plasmon_resolution = round(self.plasmon_courant / (self.dt / constants.convertTimeMeep2Atomic))
        self.dt_meep = self.dt / constants.convertTimeMeep2Atomic
        self.t_end_meep = self.t_end / constants.convertTimeMeep2Atomic

        logging.info(f"Initializing simulation with a resolution of {self.plasmon_resolution} pixels/μm ==> {1/self.plasmon_resolution:.6f} μm/pixel")

        # Key = integer step index (step = round(t / dt_meep)), Value = induced dipole (au)
        self.measured_dipole_response = {component: {} for component in self.xyz}

        self.map_direction_to_digit = {'x': 0, 'y': 1, 'z': 2}
        self.char_to_field = {'x': mp.Ex, 'y': mp.Ey, 'z': mp.Ez}

        with meep_io_context(getattr(self, 'verbose', 1)):
            self.sources_list = []
            if self.has_molecule and self.plasmol_back_propagation:
                for comp, field in zip(self.xyz, [mp.Ex, mp.Ey, mp.Ez]):
                    src_func = lambda t, c=comp: self._get_dipole_response(c, t)
                    self.sources_list.append(
                        mp.Source(
                            mp.CustomSource(src_func=src_func, is_integrated=True),
                            center=self.plasmol_molecule_position,
                            component=field
                        )
                    )
                logging.debug("Emitter for the molecule added to simulation")

            if self.has_plasmon_source:
                self.sources_list.append(self.plasmon_source_object.source)

            self.pmlList = [mp.PML(thickness=self.plasmon_pml_thickness)]
            self.nanoparticle = [self.nanoparticle] if getattr(self, 'nanoparticle', None) else []
            self.default_material = mp.Medium(index=self.plasmon_surrounding_material_index)

            self.simulation = mp.Simulation(
                resolution=self.plasmon_resolution,
                cell_size=self.cell_volume,
                boundary_layers=self.pmlList,
                sources=self.sources_list,
                symmetries=self.plasmon_symmetries,
                geometry=self.nanoparticle,
                default_material=self.default_material
            )

    def _get_step(self, t_meep: float) -> int:
        """Convert Meep time (in Meep units) to nearest integer step index."""
        return round(t_meep / self.dt_meep)

    def _get_dipole_response(self, component: str, t_meep: float):
        """
        Helper to get dipole response for a component at time t (in Meep units).
        Uses integer step index for perfect numerical stability.
        """
        step = self._get_step(t_meep)
        value_au = self.measured_dipole_response[component].get(step, 0.0)
        value_meep = value_au * constants.convertMomentAtomic2Meep

        if not np.isclose(value_au, 0.0):
            logging.debug(f"Getting dipole for {component} at step {step} "
                        f"(t={t_meep*constants.convertTimeMeep2Atomic:.6f} au). "
                        f"Emitting {value_au:.6e} au")
            
        return value_meep

    def _get_electric_field(self, sim, loc):
        """
        Extracts electric field at molecule position.
        """
        t_au = sim.meep_time() * constants.convertTimeMeep2Atomic
        logging.debug(f"Getting Electric Field at the specified position at time {round(t_au, 4)} au")

        field_e = {}
        for comp in self.xyz:
            field = sim.get_array(component=self.char_to_field[comp], center=loc, size=mp.Vector3(1E-10, 1E-10, 1E-10)).mean()
            field_e[comp] = field * constants.convertFieldMeep2Atomic
        return field_e
        
    def _call_propagation(self, sim):
        """
        Calls RT-TDDFT calculations if the electric field exceeds the response cutoff.
        Stores induced dipole using integer step indices.
        """
        field_e = self._get_electric_field(sim, self.plasmol_molecule_position)
        current_t_meep = sim.meep_time()
        current_step = self._get_step(current_t_meep)

        timestamp_au = round((current_t_meep + self.dt_meep) * constants.convertTimeMeep2Atomic, self.time_rounding_decimals)

        field_triggers = any(
            abs(field_e[comp]) >= self.plasmon_tolerance_field_e for comp in self.xyz
        )
        if field_triggers or getattr(self, 'has_core_hole', False):
            current_time_au = round(
                current_t_meep * constants.convertTimeMeep2Atomic,
                self.time_rounding_decimals,
            )
            logging.debug(f"Calling propagator at time {current_time_au} au (step {current_step})")

            eArr = [field_e[c] for c in self.xyz]
            logging.debug(f'Electric field given to propagator: {eArr} in au')

            # Required by quantum.propagation (same as drivers/quantum.py each step).
            self.molecule_propagator_params['current_time'] = current_time_au

            ind_dipole = propagation(
                params=self.molecule_propagator_params,
                molecule=self.molecule,
                exc=eArr,
                propagator=self.molecule_propagator
            )
            logging.debug(f"Propagation calculation results: {ind_dipole} in au")

            # Store the new dipole for the next step(s) that Meep's CustomSource may query
            next_step = current_step + 1
            for comp, digit in self.map_direction_to_digit.items():
                self.measured_dipole_response[comp][next_step] = ind_dipole[digit]
                # Extra safety for any internal half-step queries
                self.measured_dipole_response[comp][next_step + 1] = ind_dipole[digit]

            update_csv(self.field_p_filepath, timestamp_au, *ind_dipole)
        else:
            update_csv(self.field_p_filepath, timestamp_au, 0.0, 0.0, 0.0)

        # Always write electric field to CSV in atomic units
        update_csv(self.field_e_filepath, timestamp_au, field_e['x'], field_e['y'], field_e['z'])

    def _record_field_only(self, sim):
        """
        Record E at the molecule position without quantum propagation.

        Used by Fourier vacuum-reference runs (no NP, no molecule) to collect
        the incident field E_inc for μ(ω)/E_inc(ω) deconvolution.
        """
        field_e = self._get_electric_field(sim, self.plasmol_molecule_position)
        current_t_meep = sim.meep_time()
        timestamp_au = round(
            (current_t_meep + self.dt_meep) * constants.convertTimeMeep2Atomic,
            self.time_rounding_decimals,
        )
        update_csv(self.field_e_filepath, timestamp_au, field_e['x'], field_e['y'], field_e['z'])

    def _record_probe_fields(self, sim):
        timestamp_au = round(sim.meep_time() * constants.convertTimeMeep2Atomic, self.time_rounding_decimals)
        for i, point in enumerate(self.probe_points):
            field_e_point = self._get_electric_field(sim, point)
            self.field_data[str(point)].append((timestamp_au, field_e_point['x'], field_e_point['y'], field_e_point['z']))
            field_e_filepath = Path(self.field_e_filepath).with_suffix('')
            update_csv(f"{field_e_filepath}_{i}.csv", timestamp_au, field_e_point['x'], field_e_point['y'], field_e_point['z'])

    def _report_progress(self, sim):
        current_step = self._get_step(sim.meep_time())
        if current_step not in self._progress_report_indices:
            return
        if current_step in self._progress_reported:
            return

        self._progress_reported.add(current_step)
        percent = min(100, int(round(current_step / self._progress_total_steps * 100)))
        nd = self.time_rounding_decimals
        t_au = round(sim.meep_time() * constants.convertTimeMeep2Atomic, nd)
        t_end = round(self.t_end, nd)
        logging.info(
            f"Simulation progress: {percent}% done "
            f"({current_step}/{self._progress_total_steps} steps || {t_au:.{nd}f}/{t_end:.{nd}f} au)"
        )

    def run(self):
        """
        Runs the Meep simulation and generates a GIF of the electric field evolution if configured.
        """
        logging.info("Meep simulation started.")
        cwd = os.getcwd()
        if getattr(self, 'has_core_hole', False):
            # The sudden-hole state before any step. Each later row is stamped
            # with the time the propagated state reached.
            update_mo_occupations(self.molecule, 0.0)

        try:
            self._progress_total_steps = max(1, round(self.t_end_meep / self.dt_meep))
            self._progress_report_indices = {
                int(round(p / 100 * self._progress_total_steps)) for p in range(0, 101, 10)
            }
            self._progress_reported = set()
            
            max_time = self.t_end_meep - self.dt_meep
            decay_stop = max_time
            stop_reason = None
            stop_time_au = None

            if getattr(self, 'decay_stop', False):
                msap = getattr(self, 'plasmon_source_additional_parameters', {}) or {}
                frequency = msap.get("frequency")
                if frequency is None and msap.get("wavelength") is not None:
                    frequency = 1 / msap["wavelength"]
                decay_dt = max(self.dt_meep, 1.0 / frequency)
                decay_component = FIELD_COMPONENT_MAP[self.plasmon_source_component.lower().strip()]

                def track_decay(decay_fn):
                    def wrapped(sim):
                        nonlocal stop_reason, stop_time_au
                        if decay_fn(sim):
                            stop_reason = "decay"
                            stop_time_au = sim.meep_time() * constants.convertTimeMeep2Atomic
                            return True
                        return False
                    return wrapped

                decay_stop = track_decay(mp.stop_when_fields_decayed(
                    dt=decay_dt,
                    c=decay_component,
                    pt=mp.Vector3(*self.plasmon_source_center),
                    decay_by=self.decay_threshold,
                ))

            run_functions = [
                mp.at_every(self.dt_meep, self._report_progress),
                mp.at_beginning(self._report_progress),
            ]
            if self.has_images:
                from plasmol.utils.gif import clear_directory
                clear_directory(self.images_dir_name)
                self.simulation.use_output_directory(self.images_dir_name)
                self.images_args += " -0z0"
                run_functions.append(mp.at_every(self.images_timesteps_between * self.dt_meep, mp.output_png(mp.Ez, self.images_args)))
                run_functions.append(mp.at_beginning(mp.output_png(mp.Ez, self.images_args)))

            if self.has_molecule:
                run_functions.append(mp.at_every(self.dt_meep, self._call_propagation))
                run_functions.append(mp.at_beginning(self._call_propagation))
            elif getattr(self, 'record_field_only', False):
                if not hasattr(self, 'plasmol_molecule_position') or self.plasmol_molecule_position is None:
                    raise ValueError(
                        "record_field_only requires plasmol_molecule_position "
                        "(sample location for the vacuum reference field)."
                    )
                run_functions.append(mp.at_every(self.dt_meep, self._record_field_only))
                run_functions.append(mp.at_beginning(self._record_field_only))

            if getattr(self, 'probe_points', None):
                self.field_data = {str(p): [] for p in self.probe_points}
                run_functions.append(mp.at_every(self.dt_meep, self._record_probe_fields))
                run_functions.append(mp.at_beginning(self._record_probe_fields))
                field_e_filepath = Path(self.field_e_filepath).with_suffix('')
                for i, point in enumerate(self.probe_points):
                    init_csv(f"{field_e_filepath}_{i}.csv", f"Electric Field intensity in atomic units for the probe point: {point}")

            with meep_quiet_run(getattr(self, 'verbose', 1)):
                self.simulation.run(*run_functions, until=[decay_stop, max_time])

            if stop_reason == "decay":
                logging.info(
                    "Simulation completed successfully due to field decay "
                    f"at t = {stop_time_au:.2f} au (t_end = {self.t_end} au)."
                )
            else:
                logging.info("Simulation completed successfully!")
        except Exception as e:
            logging.error(f"Simulation failed with error: {e}", exc_info=True)
            raise
        finally:

            if self.has_images and getattr(self, 'images_make_gif', True):
                from plasmol.utils.gif import make_gif
                make_gif(self.images_dir_name)
            os.chdir(cwd)

    # ------------------------------------ #
    #             Custom methods           #
    # ------------------------------------ #
    def show3Dmap(self):
        import plotly.graph_objects as go
        eps_data = self.simulation.get_array(center=mp.Vector3(), size=self.cell_volume, component=mp.Dielectric)
        nx, ny, nz = eps_data.shape
        x, y, z = np.mgrid[0:nx, 0:ny, 0:nz]
        iso_value = 4
        fig = go.Figure(data=go.Isosurface(
            x=x.flatten(),
            y=y.flatten(),
            z=z.flatten(),
            value=eps_data.flatten(),
            isomin=iso_value,
            isomax=iso_value,
            colorscale=[[0, 'gold'], [1, 'gold']],
            showscale=False,
            opacity=0.8,
            caps=dict(x_show=False, y_show=False, z_show=False)
        ))
        fig.show()

    def show2Dmap(self):
        import plotly.graph_objects as go
        eps_data = self.simulation.get_array(center=mp.Vector3(), size=self.simulation.cell_size, component=mp.Dielectric)
        nx, ny, nz = eps_data.shape
        z_mid = nz // 2
        eps_slice = eps_data[:, :, z_mid]
        iso_value = 4
        z_plot = np.where(eps_slice >= iso_value, 1, 0)
        fig = go.Figure(data=go.Heatmap(
            z=z_plot,
            colorscale=[[0, 'white'], [1, 'black']],
            showscale=False
        ))
        fig.update_layout(
            title='2D Slice of Dielectric (XY plane at Z midpoint)',
            xaxis_title='X',
            yaxis_title='Y',
            yaxis=dict(scaleanchor='x')
        )
        fig.show()


