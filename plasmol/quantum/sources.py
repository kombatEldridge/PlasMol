# quantum/sources.py
import logging 
import numpy as np

from plasmol.utils import constants

logger = logging.getLogger("main")

class QUANTUMSOURCE:
    def __init__(self, params):
        if not params.has_molecule_source:
            logger.warning("No molecule source specified. Continuing with empty field.")
            self.times = params.times
            self.field = np.zeros((len(self.times), 3)) 
            return

        self.times = params.times
        self.source_type = params.molecule_source_type.lower().strip()
        self.intensity_au = params.molecule_source_intensity
        self.peak_time_au = params.molecule_source_peak_time
        self.width_steps = params.molecule_source_width_steps
        self.dt = params.dt
        self.width_au = self.width_steps * self.dt
        self.component = params.molecule_source_component.lower().strip()
        kwargs = {k: v for k, v in getattr(params, 'molecule_source_additional_parameters', {}).items()}

        logging.debug(f"Initializing QUANTUMSOURCE with type: {self.source_type}")

        if self.source_type == 'pulse':
            self.frequency_um = kwargs.get('frequency', None)
            if self.frequency_um is None:
                self.wavelength_um = kwargs.get('wavelength')
            else:
                self.wavelength_um = 1/self.frequency_um
            self.wavelength_au = self.wavelength_um * constants.D_AU_UM
        elif self.source_type == 'kick':
            pass
        # elif self.source_type == 'custom_shape':
            # ------------------------------------ #
            #              Additional              #
            #    custom sources can be defined     #
            #      below and supported here        #
            #          with add'l params           #
            # ------------------------------------ #
        else:
            raise ValueError("Invalid shape. Must be 'pulse' or 'kick'.")
        
        t = np.asarray(self.times)
        if self.source_type == 'pulse':
            active_component = self._pulse(t)
        elif self.source_type == 'kick':
            active_component = np.zeros_like(t)
            mask = np.isclose(t, self.peak_time_au, atol=1e-10)
            if np.any(mask):
                active_component[mask] = self.intensity_au
            else:
                raise ValueError("No exact match found for peak time in time array.")
        # elif self.source_type == 'custom_shape':
            # ------------------------------------ #
            #              Additional              #
            #    custom sources can be defined     #
            #      here and supported above        #
            #             as commented             #
            # ------------------------------------ #

        if self.component not in ('x', 'y', 'z'):
            raise ValueError("Invalid component. Must be 'x', 'y', or 'z'.")
        self.field = self._place(active_component)

    def _pulse(self, t):
        omega = 2 * np.pi * constants.C_AU / self.wavelength_au
        carrier  = np.exp(1j * omega * (t - self.peak_time_au))
        envelope = np.exp(-((t - self.peak_time_au)**2) / (2 * self.width_au**2))
        return self.intensity_au * np.real(carrier * envelope)

    def _place(self, active_component):
        field = np.zeros((len(active_component), 3))
        field[:, 'xyz'.index(self.component)] = active_component
        return field

    def is_smooth(self):
        """True when the field is a smooth function of time between samples.

        A pulse is. A kick is one nonzero sample that the propagators hold for
        the step it starts, so its impulse is ``intensity * dt``; it has no
        values between samples.
        """
        return getattr(self, 'source_type', None) == 'pulse'

    def switch_indices(self):
        """Samples where a kick switches on and off: its peak sample and the next one.

        Depends only on ``peak_time`` and the time grid, not on the intensity,
        so a zero-intensity copy of the same kick switches at the same samples.
        Empty for a pulse or no source. The first sample (index 0) is never
        listed, since nothing precedes it.
        """
        if getattr(self, 'source_type', None) != 'kick':
            return []
        t = np.asarray(self.times)
        peak = np.flatnonzero(np.isclose(t, self.peak_time_au, atol=1e-10))
        indices = set()
        for k in peak:
            indices.update(i for i in (int(k), int(k) + 1) if 1 <= i < len(t))
        return sorted(indices)

    def field_at(self, t):
        """Field of a smooth (pulse) source at arbitrary times, shape ``(len(t), 3)``.

        Used for the field inside a step, between the samples in ``field``.
        """
        if not self.is_smooth():
            raise ValueError("field_at is defined only for a 'pulse' source; a kick has no values between samples.")
        return self._place(self._pulse(np.asarray(t, dtype=float)))
        