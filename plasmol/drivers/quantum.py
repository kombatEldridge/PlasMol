# drivers/quantum.py
import math
import os
import logging
import numpy as np

from plasmol.quantum.geometry import rotate_molecule_geometry
from plasmol.quantum.core_hole import update_mo_occupations
from plasmol.quantum.molecule import MOLECULE

from plasmol.quantum.propagators import *
from plasmol.quantum.propagators.rk4_bm import GAUSS_NODES
from plasmol.quantum.propagation import propagation
from plasmol.quantum.sources import QUANTUMSOURCE
from plasmol.utils.checkpoint import (
    add_field_e_checkpoint,
    add_core_hole_mo_occ_checkpoint,
    update_checkpoint,
)

from plasmol.utils.plotting import plot_e_p_fields, maybe_plot_core_hole_occupations
from plasmol.utils.csv import init_csv, update_csv, truncate_csv

def _trim_csvs_to_checkpoint(params, checkpoint_time):
    """Trim the restored CSVs to the checkpointed state before resuming.

    The checkpoint labels the orbitals with ``checkpoint_time``, the start of
    the last finished step, so the orbitals are at ``checkpoint_time + dt``.
    The incident field keeps rows up to ``checkpoint_time``; the caller appends
    the later samples. The dipole and core-hole occupation rows describe the
    state after a step, so they keep rows up to ``checkpoint_time + dt``.
    Repeated timestamps (left by earlier resumes) are dropped from all three.
    """
    decimals = params.time_rounding_decimals
    state_time = round(checkpoint_time + params.dt, decimals)
    truncate_csv(params.field_e_filepath, checkpoint_time, decimals)
    truncate_csv(params.field_p_filepath, state_time, decimals)
    if getattr(params, 'has_core_hole', False):
        mo_occ_filepath = getattr(params, 'core_hole_mo_occ_filepath', None)
        if mo_occ_filepath:
            truncate_csv(mo_occ_filepath, state_time, decimals)


def _within_step_fields(params):
    """Field inside each step for the propagators: ``(exc_next, exc_nodes)``.

    For a pulse, ``exc_next[i]`` is E(times[i] + dt), and for ``rk4_bm``
    ``exc_nodes[i]`` is E at the two Gauss nodes of step i, from the pulse
    formula. A kick (or no source) returns ``(None, None)``: each sample is
    held over the step it starts, so the kick's impulse stays intensity * dt
    and a kick at t = 0 is not cut in half.
    """
    if not getattr(params, 'has_molecule_source', False):
        return None, None
    source = QUANTUMSOURCE(params)
    if not source.is_smooth():
        return None, None
    times = np.asarray(params.times, dtype=float)
    field = np.asarray(params.molecule_source_field, dtype=float)
    if field.shape != (times.size, 3) or not np.allclose(source.field_at(times), field, rtol=1e-12, atol=0.0):
        logging.getLogger("main").warning(
            "The molecule source field does not match the pulse it was built from; "
            "holding each field sample over its step."
        )
        return None, None
    exc_next = np.vstack([field[1:], source.field_at([times[-1] + params.dt])])
    exc_nodes = None
    if getattr(params, 'molecule_propagator_str', None) == 'rk4_bm':
        exc_nodes = np.stack([source.field_at(times + c * params.dt) for c in GAUSS_NODES], axis=1)
    return exc_next, exc_nodes


def _step_restarts(params):
    """Steps on which the leapfrog (step) propagator should restart, or None.

    A kick is held for one step, so the field jumps when it switches on and
    when it switches off. A leap across either jump drives only one leapfrog
    chain, so the step propagator restarts from the current state there.
    The steps come from the kick's timing, not its intensity, so a
    zero-intensity copy restarts at the same
    steps and takes the same sequence of updates.
    """
    if getattr(params, 'molecule_propagator_str', None) != 'step':
        return None
    if not getattr(params, 'has_molecule_source', False):
        return None
    source = QUANTUMSOURCE(params)
    if source.is_smooth():
        return None
    restarts = np.zeros(len(params.times), dtype=bool)
    restarts[source.switch_indices()] = True
    if restarts.any():
        logging.getLogger("main").info(
            f"Step propagator: restarting the leapfrog on {int(restarts.sum())} step(s) "
            "where the kick switches on or off."
        )
    return restarts


def run(params):
    # Nuclear orientation is fixed before SCF builds the AO matrices.
    rotate_molecule_geometry(params)
    logger = logging.getLogger("main")
    if not params.resumed_from_checkpoint:
        # Only initialize CSV files for new runs (checkpoint runs already have them)
        init_csv(
            params.field_e_filepath,
            "Electric Field intensity in atomic units\n"
            "Note: these values are pre-filled before propagation. RT-TDDFT computes the\n"
            "whole source field on the time grid up front, so this file is not a record\n"
            "of how far the simulation has run.",
        )
        init_csv(params.field_p_filepath, "Molecule's Polarizability Field intensity in atomic units")
        logger.debug(f"Field files successfully initialized: {params.field_e_filepath} and {params.field_p_filepath}")
        rows = [(round(t, params.time_rounding_decimals), i0, i1, i2) for t, (i0, i1, i2) in zip(params.times, params.molecule_source_field)]
        for row in rows:
            update_csv(params.field_e_filepath, *row)
        logger.debug(f"Electric field initialized in {params.field_e_filepath}.")
    else:
        # find index within params.times for checkpoint_time
        dir_component = getattr(params, 'molecule_source_component') if params.has_absorption else None
        suffix = f"_{dir_component}" if params.has_absorption and dir_component else ""
        checkpoint_time = params.values_from_checkpoint[f"checkpoint_time{suffix}"]
        index = next(i for i, t in enumerate(params.times) if t >= checkpoint_time) + 1
        # The restored incident-field CSV already holds every sample of the
        # earlier run, and the dipole and occupation CSVs may run past the
        # checkpointed state. Trim each to the checkpoint, so the rows written
        # below and by the loop are not duplicates.
        _trim_csvs_to_checkpoint(params, checkpoint_time)
        rows = [(round(t, params.time_rounding_decimals), i0, i1, i2) for t, (i0, i1, i2) in zip(params.times[index:], params.molecule_source_field[index:])]
        for row in rows:
            update_csv(params.field_e_filepath, *row)

    if getattr(params, 'has_checkpoint', False):
        add_field_e_checkpoint(params, params.field_e_filepath)

    molecule = MOLECULE(params)
    exc_next, exc_nodes = _within_step_fields(params)
    restarts = _step_restarts(params)

    total_steps = len(params.times)-1
    time = 0.0 
    source_has_been_zero = True
    dir_component = getattr(params, 'molecule_source_component') if params.has_absorption else None
    suffix = f"_{dir_component}" if params.has_absorption and dir_component else ""
    if params.resumed_from_checkpoint:
        # Mid-run resume: the kick (or other drive) may already have fired.
        # Do not skip free evolution just because E(t) is now zero.
        ckpt_time = params.values_from_checkpoint[f"checkpoint_time{suffix}"]
        if ckpt_time > 0:
            source_has_been_zero = False
    report_indices = {int(round(p / 100 * total_steps)) for p in range(0, 101, 10)}
    reported_resume_start = False
    params.propagation_completed = False
    loop_finished = False
    try:
        for index, current_time in enumerate(params.times):
            params.molecule_propagator_params['current_time'] = current_time
            if params.resumed_from_checkpoint:
                if params.times[-1] < params.values_from_checkpoint[f'checkpoint_time{suffix}']:
                    raise ValueError(f"The latest checkpoint time {params.values_from_checkpoint[f'checkpoint_time{suffix}']} is past the t_end. Please adjust your input file to continue past this point.")
                if params.times[-1] == params.values_from_checkpoint[f'checkpoint_time{suffix}']:
                    time = current_time
                if current_time <= params.values_from_checkpoint[f'checkpoint_time{suffix}']:
                    continue
            if current_time == 0:
                update_csv(params.field_p_filepath, current_time, *np.zeros(3))
                if params.has_core_hole:
                    # The sudden-hole state before any step: exact 0/1
                    # occupations in the neutral MO basis.
                    update_mo_occupations(molecule, 0.0)
            # On a resume, also report the first step propagated after the
            # checkpoint, since it rarely falls on a 10% mark.
            first_resumed_step = params.resumed_from_checkpoint and not reported_resume_start
            if index in report_indices or first_resumed_step:
                reported_resume_start = True
                percent = int(round(index / total_steps * 100))
                nd = params.time_rounding_decimals
                t_now = round(current_time, nd)
                t_end = round(params.times[-1], nd)
                logger.info(
                    f"Simulation progress: {percent}% done "
                    f"({index}/{total_steps} steps || {t_now:.{nd}f}/{t_end:.{nd}f} au)"
                )
            if current_time == params.times[-1]:
                break
            field_is_zero = (params.molecule_source_field[index] == 0).all()
            if exc_next is not None:
                field_is_zero = field_is_zero and (exc_next[index] == 0).all()
            if field_is_zero and source_has_been_zero and not params.has_core_hole:
                mu_arr = np.zeros(3)
            else:
                step_fields = {}
                if exc_next is not None:
                    step_fields['exc_next'] = exc_next[index]
                if exc_nodes is not None:
                    step_fields['exc_nodes'] = exc_nodes[index]
                if restarts is not None and restarts[index]:
                    step_fields['restart'] = True
                mu_arr = propagation(params.molecule_propagator_params, molecule, params.molecule_source_field[index], params.molecule_propagator, **step_fields)
                source_has_been_zero = False
            
            logging.debug(f"At {np.round(params.times[index+1], params.time_rounding_decimals)} au, the induced dipole is {mu_arr} in au")
            update_csv(params.field_p_filepath, round(params.times[index+1], params.time_rounding_decimals), *mu_arr)
            time = current_time
            if getattr(params, 'has_checkpoint', False) and not current_time == 0.0:
                n_steps = round(index / params.checkpoint_frequency_steps)
                reconstructed = n_steps * params.checkpoint_frequency_steps
                if math.isclose(reconstructed, index, rel_tol=1e-9, abs_tol=1e-12):
                    update_checkpoint(params, molecule, current_time)
                    params.checkpoint_written_after_init = True
        loop_finished = True
    except Exception as e:
        logger.error(f"An error occurred during simulation: {e}")
    finally:
        if getattr(params, 'has_checkpoint', False):
            add_field_e_checkpoint(params, params.field_e_filepath, getattr(params, 'final_checkpoint_filepath', None))
            if getattr(params, 'has_core_hole', False):
                add_core_hole_mo_occ_checkpoint(
                    params,
                    getattr(params, 'core_hole_mo_occ_filepath', None),
                    getattr(params, 'final_checkpoint_filepath', None),
                )
            update_checkpoint(params, molecule, time, getattr(params, 'final_checkpoint_filepath', None))
            params.final_checkpoint_written_after_init = True
            # Only a finished loop with a written final archive may drop
            # the periodic snapshot. An error leaves that file for resume.
            if loop_finished:
                params.propagation_completed = True
    base, _ = os.path.splitext(params.spectra_e_vs_p_filepath)
    plot_e_p_fields([(params.field_e_filepath, 'Incident Electric Field'), (params.field_p_filepath, 'Molecule\'s Response')], output_image_path=base)
    maybe_plot_core_hole_occupations(params)
    return bool(getattr(params, "propagation_completed", False))


