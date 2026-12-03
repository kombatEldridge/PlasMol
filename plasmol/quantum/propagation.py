# quantum/propagation.py
import inspect
import logging

from plasmol.quantum.core_hole import update_mo_occupations
from plasmol.quantum.induced_dipole import induced_dipole

logger = logging.getLogger("main")

def _accepts(propagator, name):
    try:
        parameters = inspect.signature(propagator).parameters
    except (TypeError, ValueError):
        return False
    if name in parameters:
        return True
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values())


def propagation(params, molecule, exc, propagator, exc_next=None, exc_nodes=None, restart=False):
    """
    Perform time propagation of the molecular state.

    Propagates the molecule over time using the specified method, recording polarization.

    The propagator advances the state from current_time to current_time + dt.
    Everything recorded below describes the advanced state, so it is stamped
    with the time the state reached, on the same rounding as the dipole rows.

    Parameters:
    params : object
        Parameters object with simulation settings.
    molecule : object
        Molecule object with current state.
    exc : array-like
        Electric field at the current time step.
    propagator : function
        The propagation function to use.
    exc_next : array-like, optional
        Electric field at the end of the step (current_time + dt). Passed to
        propagators that accept it (magnus2, rk4, rk4_bm). None holds ``exc`` over the step.
    exc_nodes : array-like, optional
        Electric field at the two Gauss nodes of the step, shape (2, 3).
        Passed to propagators that accept it (rk4_bm).
    restart : bool, optional
        Ask a multistep propagator (step) to restart from the current state
        instead of leaping. Passed only when True, to propagators that accept it.

    Returns:
    None
    """
    prop_params = params.copy()
    has_core_hole = prop_params.pop('has_core_hole')
    current_time = prop_params.pop('current_time')
    decimals = getattr(molecule, 'time_rounding_decimals', 12)
    reached_time = round(float(current_time) + float(prop_params['dt']), decimals)

    for name, value in (('exc_next', exc_next), ('exc_nodes', exc_nodes), ('restart', restart or None)):
        if value is not None and _accepts(propagator, name):
            prop_params[name] = value
    propagator(**prop_params, molecule=molecule, exc=exc)

    mu_arr = induced_dipole(molecule)

    # ------------------------------------ #
    #              Additional              #
    #      custom tracking functions       #
    #           can be added here          #
    # ------------------------------------ #
    if has_core_hole:
        update_mo_occupations(molecule, reached_time)
    
    return mu_arr


