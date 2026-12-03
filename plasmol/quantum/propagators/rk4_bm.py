# quantum/propagators/rk4_bm.py
import logging
import numpy as np
from scipy.linalg import expm

logger = logging.getLogger("main")

# Two-point Gauss–Legendre nodes on [0, 1], and the commutator-free
# weights of Blanes and Moan, Appl. Numer. Math. 56, 1519 (2006).
# a11 + a12 = 1/2, so a constant Fock collapses to exp(-i dt F).
_SQRT3 = np.sqrt(3.0)
_C1 = 0.5 - _SQRT3 / 6.0
_C2 = 0.5 + _SQRT3 / 6.0
_A11 = (3.0 - 2.0 * _SQRT3) / 12.0
_A12 = (3.0 + 2.0 * _SQRT3) / 12.0
# Fractions of the step where the generator is sampled. The driver evaluates
# a smooth field at t + c dt for these and passes it as ``exc_nodes``.
GAUSS_NODES = (_C1, _C2)


class _RK4NotConverged(RuntimeError):
    """Node Fock matrices did not settle for this interval."""


def _expm(F):
    if F.ndim == 3:
        return np.stack([expm(F[s]) for s in range(F.shape[0])])
    return expm(F)


def _copy_coeff(coeff):
    if isinstance(coeff, np.ndarray):
        return np.array(coeff, copy=True)
    return [np.array(c, copy=True) for c in coeff]


def _rms(A, B):
    diff = np.asarray(A) - np.asarray(B)
    return float(np.sqrt(np.mean(np.abs(diff) ** 2)))


def _fock_at(fraction, F1, F2):
    """Value (a Fock or a field) at a fraction of the step, linear between the two Gauss nodes."""
    weight2 = (fraction - _C1) / (_C2 - _C1)
    return (1.0 - weight2) * F1 + weight2 * F2


def _cf4(C_orth, F1, F2, h):
    """Unitary (for Hermitian F) fourth-order step of length h.

    The right exponential is applied first.
    """
    right = _expm(-1j * h * (_A12 * F1 + _A11 * F2))
    left = _expm(-1j * h * (_A11 * F1 + _A12 * F2))
    return left @ (right @ C_orth)


def _advance_fraction(C_orth, F1, F2, fraction, dt):
    """Propagate to ``fraction * dt`` under the linear Fock through F1 and F2."""
    step = fraction * dt
    return _cf4(
        C_orth,
        _fock_at(fraction * _C1, F1, F2),
        _fock_at(fraction * _C2, F1, F2),
        step,
    )


def _density(molecule, coeff_ao):
    return molecule.mf.make_rdm1(mo_coeff=coeff_ao, mo_occ=molecule.occ)


def _node_fields(exc, exc_next=None, exc_nodes=None):
    """Field at the two Gauss nodes of the step.

    ``exc_nodes`` (two rows, at t + c1 dt and t + c2 dt) is used as given.
    Otherwise ``exc_next`` = E(t + dt) gives the linear interpolant, and with
    neither the sample ``exc`` = E(t) is held over the whole step.
    """
    if exc_nodes is not None:
        nodes = np.asarray(exc_nodes)
        if nodes.shape[0] != 2:
            raise ValueError(f"exc_nodes must hold the field at the 2 Gauss nodes, got shape {nodes.shape}")
        return nodes[0], nodes[1]
    if exc_next is None:
        held = None if exc is None else np.asarray(exc)
        return held, held
    start = np.asarray(exc)
    end = np.asarray(exc_next)
    return start + _C1 * (end - start), start + _C2 * (end - start)


def _half_fields(E1, E2, start):
    """Node fields of the half step that begins at ``start`` (0 or 0.5) of the step."""
    if E1 is None:
        return None, None
    return (_fock_at(start + 0.5 * _C1, E1, E2),
            _fock_at(start + 0.5 * _C2, E1, E2))


def _node_focks(molecule, C_orth, F1, F2, dt, E1, E2):
    """Fock matrices at the two Gauss nodes, each with the field at its node."""
    built = []
    for node, field in ((_C1, E1), (_C2, E2)):
        C_node = _advance_fraction(C_orth, F1, F2, node, dt)
        D_node = _density(molecule, molecule.rotate_coeff_away_from_orth(C_node))
        built.append(molecule.get_F_orth(D_node, field))
    return built[0], built[1]


def _stalled(residuals, tol):
    if len(residuals) < 6:
        return False, None
    best = min(residuals)
    recent = residuals[-4:]
    settled = (
        best < max(10.0 * tol, 1e-8)
        and min(recent) > 0.9 * best
        and max(recent) < 5.0 * best
    )
    return settled, best


def _advance(molecule, dt, E1, E2):
    """One CF4 step. Raises before writing the molecule if the nodes do not settle."""
    tol = float(getattr(molecule, "molecule_pc_convergence", 1e-12))
    max_iter = int(getattr(molecule, "molecule_max_iterations", 30))
    C_orth = molecule.rotate_coeff_to_orth(molecule.mf.mo_coeff)
    D_ao = _density(molecule, molecule.mf.mo_coeff)
    # The stored Fock was built with an earlier field sample. The first guess
    # at each node is the current density with that node's field.
    F1 = molecule.get_F_orth(D_ao, E1)
    if np.array_equal(np.asarray(E1), np.asarray(E2)):
        F2 = np.array(F1, copy=True)
    else:
        F2 = molecule.get_F_orth(D_ao, E2)

    residuals = []
    converged = False
    for iteration in range(1, max(max_iter, 1) + 1):
        N1, N2 = _node_focks(molecule, C_orth, F1, F2, dt, E1, E2)
        diff = max(_rms(N1, F1), _rms(N2, F2))
        residuals.append(diff)
        F1, F2 = N1, N2
        stalled, best = _stalled(residuals, tol)
        if diff < tol or stalled:
            converged = True
            if stalled and diff >= tol and not getattr(propagate, "_floor_logged", False):
                logger.info(
                    "rk4_bm node Fock reached a roundoff floor of %.3e after %d iterations (requested %.3e). Accepting the step.",
                    best, iteration, tol,
                )
                propagate._floor_logged = True
            break

    if not converged:
        raise _RK4NotConverged(
            f"rk4_bm node Fock did not converge within {max_iter} iterations "
            f"(last residual {residuals[-1]:.3e}, requested {tol:.3e})"
        )

    C_orth_pdt = _advance_fraction(C_orth, F1, F2, 1.0, dt)
    C_pdt = molecule.rotate_coeff_away_from_orth(C_orth_pdt)
    D_ao_pdt = _density(molecule, C_pdt)
    molecule.mf.mo_coeff = C_pdt
    molecule.D_ao = D_ao_pdt
    # No Fock is rebuilt at t + dt: the next step builds its own node Focks,
    # and nothing else reads molecule.F_orth for this propagator.


def _snapshot(molecule):
    return {
        "mo_coeff": _copy_coeff(molecule.mf.mo_coeff),
        "D_ao": np.array(molecule.D_ao, copy=True),
        "F_orth": np.array(molecule.F_orth, copy=True),
    }


def _restore(molecule, snap):
    molecule.mf.mo_coeff = snap["mo_coeff"]
    molecule.D_ao = snap["D_ao"]
    molecule.F_orth = snap["F_orth"]


def propagate(dt, molecule, exc, exc_next=None, exc_nodes=None):
    """
    Advance the orbitals one step with a fourth-order commutator-free exponential.

    The evolution over the step is the two-exponential CF4 propagator

        U = exp(-i dt (a11 F1 + a12 F2)) exp(-i dt (a12 F1 + a11 F2))

    with a11 = (3 - 2√3)/12 and a12 = (3 + 2√3)/12. F1 and F2 are the Fock
    matrices at the Gauss nodes t + c dt, c = 1/2 ∓ √3/6, rebuilt from the
    density at those nodes and from the field at those nodes. A
    predictor-corrector settles those two matrices; its tolerance and
    iteration cap are the molecule's ``molecule_pc_convergence`` and
    ``molecule_max_iterations``.

    The field at the nodes comes from, in order of preference:

    - ``exc_nodes``: the field at t + c1 dt and t + c2 dt (shape (2, 3)).
      With a smooth field this keeps the step fourth order.
    - ``exc_next``: E(t + dt). The nodes take the straight line from ``exc``
      to it, which is second order in a time-dependent field.
    - neither: ``exc`` = E(t) is held over the step. That is exact for a
      field that is constant over the step (a kick sample) and first order
      for a field that varies.

    The stored Fock is not used as the generator and is not updated.
    For a Hermitian Fock the exponentials are unitary, so an orbital keeps
    its norm. An absorber still removes electrons, because that part of the
    Fock is anti-Hermitian and is exponentiated as it stands.

    If the nodes do not settle, the same interval is retried once as two
    steps of dt/2, each with the field over its own half.
    """
    E1, E2 = _node_fields(exc, exc_next, exc_nodes)
    snap = _snapshot(molecule)
    try:
        _advance(molecule, dt, E1, E2)
    except _RK4NotConverged:
        _restore(molecule, snap)
        logger.warning(
            "rk4_bm nodes did not converge within %d iterations at dt=%.6g. "
            "Retrying that interval as two steps of dt/2.",
            int(getattr(molecule, "molecule_max_iterations", 30)), dt,
        )
        # Halves of the step. The field along the step is the line through
        # the two node values (exact for the held and interpolated cases).
        try:
            for start in (0.0, 0.5):
                _advance(molecule, 0.5 * dt, *_half_fields(E1, E2, start))
        except _RK4NotConverged:
            _restore(molecule, snap)
            raise
