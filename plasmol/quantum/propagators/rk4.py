# quantum/propagators/rk4.py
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
    """Fock at a fraction of the step, linear between the two Gauss nodes."""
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


def _node_focks(molecule, C_orth, F1, F2, dt, exc):
    """Fock matrices at the two Gauss nodes, including this step's field."""
    built = []
    for node in (_C1, _C2):
        C_node = _advance_fraction(C_orth, F1, F2, node, dt)
        D_node = _density(molecule, molecule.rotate_coeff_away_from_orth(C_node))
        built.append(molecule.get_F_orth(D_node, exc))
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


def _advance(molecule, dt, exc):
    """One CF4 step. Raises before writing the molecule if the nodes do not settle."""
    tol = float(getattr(molecule, "molecule_pc_convergence", 1e-12))
    max_iter = int(getattr(molecule, "molecule_max_iterations", 30))
    C_orth = molecule.rotate_coeff_to_orth(molecule.mf.mo_coeff)
    D_ao = _density(molecule, molecule.mf.mo_coeff)
    # The stored Fock was built with the previous field sample. This step's
    # field is exc, so every stage starts from a Fock that contains it.
    F1 = molecule.get_F_orth(D_ao, exc)
    F2 = np.array(F1, copy=True)

    residuals = []
    converged = False
    for iteration in range(1, max(max_iter, 1) + 1):
        N1, N2 = _node_focks(molecule, C_orth, F1, F2, dt, exc)
        diff = max(_rms(N1, F1), _rms(N2, F2))
        residuals.append(diff)
        F1, F2 = N1, N2
        stalled, best = _stalled(residuals, tol)
        if diff < tol or stalled:
            converged = True
            if stalled and diff >= tol and not getattr(propagate, "_floor_logged", False):
                logger.info(
                    "RK4 node Fock reached a roundoff floor of %.3e after %d iterations (requested %.3e). Accepting the step.",
                    best, iteration, tol,
                )
                propagate._floor_logged = True
            break

    if not converged:
        raise _RK4NotConverged(
            f"RK4 node Fock did not converge within {max_iter} iterations "
            f"(last residual {residuals[-1]:.3e}, requested {tol:.3e})"
        )

    C_orth_pdt = _advance_fraction(C_orth, F1, F2, 1.0, dt)
    C_pdt = molecule.rotate_coeff_away_from_orth(C_orth_pdt)
    D_ao_pdt = _density(molecule, C_pdt)
    molecule.mf.mo_coeff = C_pdt
    molecule.D_ao = D_ao_pdt
    molecule.F_orth = molecule.get_F_orth(D_ao_pdt, exc)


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


def propagate(dt, molecule, exc):
    """
    Advance the orbitals one step with a fourth-order commutator-free exponential.

    The evolution over the step is the two-exponential CF4 propagator

        U = exp(-i dt (a11 F1 + a12 F2)) exp(-i dt (a12 F1 + a11 F2))

    with a11 = (3 - 2√3)/12 and a12 = (3 + 2√3)/12. F1 and F2 are the Fock
    matrices at the Gauss nodes t + c dt, c = 1/2 ∓ √3/6, rebuilt from the
    density at those nodes and from ``exc``. A predictor-corrector settles
    those two matrices; its tolerance and iteration cap are the molecule's
    ``molecule_pc_convergence`` and ``molecule_max_iterations``.

    The stored Fock is not used as the generator. It carries the previous
    field sample, and the driver passes the field for the step being taken.
    For a Hermitian Fock the exponentials are unitary, so an orbital keeps
    its norm. An absorber still removes electrons, because that part of the
    Fock is anti-Hermitian and is exponentiated as it stands.

    If the nodes do not settle, the same interval is retried once as two
    steps of dt/2 under the same field.
    """
    snap = _snapshot(molecule)
    try:
        _advance(molecule, dt, exc)
    except _RK4NotConverged:
        _restore(molecule, snap)
        logger.warning(
            "RK4 nodes did not converge within %d iterations at dt=%.6g. "
            "Retrying that interval as two steps of dt/2.",
            int(getattr(molecule, "molecule_max_iterations", 30)), dt,
        )
        try:
            _advance(molecule, 0.5 * dt, exc)
            _advance(molecule, 0.5 * dt, exc)
        except _RK4NotConverged:
            _restore(molecule, snap)
            raise
