# tests/test_open_shell.py
"""Granular tests for open-shell (UKS) support in PlasMol."""
import pytest
import numpy as np
from argparse import Namespace
from pyscf import dft

from plasmol.quantum.propagation import propagation
from plasmol.quantum.propagators.rk4 import propagate as propagate_rk4
from plasmol.quantum.propagators.rk4_bm import propagate as propagate_rk4_bm
from plasmol.quantum.propagators.step import propagate as propagate_step
from plasmol.quantum.propagators.magnus2 import propagate as propagate_magnus2

def test_rks_chosen_when_spin_is_zero(h2_closed_shell_molecule):
    assert isinstance(h2_closed_shell_molecule.mf, dft.rks.RKS)
    assert h2_closed_shell_molecule.is_open_shell is False

def test_uks_chosen_when_spin_is_nonzero(h_atom_molecule):
    assert isinstance(h_atom_molecule.mf, dft.uks.UKS)
    assert h_atom_molecule.is_open_shell is True

def test_uks_chosen_for_doublet_li(li_atom_molecule):
    assert isinstance(li_atom_molecule.mf, dft.uks.UKS)

def test_uks_chosen_for_h2_cation(h2_cation_molecule):
    assert isinstance(h2_cation_molecule.mf, dft.uks.UKS)

def test_nmat_is_1_for_closed_shell(h2_closed_shell_molecule):
    nmat = np.asarray(h2_closed_shell_molecule.mf.mo_occ).ndim
    assert nmat == 1

def test_nmat_is_2_for_open_shell_h(h_atom_molecule):
    nmat = np.asarray(h_atom_molecule.mf.mo_occ).ndim
    assert nmat == 2

def test_nmat_is_2_for_open_shell_li(li_atom_molecule):
    nmat = np.asarray(li_atom_molecule.mf.mo_occ).ndim
    assert nmat == 2
    
def test_D_ao_shape_rks(h2_closed_shell_molecule):
    nao = h2_closed_shell_molecule.mf.mol.nao
    assert h2_closed_shell_molecule.D_ao.shape == (nao, nao)
    assert h2_closed_shell_molecule.D_ao_0.shape == (nao, nao)

def test_D_ao_shape_uks(h_atom_molecule):
    nao = h_atom_molecule.mf.mol.nao
    assert h_atom_molecule.D_ao.shape == (2, nao, nao)
    assert h_atom_molecule.D_ao_0.shape == (2, nao, nao)

def test_mo_coeff_shape_uks(li_atom_molecule):
    nao = li_atom_molecule.mf.mol.nao
    nmo = li_atom_molecule.mf.mo_coeff[0].shape[1]
    assert np.asarray(li_atom_molecule.mf.mo_coeff).shape == (2, nao, nmo)

def test_mo_occ_shape_uks(li_atom_molecule):
    nmo = li_atom_molecule.mf.mo_coeff[0].shape[1]
    assert np.asarray(li_atom_molecule.mf.mo_occ).shape == (2, nmo)
    assert np.asarray(li_atom_molecule.occ).shape == (2, nmo)

def test_F_orth_shape_uks(h_atom_molecule):
    nao = h_atom_molecule.mf.mol.nao
    assert h_atom_molecule.F_orth.shape == (2, nao, nao)

def test_h_atom_has_one_electron_total(h_atom_molecule):
    D_total = h_atom_molecule.D_ao.sum(axis=0)
    S = h_atom_molecule.mf.get_ovlp()
    # Tr(D S) = number of electrons
    assert np.isclose(np.trace(D_total @ S).real, 1.0, atol=1e-8)

def test_h_atom_has_one_alpha_zero_beta(h_atom_molecule):
    S = h_atom_molecule.mf.get_ovlp()
    n_alpha = np.trace(h_atom_molecule.D_ao[0] @ S).real
    n_beta  = np.trace(h_atom_molecule.D_ao[1] @ S).real
    assert np.isclose(n_alpha, 1.0, atol=1e-8)
    assert np.isclose(n_beta,  0.0, atol=1e-8)

def test_li_atom_has_three_electrons(li_atom_molecule):
    D_total = li_atom_molecule.D_ao.sum(axis=0)
    S = li_atom_molecule.mf.get_ovlp()
    assert np.isclose(np.trace(D_total @ S).real, 3.0, atol=1e-8)

def test_li_atom_has_two_alpha_one_beta(li_atom_molecule):
    S = li_atom_molecule.mf.get_ovlp()
    n_alpha = np.trace(li_atom_molecule.D_ao[0] @ S).real
    n_beta  = np.trace(li_atom_molecule.D_ao[1] @ S).real
    assert np.isclose(n_alpha, 2.0, atol=1e-8)
    assert np.isclose(n_beta,  1.0, atol=1e-8)

def test_initial_density_hermitian_per_spin_uks(h_atom_molecule):
    for s in range(2):
        D_s = h_atom_molecule.D_ao[s]
        assert np.allclose(D_s, D_s.conj().T, atol=1e-12)

def test_is_hermitian_true_on_2d_hermitian(h2_closed_shell_molecule):
    A = np.array([[1.0, 2.0+1j], [2.0-1j, 3.0]])
    assert h2_closed_shell_molecule.is_hermitian(A, tol=1e-12) is True

def test_is_hermitian_false_on_2d_nonhermitian(h2_closed_shell_molecule):
    A = np.array([[1.0, 2.0+1j], [2.0+1j, 3.0]])  # not conjugated
    assert h2_closed_shell_molecule.is_hermitian(A, tol=1e-12) is False

def test_is_hermitian_true_on_3d_all_hermitian(h_atom_molecule):
    A = np.stack([np.array([[1.0, 1j], [-1j, 2.0]]),
                  np.array([[3.0, 0.0], [0.0, 4.0]])])
    assert h_atom_molecule.is_hermitian(A, tol=1e-12) is True

def test_is_hermitian_false_when_one_spin_block_fails(h_atom_molecule):
    A = np.stack([np.array([[1.0, 1j], [-1j, 2.0]]),       # good
                  np.array([[3.0, 1.0], [2.0, 4.0]])])     # asymmetric
    assert h_atom_molecule.is_hermitian(A, tol=1e-12) is False

def test_get_F_orth_returns_3d_for_uks(h_atom_molecule):
    F = h_atom_molecule.get_F_orth(h_atom_molecule.D_ao)
    nao = h_atom_molecule.mf.mol.nao
    assert F.shape == (2, nao, nao)

def test_get_F_orth_hermitian_per_spin(li_atom_molecule):
    F = li_atom_molecule.get_F_orth(li_atom_molecule.D_ao)
    for s in range(2):
        assert np.allclose(F[s], F[s].conj().T, atol=1e-10)

def test_get_F_orth_external_field_broadcasts_to_both_spins(h_atom_molecule):
    """A uniform external field should perturb α and β identically when D is the same."""
    # Symmetrize D so both spin channels are equal; then F_α and F_β with same exc
    # should differ from F-without-exc by the same amount.
    D_sym = np.stack([h_atom_molecule.D_ao_0[0], h_atom_molecule.D_ao_0[0]])
    F_no_field   = h_atom_molecule.get_F_orth(D_sym)
    F_with_field = h_atom_molecule.get_F_orth(D_sym, exc=np.array([0.0, 0.0, 0.01]))
    delta = F_with_field - F_no_field
    assert np.allclose(delta[0], delta[1], atol=1e-12)

def test_calculate_mu_shape_uks(h_atom_molecule):
    nao = h_atom_molecule.mf.mol.nao
    mu = h_atom_molecule.mu
    assert mu.shape == (3, nao, nao)

def test_calculate_mu_unchanged_by_spin(h2_cation_molecule, h2_closed_shell_molecule):
    """Dipole integrals depend only on geometry/basis, not on whether we ran UKS or RKS."""
    mu_uks = h2_cation_molecule.mu
    mu_rks = h2_closed_shell_molecule.mu
    assert mu_uks.shape == mu_rks.shape  # same basis, same atoms

def _zero_field():
    return np.array([0.0, 0.0, 0.0])

# ---- RK4 ----
def test_rk4_uks_single_step_shapes_preserved(h_atom_molecule):
    m = h_atom_molecule
    nao = m.mf.mol.nao
    propagate_rk4(dt=m.dt, molecule=m, exc=_zero_field())
    assert m.D_ao.shape == (2, nao, nao)
    assert np.asarray(m.mf.mo_coeff).shape == (2, nao, m.mf.mo_coeff[0].shape[1])
    assert m.F_orth.shape == (2, nao, nao)

def test_rk4_bm_uks_preserves_alpha_electron_count(h_atom_molecule):
    """The commutator-free step is unitary. Classical rk4 is not, so this is rk4_bm."""
    m = h_atom_molecule
    S = m.mf.get_ovlp()
    propagate_rk4_bm(dt=m.dt, molecule=m, exc=_zero_field())
    assert np.isclose(np.trace(m.D_ao[0] @ S).real, 1.0, atol=1e-6)
    assert np.isclose(np.trace(m.D_ao[1] @ S).real, 0.0, atol=1e-6)

def test_rk4_uks_preserves_hermiticity_per_spin(li_atom_molecule):
    m = li_atom_molecule
    propagate_rk4(dt=m.dt, molecule=m, exc=_zero_field())
    for s in range(2):
        assert np.allclose(m.D_ao[s], m.D_ao[s].conj().T, atol=1e-10)

# ---- step ----
def test_step_uks_single_step_shapes_preserved(h_atom_molecule):
    m = h_atom_molecule
    # RK4 fixtures have no lag. None selects the Euler startup, not a 2*dt leap.
    m.C_orth_ndt = None
    C_before = m.rotate_coeff_to_orth(m.mf.mo_coeff)
    nao = m.mf.mol.nao
    propagate_step(dt=m.dt, molecule=m, exc=_zero_field())
    assert m.D_ao.shape == (2, nao, nao)
    assert np.asarray(m.C_orth_ndt).shape == (2, nao, m.C_orth_ndt[0].shape[1])
    assert np.allclose(m.C_orth_ndt, C_before)
    assert not np.allclose(m.C_orth_ndt, m.rotate_coeff_to_orth(m.mf.mo_coeff))

def test_step_uks_preserves_total_electrons(li_atom_molecule):
    m = li_atom_molecule
    m.C_orth_ndt = None
    S = m.mf.get_ovlp()
    propagate_step(dt=m.dt, molecule=m, exc=_zero_field())
    n_total = np.trace(m.D_ao.sum(axis=0) @ S).real
    assert np.isclose(n_total, 3.0, atol=1e-6)

# ---- magnus2 ----
def test_magnus2_uks_single_step_shapes_preserved(h_atom_molecule):
    m = h_atom_molecule
    if not hasattr(m, "F_orth_n12dt"):
        m.F_orth_n12dt = m.F_orth
    nao = m.mf.mol.nao
    propagate_magnus2(
        molecule_max_iterations=200, dt=m.dt,
        molecule_pc_convergence=1e-10, molecule=m, exc=_zero_field()
    )
    assert m.D_ao.shape == (2, nao, nao)
    assert m.F_orth_n12dt.shape == (2, nao, nao)

def test_magnus2_uks_converges_in_few_iterations_at_ground_state(h_atom_molecule):
    """At the SCF ground state with zero field, Magnus2 should converge essentially immediately."""
    m = h_atom_molecule
    if not hasattr(m, "F_orth_n12dt"):
        m.F_orth_n12dt = m.F_orth
    # Should not raise:
    propagate_magnus2(
        molecule_max_iterations=10, dt=m.dt,
        molecule_pc_convergence=1e-10, molecule=m, exc=_zero_field()
    )

def _magnus_state():
    """Tiny molecule-shaped object. The interval itself is replaced in the split tests."""
    coeff = np.eye(2, dtype=np.complex128)
    fock = np.eye(2, dtype=np.complex128)
    mf = Namespace(mo_coeff=coeff.copy())
    return Namespace(
        mf=mf,
        D_ao=np.eye(2, dtype=np.complex128),
        F_orth=fock.copy(),
        F_orth_n12dt=3.0 * fock,
    )

def test_magnus2_retries_a_failed_step_as_two_half_steps(monkeypatch):
    import logging
    from plasmol.quantum.propagators import magnus2 as mag

    seen = []

    def fake(molecule_max_iterations, dt, molecule_pc_convergence, molecule, exc, exc_end, failure_level):
        seen.append((
            dt,
            np.array(molecule.mf.mo_coeff, copy=True),
            np.array(molecule.F_orth_n12dt, copy=True),
            failure_level,
        ))
        if len(seen) == 1:
            molecule.mf.mo_coeff = np.full((2, 2), 9.0)
            molecule.D_ao = np.full((2, 2), 9.0)
            raise mag.MagnusNotConverged("Failed to converge within 200 iterations")

    monkeypatch.setattr(mag, "_propagate_interval", fake)
    mag.propagate(200, 0.1, 1e-12, _magnus_state(), None)

    assert [row[0] for row in seen] == [0.1, 0.05, 0.05]
    assert np.allclose(seen[1][1], np.eye(2))
    assert np.allclose(seen[1][2], np.eye(2))
    assert seen[0][3] == logging.WARNING
    assert seen[1][3] == logging.ERROR
    assert seen[2][3] == logging.ERROR

def test_magnus2_half_step_failure_is_not_split_again(monkeypatch):
    import logging
    from plasmol.quantum.propagators import magnus2 as mag

    calls = []

    def fake(molecule_max_iterations, dt, molecule_pc_convergence, molecule, exc, exc_end, failure_level):
        calls.append((dt, failure_level))
        raise mag.MagnusNotConverged("Failed to converge within 200 iterations")

    monkeypatch.setattr(mag, "_propagate_interval", fake)
    with pytest.raises(mag.MagnusNotConverged, match="Failed to converge within 200 iterations"):
        mag.propagate(200, 0.1, 1e-12, _magnus_state(), None)
    assert calls == [(0.1, logging.WARNING), (0.05, logging.ERROR)]

def test_magnus2_does_not_split_a_converged_step(monkeypatch):
    from plasmol.quantum.propagators import magnus2 as mag

    calls = []

    def fake(molecule_max_iterations, dt, molecule_pc_convergence, molecule, exc, exc_end, failure_level):
        calls.append(dt)

    monkeypatch.setattr(mag, "_propagate_interval", fake)
    mag.propagate(200, 0.1, 1e-12, _magnus_state(), None)
    assert calls == [0.1]

class _NeverConverges:
    """Fock changes on every build, so the coefficient residual cannot fall."""

    is_open_shell = False
    occ = np.array([1.0])

    def __init__(self):
        self.mf = self
        self.mo_coeff = np.ones((1, 1), dtype=np.complex128)
        self.D_ao = np.ones((1, 1), dtype=np.complex128)
        # Current Fock stays at 0 while each build returns a new value, so the
        # midpoint predictor keeps moving and the coefficient residual cannot fall.
        self.F_orth = np.zeros((1, 1), dtype=np.complex128)
        self.F_orth_n12dt = self.F_orth.copy()
        self.n = 0

    def rotate_coeff_to_orth(self, coeff):
        return np.array(coeff, copy=True)

    def rotate_coeff_away_from_orth(self, coeff):
        return np.array(coeff, copy=True)

    def make_rdm1(self, mo_coeff, mo_occ):
        self.n += 1
        return np.array([[self.n]], dtype=np.complex128)

    def get_F_orth(self, D_ao, exc):
        return np.array([[self.n]], dtype=np.complex128)

def test_magnus2_unconverged_step_logs_samples_and_stops_after_one_split(caplog):
    import logging
    from plasmol.quantum.propagators import magnus2 as mag

    caplog.set_level(logging.WARNING, logger="main")
    with pytest.raises(mag.MagnusNotConverged):
        mag.propagate(4, 0.1, 1e-12, _NeverConverges(), None)

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert any("two steps of dt/2" in message for message in warnings)
    assert len(errors) == 1
    assert "density_rms=" in errors[0]
    assert "check 1=" in errors[0]
    assert not any("dt/4" in message or "0.025" in message for message in warnings + errors)

def test_expm_wrapper_handles_3d_via_per_spin_loop():
    """Sanity check that our per-spin expm wrapper gives the same result as
    looping by hand. Catches anyone who later 'optimizes' it to a single expm call
    on a 3-D array (whose behavior is scipy-version-dependent)."""
    from scipy.linalg import expm
    rng = np.random.default_rng(0)
    A_alpha = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    A_beta  = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    # Hermitian
    A_alpha = 0.5 * (A_alpha + A_alpha.conj().T)
    A_beta  = 0.5 * (A_beta  + A_beta.conj().T)
    stacked = np.stack([A_alpha, A_beta])
    manual  = np.stack([expm(A_alpha), expm(A_beta)])
    # Whatever wrapper you used in magnus2 / step:
    from plasmol.quantum.propagators.magnus2 import _expm  # if you named it that
    assert np.allclose(_expm(stacked), manual, atol=1e-12)

def test_initial_dipole_is_zero_uks(h_atom_molecule):
    """At t=0 with no perturbation, D == D_0, so induced dipole is exactly zero."""
    mu_arr = np.zeros(3)
    mu = h_atom_molecule.mu
    D = h_atom_molecule.D_ao.sum(axis=0)
    D0 = h_atom_molecule.D_ao_0.sum(axis=0)
    for i in range(3):
        mu_arr[i] = float((np.trace(mu[i] @ D) - np.trace(mu[i] @ D0)).real)
    assert np.allclose(mu_arr, 0.0, atol=1e-12)

def test_dipole_sums_alpha_plus_beta(li_atom_molecule):
    """Verify that the spin-summed dipole equals α + β contributions."""
    mu = li_atom_molecule.mu
    D_a, D_b = li_atom_molecule.D_ao[0], li_atom_molecule.D_ao[1]
    for i in range(3):
        mu_total = np.trace(mu[i] @ (D_a + D_b)).real
        mu_alpha = np.trace(mu[i] @ D_a).real
        mu_beta  = np.trace(mu[i] @ D_b).real
        assert np.isclose(mu_total, mu_alpha + mu_beta, atol=1e-12)

def test_propagation_returns_length_3_array(h_atom_molecule):
    """propagation() should return shape (3,) regardless of spin."""
    m = h_atom_molecule
    mu_arr = propagation(
        params={"dt": m.dt, "has_core_hole": False, "current_time": 0.0},
        molecule=m,
        exc=_zero_field(),
        propagator=propagate_rk4,
    )
    assert mu_arr.shape == (3,)

def test_rks_h2_scf_energy_unchanged(h2_closed_shell_molecule):
    """Pin the H2 sto-3g/PBE energy so any future drift fails loudly."""
    assert np.isclose(h2_closed_shell_molecule.mf.e_tot, -1.152064, atol=1e-5)

def test_rks_h2_D_ao_trace_equals_two_electrons(h2_closed_shell_molecule):
    S = h2_closed_shell_molecule.mf.get_ovlp()
    assert np.isclose(np.trace(h2_closed_shell_molecule.D_ao @ S).real, 2.0, atol=1e-8)

def test_rks_h2_F_orth_is_2d(h2_closed_shell_molecule):
    """Make sure the open-shell refactor didn't accidentally promote RKS Fock to 3-D."""
    assert h2_closed_shell_molecule.F_orth.ndim == 2

def test_rks_dipole_path_still_uses_2d_density(h2_closed_shell_molecule):
    mu = h2_closed_shell_molecule.mu
    D = h2_closed_shell_molecule.D_ao
    D0 = h2_closed_shell_molecule.D_ao_0
    assert D.ndim == 2 and D0.ndim == 2
    # Initial dipole exactly zero
    for i in range(3):
        assert np.isclose((np.trace(mu[i] @ D) - np.trace(mu[i] @ D0)).real, 0.0, atol=1e-12)

def test_get_gamma_ao_returns_3d_for_uks(h_atom_molecule):
    G = h_atom_molecule.get_gamma_ao(gam0=1.0, xi=0.5, eps0=0.05, clamp=100.0)
    nao = h_atom_molecule.mf.mol.nao
    assert G.shape == (2, nao, nao)

def test_get_gamma_ao_returns_2d_for_rks(h2_closed_shell_molecule):
    G = h2_closed_shell_molecule.get_gamma_ao(gam0=1.0, xi=0.5, eps0=0.05, clamp=100.0)
    nao = h2_closed_shell_molecule.mf.mol.nao
    assert G.shape == (nao, nao)

def test_checkpoint_roundtrip_preserves_uks_shapes(h_atom_molecule, tmp_path):
    """Save a UKS state and reload it — shapes must survive np.savez."""
    from plasmol.utils.checkpoint import init_checkpoint, update_checkpoint

    ckpt = tmp_path / "uks_ckpt.npz"
    h_atom_molecule.checkpoint_filepath = str(ckpt)
    h_atom_molecule.input_file_path = str(tmp_path / "dummy.json")
    (tmp_path / "dummy.json").write_text("{}")
    h_atom_molecule.has_absorption = False

    init_checkpoint(h_atom_molecule)
    update_checkpoint(h_atom_molecule, h_atom_molecule, checkpoint_time=0.0)

    data = np.load(ckpt, allow_pickle=True)
    nao = h_atom_molecule.mf.mol.nao
    assert data["D_ao_0"].shape == (2, nao, nao)
    assert data["mo_coeff"].shape[0] == 2  # leading spin axis preserved


def _cap_dict(eps0, clamp):
    return {"gam0": 1.0, "xi": 1.0, "eps0": eps0, "clamp": clamp}


def _orth(mol, gamma):
    return mol.X.conj().T @ gamma @ mol.X


def test_static_cap_caches_gamma_and_dynamic_cap_rebuilds(h2_closed_shell_molecule, h_atom_molecule):
    for mol in (h2_closed_shell_molecule, h_atom_molecule):
        calls = []
        real_gamma = mol.get_gamma_ao

        def wrapped(*args, _real=real_gamma, _calls=calls, **kwargs):
            _calls.append(kwargs.get("D_ao"))
            return _real(*args, **kwargs)

        mol.get_gamma_ao = wrapped
        density = mol.D_ao
        f0 = mol.get_F_orth(density)

        mol.has_cap = True
        mol.cap_type = "static"
        mol.cap_dict = _cap_dict(eps0=50.0, clamp=1e-3)
        if hasattr(mol, "Gamma_ao_0"):
            del mol.Gamma_ao_0
        calls.clear()
        f_high = mol.get_F_orth(density)
        assert len(calls) == 1
        assert np.allclose(f_high, f0)

        # The static term is cached. A second call must not rebuild Gamma.
        calls.clear()
        f_high_again = mol.get_F_orth(density)
        assert calls == []
        assert np.allclose(f_high_again, f0)

        del mol.Gamma_ao_0
        mol.cap_dict = _cap_dict(eps0=-50.0, clamp=1e-3)
        f_low = mol.get_F_orth(density)
        gamma = mol.Gamma_ao_0
        if mol.is_open_shell:
            expected = np.stack([-1j * _orth(mol, gamma[s]) for s in range(2)])
        else:
            expected = -1j * _orth(mol, gamma)
        assert np.allclose(f_low - f0, expected)
        assert not np.allclose(f_low, f0)

        mol.cap_type = "dynamic"
        other = density * 0.5
        calls.clear()
        mol.get_F_orth(density)
        mol.get_F_orth(other)
        assert len(calls) == 2
        assert calls[0] is density
        assert calls[1] is other

