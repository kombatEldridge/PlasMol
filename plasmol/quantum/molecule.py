# quantum/molecule.py
import math
import logging
import numpy as np
from pyscf import gto, dft
from pyscf.scf import addons
from scipy.linalg import inv

from plasmol.quantum.core_hole import setup_core_hole_mo_logging, remove_core_electrons
from plasmol.quantum.matrices import initialize_density_and_fock
from plasmol.utils import constants

logger = logging.getLogger("main")

class MOLECULE():
    """
    Represents a molecule in the RT-TDDFT simulation.

    Manages quantum mechanical properties, SCF calculations, and time propagation state.
    """
    def __init__(self, params):
        """
        Initialize the MOLECULE object with input file and parameters.

        Sets up the molecule from the input file, performs initial SCF calculation,
        and loads from checkpoint if available.

        Parameters:
        params : object
            Parameters object with simulation settings.

        Returns:
        None
        """
        for key, value in params.__dict__.items():
            setattr(self, key, value)

        self.mol = gto.M(atom=self.molecule_coords,
                    basis=self.molecule_basis,
                    unit='B',
                    charge=self.molecule_charge,
                    spin=self.molecule_spin,
                    cart=bool(getattr(self, 'molecule_cartesian', True)))
        self.mol.verbose = 0
        self.is_open_shell = (self.molecule_spin != 0) or getattr(self, 'force_open_shell', False)
        
        if self.is_open_shell:
            logger.debug("Spin is nonzero. Initializing open-shell calculation.")
            self.mf = dft.UKS(self.mol)
        else:
            logger.debug("Initializing closed-shell calculation.")
            self.mf = dft.RKS(self.mol)
        
        if hasattr(self, 'molecule_lrc_parameter'):
            if isinstance(self.molecule_lrc_parameter, (int, float)):
                self.mf.omega = self.molecule_lrc_parameter
        
        self.mf.xc = self.molecule_xc
        grid_level = getattr(self, 'molecule_grid_level', None)
        
        if grid_level is not None:
            self.mf.grids.level = int(grid_level)
        
        self.mf.kernel()

        self.C = self.mf.mo_coeff.copy()

        # The "neutral" terminology used for comparison in core-hole funcs
        if not self.is_open_shell:
            self.occ_neutral = self.mf.get_occ().copy()
            self.mo_energy = self.mf.mo_energy.copy()
        else:
            self.occ_neutral = (self.mf.mo_occ[0].copy(), self.mf.mo_occ[1].copy())
            self.mo_energy = (self.mf.mo_energy[0].copy(), self.mf.mo_energy[1].copy())

        if self.has_core_hole:
            setup_core_hole_mo_logging(self)
            remove_core_electrons(self, self.mo_removal_index_dict,
                                  getattr(self, 'mo_removal_spin_dict', None),
                                  initial_state=getattr(self, 'core_hole_initial_state', 'sudden'))
            self.occ = self.mf.mo_occ
        else:
            self.occ = self.mf.get_occ()

        if self.is_open_shell:
            occ_a, occ_b = self.mf.mo_occ
            n_occ_a = int(np.sum(occ_a > 0))
            n_occ_b = int(np.sum(occ_b > 0))
            logger.debug(f"Number of Occupied MOs: α={n_occ_a}, β={n_occ_b}")
            if n_occ_a > 0:
                e_homo_a = self.mf.mo_energy[0][occ_a > 0][-1]
                logger.debug(f"E_HOMO(α) = {e_homo_a:.6f} Ha ({e_homo_a*27.2114:.6f} eV)")
            if n_occ_b > 0:
                e_homo_b = self.mf.mo_energy[1][occ_b > 0][-1]
                logger.debug(f"E_HOMO(β) = {e_homo_b:.6f} Ha ({e_homo_b*27.2114:.6f} eV)")
        else:
            n_occ = int(np.sum(self.mf.mo_occ > 0))
            logger.debug(f"Number of Occupied MOs: {n_occ}")
            if n_occ > 0:
                e_homo = self.mf.mo_energy[self.mf.mo_occ > 0][-1]
                logger.debug(f"E_HOMO energy: {e_homo:.6f} Ha, {e_homo*27.2114:.6f} eV")

        # This sets the origin of the dipole integrals to the 
        # center of nuclear charge, so the nuclear dipole 
        # is zero there and the electronic dipole is not measured 
        # from whatever point the geometry used as the coordinate origin.
        charges = self.mf.mol.atom_charges()
        coords = self.mf.mol.atom_coords()
        nuc_charge_center = np.einsum('z,zx->x', charges, coords) / charges.sum()
        self.mf.mol.set_common_orig_(nuc_charge_center)

        # Initialize matrices and wavefunction
        self.S = self.mf.get_ovlp()
        self.X = addons.canonical_orth_(self.S)

        if not self.is_hermitian(np.dot(self.X.conj().T, self.X), tol=self.molecule_hermiticity_tolerance):
            logger.warning("Orthogonalization matrix X may not be unitary")

        # Resume rebuilds F[D, E] inside initialize_density_and_fock, and that
        # Fock adds -μ·E. The dipole integrals depend only on the geometry.
        self.mu = -1 * self.mf.mol.intor('int1e_r', comp=3)

        # We need to load these mats differently depending
        # on if we are resuming from a checkpoint file 
        initialize_density_and_fock(self)

        if not self.is_hermitian(self.D_ao, tol=1e-12):
            raise ValueError("Initial density matrix in AO is not Hermitian")
        
        self.volume = self.get_volume(self.molecule_atoms)

    def get_F_orth(self, D_ao, exc=None):
        """
        Compute the Fock matrix in the orthogonal basis.
        Fully supports RKS and UKS.
        """
        F_ao = self.mf.get_fock(dm=D_ao).astype(np.complex128)
        if exc is not None:
            potential = -1.0 * np.einsum('xij,x->ij', self.mu, exc)
            if self.is_open_shell:
                potential = np.stack([potential, potential])
            F_ao = F_ao + potential
        if self.has_cap:
            cap_kwargs = {k: v for k, v in self.cap_dict.items() if k != "type"}
            if not hasattr(self, 'Gamma_ao_0'):
                self.Gamma_ao_0 = self.get_gamma_ao(**cap_kwargs)
            if self.cap_type == 'static':
                F_ao = F_ao - 1j * self.Gamma_ao_0
            elif self.cap_type == 'dynamic':
                F_ao = F_ao - 1j * self.get_gamma_ao(**cap_kwargs, D_ao=D_ao)

        if self.is_open_shell:
            return np.stack([self.X.conj().T @ F_ao[s] @ self.X for s in range(2)])
        else:
            return self.X.conj().T @ F_ao @ self.X
    
    def rotate_coeff_to_orth(self, coeff_ao):
        """
        Transform MO coefficients from AO → orthogonal basis.
        Supports both RKS (2-D) and UKS (3-D / list).
        """
        Xinv = np.linalg.inv(self.X)
        if self.is_open_shell:
            # coeff_ao is (2, nao, nmo) or list of two arrays
            return np.stack([Xinv @ coeff_ao[s] for s in range(2)])
        else:
            return Xinv @ coeff_ao

    def rotate_coeff_away_from_orth(self, coeff_orth):
        """
        Transform MO coefficients from orthogonal → AO basis.
        Supports both RKS and UKS.
        """
        if self.is_open_shell:
            return np.stack([self.X @ coeff_orth[s] for s in range(2)])
        else:
            return self.X @ coeff_orth

    def is_hermitian(self, A, tol):
        """
        Check if a matrix is Hermitian within a tolerance.

        Parameters:
        A : np.ndarray
            Matrix to check.
        tol : float
            Numerical tolerance for Hermitian property.

        Returns:
        bool
            True if the matrix is Hermitian within tolerance, False otherwise.
        """
        if A.ndim == 3:
            return all(np.allclose(a, a.conj().T, rtol=0, atol=tol) for a in A)
        return np.allclose(A, A.conj().T, rtol=0, atol=tol)

    def get_volume(self, coords):
        volume = 0
        for atom in coords:
            if atom in constants.vdw_radii:
                radius = constants.vdw_radii[atom]
                volume += (4 / 3) * math.pi * (radius ** 3)
            else:
                logger.warning(f"Warning: No van der Waals radius for {atom}")
            
        # Dividing by 0.14818471 Å³ will set the volume to atomic units.
        return volume / constants.V_AU_AA3

    # ------------------------------------ #
    #              Additional              #
    #       functions can be defined       #
    #    here and added mid-simulation     #
    #      in quantum/propagation.py       #
    # ------------------------------------ #
    
    def get_gamma_ao(self, gam0, xi, eps0, clamp, D_ao=None):
        """
        Construct a diagonal damping matrix (Gamma(t) in the AO basis)
        according to Lopata2013: https://doi.org/10.1021/ct400569s

        Gamma_orth = self.X.conj().T @ G_ao @ self.X 
        ==> inv(self.X.conj().T) @ Gamma_orth = G_ao @ self.X 
        ==> inv(self.X.conj().T) @ Gamma_orth @ inv(self.X) = G_ao

        Parameters:
        None

        Returns:
        np.ndarray
            Gamma(t) matrix.
        """
        if D_ao is None:
            D_ao = self.D_ao_0
            
        F_ao = self.mf.get_fock(dm=D_ao).astype(np.complex128)
        F_orth = self.X.conj().T @ F_ao @ self.X

        def _gamma_one_spin(F_orth_s):
            eps, C_prime = np.linalg.eigh(F_orth_s)
            M = len(eps)
            gamma = np.zeros(M, dtype=float)
            for i in range(M):
                e_tilde = eps[i] - eps0
                if e_tilde > 0:
                    gamma[i] = min(clamp, gam0 * (np.exp(xi * e_tilde) - 1.0))
            Gamma_orth = C_prime @ np.diag(gamma) @ C_prime.conj().T
            Gamma_ao = inv(self.X.conj().T) @ Gamma_orth @ inv(self.X)
            return Gamma_ao
        
        if F_orth.ndim == 3:
            return np.stack([_gamma_one_spin(F_orth[s]) for s in range(F_orth.shape[0])])
        return _gamma_one_spin(F_orth)
