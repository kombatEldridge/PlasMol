# utils/struct.py

# Each entry is a tuple:
# (attribute_name, path_as_list, is_section_dict, boolean_name, default_value, section_condition, data_type, description, units)
param_defs = [
    # Settings (always required)
    ('dt', ['settings', 'dt'], False, None, None, None, (int, float), "Time step", "a.u."),
    ('t_end', ['settings', 't_end'], False, None, None, None, (int, float), "End time", "a.u."),
    ('driver_str', ['settings', 'driver', 'name'], True, 'has_custom', None, None, str, "Driver to run. settings.driver may be this name as a string, or a dict with 'name' plus driver-specific keys", None),

    # Plasmon params
    ('plasmon_dict', ['plasmon'], True, "has_plasmon", None, 'plasmon', dict, None, None),

    # Plasmon simulation params
    ('plasmon_simulation_dict', ['plasmon', 'simulation'], True, 'has_simulation', None, 'plasmon', dict, None, None),
    ('plasmon_cell_length', ['plasmon', 'simulation', "cell_length"], False, 'has_simulation', 0.1, 'plasmon', (int, float), "Length of the simulation cell (used if cell_volume not provided)", "μm"),
    ('plasmon_cell_volume', ['plasmon', 'simulation', "cell_volume"], False, 'has_simulation', None, 'plasmon', list, "Simulation cell volume (overrides cell_length if provided)", "μm"),
    ('plasmon_pml_thickness', ['plasmon', 'simulation', "pml_thickness"], False, 'has_simulation', 0.01, 'plasmon', (int, float), "Thickness of the PML absorbing boundary layers (recommended to be close to half the largest wavelength)", "μm"),
    ('plasmon_symmetries', ['plasmon', 'simulation', 'symmetries'], False, 'has_simulation', None, 'plasmon', list, "Symmetry operations (axis followed by phase) e.g. ['Y', 1, 'Z', -1]", None),
    ('plasmon_surrounding_material_index', ['plasmon', 'simulation', "surrounding_material_index"], False, 'has_simulation', 1.33, 'plasmon', (int, float), "Refractive index of the surrounding medium", None),
    ('plasmon_courant', ['plasmon', 'simulation', "courant"], False, 'has_simulation', 0.5, 'plasmon', (int, float), "Courant number for spatial/temporal resolution", None),

    # Plasmon source params
    ('plasmon_source_dict', ['plasmon', 'source'], True, "has_plasmon_source", None, 'plasmon', dict, None, None),
    ('plasmon_source_type', ['plasmon', 'source', 'type'], False, 'has_plasmon_source', None, 'plasmon', str, "Type of source ('continuous', 'gaussian', 'kick', or 'custom')", None),
    ('plasmon_source_center', ['plasmon', 'source', 'center'], False, 'has_plasmon_source', None, 'plasmon', list, "Center coordinates of the source", "μm"),
    ('plasmon_source_size', ['plasmon', 'source', 'size'], False, 'has_plasmon_source', None, 'plasmon', list, "Size of the source volume (for 3D simulations, propagation dimension should be zero)", "μm"),
    ('plasmon_source_component', ['plasmon', 'source', 'component'], False, 'has_plasmon_source', None, 'plasmon', str, "Electric field component the source acts on. Optional when the driver sets polarization (hybrid absorption, scatter_response_fxn)", None),
    ('plasmon_source_amplitude', ['plasmon', 'source', 'amplitude'], False, 'has_plasmon_source', 1, 'plasmon', (int, float), "Overall amplitude multiplying the source", None),
    ('plasmon_source_is_integrated', ['plasmon', 'source', 'is_integrated'], False, 'has_plasmon_source', True, 'plasmon', bool, "Whether the source is integrated over time (dipole moment)", None),
    ('plasmon_source_additional_parameters', ['plasmon', 'source', 'additional_parameters'], False, 'has_plasmon_source', None, 'plasmon', dict, "Type-specific parameters (frequency, wavelength, width, etc.)", "μm"),

    # Nanoparticle params
    ('nanoparticle_dict', ['plasmon', 'nanoparticle'], True, "has_nanoparticle", None, 'plasmon', dict, None, None),
    ('nanoparticle_material', ['plasmon', 'nanoparticle', 'material'], False, 'has_nanoparticle', None, 'plasmon', str, "Material name from meep.materials, or the name a material_file assigns onto that module", None),
    ('nanoparticle_material_file', ['plasmon', 'nanoparticle', 'material_file'], False, 'has_nanoparticle', None, 'plasmon', str, "Python file that assigns meep.materials.<material>. The name must not already be a built-in Medium. Path is relative to the JSON file.", None),
    ('nanoparticle_radius', ['plasmon', 'nanoparticle', 'radius'], False, 'has_nanoparticle', None, 'plasmon', (int, float), "Radius of the spherical nanoparticle", "μm"),
    ('nanoparticle_center', ['plasmon', 'nanoparticle', 'center'], False, 'has_nanoparticle', [0,0,0], 'plasmon', list, "Center coordinates of the nanoparticle", "μm"),

    # Images params
    ('images_dict', ['plasmon', 'images'], True, "has_images", None, 'plasmon', dict, None, None),
    ('images_timesteps_between', ['plasmon', 'images', 'timesteps_between'], False, 'has_images', None, 'plasmon', int, "Number of Meep timesteps between PNG frame outputs", None),
    ('images_additional_parameters', ['plasmon', 'images', 'additional_parameters'], False, 'has_images', ["-Zc dkbluered", "-S 10"], 'plasmon', list, "Additional arguments passed to Meep's output_png (from h5topng)", None),
    ('images_dir_name', ['plasmon', 'images', 'dir_name'], False, 'has_images', "plasmol-images", 'plasmon', str, "Directory name where PNG frames will be saved", None),
    ('images_make_gif', ['plasmon', 'images', 'make_gif'], False, 'has_images', True, 'plasmon', bool, "Automatically create animated GIF from the PNG frames after simulation", None),

    # Molecule w/in Plasmon params
    ('plasmol_molecule_position', ['plasmon', 'molecule', 'position'], True, "has_molecule_position", None, 'plasmon', list, "Position of the quantum molecule inside the Meep cell", "μm"),
    ('plasmon_tolerance_field_e', ['plasmon', 'molecule', "tolerance_field_e"], False, 'has_molecule_position', 1e-20, 'plasmon', (int, float), "Minimum |E| before quantum propagation is triggered", "a.u."),
    ('plasmol_back_propagation', ['plasmon', 'molecule', 'back_propagation'], False, "has_molecule_position", True, 'plasmon', bool, "Whether to include back-propagation of the molecule", None),
    ('plasmol_back_propagation_sym_override', ['plasmon', 'molecule', 'back_propagation_sym_override'], False, "has_molecule_position", False, 'plasmon', bool, "Allow mirror symmetries with back-propagation when the molecule is on a coordinate axis (not recommended; the induced dipole may still violate symmetries)", None),

    # Molecule params
    ('molecule_dict', ['molecule'], True, "has_molecule", None, 'molecule', dict, None, None),
    ('molecule_geometry', ['molecule', 'geometry'], False, 'has_molecule', None, 'molecule', (list, str), "Molecular geometry as list of atom+coord entries or path to .xyz file", None),
    ('molecule_geometry_units', ['molecule', 'geometry_units'], False, 'has_molecule', None, 'molecule', str, "Units of the geometry coordinates", None),
    ('molecule_rotation', ['molecule', 'rotation'], False, 'has_molecule', None, 'molecule', (dict, list), "Active rotation of the nuclear frame applied before SCF. An object {axis, angle_deg} or {align: {from_atom, to_atom, axis}, twist_deg}, or a list of those applied in order. Omitted means the input geometry is used as written. The source .xyz is not modified.", None),
    ('molecule_basis', ['molecule', 'basis'], False, 'has_molecule', None, 'molecule', str, "Basis set name (e.g. '6-31g')", None),
    ('molecule_basis_coords', ['molecule', 'basis_coords'], False, 'has_molecule', None, 'molecule', str, "Gaussian angular type: 'cartesian' (6 d functions, PlasMol default, stock NWChem) or 'spherical' (5 d functions, PySCF default)", None),
    ('molecule_cartesian', ['molecule', 'cartesian'], False, 'has_molecule', True, 'molecule', bool, "If true (PlasMol default), use Cartesian Gaussians (6 d functions). False is spherical (5 d). Alias of basis_coords.", None),
    ('molecule_grid_level', ['molecule', 'grid_level'], False, 'has_molecule', None, 'molecule', int, "PySCF DFT quadrature grid level (0–9). Omit to use the PySCF default.", None),
    ('molecule_charge', ['molecule', 'charge'], False, 'has_molecule', 0, 'molecule', int, "Total molecular charge", None),
    ('molecule_spin', ['molecule', 'spin'], False, 'has_molecule', 0, 'molecule', int, "Spin multiplicity minus one (0 = singlet)", None),
    ('molecule_xc', ['molecule', 'xc'], False, 'has_molecule', None, 'molecule', str, "Exchange-correlation functional", None),
    ('molecule_lrc_parameter', ['molecule', 'lrc_parameter'], False, 'has_molecule', None, 'molecule', (float, str), "Long-range correction parameter (mu/omega) for RSH functionals", "a.u."),
    ('molecule_propagator_str', ['molecule', 'propagator', "type"], False, 'has_molecule', 'magnus2', 'molecule', str, "Time-propagation algorithm", None),
    ('molecule_pc_convergence', ['molecule', 'propagator', "pc_convergence"], False, 'has_molecule', 1e-12, 'molecule', (int, float), "Predictor-corrector convergence threshold (magnus2 and rk4_bm)", "a.u."),
    ('molecule_max_iterations', ['molecule', 'propagator', "max_iterations"], False, 'has_molecule', 200, 'molecule', int, "Maximum predictor-corrector iterations (magnus2 and rk4_bm)", None),
    ('molecule_hermiticity_tolerance', ['molecule', 'hermiticity_tolerance'], False, 'has_molecule', 1e-12, 'molecule', (int, float), "Tolerance for checking Hermitian matrices", "a.u."),
    
    # Source params (molecule section)
    ('molecule_source_dict', ['molecule', 'source'], True, "has_molecule_source", None, 'molecule', dict, None, None),
    ('molecule_source_type', ['molecule', 'source', 'type'], False, 'has_molecule_source', None, 'molecule', str, "Shape of the external electric field source", None),
    ('molecule_source_intensity', ['molecule', 'source', 'intensity'], False, 'has_molecule_source', None, 'molecule', (int, float), "Electric field intensity", "a.u."),
    ('molecule_source_peak_time', ['molecule', 'source', 'peak_time'], False, 'has_molecule_source', None, 'molecule', (int, float), "Time at which the pulse/kick peaks", "a.u."),
    ('molecule_source_width_steps', ['molecule', 'source', 'width_steps'], False, 'has_molecule_source', None, 'molecule', int, "Width of the pulse in time steps", None),
    ('molecule_source_component', ['molecule', 'source', 'component'], False, 'has_molecule_source', None, 'molecule', str, "Direction of the electric field", None),
    ('molecule_source_additional_parameters', ['molecule', 'source', 'additional_parameters'], False, 'has_molecule_source', None, 'molecule', dict, "Additional parameters (wavelength or frequency for pulse)", "μm"),

    # Lopata CAP params
    ('cap_dict', ['molecule', 'cap'], True, "has_cap", None, 'molecule', dict, None, None),
    ('cap_type', ['molecule', 'cap', "type"], False, 'has_cap', "static", 'molecule', str, "Type of CAP (static or dynamic)", None),
    ('cap_gam0', ['molecule', 'cap', "gam0"], False, 'has_cap', 1.0, 'molecule', (int, float), "Base CAP strength", "a.u."),
    ('cap_xi', ['molecule', 'cap', "xi"], False, 'has_cap', 0.5, 'molecule', (int, float), "Energy-dependent CAP exponent", None),
    ('cap_eps0', ['molecule', 'cap', "eps0"], False, 'has_cap', 0.05, 'molecule', (int, float, str), "Reference energy for CAP", "a.u."),
    ('cap_clamp', ['molecule', 'cap', "clamp"], False, 'has_cap', 100, 'molecule', (int, float), "Maximum allowed CAP value", "a.u."),

    # Sudden core-hole (SCH / DCH) — production on quantum / absorption / plasmol
    ('core_hole_dict', ['molecule', 'core_hole'], True, "has_core_hole", None, 'molecule', dict, "Sudden SCH/DCH subsection: MO indices to ionize and occupation logging", None),
    ('mo_removal_index_dict', ['molecule', 'core_hole', 'mo_removal_index_dict'], False, 'has_core_hole', None, 'molecule', dict, "Dictionary mapping 0-based MO indices to the electrons to remove: 1 (the α electron), 2 (α and β), a spin label \"alpha\"/\"a\" or \"beta\"/\"b\", or a list of labels such as [\"alpha\", \"beta\"]. The core_hole driver uses the keys as MOs to survey and ignores the values.", None),
    ('core_hole_watch_indices', ['molecule', 'core_hole', 'watch_indices'], False, 'has_core_hole', None, 'molecule', list, "List of 0-based MO indices to include in the final hole-occupation plot. Logging always covers MOs 0 through neutral LUMO+1; omit or null to plot all logged MOs.", None),
    ('core_hole_mo_occ_filepath', ['molecule', 'core_hole', 'mo_occ_filepath'], False, 'has_core_hole', None, 'molecule', str, "Path to the CSV of time-dependent hole occupations", None),
    ('core_hole_filter_by_amplitude', ['molecule', 'core_hole', 'filter_by_amplitude'], False, 'has_core_hole', False, 'molecule', bool, "If true, plot_core_hole_mo_occupations keeps only MOs with peak-to-peak amplitude > amplitude_threshold", None),
    ('core_hole_amplitude_threshold', ['molecule', 'core_hole', 'amplitude_threshold'], False, 'has_core_hole', 0.2, 'molecule', (int, float), "Peak-to-peak hole-occupation amplitude cutoff when filter_by_amplitude is true", None),
    ('core_hole_initial_state', ['molecule', 'core_hole', 'initial_state'], False, 'has_core_hole', "sudden", 'molecule', str, "Initial core-hole state: \"sudden\" (neutral MOs with the listed spin orbitals emptied, no re-SCF; default) or \"relaxed\" (MOM/Delta-SCF re-optimization of the ion with the same spin orbitals kept empty)", None),

    # Checkpointing params
    ('checkpoint_dict', ['files', 'checkpoint'], True, "has_checkpoint", None, None, dict, None, None),
    ('checkpoint_filepath', ['files', 'checkpoint', 'filepath'], False, 'has_checkpoint', None, None, str, "Path to the checkpoint .npz file", None),
    ('checkpoint_frequency_steps', ['files', 'checkpoint', 'frequency_steps'], False, 'has_checkpoint', None, None, int, "Number of timesteps between checkpoint saves", None),
    ('checkpoint_frequency_time', ['files', 'checkpoint', 'frequency_time'], False, 'has_checkpoint', None, None, (int, float), "Amount of time between checkpoint saves", "a.u."),

    # Files
    ('field_e_filepath', ['files', 'field_e_filepath'], False, None, "field_e.csv", None, str, "File path for electric field at molecule position", None),
    ('field_p_filepath', ['files', 'field_p_filepath'], False, None, "field_p.csv", None, str, "File path for induced polarization at molecule position", None),
    ('spectra_e_vs_p_filepath', ['files', 'spectra_e_vs_p_filepath'], False, None, f"field_e_vs_p.png", None, str, "File path for electric vs polarization field plot", None),

    # Additional Parameters

    ## Checkpoint / resume
    ('checkpoint_filename_used', ['additional_parameters', 'checkpoint_filename_used'], False, None, None, None, str, "Path to the checkpoint .npz used for this resume run (injected into the restored input when restoring files with -c)", None),
    
    ## Driver: absorption (settings.driver keys besides 'name')
    ('absorption_gamma', ['settings', 'driver', 'gamma'], False, 'has_absorption', 0, 'molecule', (int, float), "Broadening factor for Fourier transformed spectrum", "a.u."),
    ('absorption_min_ev', ['settings', 'driver', 'min_ev'], False, 'has_absorption', 1.5, 'molecule', (int, float), "Minimum energy for Fourier transformed spectrum", "eV"),
    ('absorption_max_ev', ['settings', 'driver', 'max_ev'], False, 'has_absorption', 5.0, 'molecule', (int, float), "Maximum energy for Fourier transformed spectrum", "eV"),
    ('absorption_npz_filepath', ['settings', 'driver', 'npz_filepath'], False, 'has_absorption', None, 'molecule', str, "File path for npz file containing imaginary absorption and frequencies", None),
    ('absorption_spectrum_filepath', ['settings', 'driver', 'spectrum_filepath'], False, 'has_absorption', None, 'molecule', str, "Output file path for the absorption spectrum plot", None),
    ('absorption_tau', ['settings', 'driver', 'tau'], False, 'has_absorption', None, 'molecule', (int, float), "Artificial damping time constant tau; applied as exp(-t/tau) to polarization field before FFT", "a.u."),
    ('absorption_use_existing_e_field_ref', ['settings', 'driver', 'use_existing_e_field_ref'], False, 'has_absorption', False, 'molecule', bool, "Whether to use an existing vacuum E_inc field reference", None),
    ('absorption_field_e_ref_filepath', ['settings', 'driver', 'field_e_ref_filepath'], False, 'has_absorption', 'field_e_ref.csv', 'molecule', str, "Vacuum E_inc CSV (time,xx,yy,zz). If the file exists it is used and vacuum reference sims are skipped; otherwise Meep absorption runs write the merged reference here (default field_e_ref.csv)", None),
    ('absorption_reference_only', ['settings', 'driver', 'reference_only'], False, 'has_absorption', False, 'molecule', bool, "If true, only run vacuum reference E_inc simulations (no molecule/NP production runs, no spectrum); write merged field_e_ref_filepath and exit", None),
    ('absorption_polarization', ['settings', 'driver', 'polarization'], False, 'has_absorption', 'full', 'molecule', str, "Absorption polarization: 'full' (x+y+z, no NP), 'parallel' (E along NP–mol axis), 'perpendicular' (E perp. to that axis), or 'single' (JSON source as given). 'full' is rejected when a nanoparticle is present.", None),
    ('absorption_perp_component', ['settings', 'driver', 'perp_component'], False, 'has_absorption', None, 'molecule', str, "Optional Cartesian component ('x','y','z') for perpendicular mode; if omitted, chosen as the axis most orthogonal to the NP–molecule vector", None),
    ('absorption_observables', ['settings', 'driver', 'observables'], False, 'has_absorption', ["cross_section"], 'molecule', list, "Which absorption spectra to write: 'cross_section' (σ_m), 'dissipative_power' (A_diss), and/or 'A_raw' (μ/E_inc)", None),

    ## Driver: comparison.py
    ('comparison_bases', ['settings', 'driver', 'bases'], False, 'has_comparison', None, 'molecule', list, "List of basis sets to compare", None),
    ('comparison_xcs', ['settings', 'driver', 'xcs'], False, 'has_comparison', None, 'molecule', list, "List of exchange-correlation functionals to compare", None),
    ('comparison_lrc_parameters', ['settings', 'driver', 'lrc_parameters'], False, 'has_comparison', None, 'molecule', dict, "Long-range correction parameters for RSH functionals", None),
    ('comparison_num_virtual', ['settings', 'driver', 'num_virtual'], False, 'has_comparison', None, 'molecule', int, "Number of virtual orbitals to show in MO plot", None),
    ('comparison_num_occupied', ['settings', 'driver', 'num_occupied'], False, 'has_comparison', None, 'molecule', int, "Number of occupied orbitals to show in MO plot", None),
    ('comparison_y_min', ['settings', 'driver', 'y_min'], False, 'has_comparison', None, 'molecule', (int, float), "Minimum energy for MO plot (Hartree)", "Ha"),
    ('comparison_y_max', ['settings', 'driver', 'y_max'], False, 'has_comparison', None, 'molecule', (int, float), "Maximum energy for MO plot (Hartree)", "Ha"),
    ('comparison_index_min', ['settings', 'driver', 'index_min'], False, 'has_comparison', None, 'molecule', (int, float), "Lowest MO index to plot (1-indexed)", None),
    ('comparison_index_max', ['settings', 'driver', 'index_max'], False, 'has_comparison', None, 'molecule', (int, float), "Highest MO index to plot (1-indexed)", None),
    ('comparison_dir_name', ['settings', 'driver', 'dir_name'], False, 'has_comparison', "comparison-plots", 'molecule', str, "Directory name for comparison plots", None),

    ## Driver: scatter_response_fxn.py
    ('probe_points', ['settings', 'driver', 'probe_points'], False, 'has_scatter_response_fxn', None, 'plasmon', list, "List of points (x,y,z) at which to record electric field", "μm"),

    ## Driver: np_abs_cross_sec.py
    ('n_flux_freqs', ['settings', 'driver', 'n_flux_freqs'], False, 'has_np_abs_cross_sec', 50, 'plasmon', int, "Number of frequency points for flux monitors", None),
    ('flux_padding', ['settings', 'driver', 'flux_padding'], False, 'has_np_abs_cross_sec', 0.005, 'plasmon', (int, float), "Padding added to nanoparticle radius for flux box placement", "μm"),
    ('line_fit', ['settings', 'driver', 'line_fit'], False, 'has_np_abs_cross_sec', False, 'plasmon', bool, "Whether to perform Lorentzian peak fitting on the cross-section spectrum", None),
    ('decay_stop', ['additional_parameters', 'decay_stop'], False, 'has_plasmon', False, 'plasmon', bool, "Stop the simulation after the source field has decayed to a predetermined fraction of its peak", None),
    ('decay_threshold', ['additional_parameters', 'decay_threshold'], False, 'has_plasmon', 1e-5, 'plasmon', (int, float), "Field amplitude fraction at which to stop the simulation when decay_stop is true", None),

]

# Driver-specific keys that live on settings.driver next to 'name'.
# Used to normalize string-or-dict driver input and to migrate legacy
# additional_parameters blocks.
DRIVER_PARAM_KEYS = {
    'absorption': frozenset({
        'gamma', 'min_ev', 'max_ev', 'npz_filepath', 'spectrum_filepath',
        'tau', 'use_existing_e_field_ref', 'field_e_ref_filepath',
        'reference_only', 'polarization', 'perp_component', 'observables',
    }),
    'comparison': frozenset({
        'bases', 'xcs', 'lrc_parameters', 'num_virtual', 'num_occupied',
        'y_min', 'y_max', 'index_min', 'index_max', 'dir_name',
    }),
    'scatter_response_fxn': frozenset({'probe_points'}),
    'np_abs_cross_sec': frozenset({'n_flux_freqs', 'flux_padding', 'line_fit'}),
    'core_hole': frozenset(),
}

DRIVER_HAS_FLAGS = {
    'absorption': 'has_absorption',
    'comparison': 'has_comparison',
    'np_abs_cross_sec': 'has_np_abs_cross_sec',
    'scatter_response_fxn': 'has_scatter_response_fxn',
}

# Keys that may appear on settings.driver for np_abs_cross_sec (and any
# plasmon job) but are stored under additional_parameters.
SHARED_DRIVER_ADDL_KEYS = frozenset({'decay_stop', 'decay_threshold'})

# Nested legacy additional_parameters blocks: additional_parameters.absorption, etc.
LEGACY_NESTED_DRIVER_BLOCKS = frozenset({'absorption', 'comparison'})