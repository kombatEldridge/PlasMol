import re
import json
import numpy as np
import logging
import _pickle
import os
from plasmol.utils.csv import read_field_csv, init_csv
from plasmol.utils.npz import save_npz, _help_for, _unpack_lines
from argparse import Namespace
import fcntl
import time
from contextlib import contextmanager
logger = logging.getLogger("main")


def _npz_scalar(value):
    """Unwrap 0-d / object NPZ entries (``None`` is stored as an array)."""
    if isinstance(value, np.ndarray):
        if value.shape == ():
            return value.item()
        if value.dtype == object and value.size == 1:
            return value.reshape(-1)[0]
    return value


def _hidden_path(path: str) -> str:
    """Return the hidden sibling of path: a dot before the file name only.
    E.g. "checkpoint.npz" -> ".checkpoint.npz"
         "runs/na2/checkpoint.npz" -> "runs/na2/.checkpoint.npz"
    A path whose file name already starts with a dot is returned unchanged.
    """
    dir_name, base_name = os.path.split(path)
    if not base_name.startswith("."):
        base_name = "." + base_name
    return os.path.join(dir_name, base_name) if dir_name else base_name


def _visible_path(path: str) -> str:
    """Return path with one leading dot removed from the file name, if present."""
    dir_name, base_name = os.path.split(path)
    if base_name.startswith("."):
        base_name = base_name[1:]
    return os.path.join(dir_name, base_name) if dir_name else base_name


def _get_per_dir_checkpoint(base_checkpoint_filepath: str, direction: str) -> str:
    """Return hidden per-direction checkpoint path for a base name.
    E.g. base="checkpoint.npz", direction="x" -> ".checkpoint_x.npz"
         base="final-checkpoint.npz", direction="z" -> ".final-checkpoint_z.npz"
         base="runs/na2/checkpoint.npz", direction="x" -> "runs/na2/.checkpoint_x.npz"
    """
    if not base_checkpoint_filepath:
        return None
    stem, ext = os.path.splitext(_visible_path(base_checkpoint_filepath))
    return _hidden_path(f"{stem}_{direction}{ext}")

def _build_checkpoint_base(params, for_direction: str = None) -> dict:
    """Build the invariant + pre-populated optional keys for a checkpoint dict.
    Does not write anything. Used by init and by per-direction final writers.

    If for_direction is given (and is_absorption), only the checkpoint_time and
    related suffixed entries for *that* direction are pre-populated; foreign
    direction suffixed keys are omitted so that per-dir final files don't
    contain "empty" values for other directions that would stomp good data on merge.
    """
    input_file_path = params.input_file_path
    with open(input_file_path, "rb") as f:
        input_file_content = f.read()

    if hasattr(params, 'geometry_xyz_filepath') and params.geometry_xyz_filepath:
        xyz_file_path = params.geometry_xyz_filepath
        with open(xyz_file_path, "rb") as f:
            xyz_content = f.read()
    else:
        xyz_file_path = None
        xyz_content = None

    is_absorption = getattr(params, 'has_absorption', False)

    save_dict = {
        "params_dict":         dict(params.__dict__),
        "input_file_path":     input_file_path,
        "input_file_content":  input_file_content,
        "is_absorption":          is_absorption,
        "is_open_shell":       getattr(params, "molecule_spin", 0) != 0,
        "updated_after_init":  False,
        "xyz_file_path":       xyz_file_path,
        "xyz_content":         xyz_content,
    }

    for dir in params.xyz:
        suffix = f"_{dir}" if is_absorption else ""
        if for_direction is None or dir == for_direction:
            save_dict[f"checkpoint_time{suffix}"] = 0.0

    for key in OPTIONAL_KEYS:
        if key not in save_dict:
            save_dict[key] = None

    # For per-direction final files, drop suffixed keys belonging to other directions
    # so their 0/None values cannot overwrite good data from other per-dir files during merge.
    if for_direction and is_absorption:
        other_dirs = [dd for dd in params.xyz if dd != for_direction]
        keys_to_drop = []
        for k in list(save_dict.keys()):
            for od in other_dirs:
                if k.endswith(f"_{od}") or k.endswith(f"_{od}_content"):
                    keys_to_drop.append(k)
                    break
        for k in keys_to_drop:
            save_dict.pop(k, None)

    save_dict.pop('allow_pickle', None)
    return save_dict


# =============================================================================
# Exactly what must be present in every checkpoint (field contents optional for
# backward compatibility with old checkpoints).
# =============================================================================
REQUIRED_CHECKPOINT_KEYS = {
    "params_dict",
    "input_file_path",
    "input_file_content",
    "is_absorption",
    "updated_after_init",
    "xyz_file_path",
    "xyz_content",
}

OPTIONAL_KEYS = {
    "checkpoint_time",
    "C_orth_ndt", "F_orth_n12dt", 
    "field_e_content", "field_p_content",
    "core_hole_mo_occ_content",
    "D_ao_0", "mo_coeff", 
    # Fourier-specific (3 directions × 2 fields)
    "field_e_x_content", "field_p_x_content",
    "field_e_y_content", "field_p_y_content", 
    "field_e_z_content", "field_p_z_content",
    "C_orth_ndt_x", "C_orth_ndt_y", "C_orth_ndt_z",
    "F_orth_n12dt_x", "F_orth_n12dt_y", "F_orth_n12dt_z",
    "D_ao_0_x", "D_ao_0_y", "D_ao_0_z", 
    "mo_coeff_x", "mo_coeff_y", "mo_coeff_z", 
    "checkpoint_time_x", "checkpoint_time_y", "checkpoint_time_z",
    'is_open_shell'
}


def _embed_core_hole_mo_occ_content(save_dict, params, required=False):
    """Embed core_hole_mo_occ CSV bytes into save_dict when molecule.core_hole is active."""
    if not params.has_core_hole:
        return
    filepath = params.core_hole_mo_occ_filepath
    if filepath and os.path.exists(filepath):
        try:
            with open(filepath, "rb") as f:
                save_dict["core_hole_mo_occ_content"] = f.read()
        except Exception as e:
            logger.error(f"Failed to read core_hole_mo_occ file '{filepath}' for checkpoint: {e}")
            if required:
                raise RuntimeError(f"Cannot update checkpoint - unable to read core_hole_mo_occ file '{filepath}'") from e
    else:
        msg = f"core_hole_mo_occ file ('{filepath}') not found - keeping existing content"
        if required:
            logger.warning(msg)
        else:
            logger.debug(msg)


@contextmanager
def _checkpoint_lock(checkpoint_path: str, timeout: float = 45.0):
    """Exclusive file lock + atomic write protection for the checkpoint .npz.
    Prevents race conditions when multiple Fourier directions (x/y/z)
    call init/add/update simultaneously on macOS/Linux.
    """
    if not checkpoint_path:
        yield
        return

    lock_path = str(checkpoint_path) + ".lock"
    os.makedirs(os.path.dirname(lock_path) or ".", exist_ok=True)

    lock_fd = None
    start = time.time()
    try:
        lock_fd = open(lock_path, "w")
        while True:
            try:
                fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.time() - start > timeout:
                    raise TimeoutError(f"Could not acquire checkpoint lock after {timeout}s")
                time.sleep(0.05)
        yield
    finally:
        if lock_fd:
            try:
                fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
            except:
                pass
            lock_fd.close()


def _get_restored_filepath(original_path, include_dir=True, restored_text="_restored"):
    """Append '_restored' to the filename (before the extension)."""
    if not original_path:
        return None
    path = str(original_path)
    dir_name = os.path.dirname(path)
    base_name = os.path.basename(path)
    name, ext = os.path.splitext(base_name)
    restored_name = f"{name}{restored_text}{ext}"
    return os.path.join(dir_name, restored_name) if dir_name and include_dir else restored_name


def log_checkpoint_preamble(params):
    """One-time job-start banner: interval, keys, and how to unpack."""
    n_steps = int(params.checkpoint_frequency_steps)
    interval_au = getattr(params, "checkpoint_frequency_time", None)
    if interval_au is None:
        interval_au = n_steps * params.dt
    path = params.checkpoint_filepath
    final_path = f"final-{path}"
    step_word = "time step" if n_steps == 1 else "time steps"
    logger.info("Checkpointing enabled.")
    logger.info(
        f"Will write a snapshot every {interval_au:g} au "
        f"(every {n_steps} {step_word}) to {path}."
    )
    logger.info(f"A final archive is written to {final_path} at the end of the run.")
    logger.info(
        "If the run finishes, that periodic snapshot is removed "
        "and only the final archive is kept."
    )

    key_names = sorted(REQUIRED_CHECKPOINT_KEYS | OPTIONAL_KEYS)
    width = min(max((len(k) for k in key_names), default=8), 28)
    logger.info("Checkpoint archive keys:")
    for name in key_names:
        meaning = _help_for(name)
        if meaning:
            logger.info(f"  {name:<{width}}  {meaning}")
        else:
            logger.info(f"  {name}")
    logger.info("Unpack a snapshot with:")
    for line in _unpack_lines(path, key_names, needs_pickle=True):
        logger.info(f"  {line}")


def init_checkpoint(params, final_checkpoint_filepath=None):
    """Initialize the checkpoint file with the invariant data only.
    This should be called once at the start (before any Fourier directions run).
    Creates the .npz with params_dict, input_file_path, input_file_content,
    is_absorption, and all optional keys pre-initialized to None.
    """
    if final_checkpoint_filepath:
        checkpoint_path = final_checkpoint_filepath
    else:
        checkpoint_path = params.checkpoint_filepath

    checkpoint_path = _hidden_path(checkpoint_path)

    # Load existing checkpoint
    if os.path.exists(checkpoint_path):
        try:
            _ = np.load(checkpoint_path, allow_pickle=True)
        except Exception as e:
            raise RuntimeError(f"Error occurred while checking existing checkpoint: {e}")
        # Keep the old checkpoint. Pick a new name that no earlier rerun used,
        # so a previous *_new.npz is not overwritten.
        new_filepath = _get_restored_filepath(params.checkpoint_filepath, restored_text="_new")
        while os.path.exists(_hidden_path(new_filepath)) or os.path.exists(new_filepath):
            new_filepath = _get_restored_filepath(new_filepath, restored_text="_new")
        params.checkpoint_filepath = new_filepath
        logger.warning(f"Previous checkpoint file exists, moving new one to {params.checkpoint_filepath}")
        # Later updates look for the hidden file, the name with a leading dot.
        checkpoint_path = _hidden_path(params.checkpoint_filepath)

    save_dict = _build_checkpoint_base(params)

    with _checkpoint_lock(checkpoint_path):
        save_npz(checkpoint_path, detail="quiet", **save_dict)

    logger.debug(f"Initialized checkpoint to {checkpoint_path}")


def add_field_e_checkpoint(params, field_e_filepath, final_checkpoint_filepath=None):
    """
    Add the electric field content to the checkpoint.
    For Fourier final checkpoints, each direction writes its own hidden per-dir file
    (no locking) so the parent can merge later without races.
    """
    if final_checkpoint_filepath:
        checkpoint_path = final_checkpoint_filepath
    else:
        checkpoint_path = params.checkpoint_filepath

    is_absorption = getattr(params, 'has_absorption', False) or bool(getattr(params, 'molecule_source_component', None))
    dir_component = getattr(params, 'molecule_source_component', None) if is_absorption else None

    # Per-direction hidden checkpoint (Fourier only): write directly to own file, no lock.
    # This covers both the regular checkpoint path and the final-checkpoint path.
    if dir_component:
        if final_checkpoint_filepath:
            per_path = _get_per_dir_checkpoint(final_checkpoint_filepath, dir_component)
            kind = "final"
        else:
            # regular checkpoint for this Fourier direction
            reg_base = params.checkpoint_filepath
            per_path = _get_per_dir_checkpoint(reg_base, dir_component)
            kind = "regular"
        save_dict = _build_checkpoint_base(params, for_direction=dir_component)
        with open(field_e_filepath, "rb") as f:
            save_dict[f"field_e_{dir_component}_content"] = f.read()
        save_dict.pop('allow_pickle', None)
        save_npz(per_path, detail="quiet", **save_dict)
        logger.debug(f"Wrote per-direction field_e {kind} checkpoint for {dir_component}: {per_path}")
        return

    # Non-absorption path: original locked behavior on the (hidden) checkpoint.
    checkpoint_path = _hidden_path(checkpoint_path)

    # === Locked read-modify-write ===
    with _checkpoint_lock(checkpoint_path):
        if os.path.exists(checkpoint_path):
            loaded = np.load(checkpoint_path, allow_pickle=True)
            save_dict = {key: loaded[key] for key in loaded.files}
            loaded.close()
        else:
            raise FileNotFoundError("Checkpoint file not found during update")
        
        is_absorption = save_dict["is_absorption"] if "is_absorption" in save_dict else save_dict.get("is_fourier", False)
        dir_component = getattr(params, 'molecule_source_component') if is_absorption else None
        suffix = f"_{dir_component}" if is_absorption and dir_component else ""

        with open(field_e_filepath, "rb") as f:
            save_dict[f"field_e{suffix}_content"] = f.read()
    
        # In case 'allow_pickle=True' is in the save_dict
        save_dict.pop('allow_pickle', None)
        save_npz(checkpoint_path, detail="quiet", **save_dict)


def add_core_hole_mo_occ_checkpoint(params, core_hole_mo_occ_filepath, final_checkpoint_filepath=None):
    """
    Add the core-hole MO-occupation CSV content to the checkpoint.

    No-ops if the file does not exist yet (e.g. fresh run before the first
    occupation write). Mirrors add_field_e_checkpoint for non-Fourier runs;
    for Fourier per-direction files the content is embedded into the current
    direction's hidden checkpoint.
    """
    if not core_hole_mo_occ_filepath or not os.path.exists(core_hole_mo_occ_filepath):
        logger.debug(
            f"Skipping core_hole_mo_occ checkpoint embed; file not present yet "
            f"('{core_hole_mo_occ_filepath}')"
        )
        return

    if final_checkpoint_filepath:
        checkpoint_path = final_checkpoint_filepath
    else:
        checkpoint_path = params.checkpoint_filepath

    is_absorption = getattr(params, 'has_absorption', False) or bool(getattr(params, 'molecule_source_component', None))
    dir_component = getattr(params, 'molecule_source_component', None) if is_absorption else None

    if dir_component:
        if final_checkpoint_filepath:
            per_path = _get_per_dir_checkpoint(final_checkpoint_filepath, dir_component)
            kind = "final"
        else:
            per_path = _get_per_dir_checkpoint(params.checkpoint_filepath, dir_component)
            kind = "regular"

        if os.path.exists(per_path):
            loaded = np.load(per_path, allow_pickle=True)
            save_dict = {key: loaded[key] for key in loaded.files}
            loaded.close()
        else:
            save_dict = _build_checkpoint_base(params, for_direction=dir_component)

        with open(core_hole_mo_occ_filepath, "rb") as f:
            save_dict["core_hole_mo_occ_content"] = f.read()
        save_dict.pop('allow_pickle', None)
        save_npz(per_path, detail="quiet", **save_dict)
        logger.debug(
            f"Wrote core_hole_mo_occ {kind} checkpoint content for {dir_component}: {per_path}"
        )
        return

    checkpoint_path = _hidden_path(checkpoint_path)

    with _checkpoint_lock(checkpoint_path):
        if os.path.exists(checkpoint_path):
            loaded = np.load(checkpoint_path, allow_pickle=True)
            save_dict = {key: loaded[key] for key in loaded.files}
            loaded.close()
        else:
            raise FileNotFoundError("Checkpoint file not found during core_hole_mo_occ update")

        with open(core_hole_mo_occ_filepath, "rb") as f:
            save_dict["core_hole_mo_occ_content"] = f.read()

        save_dict.pop('allow_pickle', None)
        save_npz(checkpoint_path, detail="quiet", **save_dict)
    logger.debug(f"Embedded core_hole_mo_occ content from {core_hole_mo_occ_filepath}")


def update_checkpoint(params, molecule, checkpoint_time, final_checkpoint_filepath=None):
    """
    Update only the dynamic/simulation-state values for the current direction.
    Loads the existing checkpoint first, merges the new data, then writes it back.
    In Fourier mode this guarantees that data for the other two directions is preserved.

    For Fourier *final* checkpoints (final_checkpoint_filepath provided + molecule_source_component),
    we bypass locking entirely: each direction writes its own hidden per-dir file
    (e.g. .final-checkpoint_x.npz). The parent absorption driver merges them in a finally block.
    """
    if final_checkpoint_filepath:
        checkpoint_path = final_checkpoint_filepath
    else:
        checkpoint_path = params.checkpoint_filepath

    method = getattr(params, "propagator", getattr(params, "molecule_propagator_str", "")).lower()
    is_absorption = getattr(params, 'has_absorption', False)

    # Determine current direction (x/y/z) only in Fourier mode
    dir_component = getattr(params, 'molecule_source_component') if is_absorption else None

    # === Per-direction hidden (Fourier): no lock, each direction writes its own file ===
    # This now covers BOTH regular periodic checkpoints and final checkpoints for Fourier runs.
    if dir_component:
        if final_checkpoint_filepath:
            per_path = _get_per_dir_checkpoint(final_checkpoint_filepath, dir_component)
            kind = "final"
        else:
            per_path = _get_per_dir_checkpoint(params.checkpoint_filepath, dir_component)
            kind = "regular"

        if os.path.exists(per_path):
            loaded = np.load(per_path, allow_pickle=True)
            save_dict = {}
            for key in loaded.files:
                val = loaded[key]
                if isinstance(val, np.ndarray):
                    save_dict[key] = val.copy()
                elif hasattr(val, "copy"):
                    save_dict[key] = val.copy()
                else:
                    save_dict[key] = val
            loaded.close()
        else:
            save_dict = _build_checkpoint_base(params, for_direction=dir_component)

        # Ensure field_e content for this dir is present (add_field_e_checkpoint should have
        # written it for the first write, but be defensive).
        e_key = f"field_e_{dir_component}_content"
        if e_key not in save_dict or save_dict.get(e_key) is None:
            fe_path = getattr(params, f"field_e_{dir_component}_filepath", None)
            if fe_path and os.path.exists(fe_path):
                try:
                    with open(fe_path, "rb") as f:
                        save_dict[e_key] = f.read()
                except Exception as e:
                    logger.warning(f"Could not read field_e for per-dir {kind} checkpoint ({dir_component}): {e}")

        # === Embed the CSV files as exact raw bytes (direction-aware) ===
        dir_path = f"{dir_component}_dir" if is_absorption and dir_component else ''

        for name, filepath_attr in [("e", "field_e_filepath"), ("p", "field_p_filepath")]:
            base_filename = getattr(params, filepath_attr, f"field_{name}.csv").split(os.sep)[-1] or f"field_{name}.csv"
            filepath = os.path.join(dir_path, base_filename) if dir_path else getattr(params, f"field_{name}_filepath", None)
            content_key = f"field_{name}_{dir_component}_content" if is_absorption and dir_component else f"field_{name}_content"

            if filepath and os.path.exists(filepath):
                try:
                    with open(filepath, "rb") as f:
                        save_dict[content_key] = f.read()
                except Exception as e:
                    logger.error(f"Failed to read {filepath} for checkpoint: {e}")
                    raise RuntimeError(f"Cannot update checkpoint - unable to read {name} file") from e
            else:
                logger.warning(f"{name} file for {dir_component or 'non-absorption'} ('{filepath}') not found - keeping existing content")

        _embed_core_hole_mo_occ_content(save_dict, params)

        # === Update molecule / propagator state for the current direction ===
        suffix = f"_{dir_component}" if is_absorption and dir_component else ""

        save_dict[f"checkpoint_time{suffix}"] = checkpoint_time
        save_dict[f"D_ao_0{suffix}"] = molecule.D_ao_0
        save_dict[f"mo_coeff{suffix}"] = molecule.mf.mo_coeff
        if method == "step":
            save_dict[f"C_orth_ndt{suffix}"] = molecule.C_orth_ndt
        elif method == "magnus2":
            save_dict[f"F_orth_n12dt{suffix}"] = molecule.F_orth_n12dt
        save_dict["updated_after_init"] = True

        # Enforce core content
        missing = REQUIRED_CHECKPOINT_KEYS - set(save_dict.keys())
        if missing:
            raise RuntimeError(f"BUG: checkpoint is missing required keys: {missing}")
        
        save_dict.pop('allow_pickle', None)
        save_npz(per_path, detail="quiet", **save_dict)

        time_log_str = f"{'='*20} Updated per-dir {kind} checkpoint {per_path} at time = {checkpoint_time} (direction: {dir_component}) {'='*20}"
        logger.debug(time_log_str)
        return

    # === Original locked path for non-Fourier runs (and any other non-per-dir case) ===
    checkpoint_path = _hidden_path(checkpoint_path)

    # === Locked read-modify-write (this was the crashing function) ===
    with _checkpoint_lock(checkpoint_path):
        if os.path.exists(checkpoint_path):
            loaded = np.load(checkpoint_path, allow_pickle=True)
            # Deep copy everything to avoid NumPy reference issues across processes
            save_dict = {}
            for key in loaded.files:
                val = loaded[key]
                if isinstance(val, np.ndarray):
                    save_dict[key] = val.copy()
                elif hasattr(val, "copy"):
                    save_dict[key] = val.copy()
                else:
                    save_dict[key] = val
            loaded.close()
        else:
            raise FileNotFoundError("Checkpoint file not found during update")
        
        # re-compute is_absorption/dir in case (kept for minimal diff in original branch)
        is_absorption = getattr(params, 'has_absorption', False)
        dir_component = getattr(params, 'molecule_source_component') if is_absorption else None

        # === Embed the CSV files as exact raw bytes (direction-aware) ===
        dir_path = f"{dir_component}_dir" if is_absorption and dir_component else ''

        for name, filepath_attr in [("e", "field_e_filepath"), ("p", "field_p_filepath")]:
            base_filename = getattr(params, filepath_attr, f"field_{name}.csv").split(os.sep)[-1] or f"field_{name}.csv"
            filepath = os.path.join(dir_path, base_filename) if dir_path else getattr(params, f"field_{name}_filepath", None)
            content_key = f"field_{name}_{dir_component}_content" if is_absorption and dir_component else f"field_{name}_content"

            if filepath and os.path.exists(filepath):
                try:
                    with open(filepath, "rb") as f:
                        save_dict[content_key] = f.read()
                except Exception as e:
                    logger.error(f"Failed to read {filepath} for checkpoint: {e}")
                    raise RuntimeError(f"Cannot update checkpoint - unable to read {name} file") from e
            else:
                logger.warning(f"{name} file for {dir_component or 'non-absorption'} ('{filepath}') not found - keeping existing content")

        _embed_core_hole_mo_occ_content(save_dict, params)

        # === Update molecule / propagator state for the current direction ===
        suffix = f"_{dir_component}" if is_absorption and dir_component else ""

        save_dict[f"checkpoint_time{suffix}"] = checkpoint_time
        save_dict[f"D_ao_0{suffix}"] = molecule.D_ao_0
        save_dict[f"mo_coeff{suffix}"] = molecule.mf.mo_coeff
        if method == "step":
            save_dict[f"C_orth_ndt{suffix}"] = molecule.C_orth_ndt
        elif method == "magnus2":
            save_dict[f"F_orth_n12dt{suffix}"] = molecule.F_orth_n12dt
        save_dict["updated_after_init"] = True

        # Enforce core content
        missing = REQUIRED_CHECKPOINT_KEYS - set(save_dict.keys())
        if missing:
            raise RuntimeError(f"BUG: checkpoint is missing required keys: {missing}")
        
        # In case 'allow_pickle=True' is in the save_dict
        save_dict.pop('allow_pickle', None)
            
        # Write the visible checkpoint next to the hidden one.
        checkpoint_path = _visible_path(checkpoint_path)
        save_npz(checkpoint_path, detail="quiet", **save_dict)

    time_log_str = f"{'='*20} Updated checkpoint file {checkpoint_path} at time = {checkpoint_time} "
    time_log_str += f"(direction: {dir_component}) " if is_absorption else ""
    time_log_str += f"{'='*20}"
    logger.debug(time_log_str)


def _load_checkpoint_archive(fn):
    """Load a checkpoint .npz into a plain dict of arrays / objects."""
    if not fn:
        raise ValueError("Checkpoint path is not set - cannot resume")
    try:
        data = dict(np.load(fn, allow_pickle=True))
    except FileNotFoundError:
        logger.error(f"Checkpoint file {fn} not found.")
        raise
    except (_pickle.UnpicklingError, ValueError, OSError, KeyError) as e:
        logger.error(f"{fn} is not a valid checkpoint archive: {e}")
        raise

    loaded_keys = set(data.keys())
    # Older archives stored this flag as is_fourier.
    if "is_absorption" not in loaded_keys and "is_fourier" in loaded_keys:
        data["is_absorption"] = data["is_fourier"]
        loaded_keys = set(data.keys())
    missing = REQUIRED_CHECKPOINT_KEYS - loaded_keys
    extra = loaded_keys - REQUIRED_CHECKPOINT_KEYS - OPTIONAL_KEYS - {"is_fourier"}
    if missing:
        raise RuntimeError(f"Checkpoint is missing required keys: {missing}")
    if extra:
        logger.warning(f"Checkpoint contains unexpected extra keys (ignored): {extra}")
    return data


def restore_files_from_checkpoint(checkpoint_path):
    """
    Phase 1 of resume: restore on-disk artifacts only (input JSON, xyz, CSVs).

    Called when the user provides only ``-c / --checkpoint`` (no input file).
    Writes a restored input JSON with:
      - molecule.geometry pointed at the restored xyz (if any)
      - additional_parameters.checkpoint_filename_used set to ``checkpoint_path``
    Does **not** load propagator matrices or mark the run as resumed.
    """
    fn = checkpoint_path
    data = _load_checkpoint_archive(fn)
    logger.info(f"Restoring files from checkpoint: {fn}")

    # === Reconstruct geometry xyz (if any) before rewriting the input JSON ===
    restored_xyz_filepath = None
    xyz_file_path = _npz_scalar(data["xyz_file_path"])
    if xyz_file_path:
        restored_xyz_filepath = _get_restored_filepath(xyz_file_path, False, restored_text="_restored")
        content = _npz_scalar(data["xyz_content"])
        with open(restored_xyz_filepath, "w", encoding="utf-8") as f:
            f.write(content.decode("utf-8") if isinstance(content, (bytes, bytearray)) else content)
        logger.info(f"Geometry xyz file reconstructed from checkpoint: {restored_xyz_filepath}")

    # === Construct restored input file ===
    restored_input_filepath = _get_restored_filepath(data["input_file_path"], False, restored_text="_restored")
    content = np.ndarray.item(data["input_file_content"])
    raw = content.decode("utf-8") if isinstance(content, (bytes, bytearray)) else content
    stripped = ''.join(
        re.sub(r"(#|--|%|//)(.*)$", '', line)
        for line in raw.splitlines(keepends=True)
        if not line.strip().startswith(('#', '--', '%', '//'))
    )
    try:
        input_json = json.loads(stripped)
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse checkpoint input file content as JSON: {e}")
        raise
    addl = input_json.get("additional_parameters")
    if not isinstance(addl, dict):
        addl = {}
        input_json["additional_parameters"] = addl
    addl["checkpoint_filename_used"] = fn
    if restored_xyz_filepath is not None:
        molecule = input_json.get("molecule")
        if isinstance(molecule, dict) and isinstance(molecule.get("geometry"), str):
            molecule["geometry"] = restored_xyz_filepath
    with open(restored_input_filepath, "w", encoding="utf-8") as f:
        json.dump(input_json, f, indent=2)
        f.write("\n")
    logger.info(f"Input file reconstructed from checkpoint: {restored_input_filepath}")

    is_absorption = bool(data.get("is_absorption", False))
    if is_absorption:
        logger.info("Absorption checkpoint detected (contains data for x/y/z directions).")

    saved_params_dict = data["params_dict"].item()
    params = Namespace(**saved_params_dict)
    if restored_xyz_filepath is not None:
        params.geometry_xyz_filepath = restored_xyz_filepath

    # === Restore CSV files ===
    if is_absorption:
        xyz = getattr(params, "xyz", ["x", "y", "z"])
        checkpoint_dirs = [d for d in xyz
                           if float(data.get(f"checkpoint_time_{d}", 0.0)) > 1e-12]
        if len(checkpoint_dirs) < len(xyz):
            missing = set(xyz) - set(checkpoint_dirs)
            logger.info(f"No checkpoint data found for direction(s): {missing}")
        not_checkpointed_dirs = list(set(xyz) - set(checkpoint_dirs))
        name_set = ["field_e_x", "field_e_y", "field_e_z", "field_p_x", "field_p_y", "field_p_z"]
    else:
        checkpoint_dirs = []
        not_checkpointed_dirs = []
        name_set = ["field_e", "field_p"]

    for name in name_set:
        content_key = f"{name}_content"
        if content_key in data and data[content_key] is not None:
            original_filepath = getattr(params, f"{name}_filepath", None)
            if original_filepath:
                restored_filepath = _get_restored_filepath(original_filepath, restored_text="")
                try:
                    os.makedirs(os.path.dirname(restored_filepath) or ".", exist_ok=True)
                    if is_absorption and name in [f"field_p_{d}" for d in not_checkpointed_dirs]:
                        with open(restored_filepath, "wb") as f:
                            init_csv(restored_filepath, "Molecule's Polarizability Field intensity in atomic units")
                    else:
                        with open(restored_filepath, "wb") as f:
                            f.write(data[content_key])
                    logger.info(f"Restored {name} CSV from checkpoint → {restored_filepath}")
                except Exception as e:
                    logger.error(f"Failed to write restored {name} CSV: {e}")
                    raise
        else:
            logger.debug(f"No {name}_content in checkpoint (old checkpoint)")

    # === Restore core-hole MO-occupation CSV (optional; absent in older checkpoints) ===
    if "core_hole_mo_occ_content" in data and data["core_hole_mo_occ_content"] is not None:
        content = data["core_hole_mo_occ_content"]
        if isinstance(content, np.ndarray):
            content = content.item() if content.shape == () else content
        if content is not None:
            original_filepath = getattr(params, "core_hole_mo_occ_filepath", None)
            if original_filepath:
                restored_filepath = _get_restored_filepath(original_filepath, restored_text="")
                try:
                    os.makedirs(os.path.dirname(restored_filepath) or ".", exist_ok=True)
                    with open(restored_filepath, "wb") as f:
                        f.write(content)
                    logger.info(f"Restored core_hole_mo_occ CSV from checkpoint → {restored_filepath}")
                except Exception as e:
                    logger.error(f"Failed to write restored core_hole_mo_occ CSV: {e}")
                    raise

    # === Validate restored field CSVs ===
    try:
        if is_absorption:
            for d in getattr(params, "xyz", ["x", "y", "z"]):
                _ = read_field_csv(getattr(params, f"field_e_{d}_filepath"))
            for d in checkpoint_dirs:
                _ = read_field_csv(getattr(params, f"field_p_{d}_filepath"))
        else:
            _ = read_field_csv(params.field_e_filepath)
            _ = read_field_csv(params.field_p_filepath)
        logger.debug("Successfully validated restored field CSV files")
    except Exception as e:
        logger.error(f"Field CSV validation failed: {e}")
        raise RuntimeError("Checkpoint file restore succeeded but field CSVs cannot be read") from e

    logger.info("Files restored from checkpoint.")
    return {
        "restored_input_filepath": restored_input_filepath,
        "restored_xyz_filepath": restored_xyz_filepath,
        "checkpoint_path": fn,
    }


def load_state_from_checkpoint(params, checkpoint_path=None):
    """
    Phase 2 of resume: load non-file state (D_ao_0, mo_coeff, times, etc.) into params.

    Called when the parsed input has ``additional_parameters.checkpoint_filename_used``.
    Mutates ``params`` in place: sets ``values_from_checkpoint``, ``not_checkpointed_dirs``
    (absorption), and ``resumed_from_checkpoint = True``.
    """
    fn = checkpoint_path or getattr(params, "checkpoint_filename_used", None)
    if not fn:
        raise ValueError(
            "checkpoint_filename_used is not set - cannot load checkpoint state"
        )
    if not os.path.exists(fn):
        raise ValueError(
            f"Checkpoint file '{fn}' referenced by checkpoint_filename_used was not found."
        )

    data = _load_checkpoint_archive(fn)
    logger.info(f"Loading propagator state from checkpoint: {fn}")

    is_absorption = bool(data.get("is_absorption", False))
    saved_params_dict = data["params_dict"].item()

    saved_open_shell = bool(data.get("is_open_shell", False))
    current_open_shell = getattr(params, "molecule_spin", 0) != 0
    if saved_open_shell != current_open_shell:
        raise RuntimeError(
            "Checkpoint open-shell flag inconsistent with current molecule_spin "
            f"(checkpoint open_shell={saved_open_shell}, "
            f"molecule_spin={getattr(params, 'molecule_spin', None)})"
        )
    # Prefer the checkpoint's own consistency check as a second line of defense
    if saved_open_shell != (saved_params_dict.get("molecule_spin", 0) != 0):
        raise RuntimeError("Checkpoint open-shell flag inconsistent with saved molecule_spin")

    if is_absorption:
        logger.info("Absorption checkpoint detected (contains data for x/y/z directions).")

    xyz = getattr(params, "xyz", ["x", "y", "z"])
    method = getattr(params, "molecule_propagator_str",
                     getattr(params, "propagator", "") or "").lower()

    params.values_from_checkpoint = {}
    if is_absorption:
        checkpoint_dirs = [d for d in xyz
                           if float(data.get(f"checkpoint_time_{d}", 0.0)) > 1e-12]
        if len(checkpoint_dirs) < len(xyz):
            missing = set(xyz) - set(checkpoint_dirs)
            logger.info(f"No checkpoint data found for direction(s): {missing}")
        params.not_checkpointed_dirs = list(set(xyz) - set(checkpoint_dirs))
        for d in xyz:
            params.values_from_checkpoint[f"checkpoint_time_{d}"] = float(
                data[f"checkpoint_time_{d}"]
            )
            if d in checkpoint_dirs:
                params.values_from_checkpoint[f"D_ao_0_{d}"] = data[f"D_ao_0_{d}"]
                params.values_from_checkpoint[f"mo_coeff_{d}"] = data[f"mo_coeff_{d}"]
                if method == "step":
                    params.values_from_checkpoint[f"C_orth_ndt_{d}"] = data[f"C_orth_ndt_{d}"]
                elif method == "magnus2":
                    params.values_from_checkpoint[f"F_orth_n12dt_{d}"] = data[f"F_orth_n12dt_{d}"]
    else:
        params.not_checkpointed_dirs = []
        params.values_from_checkpoint["checkpoint_time"] = float(data["checkpoint_time"])
        params.values_from_checkpoint["D_ao_0"] = data["D_ao_0"]
        params.values_from_checkpoint["mo_coeff"] = data["mo_coeff"]
        if method == "step":
            params.values_from_checkpoint["C_orth_ndt"] = data["C_orth_ndt"]
        elif method == "magnus2":
            params.values_from_checkpoint["F_orth_n12dt"] = data["F_orth_n12dt"]

    params.resumed_from_checkpoint = True
    if is_absorption:
        logger.info(
            f"Loaded absorption checkpoint state at "
            f"t_x={params.values_from_checkpoint['checkpoint_time_x']} au, "
            f"t_y={params.values_from_checkpoint['checkpoint_time_y']} au, "
            f"t_z={params.values_from_checkpoint['checkpoint_time_z']} au."
        )
    else:
        logger.info(
            f"Loaded checkpoint state at "
            f"t={params.values_from_checkpoint['checkpoint_time']} au."
        )
    return params


def resume_from_checkpoint(args):
    """
    Backward-compatible entry: phase-1 file restore when only a checkpoint is given.

    Prefer ``restore_files_from_checkpoint`` / ``load_state_from_checkpoint`` for new code.
    """
    fn = getattr(args, "checkpoint", None)
    return restore_files_from_checkpoint(fn)


def merge_per_direction_checkpoints(params, checkpoint_filepath):
    """General merge of per-direction hidden checkpoints into a single combined one.

    Returns True when a visible combined archive was written.

    Works for both regular checkpoints (e.g. "checkpoint.npz" -> per-dir ".checkpoint_x.npz" etc.)
    and final checkpoints (e.g. "final-checkpoint.npz").

    The merge is careful to only pull direction-specific suffixed keys from the per-dir file
    that "owns" that direction. This prevents 0/None placeholder values (from each per-dir
    file's private base skeleton) from stomping good data from sibling per-dir files.

    Intended to be called from the parent absorption driver's finally block so it runs even
    on crashes/partial failures. The combined result is written as both hidden (for cleanup)
    and visible (for resume / artifacts).
    """
    if not checkpoint_filepath:
        return False

    directions = getattr(params, 'xyz', ['x', 'y', 'z'])
    merged = {}
    merged_any = False

    def _key_belongs_to_direction(key: str, direction: str) -> bool:
        """Return True for common keys or keys whose suffix matches this direction."""
        for d in ('x', 'y', 'z'):
            if key.endswith(f"_{d}") or key.endswith(f"_{d}_content"):
                return d == direction
        return True

    for d in directions:
        per_path = _get_per_dir_checkpoint(checkpoint_filepath, d)
        if not per_path or not os.path.exists(per_path):
            logger.info(f"No per-dir checkpoint found for direction {d} ({per_path})")
            continue
        try:
            loaded = np.load(per_path, allow_pickle=True)
            for k in loaded.files:
                if not _key_belongs_to_direction(k, d):
                    continue
                val = loaded[k]
                if isinstance(val, np.ndarray):
                    merged[k] = val.copy()
                elif hasattr(val, "copy"):
                    merged[k] = val.copy()
                else:
                    merged[k] = val
            loaded.close()
            merged_any = True
            logger.debug(f"Included per-dir checkpoint {per_path} for direction {d}")
        except Exception as e:
            logger.warning(f"Failed to load per-dir checkpoint {per_path}: {e}")

    if not merged_any:
        logger.warning(f"merge_per_direction_checkpoints: no per-direction files for base {checkpoint_filepath}; nothing to merge.")
        return False

    merged.pop('allow_pickle', None)

    # Guarantee checkpoint_time_* for all dirs so resume code that does direct lookups succeeds.
    for d in directions:
        k = f"checkpoint_time_{d}"
        if k not in merged:
            merged[k] = 0.0

    # Write hidden + visible (consistent with prior behavior)
    base = _visible_path(checkpoint_filepath)
    hidden_path = _hidden_path(base)
    save_npz(hidden_path, detail="quiet", **merged)

    visible_path = base
    save_npz(visible_path, detail="quiet", **merged)

    # Best-effort flag (final case)
    if "final" in base.lower():
        try:
            params.final_checkpoint_written_after_init = True
        except Exception:
            pass

    logger.info(f"Merged per-dir checkpoints for {base} -> {visible_path} (hidden: {hidden_path})")
    return True


def merge_final_checkpoints(params, final_checkpoint_filepath=None):
    """Backward-compatible wrapper for final checkpoints."""
    if final_checkpoint_filepath is None:
        final_checkpoint_filepath = getattr(params, 'final_checkpoint_filepath', None)
    return merge_per_direction_checkpoints(params, final_checkpoint_filepath)


def cleanup_checkpoint(params):
    # Regular checkpoint hidden
    if hasattr(params, 'checkpoint_filepath') and params.checkpoint_filepath:
        checkpoint_path = _hidden_path(params.checkpoint_filepath)
        if os.path.isfile(checkpoint_path):
            try:
                os.remove(checkpoint_path)
            except Exception:
                pass

    # Final checkpoint hidden (the combined one)
    final_base = getattr(params, 'final_checkpoint_filepath', None)
    if final_base:
        final_hidden = _hidden_path(final_base)
        if os.path.isfile(final_hidden):
            try:
                os.remove(final_hidden)
            except Exception:
                pass

        # Per-direction hidden finals (Fourier no-lock scheme)
        for d in getattr(params, 'xyz', ['x', 'y', 'z']):
            p = _get_per_dir_checkpoint(final_base, d)
            if p and os.path.isfile(p):
                try:
                    os.remove(p)
                except Exception:
                    pass

    # Regular checkpoint hidden (the combined one) + its per-direction hiddens
    reg_base = getattr(params, 'checkpoint_filepath', None)
    if reg_base:
        reg_hidden = _hidden_path(reg_base)
        if os.path.isfile(reg_hidden):
            try:
                os.remove(reg_hidden)
            except Exception:
                pass

        for d in getattr(params, 'xyz', ['x', 'y', 'z']):
            p = _get_per_dir_checkpoint(reg_base, d)
            if p and os.path.isfile(p):
                try:
                    os.remove(p)
                except Exception:
                    pass

    # Lock files sit next to the hidden checkpoints, so look in each checkpoint
    # folder as well as the working directory.
    lock_dirs = {"."}
    for fp in (getattr(params, 'checkpoint_filepath', None), final_base):
        if fp:
            lock_dirs.add(os.path.dirname(fp) or ".")
    for lock_dir in lock_dirs:
        if not os.path.isdir(lock_dir):
            continue
        for filename in os.listdir(lock_dir):
            if filename.endswith(".lock"):
                try:
                    os.remove(os.path.join(lock_dir, filename))
                except Exception:
                    pass

    # A finished run keeps only the final archive. An early stop keeps the
    # periodic snapshot so it can be resumed. The archive named at resume
    # is not this path: resume retargets new snapshots to *_new.npz.
    if not getattr(params, "propagation_completed", False):
        return
    periodic = getattr(params, "checkpoint_filepath", None)
    final = getattr(params, "final_checkpoint_filepath", None)
    if not periodic or not final:
        return
    if os.path.basename(periodic).startswith("."):
        return
    if os.path.abspath(periodic) == os.path.abspath(final):
        logger.warning(
            f"Periodic checkpoint {periodic} kept: "
            "it is the same file as the final archive."
        )
        return
    if not os.path.isfile(final):
        logger.warning(
            f"Periodic checkpoint {periodic} kept: "
            f"final archive {final} is not present."
        )
        return
    if not os.path.isfile(periodic):
        return
    try:
        os.remove(periodic)
    except Exception as e:
        logger.warning(f"Could not remove periodic checkpoint {periodic}: {e}")
        return
    logger.info(
        f"Removed periodic checkpoint {periodic}; "
        f"final archive remains at {final}."
    )
