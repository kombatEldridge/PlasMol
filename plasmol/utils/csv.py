# utils/csv.py
import os
import csv
import logging

def init_csv(filename, comment, 
             header=['Timestamps (au)', 'X Values', 'Y Values', 'Z Values']):
    """
    Initialize a CSV file with a header and comment lines.

    Creates a new CSV file with comment lines prefixed by '#', followed by a header row:
    ['Timestamps (au)', 'X Values', 'Y Values', 'Z Values'].

    Parameters:
    filename : str
        Path to the CSV file to be created.
    comment : str
        Comment string to include at the beginning of the file, split into lines.

    Returns:
    None
    """
    if os.path.exists(filename):
        logging.warning(f"{filename} already exists and will be wiped.")
    with open(filename, 'w', newline='') as file:
        for line in comment.splitlines():
            file.write(f"# {line}\n")
        file.write("\n")
        writer = csv.writer(file)
        writer.writerow(header)

def update_csv(filename, timestamp, x_value=None, y_value=None, z_value=None, *other):
    """
    Append a row of data to an existing CSV file.

    Adds a row with the timestamp and x, y, z values, defaulting to 0 if any value is not provided.
    Raises an error if the file does not exist (i.e., not initialized with init_csv).

    Parameters:
    filename : str
        Path to the CSV file.
    timestamp : float
        The timestamp for the data point in atomic units.
    x_value : float, optional
        Value for the x component, defaults to 0 if None.
    y_value : float, optional
        Value for the y component, defaults to 0 if None.
    z_value : float, optional
        Value for the z component, defaults to 0 if None.
    other : float, optional
        Value for non-xyz csv file.

    Returns:
    None
    """
    file_exists = os.path.exists(filename)
    if not other:
        row = [timestamp, 
            x_value if x_value is not None else 0,
            y_value if y_value is not None else 0,
            z_value if z_value is not None else 0]
    else:
        row = [timestamp, *other]

    if not file_exists:
        raise RuntimeError(f"{filename} hasn't been initialized yet. Call 'init_csv' before calling 'update_csv'.")
    
    with open(filename, 'a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(row)

def read_field_csv(file_path):
    """
    Read field values from a CSV file.

    Parses a CSV file with a header starting with 'Timestamps', returning four lists
    for time values and field components (x, y, z).

    Parameters:
    file_path : str
        Path to the CSV file.

    Returns:
    tuple
        A tuple of four lists: (time_values, x, y, z),
        each containing float values.
    """
    time_values, x, y, z = [], [], [], []
    with open(file_path, mode='r', newline='') as csvfile:
        reader = csv.reader(csvfile)
        for row in reader:
            if row and row[0].startswith("Timestamps"):
                break
        for row in reader:
            if len(row) < 4:
                continue
            time_values.append(float(row[0]))
            x.append(float(row[1]))
            y.append(float(row[2]))
            z.append(float(row[3]))
    return time_values, x, y, z

def truncate_csv(filename, t_max, decimals=12):
    """
    Drop data rows stamped after ``t_max`` and repeated timestamps.

    Comment lines, the blank separator, and the ``Timestamps`` header row are
    kept as written. Of the rows after the header, a row is kept when its
    timestamp is at most ``t_max`` (within half a unit of the last rounding
    decimal) and no earlier row carried the same timestamp. Order is kept.

    Resume uses this so a CSV holds each sample once, ending where the
    checkpointed state ends, before the run appends from there.

    Parameters:
    filename : str
        Path to the CSV file. A missing file is left alone.
    t_max : float
        Last timestamp to keep, in atomic units.
    decimals : int
        Rounding of the timestamps in the file.

    Returns:
    int or None
        Number of rows dropped, or None when the file does not exist.
    """
    if not os.path.exists(filename):
        return None
    tol = 0.5 * 10.0 ** (-int(decimals))
    with open(filename, 'r', newline='') as file:
        lines = file.readlines()

    kept = []
    seen = set()
    dropped = 0
    in_data = False
    for line in lines:
        if not in_data:
            kept.append(line)
            if line.startswith("Timestamps"):
                in_data = True
            continue
        cells = line.split(',')
        try:
            stamp = float(cells[0])
        except ValueError:
            # Blank or malformed line: not a sample, keep it out of the data.
            if line.strip():
                dropped += 1
            continue
        key = round(stamp, int(decimals))
        if stamp > t_max + tol or key in seen:
            dropped += 1
            continue
        seen.add(key)
        kept.append(line)

    if dropped:
        with open(filename, 'w', newline='') as file:
            file.writelines(kept)
        logging.getLogger("main").info(
            f"Trimmed {dropped} row(s) from {filename} (repeated timestamps or rows after t = {t_max} au)."
        )
    return dropped
