# Installation Guide

## Prerequisites

- Python ≥ 3.9
- Git
- Meep (via conda is strongly recommended)
- Optional but recommended: `conda` or `venv` for environment isolation

## Step-by-Step Installation

### 1. Install Meep

```bash
conda create -n plasmol python=3.12
conda activate plasmol
conda install -c conda-forge pymeep
```

Verify:

```bash
python -c "import meep as mp; print(mp.__version__)"
```

Additional information on the installation of Meep can be found on their [docs page](https://meep.readthedocs.io/en/master/Installation/).

### 2. Clone PlasMol

```bash
git clone https://github.com/kombatEldridge/PlasMol.git
cd PlasMol
```

### 3. Install Python dependencies & PlasMol

```bash
pip install -e .
```

This installs:

- pyscf, numpy, scipy, pandas, matplotlib
- rich (for `--describe` table)
- All other runtime requirements

For development (linting, testing, docs):

```bash
pip install -r requirements-dev.txt
```

### 4. Verify Installation

```bash
python -m plasmol.main --help
python -m plasmol.main --describe | head -30
```

You should see the CLI help and a parameter table.

`pip install -e .` also installs a `plasmol` command, so `plasmol --help` and `plasmol input.json` work the same as `python -m plasmol.main --help` and `python -m plasmol.main input.json`.

