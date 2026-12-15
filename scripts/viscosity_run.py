"""Viscosity production run: long weak-NVT trajectory for Green-Kubo.

FAST backend, chosen by the model's degree (2-body -> UF3FastCalculator,
3-body -> UF3Fast3BodyCalculator), swapped into a fit_uf3 simulator. Writes
nvt.traj with per-frame stress (the GK integrand), sampled every WRITE_EVERY fs.
Same protocol as the density campaign; the Nose-Hoover tdamp defaults to 100 fs
(production), overridable via TDAMP_FS for a thermostat sensitivity check. Use
several SEEDs for independent replicas (GK viscosity is noisy; average the
plateau across replicas).

  uv run python scripts/viscosity_run.py <model.json> <T_K> <atoms> <npt_steps> <nvt_steps> <write_every_fs> <label> <seed>
  defaults: NaCl 1100 K, 250 atoms, 30000 NPT, 120000 NVT, 5 fs, auto label, seed 1

  env knobs:
    INIT_STRUCTURE=<extxyz>  start from a pre-equilibrated frame (NVT-thermalise it first); else random melt
    BAROSTAT=mtknpt|nptberendsen  NPT barostat (default mtknpt; nptberendsen for stiff melts)
    DT_FS=1.0                integration timestep
    TDAMP_FS=100.0           NVT Nose-Hoover damping time (default 100 fs, = production)

Analyse:  uv run python scripts/viscosity.py results/md_<label> <T_K>
          (read the ACF running integral at its PLATEAU ~5 ps, not the noisy tail;
           the analyzer's viscosity_vs_tmax_find_plateau does this.)
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
from ase.io import read
from ase.optimize import FIRE
from fit_uf3_fast import UF3FastCalculator
from fit_uf3_fast_3body import UF3Fast3BodyCalculator
from moltensaltcalc import MoltenSaltSimulator
from moltensaltcalc.models.fit_uf3 import ZBLRepulsion
from uf3.forcefield.calculator import UFCalculator
from uf3.regression.least_squares import WeightedLinearModel

CHARGE = {"Li": 1, "Na": 1, "K": 1, "Rb": 1, "Cs": 1, "Mg": 2, "Ca": 2, "Sr": 2, "Ba": 2, "Zn": 2, "Zr": 4}
ANION = "Cl"


def _arg(i, d):
    """Return argv[i] if it is present and non-empty, else the default d."""
    return sys.argv[i] if len(sys.argv) > i and sys.argv[i] != "" else d


def build_composition(species, target):
    """Charge-balanced counts: equal cation counts summing near `target` atoms, plus matching Cl."""
    charge_per_unit = sum(CHARGE[x] for x in species)
    atoms_per_unit = len(species) + charge_per_unit
    units = max(1, round(target / atoms_per_unit))
    return [units] * len(species), units * charge_per_unit


MODEL = _arg(1, "results/3body_NaCl/model.json")
T_K = float(_arg(2, 1100.0))
TARGET = int(_arg(3, 250))
NPT_STEPS = int(_arg(4, 30000))
NVT_STEPS = int(_arg(5, 120000))
WRITE_EVERY = int(_arg(6, 5))
SEED = int(_arg(8, 1))
DT_FS = float(os.environ.get("DT_FS", "1.0"))
TDAMP_FS = float(os.environ.get("TDAMP_FS", "100.0"))
BAROSTAT = os.environ.get("BAROSTAT", "mtknpt")
np.random.seed(SEED)

# fast backend chosen by model degree (matches md_moltensaltcalc.py)
_uf = UFCalculator(WeightedLinearModel.from_json(MODEL))
_wall = ZBLRepulsion(r_in=4.0, r_out=5.0)
if _uf.degree == 3:
    fast = UF3Fast3BodyCalculator(_uf, wall=_wall)
elif _uf.degree == 2:
    fast = UF3FastCalculator(_uf, wall=_wall)
else:
    raise SystemExit(f"Unsupported UF3 degree {_uf.degree} (expected 2 or 3).")
sim = MoltenSaltSimulator(device="cpu", dispersion=None)
sim.calc = fast
print(f"[backend] fast UF3 degree-{_uf.degree}: {type(fast).__name__}, barostat={BAROSTAT}")

elements = list(sim.calc.elements)
cations = [e for e in elements if e != ANION]
n_cat, n_cl = build_composition(cations, TARGET)
LABEL = _arg(7, "".join(cations) + ANION + f"_visc_{int(T_K)}K_s{SEED}")
OUT = Path("results") / f"md_{LABEL}"
OUT.mkdir(parents=True, exist_ok=True)
print(
    f"{LABEL}: {dict(zip(cations, n_cat, strict=False))}+{{'Cl':{n_cl}}}={sum(n_cat) + n_cl} atoms, seed={SEED}, write every {WRITE_EVERY} fs"
)

_INIT = os.environ.get("INIT_STRUCTURE", "")
if _INIT:
    atoms = read(_INIT)
    atoms.calc = fast
    print(
        f"loaded pre-equilibrated start {_INIT}: {len(atoms)} atoms, density = {atoms.get_masses().sum() * 1.66054 / atoms.get_volume():.3f} g/cm^3"
    )
    FIRE(atoms, logfile=str(OUT / "min.log")).run(fmax=0.5, steps=1000)
    # thermalise the foreign-potential frame at fixed box before the barostat sees it
    atoms = (
        sim.run_nvt_simulation(
            atoms,
            T=T_K,
            steps=int(os.environ.get("UF3_EQ_STEPS", "4000")),
            timestep_fs=DT_FS,
            nvt_dyn="nosehoover",
            tdamp_fs=100.0,
            write_interval=50,
            print_interval=2000,
            traj_file=str(OUT / "eq.traj"),
            logfile=str(OUT / "eq_run.log"),
        )
        or atoms
    )
else:
    atoms = sim.build_system(
        salt_anion=[ANION], salt_cation=cations, n_anions=[n_cl], n_cations=n_cat, density_guess=2.5, lattice="random"
    )
    atoms.calc = fast
    FIRE(atoms, logfile=str(OUT / "min.log")).run(fmax=1.0, steps=200)

t0 = time.time()
atoms_eq = sim.run_npt_simulation(
    atoms,
    T=T_K,
    steps=NPT_STEPS,
    timestep_fs=DT_FS,
    npt_dyn=BAROSTAT,
    taut_fs=100.0,
    taup_fs=1000.0,
    compressibility_per_bar=5e-6,
    pressure_bar=1.01325,
    tchain=3,
    pchain=3,
    tloop=1,
    ploop=1,
    write_interval=200,
    print_interval=10000,
    traj_file=str(OUT / "npt.traj"),
    logfile=str(OUT / "npt_run.log"),
)
atoms_eq.calc = fast
sim.run_nvt_simulation(
    atoms_eq,
    T=T_K,
    steps=NVT_STEPS,
    timestep_fs=DT_FS,
    nvt_dyn="nosehoover",
    tdamp_fs=TDAMP_FS,
    write_interval=WRITE_EVERY,
    print_interval=10000,
    traj_file=str(OUT / "nvt.traj"),
    logfile=str(OUT / "nvt_run.log"),
)
print(f"done in {(time.time() - t0) / 60:.1f} min -> {OUT}/nvt.traj")
