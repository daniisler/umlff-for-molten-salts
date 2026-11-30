"""Pre-equilibrate a random-packed chloride melt with MACE-MP-0 (large) + D3 dispersion (zero damping).

Runs in the `mace` venv (needs torch_dftd; the uf3 venv has no D3). Usage:

    /home/unix/isler/PythonVenvs/mace/bin/python scripts/mp0_preequil.py START.extxyz T_K OUT.extxyz [--npt-ps 10]

START.extxyz comes from `md_supersalt.py --write-start` or `WRITE_START=... md_moltensaltcalc.py`. The relaxed frame
(positions + cell, velocities dropped) is written to OUT.extxyz and is what BOTH the SuperSalt and the UF3 MD start from.

Why: a random pack has overlaps (E ~ 1e10 eV); handing it straight to SuperSalt or a stiff UF3 fit heats the system
uncontrollably and the Nose-Hoover chain overflows. MACE-MP-0 is broad and stable; PBE-trained, so D3 is added with
zero damping (as in the SuperSalt training labels). Stages: FIRE -> Langevin NVT ramp (T/5 -> T/2 -> T) -> Berendsen NPT.
A short-range ZBL wall (< 1.8 A) guards against overlaps.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from ase import units
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.mixing import SumCalculator
from ase.io import read, write
from ase.md.langevin import Langevin
from ase.md.nptberendsen import NPTBerendsen
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.neighborlist import neighbor_list
from ase.optimize import FIRE
from mace.calculators import MACECalculator
from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator

CACHE = Path.home() / ".cache" / "mace"
MODELS = {"mp0": CACHE / "20231203mace128L1_epoch199model", "mp0-large": CACHE / "MACE_MPtrj_20229model"}
_KE, _C, _D = 14.399645, np.array([0.18175, 0.50986, 0.28022, 0.02817]), np.array([3.19980, 0.94229, 0.40290, 0.20162])


class ZBLWall(Calculator):
    """ZBL screened-nuclear repulsion, full below r_in, zero above r_out (C2 switch). Same as ZBLRepulsion in moltensaltcalc."""

    implemented_properties = ["energy", "free_energy", "forces", "stress"]

    def __init__(self, r_in=1.0, r_out=1.8, **kw):
        super().__init__(**kw)
        self.r_in, self.r_out = float(r_in), float(r_out)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        n = len(self.atoms)
        energy, forces, stress = 0.0, np.zeros((n, 3)), np.zeros((3, 3))
        i, j, d, D = neighbor_list("ijdD", self.atoms, self.r_out)
        if len(d):
            Z = self.atoms.numbers.astype(float)
            z1, z2 = Z[i], Z[j]
            a = 0.46850 / (z1**0.23 + z2**0.23)
            x = (d / a)[:, None]
            ex = np.exp(-_D[None, :] * x)
            phi, dphi = (_C[None, :] * ex).sum(1), (-_C[None, :] * _D[None, :] * ex).sum(1) / a
            pref = _KE * z1 * z2
            e_z, de_z = pref / d * phi, -pref / d**2 * phi + pref / d * dphi
            t = np.clip((d - self.r_in) / (self.r_out - self.r_in), 0.0, 1.0)
            s = 1.0 - (6 * t**5 - 15 * t**4 + 10 * t**3)
            ds = np.where((d > self.r_in) & (d < self.r_out), -(30 * t**4 - 60 * t**3 + 30 * t**2) / (self.r_out - self.r_in), 0.0)
            e, de = e_z * s, de_z * s + e_z * ds
            energy = 0.5 * e.sum()
            fi = (de / d)[:, None] * D
            np.add.at(forces, i, fi)
            stress = 0.5 * np.einsum("ki,kj->ij", D, fi) / self.atoms.get_volume()
        self.results.update(energy=energy, free_energy=energy, forces=forces,
                            stress=0.5 * (stress + stress.T).flat[[0, 4, 8, 5, 2, 1]])


def density(atoms):
    return atoms.get_masses().sum() * 1.66054 / atoms.get_volume()  # amu/A^3 -> g/cm^3


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("start")
    ap.add_argument("temp", type=float)
    ap.add_argument("out")
    ap.add_argument("--model", default="mp0-large", help="mp0 | mp0-large | path")
    ap.add_argument("--npt-ps", type=float, default=10.0, help="length of the final NPT in ps (1 fs steps)")
    ap.add_argument("--dt", type=float, default=0.5, help="timestep (fs) of the Langevin ramp")
    ap.add_argument("--nvt-steps", type=int, default=4000)
    ap.add_argument("--min-steps", type=int, default=1500)
    ap.add_argument("--no-dispersion", action="store_true", help="disable D3 (default: D3, zero damping, PBE)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    atoms = read(a.start)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    stem = out.with_suffix("")
    calcs = [MACECalculator(model_paths=str(MODELS.get(a.model, a.model)), device=a.device, default_dtype="float32")]
    if not a.no_dispersion:
        calcs.append(TorchDFTD3Calculator(device=a.device, damping="zero", xc="pbe", cutoff=40.0 * units.Bohr, dtype=torch.float32))
    calcs.append(ZBLWall(1.0, 1.8))
    atoms.calc = SumCalculator(calcs)
    T = a.temp
    print(f"MP-0 pre-equilibration: {len(atoms)} atoms, T = {T:.0f} K, model {a.model}, "
          f"D3 {'OFF' if a.no_dispersion else 'ON (zero damping, pbe)'}, NPT {a.npt_ps} ps", flush=True)
    FIRE(atoms, logfile=f"{stem}_min.log").run(fmax=0.5, steps=a.min_steps)
    for frac, dt, n in ((0.2, 0.5 * a.dt, a.nvt_steps // 4), (0.5, a.dt, a.nvt_steps // 4), (1.0, a.dt, a.nvt_steps // 2)):
        MaxwellBoltzmannDistribution(atoms, temperature_K=frac * T)
        Stationary(atoms)
        Langevin(atoms, dt * units.fs, temperature_K=frac * T, friction=0.02 / units.fs,
                 logfile=f"{stem}_nvt.log", loginterval=100).run(n)
        print(f"  Langevin {frac * T:.0f} K done: T = {atoms.get_temperature():.0f} K", flush=True)
    NPTBerendsen(atoms, 1.0 * units.fs, temperature_K=T, taut=100 * units.fs, pressure_au=1.01325 * units.bar,
                 taup=500 * units.fs, compressibility_au=5e-5 / units.bar,
                 logfile=f"{stem}_npt.log", loginterval=100).run(int(round(a.npt_ps * 1000)))
    print(f"pre-equilibrated: T = {atoms.get_temperature():.0f} K, density = {density(atoms):.3f} g/cm^3, "
          f"box = {atoms.get_volume():.1f} A^3", flush=True)
    atoms.set_momenta(0 * atoms.get_momenta())
    atoms.calc = None
    write(out, atoms)


if __name__ == "__main__":
    sys.exit(main())
