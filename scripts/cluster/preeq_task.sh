#!/usr/bin/env bash
# One MACE-MP-0-large + D3 (zero damping) pre-equilibration -> preeq/<key>.extxyz, the start frame for BOTH the SuperSalt and the UF3 MD.
#   preeq_task.sh <composition> <key> <T_K> <natoms> <dt_fs>        (e.g. Na ss_NaCl_1100K 1100 150 1.0)
# Step 1 (uf3 venv, CPU): build the random pack. Step 2 (mace venv, GPU): scripts/mp0_preequil.py (FIRE, Langevin ramp, 10 ps NPT).
cd "$(dirname "$0")/../.."
UF3=${UF3_PY:-/home/unix/isler/PythonVenvs/uf3/bin/python}; MACE=${MACE_PY:-/home/unix/isler/PythonVenvs/mace/bin/python}   # override with UF3_PY / MACE_PY
comp=$1; key=$2; T=$3; n=$4; dt=$5
out=preeq/$key.extxyz; start=preeq/${key}_start.extxyz
mkdir -p preeq; [ -f "$out" ] && exit 0
OMP_NUM_THREADS=1 $UF3 scripts/md_supersalt.py "$comp" --temp "$T" --dt "$dt" --atoms "$n" --device cpu --label "_pre_$key" --write-start "$start" || exit 1
rm -rf "results/md_supersalt__pre_$key"
OMP_NUM_THREADS=1 $MACE scripts/mp0_preequil.py "$start" "$T" "$out.tmp.extxyz" --npt-ps "${NPT_PS:-10}" ${MP0_EXTRA:-} || exit 1
mv "$out.tmp.extxyz" "$out"
