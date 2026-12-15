#!/usr/bin/env bash
# Run the recovered stiff systems LOCALLY on the Mac (uv run), sequentially, dedicated 2-body fits.
# Reuses the MACE-MP-0 pre-equilibrated frames in results_cluster/. Consistent protocol:
# dt 0.5 fs, 200 atoms, 60000 NPT / 100000 NVT (= 30/50 ps), nptberendsen.
#
# SCOPE (decided 2026-12-10): only the 3 systems the dedicated 2-body fit recovers.
#   MgCl2, ZnCl2 (pure) and NaMg (blend) hold with a physical cation-Cl RDF.
# EXCLUDED: NaCaZn and NaKZn -- the Zn-rich blends. Neither the dedicated nor the full
#   12-element 2-body model holds them (they charge-DEMIX: no cation-Cl first shell,
#   towering Cl-Cl and like-ion peaks), and their 3-body models BOIL. Genuine UF3 limits,
#   reported as exclusions in the results (alongside ZrCl4).
#
# Prereqs (already done):  make_carves_stiff.sh + fit_2body_dedicated.sh  -> results/2body_*/model.json
# Run:                     bash scripts/run_stiff_2body_local.sh
# Quick test first:        NPT=4000 NVT=6000 bash scripts/run_stiff_2body_local.sh
# Skips finished runs (summary.json present), so it is safe to stop and resume.
set -uo pipefail
RUN="${RUN:-uv run python}"
NPT="${NPT:-60000}"; NVT="${NVT:-100000}"
PRE="${PRE:-results_cluster/UF3_vs_SuperSalt_results_2026-12-06/production/preeq}"
TAG="2b_dt0.5_n200_30x50ps_nptberendsen"

run_system () {  # name  ssname  model  composition  T1 T2 T3
  local name="$1" ssname="$2" model="$3" comp="$4"; shift 4
  for T in "$@"; do
    local rn="${name}_${TAG}_${T}K"
    local pre="${PRE}/ss_${ssname}_${T}K.extxyz"
    if [ -f "results/md_${rn}/summary.json" ]; then echo "[skip] ${rn} (summary.json exists)"; continue; fi
    if [ ! -f "${pre}" ]; then echo "[MISS] pre-eq frame not found: ${pre}  -> skipping ${rn}"; continue; fi
    echo "=== MD ${rn} ==="
    env DT_FS=0.5 INIT_STRUCTURE="${pre}" $RUN scripts/md_moltensaltcalc.py \
        "${model}" "${T}" "${NPT}" "${NVT}" "${rn}" nptberendsen 200 "${comp}" \
        || echo "[FAIL] ${rn} (continuing)"
  done
  echo "--- analyse ${name} ---"
  $RUN scripts/analyze_properties.py "${name}_${TAG}" "$@" || echo "[analyse FAIL] ${name}"
}

run_system MgCl2 MgCl2 results/2body_MgCl/model.json   "Mg"              900 1000 1100
run_system ZnCl2 ZnCl2 results/2body_ZnCl/model.json   "Zn"              600 780 960
run_system NaMg  NaMg  results/2body_NaMgCl/model.json "Na:0.57,Mg:0.43" 1200 1350 1500

echo; echo "Done. Per-system properties in results/<system>_${TAG}_properties.json"
echo "Excluded (do NOT run): NaCaZn, NaKZn -- 2-body demixes, 3-body boils (see header)."
