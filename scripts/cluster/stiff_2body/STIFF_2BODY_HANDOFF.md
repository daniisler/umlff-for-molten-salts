# Stiff-system 2-body campaign — cluster handoff

Fills the last gap in the UF3-vs-SuperSalt comparison. In the 2026-12-06 production set
the stiff systems had **no usable UF3 result** (their 3-body models boil off / collapse).
The fix is a **dedicated per-system 2-body fit**. The fits and smoke tests are DONE
(on the Mac); this runs the ones that work through the *identical* consistent protocol
(dt 0.5 fs, 200 atoms, 30 ps NPT / 50 ps NVT, nptberendsen), reusing the campaign's
MACE-MP-0 pre-equilibrated start frames (bundled in preeq/, below).

UF3 only — the SuperSalt reference for all three already exists from the earlier campaign
(supersalt_{MgCl2,ZnCl2,NaMg}), so SuperSalt is NOT re-run.

No SLURM — plain background bash, same as run_campaign.sh.

## Outcome of the dedicated-2-body fits (smoke-tested on the Mac, 2026-12-10)
| system | runs here? | why |
|--------|-----------|-----|
| **MgCl2** (pure)  | **YES** | dedicated 2-body holds a physical melt |
| **ZnCl2** (pure)  | **YES** | dedicated 2-body holds a physical melt |
| **NaMg**  (blend) | **YES** | held: 1.644 g/cm3, correct Na-Cl 2.67 / Mg-Cl 2.43 RDF |
| NaCaZn (blend) | **NO — EXCLUDED** | charge-DEMIXES with BOTH the dedicated and the full 12-element 2-body model (no cation-Cl first shell; towering Cl-Cl + like-ion peaks); 3-body BOILS |
| NaKZn  (blend) | **NO — EXCLUDED** | same: 2-body demixes (Zn is 60% of cations here), 3-body boils |

NaCaZn and NaKZn are genuine UF3 limits, reported as exclusions alongside ZrCl4 — NOT run.

## The 3 systems that run (model -> composition -> temperatures)
| system | dedicated 2-body model          | composition       | T (K)              |
|--------|---------------------------------|-------------------|--------------------|
| MgCl2  | results/2body_MgCl/model.json   | Mg                | 900 / 1000 / 1100  |
| ZnCl2  | results/2body_ZnCl/model.json   | Zn                | 600 / 780 / 960    |
| NaMg   | results/2body_NaMgCl/model.json | Na:0.57,Mg:0.43   | 1200 / 1350 / 1500 |

Each run starts from preeq/ss_<name>_<T>K.extxyz (9 frames, 200 atoms, bundled in this push).

## Step 1 — Marios: push everything (fits already done), from the native terminal
results/ is gitignored, so force-add the three models; everything else adds normally:
    git add -f results/2body_MgCl/model.json results/2body_ZnCl/model.json results/2body_NaMgCl/model.json
    git add scripts/run_stiff_2body_local.sh scripts/viscosity_run.py \
            scripts/cluster/stiff_2body/queue_stiff_2body_cpu.txt \
            scripts/cluster/stiff_2body/STIFF_2BODY_HANDOFF.md \
            scripts/cluster/viscosity/queue_viscosity_cpu.txt \
            preeq/ss_MgCl2_*.extxyz preeq/ss_ZnCl2_*.extxyz preeq/ss_NaMg_*.extxyz
    git commit -m "stiff 2-body: 3 recovered systems + preeq frames + viscosity queue"
    git push
The 9 pre-equilibrated frames ship with this push (preeq/), so the jobs are self-contained
— nothing to re-equilibrate, no dependence on the cluster's Dec-6 working dir.

## Step 2 — Daniel: run on the cluster (pick either; both are plain background bash)
From the repo root, after `git pull`.

Route A — one self-contained runner (no queue, sequential, skips finished runs):
    RUN="/home/unix/isler/PythonVenvs/uf3/bin/python" PRE="preeq" \
      bash scripts/run_stiff_2body_local.sh
  (RUN = the uf3 venv python instead of `uv run`; PRE = the preeq dir at repo root.
   ~13 min/run x 9 runs on CPU. Override NPT/NVT for a quick check: NPT=4000 NVT=6000 ...)

Route B — the queue, through the same worker the campaign used:
    bash <campaign queue_worker.sh> scripts/cluster/stiff_2body/queue_stiff_2body_cpu.txt
  (queue_stiff_2body_cpu.txt = 9 MD lines + 3 ANALYSE lines, same `name | out | init | cmd`
   format as queue_prod_cpu.txt.)

Either way each system's ANALYSE/analyze step writes
results/<name>_2b_dt0.5_n200_30x50ps_nptberendsen_properties.json for the UF3-vs-SuperSalt tables.

## Check a run HELD (not just "ran")
A physical melt has a sharp **cation-Cl first peak at ~2.3-2.7 A** and settled density.
Density alone is NOT a pass — the excluded blends settle to a density but demix. The 3 systems
here already passed this on the Mac smoke tests; the cluster runs are the full-length production.

## Viscosity (alkali chlorides, Green-Kubo) — separate, optional
Only the 5 alkali chlorides (NaCl 1100, KCl 1100, RbCl 1100, CsCl 1000, LiCl 1070 K), 3 seeds
each = 15 runs. NOT the stiff systems, NOT every salt. Uses the campaign's 3-body alkali models
(results/3body_<salt>/model.json), already on the cluster — nothing new to push for this one.
    bash <campaign queue_worker.sh> scripts/cluster/viscosity/queue_viscosity_cpu.txt
Analyse each with viscosity.py at the ACF PLATEAU (~5 ps), averaged over the 3 seeds.
