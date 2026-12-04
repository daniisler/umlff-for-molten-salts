#!/usr/bin/env bash
# ============================================================================
# run_campaign.sh -- the consistent UF3-vs-SuperSalt MD campaign, one parameter
# set for every salt and every model, all started from the same MACE-MP-0 frame.
# Plain background bash (NO SLURM). Reuses the existing drivers unchanged:
#   scripts/cluster/preeq_task.sh   (MACE-MP-0 + D3 pre-equilibration)
#   scripts/md_moltensaltcalc.py    (UF3, reads INIT_STRUCTURE env)
#   scripts/md_supersalt.py         (SuperSalt, reads --init-structure)
#   scripts/analyze_properties.py   (density, RDF, diffusion, Cp, alpha_V)
#
# USAGE
#   bash scripts/run_campaign.sh                      # all 16 systems, all 3 phases
#   bash scripts/run_campaign.sh 1 11                 # only the 11 pure salts
#   bash scripts/run_campaign.sh 12 16                # only the 5 blends
#   PHASES="preeq uf3" bash scripts/run_campaign.sh   # pick phases: preeq | uf3 | ss
#   TEMPS=high bash scripts/run_campaign.sh 7 7       # only the HIGH temperature (for sweeps)
#   DRY_RUN=1 bash scripts/run_campaign.sh            # PRINT every command, run nothing
#
# CONSISTENT PRODUCTION KNOBS (same for every system -- change here, not per salt):
#   DT_FS     timestep (fs)                 default 0.5   [sweep: 1 / 0.5 / 0.25]
#   ATOMS     system size (target atoms)    default 200   [sweep: 100 / 200 / 400]
#   NPT_PS    NPT run length (ps)           default 30    -> steps = NPT_PS*1000/DT_FS
#   NVT_PS    NVT run length (ps)           default 50    -> steps = NVT_PS*1000/DT_FS
#   BAROSTAT  mtknpt | nptberendsen         default mtknpt
# Run length is set in TIME (ps); steps are derived from DT_FS so a dt sweep compares
# the SAME physical trajectory length. 0.5 fs -> 30 ps = 60000 NPT, 50 ps = 100000 NVT.
#
# SuperSalt length (MACE on CPU is ~1000x slower -- see the WARNING printed at phase ss):
#   SS_NPT_PS / SS_NVT_PS   default to NPT_PS / NVT_PS for a step-matched reference.
#   For a CPU reference, override e.g. SS_NPT_PS=7.5 SS_NVT_PS=4 (~15000/8000 steps @0.5 fs).
#
# PATHS / LAUNCH:
#   UF3_PY, MACE_PY   venvs for the pre-eq step (defaults are Daniel's cluster venvs)
#   RUN               how to launch the UF3/SuperSalt python (default "uv run python")
#   MODELS_ROOT       where the fitted UF3 models live (default "results")
#   SS_MODEL          SuperSalt model file (default data/SuperSalt-swa.model)
#   RUN_TAG           output-name tag (default dt<DT>_n<ATOMS>_<NPT_PS>x<NVT_PS>ps_<BAROSTAT>)
# ---------------------------------------------------------------------------
set -uo pipefail
cd "$(dirname "$0")/.."

PHASES="${PHASES:-preeq uf3 ss}"
DT_FS="${DT_FS:-0.5}"
ATOMS="${ATOMS:-200}"
NPT_PS="${NPT_PS:-30}"
NVT_PS="${NVT_PS:-50}"
BAROSTAT="${BAROSTAT:-mtknpt}"
SS_NPT_PS="${SS_NPT_PS:-$NPT_PS}"
SS_NVT_PS="${SS_NVT_PS:-$NVT_PS}"
RUN="${RUN:-uv run python}"
MODELS_ROOT="${MODELS_ROOT:-results}"
SS_MODEL="${SS_MODEL:-data/SuperSalt-swa.model}"
SS_EQ="${SS_EQ:-1500}"
JOBS_FILE="${JOBS_FILE:-scripts/md_campaign.txt}"
TEMPS="${TEMPS:-all}"       # all | high  (high = last temperature only, for sweeps)
DRY_RUN="${DRY_RUN:-0}"     # 1 = print commands, execute nothing
UF3_PY="${UF3_PY:-/home/unix/isler/PythonVenvs/uf3/bin/python}"
MACE_PY="${MACE_PY:-/home/unix/isler/PythonVenvs/mace/bin/python}"

# ps -> steps (round to nearest int), step count scales with dt
steps() { awk -v ps="$1" -v dt="$2" 'BEGIN{printf "%d", (ps*1000.0/dt)+0.5}'; }
NPT_STEPS=$(steps "$NPT_PS" "$DT_FS");       NVT_STEPS=$(steps "$NVT_PS" "$DT_FS")
SS_NPT_STEPS=$(steps "$SS_NPT_PS" "$DT_FS"); SS_NVT_STEPS=$(steps "$SS_NVT_PS" "$DT_FS")

# self-describing tag so sweep points never overwrite each other in the shared results/ folder
RUN_TAG="${RUN_TAG:-dt${DT_FS}_n${ATOMS}_${NPT_PS}x${NVT_PS}ps_${BAROSTAT}}"

# run a command, or just print it under DRY_RUN=1
_exec() { local label="$1"; shift
  if [ "$DRY_RUN" = 1 ]; then printf '    [%s]\n      %s\n' "$label" "$*"
  else "$@" || echo "WARN: ${label} did not finish"; fi; }

# collect systems (skip comment/blank lines)
JOBS=()
while IFS= read -r line; do JOBS+=("$line"); done \
  < <(grep -v '^[[:space:]]*#' "$JOBS_FILE" | grep -v '^[[:space:]]*$')
total=${#JOBS[@]}
start="${1:-1}"; end="${2:-$total}"

echo "========================================================================"
echo " campaign ${start}..${end} of ${total} | phases: ${PHASES} | DRY_RUN=${DRY_RUN}"
echo " dt=${DT_FS} fs | atoms=${ATOMS} | barostat=${BAROSTAT} | temps=${TEMPS} | tag=${RUN_TAG}"
echo " UF3  length: NPT ${NPT_PS} ps (${NPT_STEPS} st) / NVT ${NVT_PS} ps (${NVT_STEPS} st)"
echo " SS   length: NPT ${SS_NPT_PS} ps (${SS_NPT_STEPS} st) / NVT ${SS_NVT_PS} ps (${SS_NVT_STEPS} st)"
echo "========================================================================"
case " $PHASES " in *" ss "*)
  echo "!! WARNING: SuperSalt (MACE) on CPU is ~1000x slower per step than the UF3 fast"
  echo "!! backend. ${SS_NVT_STEPS} NVT steps x ${ATOMS} atoms per temperature is DAYS on CPU."
  echo "!! Use a GPU node for phase 'ss', or shorten it: SS_NPT_PS=7.5 SS_NVT_PS=4 ..."
  ;;
esac

for (( i=start; i<=end; i++ )); do
  read -r name model backend ss_ref comp temps <<< "${JOBS[$((i-1))]}"
  [ -z "${name:-}" ] && continue
  [ "$TEMPS" = "high" ] && temps="${temps##* }"   # keep only the last (highest) T

  echo; echo "### [${i}/${total}] ${name}  (model ${model}, ${backend}; ss_ref=${ss_ref}; comp ${comp}; T = ${temps})"
  uf3_pfx="${name}_uf3_${RUN_TAG}"
  ss_pfx="${name}_ss_${RUN_TAG}"

  for T in ${temps}; do
    tK="${T%.*}"
    key="ss_${name}_${tK}K"
    frame="preeq/${key}.extxyz"

    # ---- phase 1: MACE-MP-0 pre-equilibration (shared start frame) ----
    case " $PHASES " in *" preeq "*)
      _exec "preeq ${key}" \
        env NPT_PS="$NPT_PS" UF3_PY="$UF3_PY" MACE_PY="$MACE_PY" \
        bash scripts/cluster/preeq_task.sh "$comp" "$key" "$tK" "$ATOMS" "$DT_FS"
      ;;
    esac

    # ---- phase 2: UF3 MD from the frame ----
    case " $PHASES " in *" uf3 "*)
      if [ "$DRY_RUN" != 1 ] && [ ! -f "$frame" ]; then
        echo "    SKIP uf3 ${key}: missing ${frame} (run preeq first)"
      else
        _exec "uf3 ${uf3_pfx} @ ${tK}K" \
          env DT_FS="$DT_FS" INIT_STRUCTURE="$frame" \
          $RUN scripts/md_moltensaltcalc.py "${MODELS_ROOT}/${model}/model.json" \
          "$T" "$NPT_STEPS" "$NVT_STEPS" "${uf3_pfx}_${tK}K" "$BAROSTAT" "$ATOMS" "$comp"
      fi
      ;;
    esac

    # ---- phase 3: SuperSalt MD from the SAME frame (only where ss_ref=run) ----
    case " $PHASES " in *" ss "*)
      if [ "$ss_ref" != "run" ]; then
        echo "    SKIP ss ${name} @ ${tK} K: ss_ref=${ss_ref} (SuperSalt value is published -- Zenodo 15734854)"
      elif [ "$DRY_RUN" != 1 ] && [ ! -f "$frame" ]; then
        echo "    SKIP ss ${key}: missing ${frame} (run preeq first)"
      else
        _exec "ss ${ss_pfx} @ ${tK}K" \
          $RUN scripts/md_supersalt.py "$comp" --temp "$T" --dt "$DT_FS" \
          --atoms "$ATOMS" --npt "$SS_NPT_STEPS" --nvt "$SS_NVT_STEPS" --eq "$SS_EQ" \
          --barostat "$BAROSTAT" --model "$SS_MODEL" --init-structure "$frame" \
          --label "${ss_pfx}_${tK}K"
      fi
      ;;
    esac
  done

  # ---- per-system analysis (only when the MD phase that produced the runs ran) ----
  case " $PHASES " in *" uf3 "*)
    _exec "analyse ${uf3_pfx}" $RUN scripts/analyze_properties.py "${uf3_pfx}" ${temps} ;;
  esac
  case " $PHASES " in *" ss "*)
    if [ "$ss_ref" = "run" ]; then
      _exec "analyse supersalt_${ss_pfx}" $RUN scripts/analyze_properties.py "supersalt_${ss_pfx}" ${temps}
    fi ;;
  esac
done
echo; echo "done ${start}..${end}. UF3 -> results/<name>_uf3_${RUN_TAG}_properties.json ; SuperSalt -> results/supersalt_<name>_ss_${RUN_TAG}_properties.json"
