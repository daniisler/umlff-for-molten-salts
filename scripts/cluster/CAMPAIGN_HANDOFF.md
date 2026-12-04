# UF3-vs-SuperSalt campaign — handoff

Consistent MD campaign for the UF3-vs-SuperSalt benchmark: **one parameter set for
every salt and both models**, all started from the **MACE-MP-0 pre-equilibrated
frame** (the pipeline added in commit `15579d0`). Plain background bash, **no SLURM**.

Everything runs through one orchestrator, `scripts/run_campaign.sh`, over one
manifest, `scripts/md_campaign.txt`. The existing drivers are reused unchanged
(`cluster/preeq_task.sh`, `md_moltensaltcalc.py`, `md_supersalt.py`,
`analyze_properties.py`).

---

## What runs

Per system, per temperature, three phases from the **same** start frame:

| phase | driver | output |
|-------|--------|--------|
| `preeq` | `cluster/preeq_task.sh` → MACE-MP-0-large + D3 | `preeq/ss_<name>_<T>K.extxyz` |
| `uf3` | `md_moltensaltcalc.py` (`INIT_STRUCTURE=` the frame) | `results/md_<name>_uf3_<tag>_<T>K/` |
| `ss` | `md_supersalt.py` (`--init-structure` the frame) | `results/md_supersalt_<name>_ss_<tag>_<T>K/` |

Both models read the identical pre-equilibrated frame, so the only difference
between the UF3 and SuperSalt columns is the force field itself.

### Scope
- **UF3 runs for all 16 systems** — 11 pure salts + 5 blends, 3 temperatures each.
- **SuperSalt runs only for the 7 pure salts the paper never reported**
  (LiCl, KCl, CsCl, CaCl₂, SrCl₂, ZnCl₂, ZrCl₄). NaCl, RbCl, MgCl₂, BaCl₂ and all
  5 blends are published (Zenodo `15734854`) → `ss_ref=paper` in the manifest, and
  phase `ss` skips them.

### Production totals (dt 0.5 fs, 200 atoms)
48 pre-eq frames + 48 UF3 runs + 21 SuperSalt runs = **117 MD runs**, + 23 analyses.

---

## Parameters

One consistent set, changed only in env (not per salt):

| knob | env | default | notes |
|------|-----|---------|-------|
| timestep | `DT_FS` | 0.5 fs | **fixed by the sweep** |
| system size | `ATOMS` | 200 | **fixed by the sweep** |
| NPT length | `NPT_PS` | 30 ps | steps = `NPT_PS*1000/DT_FS` (→ 60 000 @ 0.5 fs) |
| NVT length | `NVT_PS` | 50 ps | steps = `NVT_PS*1000/DT_FS` (→ 100 000 @ 0.5 fs) |
| barostat | `BAROSTAT` | mtknpt | |

Run length is set in **time**, so step counts scale with dt and a timestep sweep
compares the same physical trajectory length.

SuperSalt (MACE) specifics:

| knob | env | default | notes |
|------|-----|---------|-------|
| device | `SS_DEVICE` | cpu | **use `cuda` on the cluster** |
| dtype | `SS_DTYPE` | float64 | `float32` much faster on GPU |
| NPT/NVT length | `SS_NPT_PS` / `SS_NVT_PS` | = `NPT_PS`/`NVT_PS` | shorten for a cheaper CPU reference |

Paths: `UF3_PY` / `MACE_PY` (pre-eq venvs) default to the cluster venvs;
`MODELS_ROOT` (default `results`) is where the fitted UF3 models live;
`RUN` (default `uv run python`) launches the UF3/SuperSalt python.

> **SuperSalt cost:** MACE on CPU is ~1000× slower per step than the UF3 fast
> backend. Run phase `ss` on a GPU node (`SS_DEVICE=cuda SS_DTYPE=float32`), or
> shorten it with `SS_NPT_PS` / `SS_NVT_PS`.

---

## How to run

`DRY_RUN=1` prints every command without executing — use it to preview.

### 0. Fit the UF3 models first
Produce `results/<model>/model.json` for every system (or set `MODELS_ROOT` to
where they already live).

### 1. Sweep — pick dt + system size
Two salts, **NaCl** (easy, idx 1) and **CaCl₂** (stiff, idx 7), each at its own
high temperature, UF3 only. 10 unique runs (200 atoms / 0.5 fs is the shared centre).

```bash
# timestep sweep (200 atoms):
for dt in 1.0 0.5 0.25; do
  PHASES="preeq uf3" TEMPS=high DT_FS=$dt ATOMS=200 bash scripts/run_campaign.sh 1 1
  PHASES="preeq uf3" TEMPS=high DT_FS=$dt ATOMS=200 bash scripts/run_campaign.sh 7 7
done
# system-size sweep (0.5 fs), all three sizes:
for n in 100 200 400; do
  PHASES="preeq uf3" TEMPS=high DT_FS=0.5 ATOMS=$n bash scripts/run_campaign.sh 1 1
  PHASES="preeq uf3" TEMPS=high DT_FS=0.5 ATOMS=$n bash scripts/run_campaign.sh 7 7
done
```

**Choosing from the results:** the largest timestep that stays stable on CaCl₂ (no
evaporation), and the smallest box whose density has converged to the 400-atom value.

### 2. Production — all 16 systems, at the chosen dt + size
Example with 0.5 fs / 200 atoms:

```bash
# UF3 for all 16 systems (CPU fine for the fast backend):
DT_FS=0.5 ATOMS=200 PHASES="preeq uf3" bash scripts/run_campaign.sh 1 16

# SuperSalt reference for the 7 pure salts, on a GPU node:
DT_FS=0.5 ATOMS=200 PHASES=ss SS_DEVICE=cuda SS_DTYPE=float32 bash scripts/run_campaign.sh 1 11
```

Jobs are independent → split index ranges and phases across nodes to parallelise
(e.g. `run_campaign.sh 1 11` and `12 16` on different nodes).

---

## Outputs
- UF3: `results/<name>_uf3_<tag>_properties.json`
- SuperSalt: `results/supersalt_<name>_ss_<tag>_properties.json`
- `<tag>` encodes the knobs (`dt0.5_n200_30x50ps_mtknpt`) so sweep points never
  overwrite each other in the shared `results/` folder.

The 9 `ss_ref=paper` systems take their SuperSalt column from the Zenodo source
data (`15734854`) — a separate pull into the comparison tables, not an MD run here.
