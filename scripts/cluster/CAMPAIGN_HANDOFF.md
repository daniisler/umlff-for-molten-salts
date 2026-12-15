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

>
> **Follow-up (stiff systems):** in production the 5 stiff systems — MgCl₂, ZnCl₂, NaMg,
> NaCaZn, NaKZn — gave no usable UF3 result (3-body boils/collapses). A dedicated
> per-system 2-body fit recovers **MgCl₂, ZnCl₂, NaMg**; **NaCaZn and NaKZn are
> exclusions** (2-body demixes, 3-body boils), alongside ZrCl₄. See
> `stiff_2body/STIFF_2BODY_HANDOFF.md`.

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


---

## Follow-up campaigns (post-production)

### Stiff systems — dedicated 2-body (`stiff_2body/`)
The 5 stiff systems had no usable UF3 result from the 3-body production runs (they boil or
collapse). The fix is a **dedicated per-system 2-body fit** (locked knobs + ZBL), run through the
*identical* protocol (dt 0.5 fs, 200 atoms, 30/50 ps, nptberendsen) from the **same preeq frames**.
- **Recovered (run):** MgCl₂ (900/1000/1100 K), ZnCl₂ (600/780/960 K), NaMg (1200/1350/1500 K).
  **UF3 only** — the SuperSalt reference for these already exists (`supersalt_{MgCl2,ZnCl2,NaMg}`).
- **Excluded (not run):** NaCaZn, NaKZn — charge-demix with both the dedicated and the full
  12-element 2-body model, and boil with 3-body; reported alongside ZrCl₄.
- Queue `stiff_2body/queue_stiff_2body_cpu.txt` (9 MD + 3 analyses); the 9 start frames are bundled
  in `preeq/`. Full guide: `stiff_2body/STIFF_2BODY_HANDOFF.md`.
- Run (UF3 only; 9 MD runs + 3 analyses):

```bash
RUN="/home/unix/isler/PythonVenvs/uf3/bin/python" PRE="preeq" \
  bash scripts/run_stiff_2body_local.sh
```

### Viscosity — Green–Kubo (`viscosity/`)
**Alkali chlorides only**, at production state points so the preeq frames are reused:
NaCl 1100, KCl 1075, RbCl 1170, CsCl 950, LiCl 1070 K — 3 seeds each = **15 runs**. Not the stiff
systems, not every salt. Uses the campaign's **3-body alkali models** and **preeq frames**, both
already on the cluster.

**Identical protocol to the density campaign** — 0.5 fs, 200 atoms, nptberendsen, 30 ps NPT /
50 ps NVT, Nosé–Hoover tdamp 100 fs, from the pre-equilibrated start frame. Every dynamics and state
parameter matches production. The only two differences are bookkeeping that Green–Kubo needs:
- the stress tensor is written every 5 steps (not 200) — an *output* frequency for the ACF integrand, not a change to the trajectory;
- 3 seeds, averaged — the GK viscosity is a single noisy collective signal with no per-atom averaging.

(`TDAMP_FS` env overrides the NVT damping for a thermostat sensitivity check — Nosé–Hoover is a gentle
global thermostat, so 100 fs is fine, but `TDAMP_FS=1000` on one salt confirms it if wanted.)

Analyse each with `viscosity.py` at the ACF **plateau (~5 ps)**, averaged over the 3 seeds.

Run (15 runs) — through the campaign worker, or directly with no worker:

```bash
bash <campaign queue_worker.sh> scripts/cluster/viscosity/queue_viscosity_cpu.txt
# or, no worker (each queue line is a full command):
while IFS='|' read -r _ _ _ cmd; do [ -n "$cmd" ] && eval "$cmd"; done \
  < scripts/cluster/viscosity/queue_viscosity_cpu.txt
```
