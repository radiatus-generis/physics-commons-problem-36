# Problem 36 (`stellarator-coil-reconstruction`): L1 Solution (`Q = 9.340704e-09`, Score `26.9478`)

**Result.** Four modular generating coils (`ORDER = 16`, 33 Fourier modes per axis) with Klein four-group stellarator symmetry achieving **L1** (`objective = 9.340704e-09`, `coarse.J = 9.248221e-09`, `fine.J = 9.248221e-09`, `score = 26.947778142634927`, `valid = true`, `level = "B"`).

**Claim: partial result.** Passes all geometric and vacuum-field requirements for **L1**; does not reach L2/L3 (`< 2.659043e-09`).

## Official Checker Verdict (`tests/check.py`, see `check_output.txt`)

All conservative geometry bounds (`length`, `curvature`, `mean_squared_curvature`, `coil_coil_distance`, `coil_surface_distance`) and vacuum-field metrics are computed and certified exclusively by the official `tests/check.py` evaluator (`solver_version = "coil-bs-trapezoid-1.0.0"`, `records_version = "996384a025e4"`, `GEOM_N = 32768`, `POLYGON_N = 1024`):

- `valid`: `true`
- `level`: `"B"`
- `milestone`: `"L1"`
- `objective` (`Q`): `9.340704e-09` (`coarse.J = 9.248221409558865e-09`, `fine.J = 9.248221449824654e-09`)
- `score`: `26.947778142634927`
- `total_length_upper` (`length`): `24.063557` ($\le 24.1$)
- `curvature_upper` (`curvature`, max over 4 coils): `5.219441` ($\le 5.25$)
- `msc_upper` (`mean_squared_curvature`, max over 4 coils): `5.318816` ($\le 5.35$)
- `intercoil_lower` (`coil_coil_distance`): `0.096132` ($\ge 0.095$)
- `coil_surface_lower` (`coil_surface_distance`): `0.263833` ($\ge 0.200$)

## Repository Contents

- `submission/coils.json` — final submitted coil Fourier coefficients and currents (`Q = 9.340704e-09`, `score = 26.947778`)
- `checkpoints/coils_l1_3.13e-7.json` — Stage 1a Fourier-continuation checkpoint
- `checkpoints/coils_l1_1.74e-8.json` — Stage 1a two-resolution polish checkpoint (`Q = 1.743631e-08`, warm-start input to `optimize_l2.py`)
- `checkpoints/coils_l1_9.38e-9.json` — Stage 1b continuation checkpoint (`Q = 9.384695e-09`, warm-start input to `optimize_al.py`)
- `optimize_coils.py` — Stage 1a vectorized analytical-gradient Biot-Savart + Fourier continuation from analytic circular start
- `optimize_l2.py` — Stage 1b quadratic-penalty continuation (`checkpoints/coils_l1_1.74e-8.json` $\to$ `checkpoints/coils_l1_9.38e-9.json`)
- `optimize_al.py` — Stage 2 $C^1$ Rockafellar-Wets Augmented Lagrangian continuation + `256 / 32x64` polish (`checkpoints/coils_l1_9.38e-9.json` $\to$ `submission/coils.json`)
- `requirements.txt` — pinned Python dependencies (`numpy==2.2.6`, `scipy==1.18.1`)
- `check_output.txt` — exact `tests/check.py` JSON output
- `log.md` — work log

## Dated Input / Source Manifest & Official `tests/check.py` Verdicts

### Cold-Start Lineage & Cutoff Compliance

- **Task package**: `OpenPhysics-Bench/openphysics-bench` (`tasks/stellarator-coil-reconstruction/**`, excluding `solution/` and `answer_keys/`), HuggingFace commit `b6ab8142b8027270e68e599361aab7b64d3cb048`.
- **Target plasma surface**: `tests/files/target.json` (SHA-256 `9ba8eee32303143ae025115d801ac168de41978572b5010c62fa1f743fd1af71`, matching `TARGET_HASH` in `tests/check.py`).
- **Cold-start initialization**: Constructed analytically in `optimize_coils.py` (`R0 = 1.0`, `a = 0.7`, 4 coils uniformly spaced in $\phi = (i + 0.5)\pi/8$ with unit currents).
- **Cutoff & input-restriction compliance**: All optimization runs were executed on `2026-12-03` from the analytic circular cold start with no published optimized coil inputs, complying with the `2026-11-06` cutoff and the restriction on published optimized coil inputs.

### Persisted Stage Artifacts (Evaluated on `tests/check.py`, `records_version = "996384a025e4"`)

| Date (UTC) | Artifact | Exact SHA-256 | `valid` / `level` / `milestone` | `Q` (`objective`) | `score` |
|---|---|---|---|---|---|
| `2026-12-03 07:32` | `coils_ms_6.13e-8.json` (backup) | `98af42cdcc038bef7f6dbe7f2a9d3d5f71b6c54ae1414f013e4544bcb9191d8f` | `true` / `"B"` / `"L1"` | `6.130638e-08` | `22.376753` |
| `2026-12-03 02:14` | `checkpoints/coils_l1_3.13e-7.json` | `dacabfc28c4ace950e1a85ef971822270646e18a35e9c9e1355986c09a1da955` | `true` / `"B"` / `"L1"` | `3.13590711e-07` | `18.411385` |
| `2026-12-03 02:28` | `checkpoints/coils_l1_1.74e-8.json` | `592aa8eb0b9b4f1a47e1eb2fed21ef4bbb66db4410da6a0070b5b690ef6982c2` | `true` / `"B"` / `"L1"` | `1.743631e-08` | `25.431377` |
| `2026-12-03 04:48` | `checkpoints/coils_l1_9.38e-9.json` | `490d28f41681075f62b69fbbe8883261d2d9174ed21437c5ebcab5d8ce4b48c1` | `true` / `"B"` / `"L1"` | `9.384695e-09` | `26.936363` |
| `2026-12-03 05:51` | `submission/coils.json` | `19678b05fcb6477263d7873967c4d31dd19b1f6b113bf986b13c07993855dd59` | `true` / `"B"` / `"L1"` | `9.340704e-09` | `26.947778` |

## Contribution & Side-by-Side Comparison on the Same `tests/check.py` Fixture

Relative to the `QA[24]` incumbent (which sets the `L2/L3` threshold `< 2.659043e-09` under the built-in `tests/check.py` records) and standard Fourier continuation + Augmented Lagrangian coil optimization, our implementation contributes:
1. A vectorized analytical-gradient Biot-Savart + geometric-penalty solver (`optimize_coils.py`) with two-resolution (`256 / 32x64` + `512 / 64x128`) `L-BFGS-B` polish.
2. A $C^1$ Rockafellar-Wets Augmented Lagrangian continuation (`optimize_al.py`) with inward radial pull and a fast sampled checkpoint filter (`check_strict_512`) that gates candidate saves before final certification.

All metrics below are measured on the exact same `tests/check.py` fixture (`records_version = "996384a025e4"`, `solver_version = "coil-bs-trapezoid-1.0.0"`):

| Stage Artifact | `Q` | `length` (`total_length_upper` $\le 24.1$) | `curvature` (max $\le 5.25$) | `mean_squared_curvature` (max $\le 5.35$) | `coil_coil_distance` (`intercoil_lower` $\ge 0.095$) | `coil_surface_distance` (`coil_surface_lower` $\ge 0.200$) | `score` |
|---|---|---|---|---|---|---|---|
| `coils_ms_6.13e-8.json` | `6.130638e-08` | `21.096929` | `5.202408` | `5.300281` | `0.098611` | `0.253135` | `22.376753` |
| `coils_l1_3.13e-7.json` | `3.13590711e-07` | `21.622485` | `5.126615` | `4.936536` | `0.101795` | `0.245036` | `18.411385` |
| `coils_l1_1.74e-8.json` | `1.743631e-08` | `23.873830` | `5.170616` | `5.339118` | `0.095238` | `0.260600` | `25.431377` |
| `coils_l1_9.38e-9.json` | `9.384695e-09` | `24.059871` | `5.203364` | `5.313647` | `0.096289` | `0.264041` | `26.936363` |
| `submission/coils.json` | `9.340704e-09` | `24.063557` | `5.219441` | `5.318816` | `0.096132` | `0.263833` | `26.947778` |

## Method & Sampled Checkpoint Filter Note

1. **Stage 1a (`optimize_coils.py`)**: Vectorized analytical-gradient Biot-Savart and geometric penalty L-BFGS-B optimization with Fourier-order continuation (`ORDER = 5 -> 10 -> 16`, or `4 -> 8 -> 12 -> 16`) from the analytic circular start, followed by `256 / 32x64` and two-resolution (`256/32x64` + `512/64x128`) polish.
2. **Stage 1b (`optimize_l2.py`)**: Warm-started `K = 16` quadratic-penalty continuation from `checkpoints/coils_l1_1.74e-8.json`, producing `checkpoints/coils_l1_9.38e-9.json`.
3. **Stage 2 (`optimize_al.py`)**: Warm-started from `checkpoints/coils_l1_9.38e-9.json` using a $C^1$ Rockafellar-Wets Augmented Lagrangian outer loop (6 outer updates of Lagrange multipliers $\lambda_i$ and penalty weights $\rho_i$ on `128 / 16x32` with inward radial pull), followed by `256 / 32x64` polish to produce `submission/coils.json`.
4. **Role of the 512-point geometry screen vs. official checker**: Inside `optimize_coils.py` (`128` coil nodes $\times$ `512` surface nodes) and `optimize_al.py` (`check_strict_512`, evaluating inter-coil distance on 512 uniform nodes and coil-surface distance on 128 nodes), the 512-point geometry screen is used **strictly as a sampled checkpoint filter** during inner iterations to gate candidate saves. It does **not** certify feasibility; all reported conservative geometric bounds (`length`, `curvature`, `mean_squared_curvature`, `coil_coil_distance`, `coil_surface_distance`) are attributed exclusively to the official `tests/check.py` evaluator (`GEOM_N = 32768`, `POLYGON_N = 1024`).

## Dependencies & Reproducibility (Fresh Workspace)

### Pinned Environment

Verified on **Python 3.12.3** with **`requirements.txt`** (`tests/check.py` strictly requires `numpy==2.2.6`):

```text
numpy==2.2.6
scipy==1.18.1
```

### Non-Overwriting Command Sequence (Fresh Workspace)

In a fresh workspace containing this repository and `tests/` from `OpenPhysics-Bench/openphysics-bench` (`tasks/stellarator-coil-reconstruction/tests` at revision `b6ab8142b8027270e68e599361aab7b64d3cb048`):

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 1. Verify the submitted coils with the official checker
.venv/bin/python tests/check.py submission

# 2. Stage 1a: Analytic circular start -> saves early ORDER=5 checkpoint to checkpoints/stage1a_k5.json,
#    then advances through ORDER=10 -> 16 to checkpoints/stage1a_k16.json
TASK_TESTS_DIR=tests .venv/bin/python optimize_coils.py \
  --orders 5,10,16 \
  --early-checkpoint checkpoints/stage1a_k5.json \
  --output checkpoints/stage1a_k16.json

# 3. Stage 1b: L2 penalty polish (explicitly passing Stage 1a output as --input)
TASK_TESTS_DIR=tests .venv/bin/python optimize_l2.py \
  --input checkpoints/stage1a_k16.json \
  --output checkpoints/stage1b_l2.json

# 4. Stage 2: Augmented Lagrangian polish (explicitly passing Stage 1b output as --input)
TASK_TESTS_DIR=tests .venv/bin/python optimize_al.py \
  --input checkpoints/stage1b_l2.json \
  --output checkpoints/stage2_al.json

# 5. Verify the replayed output with the official checker
mkdir -p replay_check && cp checkpoints/stage2_al.json replay_check/coils.json
.venv/bin/python tests/check.py replay_check
```

## Sources & Tools

- OpenPhysics-Bench Problem 36 (`tasks/stellarator-coil-reconstruction/**` at revision `b6ab8142b8027270e68e599361aab7b64d3cb048`): https://huggingface.co/datasets/OpenPhysics-Bench/openphysics-bench
- `solution/` and `answer_keys/` were excluded from download and not read.
- Antigravity (`agy`) with Gemini 4 Hydrogen (Medium), Python 3.12.3, NumPy 2.2.6, SciPy 1.18.1.

Contributor: Demetrio Belenky | Independent researcher | radiatus-generis | solver
