# Problem 36 (`stellarator-coil-reconstruction`): L1 Solution (`Q = 9.340704e-09`, Score `26.9478`)

**Result.** Four modular generating coils (`ORDER = 16`, 33 Fourier modes per axis) with Klein four-group stellarator symmetry achieving **L1** (`objective = 9.340704e-09`, `coarse.J = 9.248221e-09`, `fine.J = 9.248221e-09`, `score = 26.947778142634927`, `valid = true`, `level = "B"`).

**Claim: partial result.** Passes all geometric and vacuum-field requirements for **L1**; does not reach L2/L3 (`< 2.659043e-09`).

## Official Checker Verdict (`tests/check.py`, see `check_output.txt`)

All conservative geometry bounds and vacuum-field metrics are certified by the official checker (`tests/check.py`, `solver_version = "coil-bs-trapezoid-1.0.0"`, `records_version = "996384a025e4"`, `GEOM_N = 32768`, `POLYGON_N = 1024`):

- `valid`: `true`
- `level`: `"B"`
- `milestone`: `"L1"`
- `objective` (`Q`): `9.340704e-09` (`coarse.J = 9.248221409558865e-09`, `fine.J = 9.248221449824654e-09`)
- `score`: `26.947778142634927`
- `total_length_upper`: `24.063557` ($\le 24.1$)
- `curvature_upper` (max over 4 coils): `5.219441` ($\le 5.25$)
- `msc_upper` (max over 4 coils): `5.318816` ($\le 5.35$)
- `intercoil_lower`: `0.096132` ($\ge 0.095$)
- `coil_surface_lower`: `0.263833` ($\ge 0.200$)

## Repository Contents

- `submission/coils.json` — final submitted coil Fourier coefficients and currents (`Q = 9.340704e-09`, `score = 26.947778`)
- `checkpoints/coils_l1_3.13e-7.json` — Stage 1a Fourier-continuation checkpoint
- `checkpoints/coils_l1_1.74e-8.json` — Stage 1a two-resolution polish checkpoint (`Q = 1.743631e-08`, warm-start input to `optimize_l2.py`)
- `checkpoints/coils_l1_9.38e-9.json` — Stage 1b continuation checkpoint (`Q = 9.384695e-09`, warm-start input to `optimize_al.py`)
- `optimize_coils.py` — Stage 1a vectorized analytical-gradient Biot-Savart + Fourier continuation (`K = 4 -> 8 -> 12 -> 16`) from circular start
- `optimize_l2.py` — Stage 1b quadratic-penalty continuation (`checkpoints/coils_l1_1.74e-8.json` $\to$ `checkpoints/coils_l1_9.38e-9.json`)
- `optimize_al.py` — Stage 2 $C^1$ Rockafellar-Wets Augmented Lagrangian continuation + `256 / 32x64` polish (`checkpoints/coils_l1_9.38e-9.json` $\to$ `submission/coils.json`)
- `requirements.txt` — pinned Python dependencies (`numpy==2.2.6`, `scipy==1.18.1`)
- `check_output.txt` — exact `tests/check.py` JSON output
- `log.md` — work log

## Run Sequence, Checkpoints, and Provenance

### Task Package & Input Provenance

- **Task package**: `OpenPhysics-Bench/openphysics-bench` (`tasks/stellarator-coil-reconstruction/**`, excluding `solution/` and `answer_keys/`)
- **Task package revision (HuggingFace commit SHA)**: `b6ab8142b8027270e68e599361aab7b64d3cb048`
- **Target plasma surface**: `tests/files/target.json` (SHA-256 `9ba8eee32303143ae025115d801ac168de41978572b5010c62fa1f743fd1af71`, matching `TARGET_HASH` in `tests/check.py`)
- **Initial circular coils**: Constructed analytically in `optimize_coils.py` (lines 299–305; major radius 1, minor radius 0.7, 4 coils uniformly spaced in $\phi = (i + 0.5)\pi/8$ with unit currents), with no external coil inputs.

### Run Sequence & Checkpoint Hashes

| Stage | Script | Input | Output | Timestamp (UTC) | Output SHA-256 |
|---|---|---|---|---|---|
| Stage 1a | `optimize_coils.py` | Analytic circular start | `checkpoints/coils_l1_3.13e-7.json` | `2026-12-03 02:14:53` | `dacabfc28c4ace950e1a85ef971822270646e18a35e9c9e1355986c09a1da955` |
| Stage 1a (polish) | `optimize_coils.py` | `K=16` two-res continuation | `checkpoints/coils_l1_1.74e-8.json` | `2026-12-03 02:28:33` | `592aa8eb0b9b4f1a47e1eb2fed21ef4bbb66db4410da6a0070b5b690ef6982c2` |
| Stage 1b | `optimize_l2.py` | `checkpoints/coils_l1_1.74e-8.json` | `checkpoints/coils_l1_9.38e-9.json` | `2026-12-03 04:48:28` | `490d28f41681075f62b69fbbe8883261d2d9174ed21437c5ebcab5d8ce4b48c1` |
| Stage 2 (AL + polish) | `optimize_al.py` | `checkpoints/coils_l1_9.38e-9.json` | `submission/coils.json` | `2026-12-03 05:51:36` | `19678b05fcb6477263d7873967c4d31dd19b1f6b113bf986b13c07993855dd59` |

## Method & Geometry Filtering Note

1. **Stage 1a (`optimize_coils.py`)**: Vectorized analytical-gradient Biot-Savart and geometric penalty L-BFGS-B optimization with Fourier-order continuation (`K = 4 -> 8 -> 12 -> 16`) on `128 / 16x32`, followed by `256 / 32x64` and two-resolution (`256/32x64` + `512/64x128`) polish.
2. **Stage 1b (`optimize_l2.py`)**: Warm-started `K = 16` quadratic-penalty continuation from `checkpoints/coils_l1_1.74e-8.json`, producing `checkpoints/coils_l1_9.38e-9.json`.
3. **Stage 2 (`optimize_al.py`)**: Warm-started from `checkpoints/coils_l1_9.38e-9.json` using a $C^1$ Rockafellar-Wets Augmented Lagrangian outer loop (6 outer updates of Lagrange multipliers $\lambda_i$ and penalty weights $\rho_i$ on `128 / 16x32` with inward radial pull), followed by `256 / 32x64` polish to produce `submission/coils.json`.
4. **Role of the 512-point intercoil check vs. official checker**: Inside `optimize_al.py`, `check_strict_512` (evaluating inter-coil distance on 512 uniform nodes and coil-surface distance on 128 nodes) is used **strictly as a fast sampled checkpoint filter** during optimization to gate candidate saves. It does **not** certify feasibility; all conservative geometry bounds (`total_length_upper`, `curvature_upper`, `msc_upper`, `intercoil_lower`, `coil_surface_lower`, `fourth_derivative_bound`, `speed_lower`) are computed and certified exclusively by the official checker (`tests/check.py`, using `GEOM_N = 32768`, `POLYGON_N = 1024`, and Taylor remainder bounds).

## Dependencies & Reproducibility (Fresh Workspace)

### Pinned Environment

Verified on **Python 3.12.3** with **`requirements.txt`** (`tests/check.py` strictly requires `numpy==2.2.6`):

```text
numpy==2.2.6
scipy==1.18.1
```

### Commands (Workspace-Relative Paths)

In a fresh workspace containing this repository and `tests/` from `OpenPhysics-Bench/openphysics-bench` (`tasks/stellarator-coil-reconstruction/tests` at revision `b6ab8142b8027270e68e599361aab7b64d3cb048`):

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 1. Verify the submitted coils with the official checker
.venv/bin/python tests/check.py submission

# 2. Replay Stage 2 (Augmented Lagrangian) from the Stage 1b checkpoint
TASK_TESTS_DIR=tests .venv/bin/python optimize_al.py \
  --input checkpoints/coils_l1_9.38e-9.json \
  --output checkpoints/coils_al_replay.json

# 3. Verify the replayed output with the official checker
mkdir -p replay_check && cp checkpoints/coils_al_replay.json replay_check/coils.json
.venv/bin/python tests/check.py replay_check
```

Optional Stage 1a / Stage 1b replay from circular start:

```bash
# Stage 1a: circular start -> checkpoints/coils_stage1.json
TASK_TESTS_DIR=tests .venv/bin/python optimize_coils.py

# Stage 1b: warm-start continuation
TASK_TESTS_DIR=tests .venv/bin/python optimize_l2.py \
  --input checkpoints/coils_l1_1.74e-8.json \
  --output checkpoints/coils_l2_replay.json
```

## Sources & Tools

- OpenPhysics-Bench Problem 36 (`tasks/stellarator-coil-reconstruction/**` at revision `b6ab8142b8027270e68e599361aab7b64d3cb048`): https://huggingface.co/datasets/OpenPhysics-Bench/openphysics-bench
- `solution/` and `answer_keys/` were excluded from download and not read.
- Antigravity (`agy`) with Gemini 4 Hydrogen (Medium), Python 3.12.3, NumPy 2.2.6, SciPy 1.18.1.

Contributor: Demetrio Belenky | Independent researcher | radiatus-generis | solver
