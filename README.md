# Problem 36 (`stellarator-coil-reconstruction`): L1 Solution (`Q = 9.340704e-09`, Score `26.9478`)

**Result.** Four modular generating coils (`ORDER = 16`, 33 Fourier modes per axis) with Klein four-group stellarator symmetry achieving **L1** (`objective = 9.340704e-09`, `coarse.J = 9.248221e-09`, `fine.J = 9.248221e-09`, `score = 26.947778142634927`, `valid = true`, `level = "B"`).
**Claim: partial result.** Passes all geometric and vacuum-field requirements for **L1**; does not reach L2/L3 (`< 2.659e-9`).

## Checker Verdict (see `check_output.txt`)
- `valid`: `true`
- `level`: `"B"`
- `milestone`: `"L1"`
- `objective` (`Q`): `9.340704e-09` (`coarse.J`: `9.248221e-09`, `fine.J`: `9.248221e-09`)
- `score`: `26.947778142634927`
- `total_length_upper`: `24.063557` ($\le 24.1$)
- `curvature_upper` (max): `5.219441` ($\le 5.25$)
- `msc_upper` (max): `5.318816` ($\le 5.35$)
- `intercoil_lower`: `0.096132` ($\ge 0.095$)
- `coil_surface_lower`: `0.263833` ($\ge 0.200$)

## Contents
- `submission/coils.json` — coil Fourier coefficients and currents (sha256 `19678b05fcb6477263d7873967c4d31dd19b1f6b113bf986b13c07993855dd59`)
- `optimize_coils.py` — vectorized analytical-gradient Biot-Savart + Fourier continuation (`K=4 -> 8 -> 12 -> 16`)
- `optimize_al.py` — $C^1$ Augmented Lagrangian continuation + `256 / 32x64` polish
- `check_output.txt` — exact `tests/check.py` JSON output
- `log.md` — work log

## Method
1. **Analytical-gradient Biot-Savart & Fourier continuation (`optimize_coils.py`)**: Exact vectorized derivatives of the normalized normal-field objective $J = \sum w (B \cdot n)^2 / |B|^2$ and geometric bounds (length, curvature, mean-square curvature, inter-coil distance, coil-surface distance, fourth-derivative bound) with L-BFGS-B across `K = 4 -> 8 -> 12 -> 16`.
2. **Augmented Lagrangian continuation (`optimize_al.py`)**: Outer updates of Lagrange multipliers $\lambda_i$ and penalty weights $\rho_i$ on `128 / 16x32` with `512`-point certified-buffer gating, followed by `256 / 32x64` polish.

## Reproduce
`tests/check.py` comes from the gated OpenPhysics-Bench package and is not included here.

```bash
python3 check.py submission
python3 optimize_coils.py   # initial K=4->8->12->16 stage (requires numpy==2.2.6, scipy)
python3 optimize_al.py      # Augmented Lagrangian continuation + 256/32x64 polish
```

## Sources
- OpenPhysics-Bench Problem 36 package (`task.md`, `check.py`): https://huggingface.co/datasets/OpenPhysics-Bench/openphysics-bench
- `solution/` and `answer_keys/` were excluded from download and not read.

## Tools
Antigravity (`agy`) with Gemini 4 Hydrogen (Medium), Python 3 + NumPy 2.2.6 + SciPy.

Contributor: Demetrio Belenky | Independent researcher | | radiatus-generis | solver
