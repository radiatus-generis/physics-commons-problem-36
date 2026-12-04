#!/usr/bin/env python3
"""Warm-started K=16 continuation from best_checkpoint.npz toward L2/L3 (< 2.659e-9)."""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

for _cand in (
    os.environ.get("TASK_TESTS_DIR"),
    str(Path(__file__).resolve().parent / "tests"),
    str(Path.cwd() / "tests"),
    str(Path(__file__).resolve().parent.parent / "opb" / "tasks" / "stellarator-coil-reconstruction" / "tests"),
):
    if _cand and Path(_cand, "check.py").exists():
        sys.path.insert(0, _cand)
        break
import check as chk
from optimize_coils import BasisCache, eval_biot_savart_with_grad, pack_params, save_coils, unpack_params

TRANSFORMS = np.array([
    [1.0, 1.0, 1.0],
    [-1.0, -1.0, 1.0],
    [1.0, -1.0, -1.0],
    [-1.0, 1.0, -1.0],
], dtype=np.float64)


def eval_geom_tight(cs, k_active, gbasis, dbasis, surf_x_dist, pen_scale=1e-3):
    nc = 1 + 2 * k_active
    c_act = cs[:, :, :nc]
    ng = gbasis.B0.shape[0]
    dt = 2.0 * np.pi / ng

    v = np.einsum("nk,cak->cna", gbasis.B1, c_act)
    a = np.einsum("nk,cak->cna", gbasis.B2, c_act)

    v2 = np.sum(v * v, axis=2) + 1e-16
    speed = np.sqrt(v2)
    lengths = dt * np.sum(speed, axis=1)
    total_len = float(np.sum(lengths))

    cross_va = np.cross(v, a)
    c_norm2 = np.sum(cross_va * cross_va, axis=2) + 1e-16
    kappa2 = c_norm2 / (v2 ** 3)
    kappa = np.sqrt(kappa2)
    msc = dt * np.sum(kappa2 * speed, axis=1) / lengths

    w_len = 1e-2 * pen_scale
    w_curv = 1e-1 * pen_scale
    w_msc = 1e-1 * pen_scale
    w_cc = 1.0 * pen_scale
    w_cs = 1e-1 * pen_scale
    w_d4 = 1e-6 * pen_scale

    pen = 0.0
    grad_v = np.zeros_like(v)
    grad_a = np.zeros_like(a)
    grad_c = np.zeros_like(c_act)

    if total_len > 24.05:
        ex = total_len - 24.05
        pen += w_len * ex * ex
        grad_v += (2.0 * w_len * ex * dt / speed)[:, :, None] * v

    sp_lo = np.maximum(0.0, 0.12 - speed)
    sp_hi = np.maximum(0.0, speed - 3.90)
    if np.any(sp_lo > 0) or np.any(sp_hi > 0):
        pen += w_curv * float(np.sum(sp_lo * sp_lo + sp_hi * sp_hi))
        grad_v += (2.0 * w_curv * (sp_hi - sp_lo) / speed)[:, :, None] * v

    k_ex = np.maximum(0.0, kappa - 5.18)
    if np.any(k_ex > 0):
        pen += w_curv * float(np.sum(k_ex * k_ex))
        dk2 = w_curv * k_ex / kappa
        dc_va = (2.0 * dk2 / (v2 ** 3))[:, :, None] * cross_va
        grad_v += np.cross(a, dc_va) - (6.0 * dk2 * kappa2 / v2)[:, :, None] * v
        grad_a += np.cross(dc_va, v)

    msc_ex = np.maximum(0.0, msc - 5.26)
    if np.any(msc_ex > 0):
        pen += w_msc * float(np.sum(msc_ex * msc_ex))
        dm = 2.0 * w_msc * msc_ex
        num_i = dt * np.sum(c_norm2 / (v2 ** 2.5), axis=1)
        dnum = (dm / lengths)[:, None] * dt
        dL_i = -dm * num_i / (lengths ** 2) * dt
        dc_va = (2.0 * dnum / (v2 ** 2.5))[:, :, None] * cross_va
        grad_v += np.cross(a, dc_va) - (5.0 * dnum * c_norm2 / (v2 ** 3.5))[:, :, None] * v + (dL_i[:, None] / speed)[:, :, None] * v
        grad_a += np.cross(dc_va, v)

    k_vec = np.arange(1, k_active + 1, dtype=np.float64)
    k4 = k_vec ** 4
    s_norm = np.sqrt(np.sum(c_act[:, :, 1::2] ** 2, axis=1) + 1e-16)
    c_norm = np.sqrt(np.sum(c_act[:, :, 2::2] ** 2, axis=1) + 1e-16)
    d4 = np.sum((s_norm + c_norm) * k4[None, :], axis=1)
    d4_ex = np.maximum(0.0, d4 - 4500.0)
    if np.any(d4_ex > 0):
        pen += w_d4 * float(np.sum(d4_ex * d4_ex))
        dd4 = 2.0 * w_d4 * d4_ex[:, None] * k4[None, :]
        grad_c[:, :, 1::2] += (dd4 / s_norm)[:, None, :] * c_act[:, :, 1::2]
        grad_c[:, :, 2::2] += (dd4 / c_norm)[:, None, :] * c_act[:, :, 2::2]

    r_d = np.einsum("nk,cak->cna", dbasis.B0, c_act)
    grad_rd = np.zeros_like(r_d)

    for grp in range(4):
        diag = TRANSFORMS[grp]
        for ci in range(4):
            pts = r_d[ci] * diag[None, :]
            delta = pts[:, None, :] - surf_x_dist[None, :, :]
            dist = np.sqrt(np.sum(delta * delta, axis=2) + 1e-16)
            viol = np.maximum(0.0, 0.212 - dist)
            if np.any(viol > 0):
                pen += w_cs * float(np.sum(viol * viol))
                d_pts = np.sum((-2.0 * w_cs * viol / dist)[:, :, None] * delta, axis=1)
                grad_rd[ci] += d_pts * diag[None, :]

    for grp in range(4):
        diag = TRANSFORMS[grp]
        for ci in range(4):
            for cj in range(ci + (grp == 0), 4):
                pts_i = r_d[ci]
                pts_j = r_d[cj] * diag[None, :]
                delta = pts_i[:, None, :] - pts_j[None, :, :]
                dist = np.sqrt(np.sum(delta * delta, axis=2) + 1e-16)
                viol = np.maximum(0.0, 0.0965 - dist)
                if np.any(viol > 0):
                    pen += w_cc * float(np.sum(viol * viol))
                    fac = (-2.0 * w_cc * viol / dist)[:, :, None] * delta
                    grad_rd[ci] += np.sum(fac, axis=1)
                    grad_rd[cj] -= np.sum(fac, axis=0) * diag[None, :]

    grad_c += (
        np.einsum("nk,cna->cak", dbasis.B0, grad_rd)
        + np.einsum("nk,cna->cak", gbasis.B1, grad_v)
        + np.einsum("nk,cna->cak", gbasis.B2, grad_a)
    )
    metrics = (total_len, float(np.max(kappa)), float(np.max(msc)))
    return pen, grad_c, metrics


def check_strict_margins(cs, k_active, gbasis, dbasis, sx_dist):
    nc = 1 + 2 * k_active
    c_act = cs[:, :, :nc]
    ng = gbasis.B0.shape[0]
    dt = 2.0 * np.pi / ng
    v = np.einsum("nk,cak->cna", gbasis.B1, c_act)
    a = np.einsum("nk,cak->cna", gbasis.B2, c_act)
    v2 = np.sum(v * v, axis=2) + 1e-16
    speed = np.sqrt(v2)
    lengths = dt * np.sum(speed, axis=1)
    total_len = float(np.sum(lengths))
    kappa2 = (np.sum(np.cross(v, a) ** 2, axis=2) + 1e-16) / (v2 ** 3)
    max_k = float(np.max(np.sqrt(kappa2)))
    max_msc = float(np.max(dt * np.sum(kappa2 * speed, axis=1) / lengths))
    rd = np.einsum("nk,cak->cna", dbasis.B0, c_act)
    min_cs = 999.0
    for grp in range(4):
        diag = TRANSFORMS[grp]
        for ci in range(4):
            d = np.linalg.norm((rd[ci] * diag[None, :])[:, None, :] - sx_dist[None, :, :], axis=2)
            min_cs = min(min_cs, float(np.min(d)))
    min_cc = 999.0
    for grp in range(4):
        diag = TRANSFORMS[grp]
        for ci in range(4):
            for cj in range(ci + (grp == 0), 4):
                d = np.linalg.norm(rd[ci][:, None, :] - (rd[cj] * diag[None, :])[None, :, :], axis=2)
                min_cc = min(min_cc, float(np.min(d)))
    ok = (total_len <= 24.055 and max_k <= 5.20 and max_msc <= 5.28 and min_cc >= 0.0958 and min_cs >= 0.2008)
    return ok, (total_len, max_k, max_msc, min_cc, min_cs)


def run_stage(name, cs, currents, nq, sx, sn, sw, chunk, gbasis, dbasis, sx_dist, maxit, pen_scale, t0, best_state, output_path):
    basis = BasisCache(nq, 0.0, 16)
    bounds = [(-3.0, 3.0)] * (4 * 3 * 33) + [(0.5, 1.5)] * 3
    x0 = pack_params(cs, currents, 16)
    it_count = [0]

    def obj(x):
        c_, cur_ = unpack_params(x, 16)
        J, gc, gcur = eval_biot_savart_with_grad(c_, cur_, 16, basis, sx, sn, sw, nq, chunk=chunk)
        p, gp, _ = eval_geom_tight(c_, 16, gbasis, dbasis, sx_dist, pen_scale=pen_scale)
        it_count[0] += 1
        if it_count[0] % 25 == 0:
            print(f"  [{name}] eval={it_count[0]:3d} | J={J:.3e} | pen={p:.3e} | t={time.monotonic()-t0:.1f}s", flush=True)
        if p < 1e-6 and J < best_state["J"]:
            ok, m = check_strict_margins(c_, 16, gbasis, dbasis, sx_dist)
            if ok:
                best_state["J"] = J
                np.savez(Path(output_path).with_suffix(".npz"), cs=c_, currents=cur_, J=J, pen=p)
                save_coils(c_, cur_, output_path)
        return J + p, np.concatenate([(gc + gp).ravel(), gcur])

    res = minimize(obj, x0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": maxit, "ftol": 1e-16, "gtol": 1e-12})
    cs, currents = unpack_params(res.x, 16)
    ok, m = check_strict_margins(cs, 16, gbasis, dbasis, sx_dist)
    print(f"Done {name} | best_J={best_state['J']:.3e} | ok={ok} L={m[0]:.3f} k={m[1]:.3f} msc={m[2]:.3f} cc={m[3]:.4f} cs={m[4]:.3f} | t={time.monotonic()-t0:.1f}s", flush=True)
    return cs, currents


def main():
    parser = argparse.ArgumentParser(description="Stage 1b continuation optimizer for Problem 36.")
    parser.add_argument("--input", default="checkpoints/coils_l1_1.74e-8.json", help="Warm-start checkpoint JSON or NPZ.")
    parser.add_argument("--output", default="checkpoints/coils_l1_9.38e-9.json", help="Output checkpoint JSON.")
    args = parser.parse_args()

    t0 = time.monotonic()
    in_path = Path(args.input)
    if in_path.suffix == ".npz":
        ckpt = np.load(in_path)
        cs = ckpt["cs"]
        currents = ckpt["currents"]
    else:
        with open(in_path) as f:
            data = json.load(f)
        cs = np.array(data["coils"], dtype=np.float64)
        currents = np.array(data["currents"], dtype=np.float64)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    print(f"Loaded warm start from {in_path} (shape={cs.shape})", flush=True)

    modes = chk.load_target()
    sx_fast, sn_fast, sw_fast = chk.surface(modes, 16, 32, 0.0)
    sx_dist, _, _ = chk.surface(modes, 16, 32, 0.5)
    sx_c, sn_c, sw_c = chk.surface(modes, 32, 64, 0.0)

    gb = BasisCache(512, 0.0, 16)
    db = BasisCache(512, 0.0, 16)
    best_state = {"J": 1e9}

    # Stage A: fast 128/16x32, pen_scale=1e-4, 150 iters
    cs, currents = run_stage("StageA-1e-4", cs, currents, 128, sx_fast, sn_fast, sw_fast, 64, gb, db, sx_dist, 150, 1e-4, t0, best_state, args.output)
    # Stage B: coarse 256/32x64, pen_scale=1e-3, 30 iters
    best_state["J"] = 1e9
    cs, currents = run_stage("StageB-256", cs, currents, 256, sx_c, sn_c, sw_c, 64, gb, db, sx_dist, 30, 1e-3, t0, best_state, args.output)

    print(f"Finished L2/L3 push in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
