#!/usr/bin/env python3
"""Fast vectorized analytical-gradient Biot-Savart + geometric penalty optimizer for Problem 36."""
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

ORDER = 16
TRANSFORMS = np.array([
    [1.0, 1.0, 1.0],
    [-1.0, -1.0, 1.0],
    [1.0, -1.0, -1.0],
    [-1.0, 1.0, -1.0],
], dtype=np.float64)
SIGNS = np.array([1.0, 1.0, -1.0, -1.0], dtype=np.float64)


def pack_params(cs, currents, k_active):
    n_coeff = 1 + 2 * k_active
    return np.concatenate([cs[:, :, :n_coeff].ravel(), currents[1:].ravel()])


def unpack_params(x, k_active):
    n_coeff = 1 + 2 * k_active
    n_c = 4 * 3 * n_coeff
    cs = np.zeros((4, 3, 33), dtype=np.float64)
    cs[:, :, :n_coeff] = x[:n_c].reshape(4, 3, n_coeff)
    currents = np.ones(4, dtype=np.float64)
    currents[1:] = x[n_c:]
    return cs, currents


class BasisCache:
    def __init__(self, n, shift, k_active):
        t = (np.arange(n) + shift) * (2.0 * np.pi / n)
        k = np.arange(1, k_active + 1, dtype=np.float64)
        ang = t[:, None] * k[None, :]
        sin_kt = np.sin(ang)
        cos_kt = np.cos(ang)
        nc = 1 + 2 * k_active
        self.B0 = np.zeros((n, nc), dtype=np.float64)
        self.B0[:, 0] = 1.0
        self.B0[:, 1::2] = sin_kt
        self.B0[:, 2::2] = cos_kt

        self.B1 = np.zeros((n, nc), dtype=np.float64)
        self.B1[:, 1::2] = cos_kt * k[None, :]
        self.B1[:, 2::2] = -sin_kt * k[None, :]

        self.B2 = np.zeros((n, nc), dtype=np.float64)
        self.B2[:, 1::2] = -sin_kt * (k[None, :] ** 2)
        self.B2[:, 2::2] = -cos_kt * (k[None, :] ** 2)


def eval_biot_savart_with_grad(cs, currents, k_active, basis, surf_x, surf_n, surf_w, nq, chunk=64):
    nc = 1 + 2 * k_active
    c_act = cs[:, :, :nc]
    scale = 1e-2 * (2.0 * np.pi / nq)

    g_base = np.einsum("nk,cak->cna", basis.B0, c_act)
    v_base = np.einsum("nk,cak->cna", basis.B1, c_act)

    g_list, v_list = [], []
    for grp in range(4):
        diag = TRANSFORMS[grp]
        sgn = SIGNS[grp]
        g_list.append(g_base * diag[None, None, :])
        v_list.append(v_base * (diag[None, None, :] * currents[:, None, None] * sgn * scale))
    g_all = np.concatenate(g_list, axis=0).reshape(-1, 3)
    v_all = np.concatenate(v_list, axis=0).reshape(-1, 3)

    P = len(surf_x)
    w_sum = float(np.sum(surf_w))
    dB_all = np.empty((P, 3), dtype=np.float64)
    J_val = 0.0

    for lo in range(0, P, chunk):
        hi = min(P, lo + chunk)
        delta = surf_x[lo:hi, None, :] - g_all[None, :, :]
        r2 = np.sum(delta * delta, axis=2)
        inv_r3 = r2 ** -1.5
        B = np.sum(np.cross(v_all[None, :, :], delta) * inv_r3[:, :, None], axis=1)

        bn = np.sum(B * surf_n[lo:hi], axis=1)
        b2 = np.sum(B * B, axis=1)
        w = surf_w[lo:hi] / w_sum
        J_val += float(np.sum(w * (bn * bn) / b2))
        dB_all[lo:hi] = (w[:, None] / b2[:, None]) * (2.0 * bn[:, None] * surf_n[lo:hi] - (2.0 * bn * bn / b2)[:, None] * B)

    dg_all = np.zeros_like(g_all)
    dv_all = np.zeros_like(v_all)
    for lo in range(0, P, chunk):
        hi = min(P, lo + chunk)
        delta = surf_x[lo:hi, None, :] - g_all[None, :, :]
        r2 = np.sum(delta * delta, axis=2)
        inv_r3 = r2 ** -1.5
        inv_r5 = inv_r3 / r2
        dB = dB_all[lo:hi, None, :]

        dv_all += np.sum(np.cross(delta, dB) * inv_r3[:, :, None], axis=0)
        cross_vd = np.cross(v_all[None, :, :], delta)
        dot_term = np.sum(dB * cross_vd, axis=2)
        d_delta = inv_r3[:, :, None] * np.cross(dB, v_all[None, :, :]) - (3.0 * inv_r5 * dot_term)[:, :, None] * delta
        dg_all -= np.sum(d_delta, axis=0)

    dg_16 = dg_all.reshape(4, 4, nq, 3)
    dv_16 = dv_all.reshape(4, 4, nq, 3)

    grad_g_base = np.zeros_like(g_base)
    grad_v_base = np.zeros_like(v_base)
    grad_currents = np.zeros(4, dtype=np.float64)
    for grp in range(4):
        diag = TRANSFORMS[grp]
        sgn = SIGNS[grp]
        grad_g_base += dg_16[grp] * diag[None, None, :]
        grad_v_base += dv_16[grp] * (diag[None, None, :] * currents[:, None, None] * sgn * scale)
        grad_currents += np.sum(dv_16[grp] * (v_base * diag[None, None, :] * sgn * scale), axis=(1, 2))

    grad_c = np.einsum("nk,cna->cak", basis.B0, grad_g_base) + np.einsum("nk,cna->cak", basis.B1, grad_v_base)
    return J_val, grad_c, grad_currents[1:]


def eval_geom_penalties(cs, k_active, gbasis, dbasis, surf_x_dist, w_len=1e-2, w_curv=1e-3, w_msc=1e-3, w_cc=1e-1, w_cs=1e-1, w_d4=1e-6):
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

    pen = 0.0
    grad_v = np.zeros_like(v)
    grad_a = np.zeros_like(a)
    grad_c = np.zeros_like(c_act)

    if total_len > 24.02:
        ex = total_len - 24.02
        pen += w_len * ex * ex
        dL = 2.0 * w_len * ex * dt
        grad_v += (dL / speed)[:, :, None] * v

    sp_lo = np.maximum(0.0, 0.15 - speed)
    sp_hi = np.maximum(0.0, speed - 3.85)
    if np.any(sp_lo > 0) or np.any(sp_hi > 0):
        pen += w_curv * float(np.sum(sp_lo * sp_lo + sp_hi * sp_hi))
        d_sp = 2.0 * w_curv * (sp_hi - sp_lo)
        grad_v += (d_sp / speed)[:, :, None] * v

    k_ex = np.maximum(0.0, kappa - 5.10)
    if np.any(k_ex > 0):
        pen += w_curv * float(np.sum(k_ex * k_ex))
        dk2 = w_curv * k_ex / kappa
        dc_va = (2.0 * dk2 / (v2 ** 3))[:, :, None] * cross_va
        grad_v += np.cross(a, dc_va) - (6.0 * dk2 * kappa2 / v2)[:, :, None] * v
        grad_a += np.cross(dc_va, v)

    msc_ex = np.maximum(0.0, msc - 5.20)
    if np.any(msc_ex > 0):
        pen += w_msc * float(np.sum(msc_ex * msc_ex))
        dm = 2.0 * w_msc * msc_ex
        num_i = dt * np.sum(c_norm2 / (v2 ** 2.5), axis=1)
        dnum = (dm / lengths)[:, None] * dt
        dL_i = -dm * num_i / (lengths ** 2) * dt
        dc_va = (2.0 * dnum / (v2 ** 2.5))[:, :, None] * cross_va
        grad_v += np.cross(a, dc_va) - (5.0 * dnum * c_norm2 / (v2 ** 3.5))[:, :, None] * v + (dL_i[:, None] / speed)[:, :, None] * v
        grad_a += np.cross(dc_va, v)

    if k_active >= 1:
        k_vec = np.arange(1, k_active + 1, dtype=np.float64)
        k4 = k_vec ** 4
        s_norm = np.sqrt(np.sum(c_act[:, :, 1::2] ** 2, axis=1) + 1e-16)
        c_norm = np.sqrt(np.sum(c_act[:, :, 2::2] ** 2, axis=1) + 1e-16)
        d4 = np.sum((s_norm + c_norm) * k4[None, :], axis=1)
        d4_ex = np.maximum(0.0, d4 - 4200.0)
        if np.any(d4_ex > 0):
            pen += w_d4 * float(np.sum(d4_ex * d4_ex))
            dd4 = 2.0 * w_d4 * d4_ex[:, None] * k4[None, :]
            grad_c[:, :, 1::2] += (dd4 / s_norm)[:, None, :] * c_act[:, :, 1::2]
            grad_c[:, :, 2::2] += (dd4 / c_norm)[:, None, :] * c_act[:, :, 2::2]

    # Sampled checkpoint filter only (128 coil nodes x 512 surface nodes) used during inner
    # iterations; conservative geometric bounds (length, curvature, mean_squared_curvature,
    # coil_coil_distance, coil_surface_distance) are certified exclusively by tests/check.py.
    r_d = np.einsum("nk,cak->cna", dbasis.B0, c_act)
    grad_rd = np.zeros_like(r_d)

    for grp in range(4):
        diag = TRANSFORMS[grp]
        for ci in range(4):
            pts = r_d[ci] * diag[None, :]
            delta = pts[:, None, :] - surf_x_dist[None, :, :]
            dist = np.sqrt(np.sum(delta * delta, axis=2) + 1e-16)
            viol = np.maximum(0.0, 0.215 - dist)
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
                viol = np.maximum(0.0, 0.105 - dist)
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
    return pen, grad_c


def save_coils(cs, currents, path):
    obj = {
        "schema": 1,
        "currents": [float(c) for c in currents],
        "coils": [[[float(v) for v in axis] for axis in coil] for coil in cs],
    }
    Path(path).write_text(json.dumps(obj) + "\n")


def run_stage(name, cs, currents, k_act, grids, gbasis, dbasis, sx_dist, maxit, pen_scale, t0, best_state):
    """grids: list of (nq, shift, sx, sn, sw, chunk)."""
    bases = [BasisCache(nq, sh, k_act) for (nq, sh, _, _, _, _) in grids]
    nc = 1 + 2 * k_act
    bounds = [(-3.0, 3.0)] * (4 * 3 * nc) + [(0.5, 1.5)] * 3
    x0 = pack_params(cs, currents, k_act)
    weights = (1e-2 * pen_scale, 1e-3 * pen_scale, 1e-3 * pen_scale, 1e-1 * pen_scale, 1e-1 * pen_scale, 1e-6 * pen_scale)
    it_count = [0]

    def obj(x):
        c_, cur_ = unpack_params(x, k_act)
        if len(grids) == 1:
            nq, _, sx, sn, sw, ch = grids[0]
            J, gc, gcur = eval_biot_savart_with_grad(c_, cur_, k_act, bases[0], sx, sn, sw, nq, chunk=ch)
        else:
            # Smooth max(J_coarse, J_fine) via log-sum-exp / softplus or 0.5*(J_c + J_f) + max
            J_list, gc_list, gcur_list = [], [], []
            for b_, (nq, _, sx, sn, sw, ch) in zip(bases, grids):
                Ji, gci, gcuri = eval_biot_savart_with_grad(c_, cur_, k_act, b_, sx, sn, sw, nq, chunk=ch)
                J_list.append(Ji); gc_list.append(gci); gcur_list.append(gcuri)
            # 0.5*(Jc + Jf) + 0.5*sqrt((Jc-Jf)^2 + eps)
            Jc, Jf = J_list[0], J_list[1]
            diff = Jc - Jf
            eps = 1e-24
            rad = math.sqrt(diff * diff + eps)
            J = 0.5 * (Jc + Jf + rad)
            wc = 0.5 * (1.0 + diff / rad)
            wf = 0.5 * (1.0 - diff / rad)
            gc = wc * gc_list[0] + wf * gc_list[1]
            gcur = wc * gcur_list[0] + wf * gcur_list[1]

        p, gp = eval_geom_penalties(c_, k_act, gbasis, dbasis, sx_dist, *weights)
        it_count[0] += 1
        if it_count[0] % 25 == 0:
            print(f"  [{name}] eval={it_count[0]:3d} | J={J:.3e} | pen={p:.3e} | t={time.monotonic()-t0:.1f}s", flush=True)
        if p < 1e-8 and J < best_state["J"]:
            best_state["J"] = J
            np.savez("checkpoints/best_checkpoint.npz", cs=c_, currents=cur_, J=J, pen=p)
            save_coils(c_, cur_, "checkpoints/coils_stage1.json")
        return J + p, np.concatenate([(gc + gp).ravel(), gcur])

    res = minimize(obj, x0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": maxit, "ftol": 1e-16, "gtol": 1e-12})
    cs, currents = unpack_params(res.x, k_act)
    print(f"Done {name} | best_J={best_state['J']:.3e} | t={time.monotonic()-t0:.1f}s", flush=True)
    return cs, currents


def main():
    parser = argparse.ArgumentParser(description="Stage 1a Fourier-continuation coil optimizer")
    parser.add_argument("--init", type=str, default=None, help="Optional initial coils.json (default: analytic circular start)")
    parser.add_argument("--output", type=str, default="checkpoints/coils_stage1.json", help="Output coils.json path")
    parser.add_argument("--early-checkpoint", type=str, default="checkpoints/stage1a_k5.json", help="Distinct path for early-order checkpoint")
    parser.add_argument("--orders", type=str, default="4,8,12,16", help="Comma-separated Fourier continuation orders")
    args = parser.parse_args()

    t0 = time.monotonic()
    Path("checkpoints").mkdir(parents=True, exist_ok=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.early_checkpoint).parent.mkdir(parents=True, exist_ok=True)
    modes = chk.load_target()
    if args.init:
        with open(args.init) as f:
            data = json.load(f)
        cs = np.zeros((4, 3, 33))
        for i, c in enumerate(data["coils"]):
            arr = np.array(c["coefficients"], dtype=np.float64)
            cs[i, :, :arr.shape[1]] = arr
        currents = np.array(data["currents"], dtype=np.float64)
    else:
        cs = np.zeros((4, 3, 33))
        for i in range(4):
            phi = (i + 0.5) * math.pi / 8
            c, s = math.cos(phi), math.sin(phi)
            cs[i, 0, 0], cs[i, 1, 0] = c, s
            cs[i, 0, 2], cs[i, 1, 2], cs[i, 2, 1] = 0.7 * c, 0.7 * s, 0.7
        currents = np.ones(4, dtype=np.float64)

    sx_fast, sn_fast, sw_fast = chk.surface(modes, 16, 32, 0.0)
    sx_dist, _, _ = chk.surface(modes, 16, 32, 0.5)
    sx_c, sn_c, sw_c = chk.surface(modes, 32, 64, 0.0)
    sx_f, sn_f, sw_f = chk.surface(modes, 64, 128, 0.5)

    best_state = {"J": 1e9}
    orders = [int(x.strip()) for x in args.orders.split(",") if x.strip()]
    early_orders = [k for k in orders if k < 16]

    for idx, k_act in enumerate(early_orders):
        gb = BasisCache(256, 0.0, k_act)
        db = BasisCache(128, 0.0, k_act)
        cs, currents = run_stage(
            f"K={k_act}", cs, currents, k_act,
            [(128, 0.0, sx_fast, sn_fast, sw_fast, 64)],
            gb, db, sx_dist, 150, 1.0, t0, best_state,
        )
        if idx == 0:
            save_coils(cs, currents, args.early_checkpoint)

    # K=16 on exact coarse grid (256, 32x64)
    gb16 = BasisCache(512, 0.0, 16)
    db16 = BasisCache(128, 0.0, 16)
    cs, currents = run_stage(
        "K=16-coarse", cs, currents, 16,
        [(256, 0.0, sx_c, sn_c, sw_c, 64)],
        gb16, db16, sx_dist, 200, 1.0, t0, best_state,
    )

    # Two-resolution polish: coarse + fine (60 iters)
    best_state["J"] = 1e9  # reset for two-res tracking
    cs, currents = run_stage(
        "K=16-two-res", cs, currents, 16,
        [(256, 0.0, sx_c, sn_c, sw_c, 64), (512, 0.5, sx_f, sn_f, sw_f, 32)],
        gb16, db16, sx_dist, 60, 2.0, t0, best_state,
    )
    save_coils(cs, currents, args.output)
    print(f"Finished optimization in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
