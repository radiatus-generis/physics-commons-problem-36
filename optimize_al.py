#!/usr/bin/env python3
"""Augmented Lagrangian K=16 optimizer with inward radial pull for Problem 36."""
import argparse
import json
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

# Point targets inside check.py certified limits
TGT_LEN = 24.055
TGT_KAPPA = 5.190
TGT_MSC = 5.265
TGT_CC = 0.0967
TGT_CS = 0.2120
PULL_TARGET_CS = 0.2350


def al_term(g, lam, rho):
    """C^1 Rockafellar-Wets Augmented Lagrangian for inequality g <= 0."""
    eff = np.maximum(0.0, lam + rho * g)
    val = 0.5 / rho * float(np.sum(eff * eff - lam * lam))
    return val, eff


def eval_geom_al(cs, gbasis, dbasis_cc, dbasis_cs, sx_dist, state, w_pull=2e-9):
    c_act = cs[:, :, :33]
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

    al_val = 0.0
    grad_v = np.zeros_like(v)
    grad_a = np.zeros_like(a)
    grad_c = np.zeros_like(c_act)

    # 1. Total length <= TGT_LEN
    g_len = total_len - TGT_LEN
    v_len, eff_len = al_term(g_len, state["lam_len"], state["rho_len"])
    al_val += v_len
    if eff_len > 0.0:
        grad_v += (eff_len * dt / speed)[:, :, None] * v

    # 2. Speed & d4 soft safety bounds
    sp_lo = np.maximum(0.0, 0.12 - speed)
    sp_hi = np.maximum(0.0, speed - 3.90)
    if np.any(sp_lo > 0) or np.any(sp_hi > 0):
        w_sp = 1e-4
        al_val += w_sp * float(np.sum(sp_lo * sp_lo + sp_hi * sp_hi))
        grad_v += (2.0 * w_sp * (sp_hi - sp_lo) / speed)[:, :, None] * v

    # 3. Curvature <= TGT_KAPPA
    g_k = kappa - TGT_KAPPA
    v_k, eff_k = al_term(g_k, state["lam_k"], state["rho_k"])
    al_val += v_k
    if np.any(eff_k > 0):
        dk2 = 0.5 * eff_k / kappa
        dc_va = (2.0 * dk2 / (v2 ** 3))[:, :, None] * cross_va
        grad_v += np.cross(a, dc_va) - (6.0 * dk2 * kappa2 / v2)[:, :, None] * v
        grad_a += np.cross(dc_va, v)

    # 4. Mean-square curvature <= TGT_MSC
    g_msc = msc - TGT_MSC
    v_msc, eff_msc = al_term(g_msc, state["lam_msc"], state["rho_msc"])
    al_val += v_msc
    if np.any(eff_msc > 0):
        dm = eff_msc
        num_i = dt * np.sum(c_norm2 / (v2 ** 2.5), axis=1)
        dnum = (dm / lengths)[:, None] * dt
        dL_i = -dm * num_i / (lengths ** 2) * dt
        dc_va = (2.0 * dnum / (v2 ** 2.5))[:, :, None] * cross_va
        grad_v += (
            np.cross(a, dc_va)
            - (5.0 * dnum * c_norm2 / (v2 ** 3.5))[:, :, None] * v
            + (dL_i[:, None] / speed)[:, :, None] * v
        )
        grad_a += np.cross(dc_va, v)

    # 5. Fourth derivative bound
    k_vec = np.arange(1, 17, dtype=np.float64)
    k4 = k_vec ** 4
    s_norm = np.sqrt(np.sum(c_act[:, :, 1::2] ** 2, axis=1) + 1e-16)
    c_norm = np.sqrt(np.sum(c_act[:, :, 2::2] ** 2, axis=1) + 1e-16)
    d4 = np.sum((s_norm + c_norm) * k4[None, :], axis=1)
    d4_ex = np.maximum(0.0, d4 - 4500.0)
    if np.any(d4_ex > 0):
        w_d4 = 1e-8
        al_val += w_d4 * float(np.sum(d4_ex * d4_ex))
        dd4 = 2.0 * w_d4 * d4_ex[:, None] * k4[None, :]
        grad_c[:, :, 1::2] += (dd4 / s_norm)[:, None, :] * c_act[:, :, 1::2]
        grad_c[:, :, 2::2] += (dd4 / c_norm)[:, None, :] * c_act[:, :, 2::2]

    # 6. Coil-surface separation >= TGT_CS + tiny inward radial pull on min_cs > PULL_TARGET_CS
    r_cs = np.einsum("nk,cak->cna", dbasis_cs.B0, c_act)
    grad_rcs = np.zeros_like(r_cs)
    min_cs_vals = []
    for grp in range(4):
        diag = TRANSFORMS[grp]
        for ci in range(4):
            pts = r_cs[ci] * diag[None, :]
            delta = pts[:, None, :] - sx_dist[None, :, :]
            dist = np.sqrt(np.sum(delta * delta, axis=2) + 1e-16)
            idx_pair = grp * 4 + ci
            g_cs = TGT_CS - dist
            v_cs, eff_cs = al_term(g_cs, state["lam_cs"][idx_pair], state["rho_cs"])
            al_val += v_cs
            if np.any(eff_cs > 0):
                d_pts = np.sum((-eff_cs / dist)[:, :, None] * delta, axis=1)
                grad_rcs[ci] += d_pts * diag[None, :]

            # Tiny inward radial pull on the closest coil-surface point if > PULL_TARGET_CS
            flat_idx = int(np.argmin(dist))
            i_n, i_s = divmod(flat_idx, dist.shape[1])
            d_min = float(dist[i_n, i_s])
            min_cs_vals.append(d_min)
            if w_pull > 0.0 and d_min > PULL_TARGET_CS:
                ex = d_min - PULL_TARGET_CS
                al_val += w_pull * ex * ex
                grad_rcs[ci, i_n] += (2.0 * w_pull * ex / d_min) * delta[i_n, i_s] * diag

    # 7. Intercoil separation >= TGT_CC on dbasis_cc (256-pt)
    r_cc = np.einsum("nk,cak->cna", dbasis_cc.B0, c_act)
    grad_rcc = np.zeros_like(r_cc)
    pair_idx = 0
    max_g_cc = -1e9
    for grp in range(4):
        diag = TRANSFORMS[grp]
        for ci in range(4):
            for cj in range(ci + (grp == 0), 4):
                pts_i = r_cc[ci]
                pts_j = r_cc[cj] * diag[None, :]
                delta = pts_i[:, None, :] - pts_j[None, :, :]
                dist = np.sqrt(np.sum(delta * delta, axis=2) + 1e-16)
                g_cc = TGT_CC - dist
                max_g_cc = max(max_g_cc, float(np.max(g_cc)))
                v_cc, eff_cc = al_term(g_cc, state["lam_cc"][pair_idx], state["rho_cc"])
                al_val += v_cc
                if np.any(eff_cc > 0):
                    fac = (-eff_cc / dist)[:, :, None] * delta
                    grad_rcc[ci] += np.sum(fac, axis=1)
                    grad_rcc[cj] -= np.sum(fac, axis=0) * diag[None, :]
                pair_idx += 1

    grad_c += (
        np.einsum("nk,cna->cak", dbasis_cs.B0, grad_rcs)
        + np.einsum("nk,cna->cak", dbasis_cc.B0, grad_rcc)
        + np.einsum("nk,cna->cak", gbasis.B1, grad_v)
        + np.einsum("nk,cna->cak", gbasis.B2, grad_a)
    )
    info = (total_len, float(np.max(kappa)), float(np.max(msc)), TGT_CC - max_g_cc, min(min_cs_vals))
    return al_val, grad_c, (g_len, g_k, g_msc, max_g_cc), info


def update_al_multipliers(cs, gbasis, dbasis_cc, dbasis_cs, sx_dist, state):
    c_act = cs[:, :, :33]
    ng = gbasis.B0.shape[0]
    dt = 2.0 * np.pi / ng
    v = np.einsum("nk,cak->cna", gbasis.B1, c_act)
    a = np.einsum("nk,cak->cna", gbasis.B2, c_act)
    v2 = np.sum(v * v, axis=2) + 1e-16
    speed = np.sqrt(v2)
    lengths = dt * np.sum(speed, axis=1)
    total_len = float(np.sum(lengths))
    kappa2 = (np.sum(np.cross(v, a) ** 2, axis=2) + 1e-16) / (v2 ** 3)
    kappa = np.sqrt(kappa2)
    msc = dt * np.sum(kappa2 * speed, axis=1) / lengths

    g_len = total_len - TGT_LEN
    state["lam_len"] = max(0.0, state["lam_len"] + state["rho_len"] * g_len)
    if g_len > 1e-4:
        state["rho_len"] = min(state["rho_len"] * 2.5, 1e-2)

    g_k = kappa - TGT_KAPPA
    state["lam_k"] = np.maximum(0.0, state["lam_k"] + state["rho_k"] * g_k)
    if float(np.max(g_k)) > 1e-4:
        state["rho_k"] = min(state["rho_k"] * 2.5, 1e-1)

    g_msc = msc - TGT_MSC
    state["lam_msc"] = np.maximum(0.0, state["lam_msc"] + state["rho_msc"] * g_msc)
    if float(np.max(g_msc)) > 1e-4:
        state["rho_msc"] = min(state["rho_msc"] * 2.5, 1e-1)

    r_cs = np.einsum("nk,cak->cna", dbasis_cs.B0, c_act)
    max_g_cs = -1e9
    for grp in range(4):
        diag = TRANSFORMS[grp]
        for ci in range(4):
            pts = r_cs[ci] * diag[None, :]
            dist = np.linalg.norm(pts[:, None, :] - sx_dist[None, :, :], axis=2)
            g_cs = TGT_CS - dist
            max_g_cs = max(max_g_cs, float(np.max(g_cs)))
            idx_pair = grp * 4 + ci
            state["lam_cs"][idx_pair] = np.maximum(0.0, state["lam_cs"][idx_pair] + state["rho_cs"] * g_cs)
    if max_g_cs > 1e-4:
        state["rho_cs"] = min(state["rho_cs"] * 2.5, 1.0)

    r_cc = np.einsum("nk,cak->cna", dbasis_cc.B0, c_act)
    pair_idx = 0
    max_g_cc = -1e9
    for grp in range(4):
        diag = TRANSFORMS[grp]
        for ci in range(4):
            for cj in range(ci + (grp == 0), 4):
                dist = np.linalg.norm(r_cc[ci][:, None, :] - (r_cc[cj] * diag[None, :])[None, :, :], axis=2)
                g_cc = TGT_CC - dist
                max_g_cc = max(max_g_cc, float(np.max(g_cc)))
                state["lam_cc"][pair_idx] = np.maximum(0.0, state["lam_cc"][pair_idx] + state["rho_cc"] * g_cc)
                pair_idx += 1
    if max_g_cc > 1e-5:
        state["rho_cc"] = min(state["rho_cc"] * 2.5, 1.0)


def check_strict_512(cs, gbasis, dbasis_512, dbasis_cs, sx_dist):
    c_act = cs[:, :, :33]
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

    r_cs = np.einsum("nk,cak->cna", dbasis_cs.B0, c_act)
    min_cs = 999.0
    for grp in range(4):
        diag = TRANSFORMS[grp]
        for ci in range(4):
            d = np.linalg.norm((r_cs[ci] * diag[None, :])[:, None, :] - sx_dist[None, :, :], axis=2)
            min_cs = min(min_cs, float(np.min(d)))

    r_512 = np.einsum("nk,cak->cna", dbasis_512.B0, c_act)
    min_cc = 999.0
    for grp in range(4):
        diag = TRANSFORMS[grp]
        for ci in range(4):
            for cj in range(ci + (grp == 0), 4):
                d = np.linalg.norm(r_512[ci][:, None, :] - (r_512[cj] * diag[None, :])[None, :, :], axis=2)
                min_cc = min(min_cc, float(np.min(d)))

    ok = (
        total_len <= 24.065
        and max_k <= 5.21
        and max_msc <= 5.315
        and min_cc >= 0.0962
        and min_cs >= 0.202
    )
    return ok, (total_len, max_k, max_msc, min_cc, min_cs)


def run_al_inner(name, cs, currents, nq, sx, sn, sw, gbasis, dbasis_cc, dbasis_cs, dbasis_512, sx_dist, maxit, al_state, w_pull, t0, best_state, output_path, ckpt_path):
    basis = BasisCache(nq, 0.0, 16)
    bounds = [(-3.0, 3.0)] * (4 * 3 * 33) + [(0.5, 1.5)] * 3
    x0 = pack_params(cs, currents, 16)
    it_count = [0]

    def obj(x):
        c_, cur_ = unpack_params(x, 16)
        J, gc, gcur = eval_biot_savart_with_grad(c_, cur_, 16, basis, sx, sn, sw, nq, chunk=64)
        al_v, gp, _, info = eval_geom_al(c_, gbasis, dbasis_cc, dbasis_cs, sx_dist, al_state, w_pull=w_pull)
        it_count[0] += 1
        if it_count[0] % 50 == 0:
            print(
                f"  [{name}] eval={it_count[0]:3d} | J={J:.3e} | al={al_v:.3e} | "
                f"L={info[0]:.3f} k={info[1]:.3f} msc={info[2]:.3f} cc={info[3]:.4f} cs={info[4]:.3f} | t={time.monotonic()-t0:.1f}s",
                flush=True,
            )
        if J < best_state["J"] and info[0] <= 24.07 and info[1] <= 5.22 and info[2] <= 5.32 and info[3] >= 0.0960:
            ok, m = check_strict_512(c_, gbasis, dbasis_512, dbasis_cs, sx_dist)
            if ok:
                best_state["J"] = J
                np.savez(ckpt_path, cs=c_, currents=cur_, J=J)
                save_coils(c_, cur_, output_path)
        return J + al_v, np.concatenate([(gc + gp).ravel(), gcur])

    res = minimize(obj, x0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": maxit, "ftol": 1e-16, "gtol": 1e-12})
    cs_out, cur_out = unpack_params(res.x, 16)
    ok, m = check_strict_512(cs_out, gbasis, dbasis_512, dbasis_cs, sx_dist)
    print(
        f"Done {name} | best_J={best_state['J']:.3e} | ok512={ok} "
        f"L={m[0]:.3f} k={m[1]:.3f} msc={m[2]:.3f} cc={m[3]:.4f} cs={m[4]:.3f} | t={time.monotonic()-t0:.1f}s",
        flush=True,
    )
    return cs_out, cur_out


def main():
    parser = argparse.ArgumentParser(description="Stage 2 Augmented Lagrangian optimizer for Problem 36.")
    parser.add_argument("--input", default="checkpoints/coils_l1_9.38e-9.json", help="Warm-start checkpoint JSON.")
    parser.add_argument("--output", default="submission/coils.json", help="Output checkpoint JSON.")
    parser.add_argument("--checkpoint", default="checkpoints/best_al_checkpoint.npz", help="Intermediate NPZ checkpoint path.")
    args = parser.parse_args()

    t0 = time.monotonic()
    start_path = Path(args.input)
    output_path = Path(args.output)
    ckpt_path = Path(args.checkpoint)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    with open(start_path) as f:
        data = json.load(f)
    cs = np.array(data["coils"], dtype=np.float64)
    currents = np.array(data["currents"], dtype=np.float64)
    save_coils(cs, currents, str(output_path))
    print(f"Warm-started from {start_path} (shape={cs.shape})", flush=True)

    modes = chk.load_target()
    sx_fast, sn_fast, sw_fast = chk.surface(modes, 16, 32, 0.0)
    sx_dist, _, _ = chk.surface(modes, 16, 32, 0.5)
    sx_c, sn_c, sw_c = chk.surface(modes, 32, 64, 0.0)

    gb = BasisCache(512, 0.0, 16)
    db_cc = BasisCache(256, 0.0, 16)
    db_cs = BasisCache(128, 0.0, 16)
    db_512 = BasisCache(512, 0.0, 16)

    al_state = {
        "lam_len": 0.0, "rho_len": 1e-5,
        "lam_k": np.zeros((4, 512), dtype=np.float64), "rho_k": 1e-4,
        "lam_msc": np.zeros(4, dtype=np.float64), "rho_msc": 1e-4,
        "lam_cs": np.zeros((16, 128, len(sx_dist)), dtype=np.float64), "rho_cs": 1e-3,
        "lam_cc": np.zeros((36, 256, 256), dtype=np.float64), "rho_cc": 1e-3,
    }
    best_state = {"J": 1e9}

    for outer in range(1, 7):
        cs, currents = run_al_inner(
            f"AL-{outer}", cs, currents, 128, sx_fast, sn_fast, sw_fast,
            gb, db_cc, db_cs, db_512, sx_dist, 250, al_state, 2e-9, t0, best_state, str(output_path), str(ckpt_path),
        )
        update_al_multipliers(cs, gb, db_cc, db_cs, sx_dist, al_state)
        print(
            f"  [AL-{outer} update] rho_len={al_state['rho_len']:.1e} rho_k={al_state['rho_k']:.1e} "
            f"rho_msc={al_state['rho_msc']:.1e} rho_cc={al_state['rho_cc']:.1e}",
            flush=True,
        )

    # Polish best feasible candidate (or current cs if feasible) on 256 / 32x64
    if ckpt_path.exists():
        ck = np.load(ckpt_path)
        cs, currents = ck["cs"], ck["currents"]
        print(f"Loaded best feasible AL checkpoint J={float(ck['J']):.3e} for 256/32x64 polish", flush=True)

    best_state["J"] = 1e9
    cs, currents = run_al_inner(
        "Polish-256", cs, currents, 256, sx_c, sn_c, sw_c,
        gb, db_cc, db_cs, db_512, sx_dist, 50, al_state, 0.0, t0, best_state, str(output_path), str(ckpt_path),
    )
    print(f"Finished AL optimization in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
