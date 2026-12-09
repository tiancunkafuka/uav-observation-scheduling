# -*- coding: utf-8 -*-
"""
sci_threshold_sweep.py — Theorem 1 条件边界实验（评审二轮 P3）。

两个部分：
A) 基准实例：v/ω ∈ [0.8, 1.25]×r_min 扫描，比较 {v0}∪边界弧 vs
   全场 0.05 m 网格（含内部点）。基准几何中 T2/T3 位于楼顶、可观测区
   为环带，且 v0 指向时间压过一切内部点（行驶时间已超 v0 指向），
   内部点永不取胜——条件失效但结论仍成立（充分非必要条件）。
B) 合成开场地案例：无建筑物、车辆在预警正下方远处的无遮挡场地
   （R=80 m，H=35 m），纯仰角物理。解析+数值扫描 v/ω 跨越
   r_min=(H-2)/tan80°，定位内部点首次取胜的临界值——定理条件的
   "真实余量"（沿 v0-预警连线的解析 f(t)=t/v+arctan((H-2)/(R-t))/ω，
   二维细网格交叉验证）。
输出 results/sci_threshold_sweep.csv + figs/fig_sci_threshold_sweep.png。
"""
import os
import time

import numpy as np
import pandas as pd

import common as cm
from sci_boundary_arc import boundary_points
from sci_cont_sched import DistCache

HERE = os.path.dirname(os.path.abspath(__file__))
RESDIR = os.path.join(HERE, "..", "results")
FIGDIR = os.path.join(HERE, "..", "figs")

ALERTS = ["T1", "T2", "T3"]
V_SPEED = cm.VEH_SPEED
SWEEP_FRACS_A = [0.80, 0.90, 0.95, 0.99, 1.00, 1.01, 1.05, 1.10, 1.20, 1.25]


def r_min_of_H(H):
    return (H - cm.CAM_H) / np.tan(np.deg2rad(80.0))


def slew_at_omega(s, tgt, omega_deg):
    s = np.asarray(s, dtype=float)
    tgt = np.asarray(tgt, dtype=float)
    r = np.hypot(tgt[0] - s[..., 0], tgt[1] - s[..., 1])
    az = np.mod(np.rad2deg(np.arctan2(tgt[1] - s[..., 1],
                                      tgt[0] - s[..., 0])), 360.0)
    pan = np.minimum(az, 360.0 - az)
    elev = np.rad2deg(np.arctan2(tgt[2] - cm.CAM_H, r))
    return np.maximum(pan, np.abs(elev)) / omega_deg


# ---------------- Part A: benchmark instance ----------------
def grid_opt_with_v0(a, omega_deg, dc, capped_flag, max_evals=50000):
    """全场 0.05 m 网格最优（含 v0）。返回 (best, on_boundary)。"""
    g = np.load(os.path.join(RESDIR, f"q1_grid_{a}_005.npz"))
    xs, ys, mask = g["xs"], g["ys"], g["mask"]
    iy, ix = np.where(mask)
    pts = np.stack([xs[ix], ys[iy]], axis=1)
    tgt = cm.TARGETS[a]
    slews = slew_at_omega(pts, tgt, omega_deg)
    bflag = np.zeros(ix.size, dtype=bool)
    ny, nx = mask.shape
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            bflag |= ~mask[np.clip(iy + dy, 0, ny - 1),
                           np.clip(ix + dx, 0, nx - 1)]
    best, on_b = np.inf, False
    order_v = sorted(range(len(cm.VNAMES)),
                     key=lambda vi: np.hypot(cm.VINIT[vi][0] - tgt[0],
                                             cm.VINIT[vi][1] - tgt[1]))
    for vi in order_v:
        v0 = cm.VINIT[vi]
        m, _, _ = cm.observable(np.array([v0[0]]), np.array([v0[1]]), *tgt)
        if bool(m[0]):
            val = float(slew_at_omega(v0, tgt, omega_deg))
            if val < best:
                best, on_b = val, False
        d_e = np.hypot(pts[:, 0] - v0[0], pts[:, 1] - v0[1]) / V_SPEED
        arr = d_e + slews
        order = np.argsort(arr)
        keep = order[arr[order] < best]
        if len(keep):
            n = min(len(keep), max_evals)
            vals = np.empty(n)
            for j in range(n):
                vals[j] = dc.dist(v0, pts[keep[j]]) / V_SPEED + slews[keep[j]]
            j = int(np.argmin(vals))
            if vals[j] < best:
                best = float(vals[j])
                on_b = bool(bflag[keep[j]])
            if n < len(keep):
                capped_flag[0] = True
    return best, on_b


def arc_opt_with_v0(a, omega_deg, dc):
    """{v0} ∪ 边界弧最优。"""
    _, _, kept = boundary_points(cm.TARGETS[a])
    pts = np.vstack([p for _, p in kept])
    tgt = cm.TARGETS[a]
    slews = slew_at_omega(pts, tgt, omega_deg)
    best = np.inf
    for vi in range(len(cm.VNAMES)):
        v0 = cm.VINIT[vi]
        m, _, _ = cm.observable(np.array([v0[0]]), np.array([v0[1]]), *tgt)
        if bool(m[0]):
            best = min(best, float(slew_at_omega(v0, tgt, omega_deg)))
        for j in range(len(pts)):
            val = dc.dist(v0, pts[j]) / V_SPEED + slews[j]
            if val < best:
                best = float(val)
    return best


# ---------------- Part B: synthetic open-field case ----------------
def synth_case(v_omega_fracs, R=80.0, H=35.0):
    """无建筑场地：车辆 (50,10)，预警 (50,90)。f(t) = t/v +
    arctan((H-2)/(R-t))/ω 沿连线解析；边界候选 = 仰角圆（elev=80°）
    与 v0；二维 600×600 网格交叉验证。返回逐 frac 行。"""
    rmin = r_min_of_H(H)
    rows = []
    xs = np.linspace(0, 100, 601)
    X, Y = np.meshgrid(xs, xs)
    dgrid = np.hypot(X - 50.0, Y - 10.0)
    rgrid = np.hypot(X - 50.0, Y - 90.0)
    elev_grid = np.arctan2(H - cm.CAM_H, rgrid)
    feas = elev_grid <= np.deg2rad(80.0)
    for frac in v_omega_fracs:
        omega_rad = np.deg2rad(cm.GIMBAL_OMEGA) / frac
        tt = np.linspace(0, R - rmin, 20001)
        rr = R - tt
        elev = np.arctan((H - cm.CAM_H) / rr)
        f = tt / V_SPEED + elev / omega_rad
        j = int(np.argmin(f))
        f_int = float(f[j])
        t_int = float(tt[j])
        f_bnd_circle = (R - rmin) / V_SPEED + np.deg2rad(80.0) / omega_rad
        f_v0 = np.arctan((H - cm.CAM_H) / R) / omega_rad
        f_bnd = min(f_bnd_circle, f_v0)
        # 数值二维网格：全场 vs 边界（elev≈80° 层）
        f2 = np.where(feas, dgrid / V_SPEED + elev_grid / omega_rad, np.inf)
        g_opt = float(f2.min())
        g_bnd = float(np.where(
            feas & (np.abs(elev_grid - np.deg2rad(80.0)) < 1.5e-3),
            dgrid / V_SPEED + elev_grid / omega_rad, np.inf).min())
        rows.append({"case": "synthetic", "frac": frac,
                     "v_over_omega": V_SPEED / omega_rad, "r_min": rmin,
                     "interior_opt_s": f_int, "boundary_opt_s": f_bnd,
                     "grid_opt_s": g_opt, "grid_boundary_s": g_bnd,
                     "interior_wins": f_int < f_bnd - 1e-9,
                     "t_int_m": t_int})
    return rows


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dc = DistCache()
    rows = []

    # ---- Part A: benchmark ----
    print("== Part A: 基准实例 ==", flush=True)
    for a in ALERTS:
        for frac in SWEEP_FRACS_A:
            omega_deg = cm.GIMBAL_OMEGA / frac
            v_ow = V_SPEED / np.deg2rad(omega_deg)
            t0 = time.time()
            capped_flag = [False]
            g_opt, on_b = grid_opt_with_v0(a, omega_deg, dc, capped_flag)
            a_opt = arc_opt_with_v0(a, omega_deg, dc)
            rows.append({"case": a, "frac": frac, "v_over_omega": v_ow,
                         "r_min": r_min_of_H(cm.TARGETS[a][2]),
                         "arc_opt_s": a_opt, "grid_opt_s": g_opt,
                         "gap_ms": (a_opt - g_opt) * 1000.0,
                         "grid_opt_on_boundary": on_b,
                         "approx_capped": bool(capped_flag[0])})
            print(f"  {a} frac={frac:.2f} v/w={v_ow:.3f} arc={a_opt:.4f} "
                  f"grid={g_opt:.4f} gap={(a_opt-g_opt)*1000:+.2f}ms "
                  f"on_b={on_b} cap={capped_flag[0]} ({time.time()-t0:.0f}s)",
                  flush=True)

    # ---- Part B: synthetic ----
    print("== Part B: 合成开场地 ==", flush=True)
    srows = synth_case([0.5, 1.0, 2.0, 4.0, 5.0, 5.5, 6.0, 7.0, 8.0])
    rows.extend(srows)
    for r in srows:
        print(f"  frac={r['frac']:.1f} v/w={r['v_over_omega']:.3f} "
              f"int={r['interior_opt_s']:.4f} bnd={r['boundary_opt_s']:.4f} "
              f"wins={r['interior_wins']} t*={r['t_int_m']:.1f}m",
              flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESDIR, "sci_threshold_sweep.csv"), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.6))
    colors = {"T1": "#0072B2", "T2": "#D55E00", "T3": "#009E73"}
    ax = axes[0]
    for a in ALERTS:
        sub = df[df.case == a]
        ax.plot(sub.frac, sub.arc_opt_s, 'o-', ms=3.5, lw=1.1,
                color=colors[a], label=a)
    ax.axvline(1.0, color='0.35', ls=':', lw=0.9)
    ax.set_xlabel(r'$v/\omega$ (fraction of $r_{\min}$)')
    ax.set_ylabel('Pointing time (s)')
    ax.set_title('(a) Benchmark', fontsize=9)
    ax = axes[1]
    sub = df[df.case == 'synthetic']
    ax.plot(sub.frac, sub.boundary_opt_s, 'o-', ms=3.5, lw=1.1, color='#0072B2')
    ax.axvline(1.0, color='0.35', ls=':', lw=0.9)
    ax.set_xlabel(r'$v/\omega$ (fraction of $r_{\min}$)')
    ax.set_ylabel('Pointing time (s)')
    ax.set_title('(b) Open field, $R$ = 80 m', fontsize=9)
    for a_ in axes:
        a_.ticklabel_format(useOffset=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3,
               frameon=False, fontsize=7.5, title="target",
               title_fontsize=7.5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig_sci_threshold_sweep.png"), dpi=300)
    fig.savefig(os.path.join(FIGDIR, "fig_sci_threshold_sweep.pdf"),
                bbox_inches="tight")
    print('fig saved; rows:', len(df), flush=True)
    return df


if __name__ == "__main__":
    main()
