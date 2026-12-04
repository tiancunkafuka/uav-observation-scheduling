# -*- coding: utf-8 -*-
"""
sci_boundary_arc.py — SCI 篇：边界弧上的一维优化（引理推论：网格扫描 → 弧上优化）。

将边界最优性引理落地为连续空间证书：
  * 显式构造可观测域边界 ∂Ω_a 的候选原语（仰角圆、角点切射线、顶部掠射线段、
    建筑净空偏移边界、场地内缩边缘）；
  * 用"开放约定"（LOS 掠过楼体允许）把 ∂Ω_a 上的点保留下来，并用 8 方向探针
    做边界一致性检验（保留点附近必须存在不可观测点）；
  * 在边界弧上以 0.05 m 采样 + 局部 0.002 m 细化做一维优化，得到弧上最优
    p_arc(v,a)，与 0.1 m 网格 p_grid(v,a)（论文表 8 口径）对比。

误差控制：f(s) = d(v0,s)/3 + tau(s,a) 沿任意曲线的 Lipschitz 常数
  L = 1/3 + sup|grad tau| <= 1/3 + 0.3282 = 0.6615 s/m（2026-11-25 修正：
  旧值 0.0044 缺 180/π 因子，见 sci_notes_boundary_lemma.md），
  0.002 m 细化后的采样误差 <= L*0.002/2 ≈ 6.6e-4 s。
  严格证书已由 sci_arc_bisect.py（一维分支定界，宽度 <= 2e-4 s）替代。
"""
import os
import sys

import numpy as np

import common as cm

HERE = os.path.dirname(os.path.abspath(__file__))
RESDIR = os.path.join(HERE, "..", "results")

SAMPLE_H = 0.05      # m, 边界弧初采样间距
REFINE_H = 0.002     # m, 局部细化间距
REFINE_WIN = 0.10    # m, 局部细化窗口（argmin 两侧各 0.05 m）
PROBE_D = 0.01       # m, 边界一致性探针距离
L_F = 0.6615         # s/m, f 沿弧 Lipschitz 上界（保守；2026-11-25 修正）

EPS = 1e-9


# ----------------------------------------------------------------------
# 开放约定下的可观测性（LOS 与楼体仅掠触时允许；穿过内部才遮挡）
# ----------------------------------------------------------------------
def los_occluded_open(xc, yc, xt, yt, H, rects=cm.B_RECTS):
    """True iff LOS passes through the OPEN prism interior of some building.
    Grazing an edge/face/vertex is allowed (open convention)."""
    xc = np.asarray(xc, dtype=float)
    yc = np.asarray(yc, dtype=float)
    shape = np.broadcast(xc, yc).shape
    xc = np.broadcast_to(xc, shape).ravel()
    yc = np.broadcast_to(yc, shape).ravel()
    z0, z1 = cm.CAM_H, float(H)
    occ = np.zeros(xc.size, dtype=bool)
    for xmin, ymin, xmax, ymax, h in rects:
        lo_all = np.full(xc.size, -np.inf)
        hi_all = np.full(xc.size, np.inf)
        ok = np.ones(xc.size, dtype=bool)
        for p0, p1, lo, hi in ((xc, xt, xmin, xmax), (yc, yt, ymin, ymax),
                              (np.full(xc.size, z0), z1, 0.0, h)):
            d = np.asarray(p1, dtype=float) - p0
            nz = np.abs(d) > 1e-12
            dd = np.where(nz, d, 1.0)
            ta = np.where(nz, (lo - p0) / dd, 0.0)
            tb = np.where(nz, (hi - p0) / dd, 0.0)
            t_lo = np.minimum(ta, tb)
            t_hi = np.maximum(ta, tb)
            # |d|≈0：坐标恒定。严格在开区间内 → 无约束；否则 LOS 不可能穿过内部
            lo_all = np.where(nz, np.maximum(lo_all, t_lo), lo_all)
            hi_all = np.where(nz, np.minimum(hi_all, t_hi), hi_all)
            ok &= nz | ((p0 > lo) & (p0 < hi))
        # 开交集非空且与 (0,1) 有开重叠
        occ |= ok & (lo_all < hi_all - 1e-12) & (hi_all > 0.0) & (lo_all < 1.0)
    return occ.reshape(shape)


def observable_open(xc, yc, xt, yt, H, rects=cm.B_RECTS):
    """开放约定可观测：几何可行 ∧ 仰角范围 ∧ LOS 不穿过楼体内部。"""
    r, elev = cm.target_geometry(xc, yc, xt, yt, H)
    mask = (cm.station_feasible(xc, yc, rects=rects) &
            (elev >= cm.ELEV_MIN) & (elev <= cm.ELEV_MAX) &
            ~los_occluded_open(xc, yc, xt, yt, H, rects=rects))
    return mask, elev, r


def rmin_for(H):
    # 微小外扩避免浮点误差把 elev 算成 80.0000…° 而丢点
    return (H - cm.CAM_H) / np.tan(np.deg2rad(cm.ELEV_MAX)) * (1.0 + 1e-9)


def _seg_param(p0, p1, h):
    """直线段按弧长采样。"""
    L = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
    n = max(2, int(np.ceil(L / h)) + 1)
    t = np.linspace(0.0, 1.0, n)
    return np.stack([p0[0] + t * (p1[0] - p0[0]),
                     p0[1] + t * (p1[1] - p0[1])], axis=1)


def _clip_field(pts):
    ok = ((pts[:, 0] >= cm.FIELD[0]) & (pts[:, 0] <= cm.FIELD[1]) &
          (pts[:, 1] >= cm.FIELD[2]) & (pts[:, 1] <= cm.FIELD[3]))
    return pts[ok]


def make_primitives(tgt, h=SAMPLE_H, rects=cm.B_RECTS):
    """构造目标 tgt=(tx,ty,H) 的可观测域边界候选原语。

    返回 list[(kind, pts)]：
      kind ∈ {"elev", "ray", "top", "offset", "field"}
    """
    tx, ty, H = (tgt[0], tgt[1], tgt[2])
    prims = []

    # 1) 仰角圆 r = r_min
    r = rmin_for(H)
    n = max(16, int(np.ceil(2 * np.pi * r / h)))
    th = np.linspace(0.0, 2 * np.pi, n + 1)[:-1]
    prims.append(("elev", np.stack([tx + r * np.cos(th),
                                    ty + r * np.sin(th)], axis=1)))

    for xmin, ymin, xmax, ymax, hh in rects:
        # 2) 角点切射线（自角点背离目标延伸）
        for cx, cy in ((xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)):
            d = np.array([cx - tx, cy - ty])
            Ld = float(np.hypot(*d))
            if Ld < 1e-12:
                continue
            u = d / Ld
            p0 = np.array([cx, cy])
            p1 = p0 + 300.0 * u          # 足够穿出场地的射线
            prims.append(("ray", _clip_field(_seg_param(p0, p1, h))))

        # 3) 顶部掠射线段：LOS 在楼体顶部边缘处 z = hh 相切
        #    s = (xe - lam*tx)/(1-lam) 沿顶部边缘扫描，lam = (hh-2)/(H-2)
        if H > cm.CAM_H and 0.0 < (hh - cm.CAM_H) / (H - cm.CAM_H) < 1.0:
            lam_t = (hh - cm.CAM_H) / (H - cm.CAM_H)
            den = 1.0 - lam_t
            for xe, y0, y1, vert in ((xmin, ymin, ymax, True),
                                     (xmax, ymin, ymax, True),
                                     (ymin, xmin, xmax, False),
                                     (ymax, xmin, xmax, False)):
                if vert:
                    n = max(2, int(np.ceil((y1 - y0) / (h * den))) + 1)
                    yy = np.linspace(y0, y1, n)
                    sx = (xe - lam_t * tx) / den
                    sy = (yy - lam_t * ty) / den       # 扫描坐标也要透视映射
                    pts = np.stack([np.full(n, sx), sy], axis=1)
                else:
                    n = max(2, int(np.ceil((y1 - y0) / (h * den))) + 1)
                    xx = np.linspace(y0, y1, n)
                    sx = (xx - lam_t * tx) / den       # 扫描坐标也要透视映射
                    sy = (xe - lam_t * ty) / den
                    pts = np.stack([sx, np.full(n, sy)], axis=1)
                prims.append(("top", _clip_field(pts)))

        # 4) 建筑净空偏移边界（圆角矩形）：4 条偏移直边 + 4 段四分之一圆
        #    直边 = 距楼体边 R 的平行线（跨度 = 楼体自身跨度，不延伸）
        R = cm.VEH_R
        for (p0, p1) in (((xmin, ymin - R), (xmax, ymin - R)),
                         ((xmin, ymax + R), (xmax, ymax + R)),
                         ((xmin - R, ymin), (xmin - R, ymax)),
                         ((xmax + R, ymin), (xmax + R, ymax))):
            prims.append(("offset", _seg_param(p0, p1, h)))
        for cx, cy, a0, a1 in ((xmax, ymax, 0.0, 90.0),
                               (xmin, ymax, 90.0, 180.0),
                               (xmin, ymin, 180.0, 270.0),
                               (xmax, ymin, 270.0, 360.0)):
            n = max(8, int(np.ceil(0.5 * np.pi * R / h)) + 1)
            th = np.deg2rad(np.linspace(a0, a1, n))
            prims.append(("offset", np.stack([cx + R * np.cos(th),
                                              cy + R * np.sin(th)], axis=1)))

    # 5) 场地内缩边缘（车辆圆盘半径）
    R = cm.VEH_R
    for (p0, p1) in (((R, R), (100.0 - R, R)),
                     ((R, 100.0 - R), (100.0 - R, 100.0 - R)),
                     ((R, R), (R, 100.0 - R)),
                     ((100.0 - R, R), (100.0 - R, 100.0 - R))):
        prims.append(("field", _seg_param(p0, p1, h)))
    return prims


def boundary_filter(pts, tx, ty, H, rects=cm.B_RECTS):
    """保留开放可观测且附近存在不可观测点（闭合约定）的点 = 真边界点。"""
    if len(pts) == 0:
        return np.zeros(0, dtype=bool)
    omask, _, _ = observable_open(pts[:, 0], pts[:, 1], tx, ty, H,
                                  rects=rects)
    if not omask.any():
        return omask
    keep = omask.copy()
    sub = pts[omask]
    near = np.zeros(len(sub), dtype=bool)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1),
                   (0.7071, 0.7071), (0.7071, -0.7071),
                   (-0.7071, 0.7071), (-0.7071, -0.7071)):
        px = sub[:, 0] + PROBE_D * dx
        py = sub[:, 1] + PROBE_D * dy
        pm, _, _ = cm.observable(px, py, tx, ty, H, rects=rects)   # 闭合约定
        near |= ~pm
    keep[omask] = near
    return keep


def slew_at(s, tgt):
    s = np.asarray(s, dtype=float)
    tgt = np.asarray(tgt, dtype=float)
    r = np.hypot(tgt[0] - s[..., 0], tgt[1] - s[..., 1])
    az = np.mod(np.rad2deg(np.arctan2(tgt[1] - s[..., 1],
                                      tgt[0] - s[..., 0])), 360.0)
    pan = np.minimum(az, 360.0 - az)
    elev = np.rad2deg(np.arctan2(tgt[2] - cm.CAM_H, r))
    return np.maximum(pan, np.abs(elev)) / cm.GIMBAL_OMEGA


def f_exact(v0, s, tgt, rects=cm.B_RECTS):
    return cm.path_dist(v0, s, rects=rects) / cm.VEH_SPEED + slew_at(s, tgt)


def argmin_with_prune(v0, pts, slew, tol=1e-9, rects=cm.B_RECTS):
    """下界剪枝的精确 min：lower = |s-v0|/3 + slew <= f，按 lower 升序逐个精确化。"""
    if len(pts) == 0:
        return np.inf, np.zeros(0, dtype=int), None
    d_e = np.hypot(pts[:, 0] - v0[0], pts[:, 1] - v0[1]) / cm.VEH_SPEED
    lower = d_e + slew
    order = np.argsort(lower)
    best = np.inf
    exact = np.empty(len(pts))
    exact[:] = np.inf
    n_exact = 0
    for j in order:
        if lower[j] >= best - 1e-12:
            break
        exact[j] = cm.path_dist(v0, pts[j], rects=rects) / cm.VEH_SPEED + slew[j]
        n_exact += 1
        if exact[j] < best:
            best = exact[j]
    arg = np.where(exact <= best + tol)[0]
    return best, arg, n_exact


def local_refine(v0, tgt, prim, idxs_local, best, rects=cm.B_RECTS):
    """在每个 argmin 样本点所在原语的 ±REFINE_WIN 窗口内按 REFINE_H 重新采样。

    idxs_local：该原语数组内的本地索引。
    """
    kind, pts = prim
    wins = []
    for j in idxs_local:
        if kind == "elev":
            r = rmin_for(tgt[2])
            th0 = np.arctan2(pts[j, 1] - tgt[1], pts[j, 0] - tgt[0])
            dth = REFINE_WIN / r
            n = int(np.ceil(2 * REFINE_WIN / REFINE_H)) + 1
            th = th0 + np.linspace(-dth, dth, n)
            wins.append(np.stack([tgt[0] + r * np.cos(th),
                                  tgt[1] + r * np.sin(th)], axis=1))
        else:
            # 直线段：沿样本 j 前后窗口
            L = float(np.hypot(pts[-1, 0] - pts[0, 0], pts[-1, 1] - pts[0, 1]))
            if L < 1e-9:
                continue
            s0 = float(np.hypot(pts[j, 0] - pts[0, 0], pts[j, 1] - pts[0, 1]))
            lo, hi = max(0.0, s0 - REFINE_WIN), min(L, s0 + REFINE_WIN)
            n = int(np.ceil((hi - lo) / REFINE_H)) + 1
            t = np.linspace(lo, hi, n) / L          # 只扫窗口，不扫整段
            wins.append(np.stack([pts[0, 0] + t * (pts[-1, 0] - pts[0, 0]),
                                  pts[0, 1] + t * (pts[-1, 1] - pts[0, 1])],
                                 axis=1))
    for wpts in wins:
        wpts = wpts[((wpts[:, 0] >= cm.FIELD[0] - 1e-9) &
                     (wpts[:, 0] <= cm.FIELD[1] + 1e-9) &
                     (wpts[:, 1] >= cm.FIELD[2] - 1e-9) &
                     (wpts[:, 1] <= cm.FIELD[3] + 1e-9))]
        tx, ty, H = (tgt[0], tgt[1], tgt[2])
        omask, _, _ = observable_open(wpts[:, 0], wpts[:, 1], tx, ty, H,
                                      rects=rects)
        wpts = wpts[omask]   # 只允许有效站位（仰角圆内侧/阴影内等无效点剔除）
        for s in wpts:
            val = f_exact(v0, s, tgt, rects=rects)
            if val < best:
                best = val
    return best


def grid_p(v0, a):
    """与论文表 8 同口径：0.1 m 可观测网格上的 min（剪枝精确化）。"""
    g = np.load(os.path.join(RESDIR, f"q1_grid_{a}.npz"))
    xs, ys, mask = g["xs"], g["ys"], g["mask"]
    iy, ix = np.where(mask)
    cells = np.stack([xs[ix], ys[iy]], axis=1)
    slew = slew_at(cells, cm.TARGETS[a])
    best, arg, n = argmin_with_prune(v0, cells, slew)
    return best, cells[arg], n


def boundary_points(tgt, prims=None, rects=cm.B_RECTS):
    """构造目标 tgt 的边界点集（原语采样 + 边界一致性过滤），
    返回 (pts_all, kinds_all, kept)。kept = list[(kind, pts)]。"""
    tx, ty, H = (tgt[0], tgt[1], tgt[2])
    if prims is None:
        prims = make_primitives(tgt, rects=rects)
    kept = []
    for kind, pts in prims:
        k = boundary_filter(pts, tx, ty, H, rects=rects)
        if k.any():
            kept.append((kind, pts[k]))
    pts_all = np.vstack([p for _, p in kept]) if kept else np.zeros((0, 2))
    kinds_all = (np.concatenate([np.full(len(p), k) for k, p in kept])
                 if kept else np.zeros(0))
    return pts_all, kinds_all, kept


def p_arc_single(v0, tgt, kept=None, refine=True, rects=cm.B_RECTS):
    """单预警弧上最优：p_arc(v, tgt) = min_{s ∈ {v0} ∪ ∂Ω} f(v0, s, tgt)。

    返回 (p, argkinds, argpts)。v0 可观测时含 v0 候选；kept 可传入缓存边界点集
    （同一预警对多辆车重复使用时避免重建原语）。
    """
    if kept is None:
        _, _, kept = boundary_points(tgt, rects=rects)
    v0 = np.asarray(v0, dtype=float)
    tx, ty, H = (tgt[0], tgt[1], tgt[2])
    arg = np.zeros(0, dtype=int)
    if kept:
        pts_all = np.vstack([p for _, p in kept])
        kinds_all = np.concatenate([np.full(len(p), k) for k, p in kept])
        p_arc, arg, n_exact = argmin_with_prune(v0, pts_all,
                                                slew_at(pts_all, tgt),
                                                rects=rects)
    else:
        p_arc = np.inf
    v0_obs = bool(cm.observable(np.array([v0[0]]), np.array([v0[1]]),
                                tx, ty, H, rects=rects)[0][0])
    f_v0 = slew_at(v0.reshape(1, 2), tgt)[0] if v0_obs else np.inf
    p_best = min(p_arc, f_v0)
    if np.isfinite(p_arc) and p_arc <= f_v0 + 1e-12:
        argkinds = sorted(set(kinds_all[arg]))
        argpts = pts_all[arg]
    else:
        argkinds = ["v0"]
        argpts = v0.reshape(1, 2)
    if refine and len(kept):
        off = 0
        for prim in kept:
            n_p = len(prim[1])
            arg_local = arg[(arg >= off) & (arg < off + n_p)] - off
            if len(arg_local):
                p_best = local_refine(v0, tgt, prim, arg_local, p_best,
                                      rects=rects)
            off += n_p
    return p_best, argkinds, argpts


def main():
    print("=" * 78)
    print("边界弧一维优化 — 连续空间证书（0.05 m 采样 + 0.002 m 局部细化）")
    print("=" * 78)
    results = []
    for a in cm.TARGETS:
        tgt = cm.TARGETS[a]
        prims = make_primitives(tgt)
        n_raw = sum(len(p) for _, p in prims)
        _, _, kept = boundary_points(tgt, prims=prims)
        n_kept = sum(len(p) for _, p in kept)
        print(f"\n{a}: 原语采样 {n_raw:,} 点 → 边界一致 {n_kept:,} 点 "
              f"({100.0 * n_kept / max(n_raw, 1):.1f}%)")
        for kind, pts in kept:
            print(f"    {kind:7s} {len(pts):,} 点")
        for vi, v in enumerate(cm.VNAMES):
            v0 = cm.VINIT[vi]
            p_best, argkinds, argpts = p_arc_single(v0, tgt, kept=kept)
            p_g, arg_g, n_g = grid_p(v0, a)
            delta = p_g - p_best
            ok = delta >= -1e-3
            results.append((v, a, p_g, p_best, delta, ok, argkinds, argpts))
            print(f"  {v} -> {a}: p_grid = {p_g:7.4f} s | "
                  f"p_arc = {p_best:7.4f} s | Δ = {delta:+7.4f} s "
                  f"| 弧上argmin: {argkinds} "
                  f"({', '.join(f'({x:.2f},{y:.2f})' for x, y in argpts[:3])}"
                  f"{'…' if len(argpts) > 3 else ''}) "
                  f"{'OK' if ok else '*** 弧上值劣于网格 ***'}")
    print("\n" + "=" * 78)
    bad = [r for r in results if not r[5]]
    print(f"总结论: {len(results)} 组 (v,a)，弧上最优 <= 网格最优: "
          f"{len(results) - len(bad)}/{len(results)} "
          f"{'✓' if not bad else '✗ ' + str(bad)}")
    return results


if __name__ == "__main__":
    main()
