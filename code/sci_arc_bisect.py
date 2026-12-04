# -*- coding: utf-8 -*-
"""
sci_arc_bisect.py — 边界弧一维分支定界证书（rigorous 1D branch-and-bound）。

目标（关闭评审 C1）：把 p(v,a) = min_{s ∈ {v0} ∪ ∂Ω_a} [d(v0,s)/v + τ(s,a)]
的弧上优化从"采样 + Lipschitz 误差界"升级为**严格证书**：
对每对 (v,a)，证明弧上最小值落在 [lo, hi] 内，hi - lo <= TOL，无遗漏谷底。

严谨性要素
----------
1. 域分割。曲线（五原语：仰角圆/角点切射线/顶部掠射/净空偏移/场地边缘）被
   分割为"干净子区间"：
   a. 不可行分割：station 距任一楼体 < VEH_R 或出场地内缩框的部分剔除
      （分区点 = 曲线与圆角矩形边界 R=1.5 的交点；子区间中点分类）；
   b. 仰角盘分割：|s - tgt| < r_min 的部分 elev > 80°，不可观测，剔除；
   c. 可视事件分割：旅行距离 d(v0,·)（角点可见图度量）在事件点两侧的候选
      路径集不同。事件 = 曲线与以下直线的交点（R_eff = VEH_R - PATH_TOL
      = 1.49，与 _visible 的通行判据一致）：
        - 每个图节点（420 角点弧采样 + v0）到每个圆角矩形连接点（junction，
          8/楼）的连线（40/节点）；
        - 每个图节点到每个角圆（R_eff）的切线（2/角圆 = 40/节点）；
        - 每个图节点沿坐标轴方向的直线（2/节点）；
        - 曲线自身与 R_eff 圆角矩形边界（4 直边 + 4 角圆/楼）的交点。
      在两个相邻事件点之间，可见角点集恒定，故
      d(v0,q) = min{ |v0-q|, min_c [d0(c) + |q-c|] }（候选集恒定）是
      1-Lipschitz 函数之 min，仍是 1-Lipschitz（欧氏距离意义下）。
2. τ 的 Lipschitz 界（修正版，2026-11-25）：
      |∇pan_deg| = (180/π)/r  [deg/m]，|∇elev_deg| <= (180/π)/(H-2)，
      τ = max(pan,|elev|)/ω  ⇒  L_τ(r) = (180/π)/(ω·r) ≤
      (180/π)/ω · max{1/r_seg, (H-2)/(r_seg² + (H-2)²)}
      r_seg = 子区间上水平距离的最小值（解析精确）。r_seg ≥ r_min（仰角盘
      已剔除）⇒ L_τ ≤ 0.3282 s/m（T2 最紧），L_f = 1/3 + L_τ。
      注：旧笔记的 0.0044 s/m 与"75× 裕量"是单位错误（缺 180/π 因子），
      已修正；定理条件 L_τ < 1/v 仍成立（裕量 1.5%~39%）。
3. 分支定界。区间 I（弧长 len，中点 c）：对 I 内任意（可观测）s，
      f(s) = d(v0,s)/3 + τ(s) ≥ f(c) - L_f·len/2 = LB(I)；
      UB = 可观测中点处的 f。堆按 LB 弹出，直至 min LB ≥ UB - TOL。
      分割点（事件点/不可行交点/仰角交点/曲线端点）全部单独求值，
      保证极小值恰落在分割点时不漏。
4. 证书语义：弧集最小值 ∈ [lo, hi]，hi - lo ≤ TOL。可观测边界的最小值
   ≥ 弧集最小值（可观测 ⊆ 弧集）且 ≤ hi（UB 点可观测）⇒ 同样被夹住。

输出：results/sci_arc_bisect.json + 与 p_arc_single（采样+细化）的对比。
"""
import heapq
import json
import os
import sys
import time

import numpy as np

import common as cm
from sci_boundary_arc import (make_primitives, observable_open, rmin_for,
                              slew_at, p_arc_single)
from sci_cont_sched import DistCache

HERE = os.path.dirname(os.path.abspath(__file__))
RESDIR = os.path.join(HERE, "..", "results")

TOL = 2e-4            # s，证书宽度
MAX_POPS = 500_000    # 每 (v,a) 最大展开节点数
CHUNK = 0.5           # m，初始区间切块长度（防长区间 LB 过松导致事件全级联）
K_SLEW = (180.0 / np.pi) / cm.GIMBAL_OMEGA   # 1.9099 s，τ 梯度因子
R_EFF = cm.VEH_R - cm.PATH_TOL               # 1.49，旅行通行判据半径
EPS = 1e-9


# ----------------------------------------------------------------------
# 曲线几何
# ----------------------------------------------------------------------
def build_curves(tgt):
    """从原语采样重建几何曲线。返回 list of dict:
       {'kind':'line', 'p0','p1','L'} 或 {'kind':'circ','c','R','th0','th1','L'}
    """
    curves = []
    for kind, pts in make_primitives(tgt):
        if len(pts) < 2:
            continue
        if kind == "elev":
            R = rmin_for(tgt[2])
            curves.append({"kind": "circ", "c": np.array([tgt[0], tgt[1]]),
                           "R": R, "th0": 0.0, "th1": 2 * np.pi,
                           "L": 2 * np.pi * R})
        elif kind == "offset" and _is_arc(pts):
            # 净空四分之一圆弧：圆心 = 楼角，半径 VEH_R
            c = _arc_center(pts)
            th0 = float(np.arctan2(pts[0, 1] - c[1], pts[0, 0] - c[0]))
            th1 = float(np.arctan2(pts[-1, 1] - c[1], pts[-1, 0] - c[0]))
            R = float(np.hypot(pts[0, 0] - c[0], pts[0, 1] - c[1]))
            curves.append({"kind": "circ", "c": c, "R": R,
                           "th0": th0 % (2 * np.pi),
                           "th1": th1 % (2 * np.pi),
                           "L": R * _angspan(th0, th1)})
        else:
            p0, p1 = np.asarray(pts[0], float), np.asarray(pts[-1], float)
            L = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
            if L < 1e-9:
                continue
            curves.append({"kind": "line", "p0": p0, "p1": p1, "L": L})
    return curves


def _is_arc(pts):
    """净空弧采样（角点数少且曲率一致）vs 直边：用弦高判据。"""
    p0, p1 = pts[0], pts[-1]
    pm = pts[len(pts) // 2]
    d = np.hypot(p1[0] - p0[0], p1[1] - p0[1])
    if d < 1e-9:
        return False
    # 中点到弦的距离
    h = abs((p1[0] - p0[0]) * (pm[1] - p0[1])
            - (p1[1] - p0[1]) * (pm[0] - p0[0])) / d
    return h > 1e-6


def _arc_center(pts):
    """圆弧采样 -> 圆心（与楼角最近的那个）。"""
    best, bd = None, np.inf
    for cx, cy in _true_corners(cm.B_RECTS):
        d = abs(np.hypot(pts[0, 0] - cx, pts[0, 1] - cy) - cm.VEH_R)
        if d < bd:
            bd, best = d, (cx, cy)
    return np.array(best, float)


def _angspan(th0, th1):
    """[th0, th1] 的角跨度（处理 wrap）。"""
    s = (th1 - th0) % (2 * np.pi)
    return 2 * np.pi - s if s > np.pi else s


def _true_corners(rects):
    out = []
    for xmin, ymin, xmax, ymax, _h in rects:
        out.extend([(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)])
    return out


def curve_point(curve, t):
    if curve["kind"] == "line":
        p0, p1, L = curve["p0"], curve["p1"], curve["L"]
        return p0 + (t / L) * (p1 - p0)
    c, R, th0 = curve["c"], curve["R"], curve["th0"]
    th = th0 + t / R
    return c + R * np.array([np.cos(th), np.sin(th)])


# ----------------------------------------------------------------------
# 交点计算（返回 curve 参数 t 的数组）
# ----------------------------------------------------------------------
def _line_x_line(p0, p1, o, u):
    """直线段 [p0,p1] 与无限直线 (o,u) 的交点 t ∈ [0,L]（可为负/超界）。"""
    d = p1 - p0
    den = d[0] * u[1] - d[1] * u[0]
    if abs(den) < 1e-12:
        return None
    t = ((o[0] - p0[0]) * u[1] - (o[1] - p0[1]) * u[0]) / den
    return t * np.hypot(d[0], d[1])


def _line_x_circ(p0, p1, c, R):
    """直线段与圆 (c,R) 的交点 t。"""
    d = p1 - p0
    L = np.hypot(d[0], d[1])
    f = p0 - c
    b = 2 * (d @ f) / L
    a = 1.0
    cc = f @ f - R * R
    disc = b * b - 4 * a * cc
    if disc < 0:
        return []
    sq = np.sqrt(disc)
    return [(-b - sq) / (2 * a) * L, (-b + sq) / (2 * a) * L]


def _angspan_vec(th0, th):
    s = np.mod(th - th0, 2 * np.pi)
    return np.where(s > np.pi, 2 * np.pi - s, s)


def _circ_x_lines_vec(c, R, th0, th1, O, U):
    """圆弧（c,R，θ∈[th0,th1]）与全部无限直线 (O,U)（单位方向）的交点 t。"""
    f = O - c
    b = 2 * np.einsum("ij,ij->i", f, U)
    cc = np.einsum("ij,ij->i", f, f) - R * R
    disc = b * b - 4 * cc
    span = _angspan(th0, th1)
    ts = []
    ok = disc >= 0
    if not ok.any():
        return ts
    for sgn in (-1, 1):
        lam = (-b[ok] + sgn * np.sqrt(disc[ok])) / 2
        s = O[ok] + lam[:, None] * U[ok]
        th = np.mod(np.arctan2(s[:, 1] - c[1], s[:, 0] - c[0]),
                    2 * np.pi)
        t = R * _angspan_vec(th0, th)
        m = t <= R * span + 1e-9
        ts.extend(t[m].tolist())
    return ts


def _circ_x_circ(c1, R1, th0, th1, c2, R2):
    """圆弧与圆 (c2,R2) 的交点（弧长参数 t）。"""
    d = c2 - c1
    dd = np.hypot(d[0], d[1])
    if dd < 1e-12:
        return []
    if dd > R1 + R2 + 1e-9 or dd < abs(R1 - R2) - 1e-9:
        # 同心 / 相离 / 内含且不相切 → 无交点（切点由 dd 边界情形近似给出）
        if abs(dd - (R1 + R2)) < 1e-6 or abs(dd - abs(R1 - R2)) < 1e-6:
            pass
        else:
            return []
    cosk = (dd * dd + R1 * R1 - R2 * R2) / (2 * dd * R1)
    cosk = float(np.clip(cosk, -1.0, 1.0))
    phi = float(np.arctan2(d[1], d[0]))
    out = []
    for sg in (-1, 1):
        th = (phi + sg * np.arccos(cosk)) % (2 * np.pi)
        t = R1 * _angspan(th0, th)
        if t <= R1 * _angspan(th0, th1) + 1e-9:
            out.append(t)
    return out


def _clip01(t, L, pad=1e-9):
    t = np.asarray(t, float)
    return t[(t >= -pad) & (t <= L + pad)]


# ----------------------------------------------------------------------
# 分割点集合
# ----------------------------------------------------------------------
def forbidden_crossings(curve, tgt, R):
    """曲线与 (场地内缩框 ∪ 楼体圆角矩形边界，半径 R) 的交点 t。
    R=1.5 用于站位可行性；R=1.49 用于旅行可见事件。"""
    ts = []
    # 场地内缩框边
    for const, ax in ((cm.FIELD[0] + cm.VEH_R, 0), (cm.FIELD[1] - cm.VEH_R, 0),
                      (cm.FIELD[2] + cm.VEH_R, 1), (cm.FIELD[3] - cm.VEH_R, 1)):
        ts.extend(_curve_x_constline(curve, const, ax))
    for xmin, ymin, xmax, ymax, _h in cm.B_RECTS:
        # 4 条偏移直边（跨度 = 楼体自身跨度）
        for const, ax, lo, hi in ((xmin - R, 0, ymin, ymax),
                                  (xmax + R, 0, ymin, ymax),
                                  (ymin - R, 1, xmin, xmax),
                                  (ymax + R, 1, xmin, xmax)):
            ts.extend(_curve_x_spanline(curve, const, ax, lo, hi))
        # 4 个角圆
        for cx, cy in ((xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)):
            ts.extend(_curve_x_circle(curve, np.array([cx, cy]), R))
    return _clip01(ts, curve["L"])


def _curve_x_constline(curve, const, ax):
    """曲线与 x=const (ax=0) 或 y=const (ax=1) 的无限直线交点。"""
    if curve["kind"] == "line":
        p0, p1 = curve["p0"], curve["p1"]
        den = p1[ax] - p0[ax]
        if abs(den) < 1e-12:
            return []
        t = (const - p0[ax]) / den * curve["L"]
        return [t]
    c, R, th0, th1 = curve["c"], curve["R"], curve["th0"], curve["th1"]
    k = (const - c[ax]) / R
    if abs(k) > 1.0 + 1e-12:
        return []
    k = np.clip(k, -1.0, 1.0)
    out = []
    for th in (np.arccos(k), -np.arccos(k)) if ax == 0 else \
              (np.arcsin(k), np.pi - np.arcsin(k)):
        th = th % (2 * np.pi)
        t = R * _angspan(th0, th)
        if t <= R * _angspan(th0, th1) + 1e-9:
            out.append(t)
    return out


def _curve_x_spanline(curve, const, ax, lo, hi):
    """曲线与 x/y=const 且另一坐标 ∈ [lo,hi] 的线段交点。"""
    out = []
    for t in _curve_x_constline(curve, const, ax):
        s = curve_point(curve, t)
        other = s[1 - ax]
        if lo - 1e-9 <= other <= hi + 1e-9:
            out.append(t)
    return out


def _curve_x_circle(curve, c2, R2):
    """曲线与圆 (c2,R2) 的交点。"""
    if curve["kind"] == "line":
        return _line_x_circ(curve["p0"], curve["p1"], c2, R2)
    return _circ_x_circ(curve["c"], curve["R"], curve["th0"], curve["th1"],
                        c2, R2)


def elev_crossings(curve, tgt):
    """曲线与 |s - tgt| = r_min 的交点（仰角 80° 盘边界）。"""
    return _curve_x_circle(curve, np.array([tgt[0], tgt[1]]), rmin_for(tgt[2]))


def occl_crossings(curve, tgt):
    """曲线与遮挡跃迁线的交点。LOS s->tgt 穿过棱柱内部的跃迁只发生在
    s 位于（2D）直线 tgt-楼角（20 条）或屋顶透视掠射线（<=20 条）上。"""
    tx, ty, H = (tgt[0], tgt[1], tgt[2])
    tg = np.array([tx, ty])
    ts = []
    for xmin, ymin, xmax, ymax, h in cm.B_RECTS:
        for cx, cy in ((xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)):
            d = np.array([cx - tx, cy - ty])
            n = np.hypot(d[0], d[1])
            if n < 1e-9:
                continue
            u = d / n
            ts.extend(_x_lines(curve, tg, u))
        if H > cm.CAM_H and 0.0 < (h - cm.CAM_H) / (H - cm.CAM_H) < 1.0:
            lam = (h - cm.CAM_H) / (H - cm.CAM_H)
            den = 1.0 - lam
            for (p0, p1) in (((xmin, ymin), (xmin, ymax)),
                             ((xmax, ymin), (xmax, ymax)),
                             ((xmin, ymin), (xmax, ymin)),
                             ((xmin, ymax), (xmax, ymax))):
                # 屋顶边 2D 投影（x 方向边：sx = (xe - lam tx)/den 随 y 变）
                if abs(p1[0] - p0[0]) < 1e-12:
                    # 竖直边（x 固定）：线方向为 y 向透视
                    xe = p0[0]
                    sx0 = (xe - lam * tx) / den
                    u = np.array([0.0, 1.0])
                    ts.extend(_x_lines(curve, np.array([sx0, 0.0]), u))
                else:
                    ye = p0[1]
                    sy0 = (ye - lam * ty) / den
                    u = np.array([1.0, 0.0])
                    ts.extend(_x_lines(curve, np.array([0.0, sy0]), u))
    return _clip01(ts, curve["L"])


def _x_lines(curve, o, u):
    """曲线与无限直线 (o,u)（单位方向）的交点 t 列表。"""
    if curve["kind"] == "line":
        t = _line_x_line(curve["p0"], curve["p1"], o, u)
        return [t] if t is not None else []
    return _circ_x_lines_vec(curve["c"], curve["R"], curve["th0"],
                             curve["th1"], np.asarray([o]),
                             np.asarray([u]))


def event_lines(dc):
    """每图节点 × 82 条事件直线（节点 = 420 角点弧采样 + v0）。
    返回 (O, U)：(N,2) 原点与单位方向。"""
    nodes = list(dc.carr) + [np.asarray(v, float) for v in cm.VINIT]
    Os, Us = [], []
    corners = np.array(_true_corners(cm.B_RECTS))
    # 每个楼体的 8 个圆角矩形连接点（R_eff）
    for xmin, ymin, xmax, ymax, _h in cm.B_RECTS:
        for cx, cy in ((xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)):
            junc = np.array([[cx, cy + R_EFF], [cx + R_EFF, cy],
                             [cx, cy - R_EFF], [cx - R_EFF, cy]])
            for j in junc:
                for c in nodes:
                    u = j - c
                    n = np.hypot(u[0], u[1])
                    if n > 1e-9:
                        Os.append(c)
                        Us.append(u / n)
        # 角圆切线
        for cx, cy in ((xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)):
            k = np.array([cx, cy])
            for c in nodes:
                d = k - c
                dd = np.hypot(d[0], d[1])
                if dd <= R_EFF + 1e-9:
                    continue
                phi = np.arctan2(d[1], d[0])
                beta = np.arccos(min(1.0, R_EFF / dd))
                for th in (phi + beta, phi - beta):
                    Os.append(c)
                    Us.append(np.array([np.cos(th), np.sin(th)]))
    # 轴平行线
    for c in nodes:
        Os.append(c); Us.append(np.array([1.0, 0.0]))
        Os.append(c); Us.append(np.array([0.0, 1.0]))
    return np.asarray(Os), np.asarray(Us)


def event_hits(curve, O, U, tgt):
    """曲线与所有事件直线的交点 t（含曲线自身与 R_eff 边界的交点）。"""
    ts = []
    if curve["kind"] == "line":
        p0, p1 = curve["p0"], curve["p1"]
        d = p1 - p0
        den = d[0] * U[:, 1] - d[1] * U[:, 0]
        ok = np.abs(den) > 1e-12
        num = (O[:, 0] - p0[0]) * U[:, 1] - (O[:, 1] - p0[1]) * U[:, 0]
        t = num[ok] / den[ok] * curve["L"]
        ts.extend(t.tolist())
    else:
        ts.extend(_circ_x_lines_vec(curve["c"], curve["R"], curve["th0"],
                                    curve["th1"], O, U))
    ts.extend(forbidden_crossings(curve, tgt, R_EFF))
    return _clip01(ts, curve["L"])


# ----------------------------------------------------------------------
# 干净子区间
# ----------------------------------------------------------------------
def clean_intervals(curve, tgt):
    """(forbidden ∪ elev ∪ occlusion) 分割后保留的可观测子区间 (t0,t1)。
    遮挡阴影内的点（可行但 LOS 被挡）必须剔除：它们的 f 远小于任何可观测点，
    会把证书下界拖垮。"""
    ts = list(forbidden_crossings(curve, tgt, cm.VEH_R))
    ts += list(elev_crossings(curve, tgt))
    ts += list(occl_crossings(curve, tgt))
    ts = np.unique(_clip01(ts, curve["L"]))
    bounds = np.concatenate([[0.0], ts, [curve["L"]]])
    clean = []
    tx, ty, H = (tgt[0], tgt[1], tgt[2])
    for t0, t1 in zip(bounds[:-1], bounds[1:]):
        if t1 - t0 < 1e-9:
            continue
        tm = (t0 + t1) / 2
        s = curve_point(curve, tm)
        m, _, _ = observable_open(np.array([s[0]]), np.array([s[1]]),
                                  tx, ty, H)
        if bool(m[0]):
            clean.append((float(t0), float(t1)))
    return clean


def interval_rseg(curve, t0, t1, tgt):
    """子区间上水平距离 min |s - tgt|（解析精确）。"""
    tx, ty = tgt[0], tgt[1]
    if curve["kind"] == "line":
        p0 = curve_point(curve, t0)
        p1 = curve_point(curve, t1)
        v = p1 - p0
        L2 = v @ v
        if L2 < 1e-18:
            return float(np.hypot(p0[0] - tx, p0[1] - ty))
        u = max(0.0, min(1.0, ((np.array([tx, ty]) - p0) @ v) / L2))
        proj = p0 + u * v
        return float(np.hypot(proj[0] - tx, proj[1] - ty))
    c, R, th0 = curve["c"], curve["R"], curve["th0"]
    thc = float(np.arctan2(ty - c[1], tx - c[0])) % (2 * np.pi)
    span = _angspan(th0, th1=th0 + (t1 - t0) / R)   # 子弧角跨度
    d_c = float(np.hypot(tx - c[0], ty - c[1]))
    # 最近点角是否在子弧内
    if _angspan(th0, thc) <= span + 1e-9:
        return abs(d_c - R)
    d0 = float(np.hypot(curve_point(curve, t0)[0] - tx,
                        curve_point(curve, t0)[1] - ty))
    d1 = float(np.hypot(curve_point(curve, t1)[0] - tx,
                        curve_point(curve, t1)[1] - ty))
    return min(d0, d1)


def lf_of(r_seg, H):
    """L_f = 1/3 + L_τ(r_seg)。"""
    l_tau = K_SLEW * max(1.0 / r_seg, (H - cm.CAM_H) /
                         (r_seg * r_seg + (H - cm.CAM_H) ** 2))
    return 1.0 / cm.VEH_SPEED + l_tau


# ----------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------
def split_points(curves, events, tgt):
    """每预警去重的全部分割点（事件/不可行/仰角交点 + 曲线端点）。"""
    pts = []
    for cid, cv in enumerate(curves):
        ts = set()
        ts.update(forbidden_crossings(cv, tgt, cm.VEH_R))
        ts.update(elev_crossings(cv, tgt))
        ts.update(occl_crossings(cv, tgt))
        ts.update(events[cid])
        ts.add(0.0)
        ts.add(cv["L"])
        for t in ts:
            s = curve_point(cv, t)
            pts.append((round(float(s[0]), 6), round(float(s[1]), 6)))
    return np.unique(np.asarray(pts), axis=0)


def fast_dist(dc, v0, d1, s):
    """dist(v0, s) 的快速精确版：最短图路径最后一段必从某可见角点直连 s，
    故 d = min(d1[c] + |s-c|, |v0-s| if visible)，无需 Floyd 全对全。
    d1 = dc.corner_dists(v0)（缓存）。"""
    vm = cm._visible_mask(np.asarray(s, float), dc.carr, dc.rects, dc.veh_r)
    w = np.where(vm, np.hypot(dc.carr[:, 0] - s[0], dc.carr[:, 1] - s[1]),
                 np.inf)
    via = float((d1 + w).min())
    if cm._visible(v0, s, dc.rects, dc.veh_r):
        via = min(via, float(np.hypot(s[0] - v0[0], s[1] - v0[1])))
    return via


def certify_pair(dc, v0, tgt, curves, events, split_pts, verbose=False):
    """对一对 (v,a) 做弧上 B&B 证书。返回 dict。"""
    tx, ty, H = (tgt[0], tgt[1], tgt[2])
    v0 = np.asarray(v0, float)
    d1 = dc.corner_dists(v0)

    def f_of(s):
        return fast_dist(dc, v0, d1, s) / cm.VEH_SPEED + float(slew_at(s, tgt))

    # —— 候选种子：p_arc_single（采样+细化）与 v0 ——
    t_ph = time.time()
    p_sampled, kinds_s, argpts_s = p_arc_single(v0, tgt)
    ub, ub_pt = p_sampled, np.asarray(argpts_s[0], float) \
        if len(argpts_s) else None
    disc_min = p_sampled          # 离散候选的精确值（复合下界项）
    v0_obs = bool(observable_open(np.array([v0[0]]), np.array([v0[1]]),
                                  tx, ty, H)[0][0])
    if v0_obs:
        fv0 = float(slew_at(v0.reshape(1, 2), tgt)[0])
        disc_min = min(disc_min, fv0)
        if fv0 < ub:
            ub, ub_pt = fv0, v0

    # —— 全部分割点单独求值（UB 种子 + 防"极小值恰在分割点"死循环）。
    #     严谨性过滤：eLB = |s-v0|/v + τ >= f(s)；eLB >= ub + TOL/2 的点
    #     不可能低于 ub - TOL，安全跳过（退化缝隙 < 1e-9 m 的误差可忽略）。
    m_all, _, _ = observable_open(split_pts[:, 0], split_pts[:, 1],
                                  tx, ty, H)
    pts_obs = split_pts[m_all]
    if len(pts_obs):
        e_lb = (np.hypot(pts_obs[:, 0] - v0[0], pts_obs[:, 1] - v0[1])
                / cm.VEH_SPEED + slew_at(pts_obs, tgt))
        keep = e_lb < ub + TOL / 2
        n_split = int(keep.sum())
        pts_keep = pts_obs[keep]
        if len(pts_keep):
            via = np.empty(len(pts_keep))
            for i, p in enumerate(pts_keep):
                via[i] = fast_dist(dc, v0, d1, p)
            vals = via / cm.VEH_SPEED + slew_at(pts_keep, tgt)
            disc_min = min(disc_min, float(vals.min()))
            j = int(np.argmin(vals))
            if vals[j] < ub:
                ub, ub_pt = vals[j], pts_keep[j]
    if verbose:
        print(f"    阶段: 采样种子 {time.time() - t_ph:.1f}s, 分割点过滤 "
              f"{n_split} 个")

    # —— 干净子区间（切块）+ B&B ——
    evs = [np.unique(events[cid]) for cid in range(len(curves))]
    heap = []
    cnt = [0]
    for cid, cv in enumerate(curves):
        ev = evs[cid]
        for t0, t1 in clean_intervals(cv, tgt):
            for u0 in np.arange(t0, t1, CHUNK):
                u1 = min(t1, u0 + CHUNK)
                if u1 - u0 < 1e-9:
                    continue
                r_seg = interval_rseg(cv, u0, u1, tgt)
                Lf = lf_of(r_seg, H)
                um = (u0 + u1) / 2
                s = curve_point(cv, um)
                fmid = f_of(s)
                lb = fmid - Lf * (u1 - u0) / 2
                m, _, _ = observable_open(np.array([s[0]]), np.array([s[1]]),
                                          tx, ty, H)
                if bool(m[0]) and fmid < ub:
                    ub, ub_pt = fmid, s
                heapq.heappush(heap, (lb, cnt[0], cid, u0, u1, r_seg, Lf))
                cnt[0] += 1

    if verbose:
        print(f"    初始堆 {len(heap):,} 块, 用时 {time.time() - t_ph:.1f}s, "
              f"ub={ub:.5f}")
    lo_extra = np.inf   # 退化叶（len < 1e-9）的 LB 下界贡献
    n_pops = 0
    while heap:
        lb, _, cid, t0, t1, r_seg, Lf = heap[0]
        if lb >= ub - TOL:
            break
        heapq.heappop(heap)
        n_pops += 1
        if verbose and n_pops % 50000 == 0:
            print(f"    pops={n_pops:,} lb={lb:.5f} ub={ub:.5f} "
                  f"gap={ub - lb:.5f}")
        if n_pops > MAX_POPS:
            print(f"  [warn] (v,a) 达到展开上限 {MAX_POPS}，证书未收敛")
            break
        cv = curves[cid]
        ev = evs[cid]
        # 严格内部事件：(t0+1e-9, t1-1e-9)，保证分割出的子区间长度 >= 1e-9
        i0 = int(np.searchsorted(ev, t0 + 1e-9, side="right"))
        i1 = int(np.searchsorted(ev, t1 - 1e-9, side="left"))
        if i1 > i0:
            # 事件在内部：在中位事件处分割（保证子区间事件自由）
            tcut = ev[(i0 + i1) // 2]
        else:
            tcut = (t0 + t1) / 2
        if t1 - t0 < 1e-9:
            # 退化叶：不可再分，其 LB 计入全局下界（子区间 LB >= 父 LB）
            lo_extra = min(lo_extra, lb)
            continue
        for u0, u1 in ((t0, tcut), (tcut, t1)):
            if u1 - u0 < 1e-9:
                # 退化子区间：min >= 父 LB（LB 单调性），计入 lo_extra
                lo_extra = min(lo_extra, lb)
                continue
            rs = interval_rseg(cv, u0, u1, tgt)
            Lfc = lf_of(rs, H)
            um = (u0 + u1) / 2
            s = curve_point(cv, um)
            fmid = f_of(s)
            lbc = fmid - Lfc * (u1 - u0) / 2
            m, _, _ = observable_open(np.array([s[0]]), np.array([s[1]]),
                                      tx, ty, H)
            if bool(m[0]) and fmid < ub:
                ub, ub_pt = fmid, s
            heapq.heappush(heap, (lbc, cnt[0], cid, u0, u1, rs, Lfc))
            cnt[0] += 1

    lo = min(heap[0][0] if heap else np.inf, lo_extra, disc_min)
    return {"p_sampled": float(p_sampled), "lo": float(lo),
            "hi": float(ub), "ub_pt": ub_pt.tolist(),
            "n_pops": n_pops, "n_split": n_split,
            "width": float(ub - lo)}


def main():
    t0_all = time.time()
    dc = DistCache()
    O, U = event_lines(dc)
    print(f"事件直线: {len(O):,} 条（{len(dc.carr) + 5} 节点 × 82）")

    results = {}
    for a in cm.TARGETS:
        tgt = cm.TARGETS[a]
        curves = build_curves(tgt)
        evs = []
        for cv in curves:
            evs.append(np.asarray(sorted(set(event_hits(cv, O, U, tgt)))))
        n_ev = sum(len(e) for e in evs)
        n_cl = sum(len(clean_intervals(cv, tgt)) for cv in curves)
        print(f"\n{a}: {len(curves)} 条曲线, 事件命中 {n_ev:,}, "
              f"干净子区间 {n_cl:,}")
        spts = split_points(curves, evs, tgt)
        print(f"  分割点（去重）: {len(spts):,}")
        for vi, v in enumerate(cm.VNAMES):
            v0 = cm.VINIT[vi]
            tt = time.time()
            r = certify_pair(dc, v0, tgt, curves, evs, spts,
                             verbose=True)
            r["t_sec"] = round(time.time() - tt, 1)
            results[f"{v}-{a}"] = r
            print(f"  {v}->{a}: [{r['lo']:.5f}, {r['hi']:.5f}] "
                  f"(宽 {r['width']*1000:.2f} ms) | 采样 p={r['p_sampled']:.5f} "
                  f"| Δ={r['hi'] - r['p_sampled']:+.5f} | 展开 {r['n_pops']:,} "
                  f"| {r['t_sec']} s")

    with open(os.path.join(RESDIR, "sci_arc_bisect.json"), "w",
              encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n总用时 {time.time() - t0_all:.0f} s -> "
          f"results/sci_arc_bisect.json")


if __name__ == "__main__":
    main()
