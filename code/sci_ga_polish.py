# -*- coding: utf-8 -*-
"""
sci_ga_polish.py — 从 CP-SAT 证书解中提取站位并连续打磨(2026-12-08)。

Mc 种子 7 结构:连续局部搜索 8.8354 s,而 structure-pinned CP-SAT 在
候选网格上证明 OPT 8.8180 s(低 17.4 ms,超出 2.5 ms 舍入松弛)→
证书候选集(共享 top-K 边界站 + 精细网格)包含局部搜索未到达的
更好站位组合。本脚本重解钉扎模型、提取最优站位,以这些站位为
起点跑连续局部搜索闭合间隙,并用独立事件仿真零误差交叉验证。
"""
import json
import os
import time

import numpy as np

import common as cm
from ortools.sat.python import cp_model
from sci_boundary_arc import observable_open, slew_at
from sci_cpsat_compare import exact_dist_matrix
from sci_ga_structure import build_stations, p_table
from sci_cont_sched import DistCache, eval_config, local_search
import sci_instances as si
from sci_ga_verify import simulate_generic

HERE = os.path.dirname(os.path.abspath(__file__))
RESDIR = os.path.join(HERE, "..", "results")
M_MS = 60000 * 1000


def certify_with_solution(inst, tasks, sol, time_limit=580.0):
    """结构钉死 CP-SAT(与 sci_inst_sched.certify_structure 同模型),
    额外返回每 (v,a) 的选中站位。"""
    rects = np.array(inst["buildings"], dtype=float)
    vehs = np.array(inst["vehicles"], dtype=float)
    tgts = [tuple(t) for t in inst["targets"]]
    cands, pmat, _, _, _ = p_table(inst, k=30)
    m = cp_model.CpModel()
    cand = {}
    for v, seq in tasks.items():
        for a in seq:
            sel = [cands[a]]
            if (v, a) in sol:
                sx, sy = sol[(v, a)]
                gx = np.arange(sx - 0.25, sx + 0.25 + 1e-9, 0.1)
                gy = np.arange(sy - 0.25, sy + 0.25 + 1e-9, 0.1)
                X, Y = np.meshgrid(gx, gy)
                om, _, _ = observable_open(X.ravel(), Y.ravel(),
                                           tgts[a][0], tgts[a][1],
                                           tgts[a][2], rects=rects)
                sel.append(np.stack([X.ravel()[om], Y.ravel()[om]], 1))
                sel.append(np.asarray([sx, sy], float).reshape(1, 2))
            cand[(v, a)] = np.vstack(sel)
    st, point = {}, {}
    for v, seq in tasks.items():
        for a in seq:
            C = cand[(v, a)]
            d = exact_dist_matrix(vehs[v].reshape(1, 2), C, rects=rects)[0][0]
            P = np.round((d / cm.VEH_SPEED + slew_at(C, tgts[a])) * 1000.0)
            st[(v, a)] = m.NewIntVar(0, len(C) - 1, f"st_{v}_{a}")
            point[(v, a)] = m.NewIntVar(0, M_MS, f"pt_{v}_{a}")
            m.AddElement(st[(v, a)], P.astype(int).tolist(), point[(v, a)])
    obs = {a: m.NewIntVar(0, M_MS, f"obs_{a}")
           for a in sorted({x for seq in tasks.values() for x in seq})}
    for v, seq in tasks.items():
        for a in seq:
            m.Add(obs[a] >= point[(v, a)])
    for v, seq in tasks.items():
        for k in range(len(seq) - 1):
            a, b = seq[k], seq[k + 1]
            Ca, Cb = cand[(v, a)], cand[(v, b)]
            dAB = exact_dist_matrix(Ca, Cb, rects=rects)[0]
            tab = (slew_at(Ca, tgts[a])[:, None] + dAB / cm.VEH_SPEED
                   + slew_at(Cb, tgts[b])[None, :])
            za = m.NewIntVar(0, len(Ca) * len(Cb) - 1, f"za_{v}_{k}")
            m.AddMultiplicationEquality(za, st[(v, a)], len(Cb))
            z = m.NewIntVar(0, len(Ca) * len(Cb) - 1, f"z_{v}_{k}")
            m.Add(z == za + st[(v, b)])
            tr = m.NewIntVar(0, M_MS, f"tr_{v}_{k}")
            m.AddElement(z, np.round(tab * 1000.0).astype(int).ravel()
                         .tolist(), tr)
            m.Add(obs[b] >= obs[a] + 5000 + tr)
    mk = m.NewIntVar(0, M_MS, "mk")
    for a in obs:
        m.Add(mk >= obs[a])
    m.Minimize(mk)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.max_deterministic_time = time_limit
    solver.parameters.num_search_workers = 8
    status = solver.Solve(m)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None, None, status
    stations = {}
    for v, seq in tasks.items():
        for a in seq:
            stations[(v, a)] = tuple(cand[(v, a)][solver.Value(st[(v, a)])])
    return solver.ObjectiveValue() / 1000.0, stations, status


def main():
    tag, nv, na, nb = "Mc", 15, 10, 6
    d = json.load(open(os.path.join(RESDIR, "sci_ga_multiseed_extra.json"),
                       encoding="utf-8"))
    tasks = {int(v): seq for v, seq in d["7"]["best_tasks"].items()}
    inst = si.gen_instance(20261124 + si.TAG_SEED[tag], nv, na, nb)
    cands, pmat, rects, vehs, tgts = p_table(inst)
    stations = build_stations(inst, cands, pmat)
    sol0 = {k: stations[k] for v, seq in tasks.items()
            for k in [(v, a) for a in seq]}
    dc = DistCache(rects=rects)
    v0 = {v: np.asarray(vehs[v], float) for v in range(nv)}
    pair = {}
    for v, seq in tasks.items():
        for a in seq:
            pair.setdefault(a, []).append(v)

    print(f"[{tag}] seed 7 结构: 局部搜索基线 "
          f"{d['7']['refined']:.4f} s, 重解 CP-SAT 提取站位...", flush=True)
    t0 = time.time()
    m_cp, sol_cp, status = certify_with_solution(inst, tasks, sol0)
    print(f"  CP-SAT {m_cp:.4f} s (status={status}, "
          f"{time.time() - t0:.1f} s)", flush=True)
    if sol_cp is None:
        print("  无解,退出")
        return 1

    # 以 CP-SAT 站位为起点连续打磨
    st1, m1 = local_search(sol_cp, dc, tasks=tasks, pair=pair, v0=v0,
                           tgts=tgts, rects=rects,
                           iters=2, max_sweeps=30)
    print(f"  CP-SAT 起点连续打磨: {m1:.4f} s", flush=True)
    # 也以 p-argmin 起点再打磨(对照)
    st2, m2 = local_search(sol0, dc, tasks=tasks, pair=pair, v0=v0,
                           tgts=tgts, rects=rects,
                           iters=2, max_sweeps=30)
    print(f"  p-argmin 起点连续打磨: {m2:.4f} s", flush=True)

    best_st, best_m = (st1, m1) if m1 <= m2 else (st2, m2)
    # 独立事件仿真零误差验证
    tgt_dict = {i: tuple(t) for i, t in enumerate(tgts)}
    assign = {v: [(a, tuple(float(x) for x in best_st[(v, a)]))
                  for a in seq] for v, seq in tasks.items()}
    obs = simulate_generic(assign, tgt_dict, {v: tuple(v0[v]) for v in tasks},
                           rects=rects)
    mk = max(obs.values())
    print(f"  事件仿真验证: {mk:.6f} s | 差 {abs(mk - best_m):.2e} s", flush=True)

    out = {"cp_value": m_cp, "cp_status": str(status),
           "polished_from_cp": m1, "polished_from_argmin": m2,
           "best": best_m, "sim": mk, "sim_diff": abs(mk - best_m),
           "best_stations": {f"{v}_{a}": list(map(float, best_st[(v, a)]))
                             for v, seq in tasks.items() for a in seq}}
    with open(os.path.join(RESDIR, "sci_ga_polish.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"  最终 {tag}: {best_m:.4f} s(写入 sci_ga_polish.json)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
