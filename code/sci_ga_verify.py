# -*- coding: utf-8 -*-
"""
sci_ga_verify.py — GA 最优结构的独立事件仿真交叉验证。

common.simulate 写死基准实例 VNAMES，无法用于随机实例；本脚本实现同语义的
通用事件仿真（任意车辆/预警编号、阻挡规则与 common.simulate 一致），对
sci_ga_structure.json 中每个实例的最优结构做零误差交叉验证。
"""
import json
import os

import numpy as np

import common as cm
import sci_instances as si
from sci_ga_structure import p_table, build_stations
from sci_cont_sched import DistCache, eval_config

HERE = os.path.dirname(os.path.abspath(__file__))
RESDIR = os.path.join(HERE, "..", "results")
SIZES = {"Sc": (8, 5, 5), "Mc": (15, 10, 6), "Lc": (30, 20, 8)}


def simulate_generic(assign, targets, start_pos, rects,
                     speed=cm.VEH_SPEED, obs_dur=cm.OBS_DUR):
    """通用事件仿真：assign {v: [(a, (x,y)), ...]}，targets {a: (x,y,H)}，
    start_pos {v: (x,y)}，rects = 实例建筑。语义与 common.simulate 一致
    （含阻挡/死锁规则）。"""
    vnames = sorted(assign)
    pos = {v: np.asarray(start_pos[v], float) for v in vnames}
    idx = {v: 0 for v in vnames}
    t_free = {v: 0.0 for v in vnames}
    state = {v: "free" for v in vnames}
    point_time = {}
    pending = {}
    obs_start = {}
    all_alerts = sorted({a for tv in assign.values() for a, _ in tv})
    for _ in range(10000):
        progressed = False
        for v in vnames:
            if state[v] == "free" and idx[v] < len(assign[v]):
                a, (sx, sy) = assign[v][idx[v]]
                d = cm.path_dist(pos[v], (sx, sy), rects=rects)
                if not np.isfinite(d):
                    raise cm.Deadlock("unreachable station")
                t_arr = t_free[v] + d / speed
                az = cm.azimuth(sx, sy, targets[a][0], targets[a][1])
                r, elev = cm.target_geometry(sx, sy, targets[a][0],
                                             targets[a][1], targets[a][2])
                t_point = t_arr + cm.slew_time(az, elev)
                pos[v] = (sx, sy)
                state[v] = "pointed"
                point_time[(a, v)] = t_point
                pending[(a, v)] = ((sx, sy), az, elev)
                t_free[v] = np.inf
                progressed = True
        for a in all_alerts:
            if a in obs_start:
                continue
            vs = [v for v in vnames if (a, v) in point_time]
            if len(vs) >= 2:
                t0 = max(point_time[(a, v)] for v in vs[:2])
                obs_start[a] = t0
                for v in vs[:2]:
                    (sx, sy), az, elev = pending.pop((a, v))
                    t_reset = t0 + obs_dur + cm.slew_time(az, elev)
                    t_free[v] = t_reset
                    state[v] = "free"
                    idx[v] += 1
                progressed = True
        if not progressed:
            break
    return obs_start


def main():
    d = json.load(open(os.path.join(RESDIR, "sci_ga_structure.json")))
    print("=" * 72)
    print("GA 最优结构: eval_config vs 通用事件仿真(零误差交叉验证)")
    print("=" * 72)
    ok_all = True
    for tag, (nv, na, nb) in SIZES.items():
        tasks = {int(v): seq for v, seq in d[tag]["best_tasks"].items()}
        inst = si.gen_instance(20261124 + si.TAG_SEED[tag], nv, na, nb)
        cands, pmat, rects, vehs, tgts = p_table(inst)
        stations = build_stations(inst, cands, pmat)
        sol = {k: stations[k] for v, seq in tasks.items()
               for k in [(v, a) for a in seq]}
        pair = {}
        for v, seq in tasks.items():
            for a in seq:
                pair.setdefault(a, []).append(v)
        dc = DistCache(rects=rects)
        v0 = {v: np.asarray(vehs[v], float) for v in range(nv)}
        m, _, _ = eval_config(sol, dc, tasks=tasks, pair=pair, v0=v0, tgts=tgts)
        tgt_dict = {i: tuple(t) for i, t in enumerate(tgts)}
        assign = {v: [(a, tuple(float(x) for x in sol[(v, a)]))
                      for a in seq] for v, seq in tasks.items()}
        obs = simulate_generic(assign, tgt_dict, {v: tuple(v0[v]) for v in tasks},
                               rects=rects)
        mk = max(obs.values())
        diff = abs(m - mk)
        ok = diff < 1e-9
        ok_all &= ok
        print(f"{tag}: eval_config {m:.6f} | 事件仿真 {mk:.6f} | "
              f"差 {diff:.2e} s | {'OK' if ok else '不一致!'}")
    print("=" * 72)
    print("全部一致" if ok_all else "存在不一致,需要排查")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
