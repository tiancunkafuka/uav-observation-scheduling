# -*- coding: utf-8 -*-
"""
sci_baseline_greedy.py — 随机算例朴素基线：贪心最近指派（无连续细化）。

Table 4 补基线列用：与管线共享同一候选站位表 p(i,a)（弧优化），但
① 指派用朴素贪心（按 p 升序逐对抢车，5 个随机顺序重启取最优）；
② 站位固定为 p-argmin 候选，不做连续局部搜索；
③ 无 LB2 引导、无结构池扰动、无逐结构证书。
衡量"去掉方法后的朴素对手"——管线超过它的部分即方法贡献。
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sci_inst_sched import p_table
from sci_cont_sched import DistCache, eval_config
from sci_boundary_arc import slew_at
from sci_cpsat_compare import exact_dist_matrix
import sci_instances as si

HERE = os.path.dirname(os.path.abspath(__file__))
RESDIR = os.path.join(HERE, "..", "results")
RESTARTS = 5


def baseline_structures(inst, cands, pmat, rng):
    """贪心指派（多随机重启）→ [(makespan, tasks), ...] 全部可行候选。
    站位固定 p-argmin 候选，无细化。"""
    nv, na = pmat.shape
    rects = np.array(inst["buildings"], dtype=float)
    vehs = np.array(inst["vehicles"], dtype=float)
    tgts = [tuple(t) for t in inst["targets"]]
    dc = DistCache(rects=rects)
    v0 = {v: np.asarray(vehs[v], float) for v in range(nv)}
    out = []
    # 变体 0：全单任务（宽裕区制 nv >= 2na 的自然朴素选择，容量 1 就近两车）
    for allow_double in ([False, True] if nv >= 2 * na else [True]):
        for rep in range(RESTARTS):
            cap = np.full(nv, 2 if allow_double else 1)
            assign = {a: [] for a in range(na)}
            order = list(range(na))
            if rep:
                rng.shuffle(order)
            pairs = [(pmat[v, a] + (rng.normal(0, 0.25) if rep else 0.0),
                      v, a)
                     for a in order for v in range(nv)]
            pairs.sort()
            for _, v, a in pairs:
                if len(assign[a]) < 2 and cap[v] > 0:
                    assign[a].append(v)
                    cap[v] -= 1
            if not all(len(assign[a]) == 2 for a in range(na)):
                continue
            tasks = {v: sorted([a for a in range(na) if v in assign[a]],
                               key=lambda a: pmat[v, a])
                     for v in range(nv) if cap[v] < 2}
            stations = {}
            for v, seq in tasks.items():
                for a in seq:
                    C = cands[a]
                    dmat = exact_dist_matrix(vehs[v].reshape(1, 2), C,
                                             rects=rects)[0][0]
                    f = dmat / 3.0 + slew_at(C, tgts[a])
                    stations[(v, a)] = C[int(np.argmin(f))]
            pair = {}
            for v, seq in tasks.items():
                for a in seq:
                    pair.setdefault(a, []).append(v)
            m, _, _ = eval_config(stations, dc, tasks=tasks, pair=pair,
                                  v0=v0, tgts=tgts)
            out.append((m, tasks))
    return out


def greedy_baseline(inst, cands, pmat, rng):
    """贪心指派（多随机重启）→ 最优 makespan（朴素基线值）。"""
    return min(m for m, _ in baseline_structures(inst, cands, pmat, rng))


def main():
    print("=" * 72)
    print("随机算例朴素基线：贪心最近指派（无细化、无 LB2 引导）")
    print("=" * 72)
    out = {}
    for tag, nv, na, nb in [("S", 10, 5, 5), ("M", 25, 10, 6),
                            ("L", 50, 20, 8), ("Sc", 8, 5, 5),
                            ("Mc", 15, 10, 6), ("Lc", 30, 20, 8)]:
        inst = si.load_instance(os.path.join(
            si.INSTDIR, f"inst_{tag}_{nv}v_{na}a_{nb}b.json"))
        t0 = time.time()
        cands, pmat, _, _, _ = p_table(inst)
        rng = np.random.default_rng(20261125 + si.TAG_SEED.get(tag, 0))
        m = greedy_baseline(inst, cands, pmat, rng)
        out[tag] = {"makespan": m, "t_sec": round(time.time() - t0, 1)}
        print(f"{tag} ({nv}v {na}a): 贪心基线 {m:.4f} s | "
              f"{out[tag]['t_sec']} s", flush=True)
    with open(os.path.join(RESDIR, "sci_baseline_greedy.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\n对比（管线终值见 sci_experiments_log）:")


if __name__ == "__main__":
    main()
