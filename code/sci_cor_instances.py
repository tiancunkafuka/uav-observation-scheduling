# -*- coding: utf-8 -*-
"""
sci_cor_instances.py — COR 修订:稀缺区制独立实例扩充实验(2026-12-08)。

审稿意见问题五:稀缺区制只有 3 个代表性实例,且"同实例多种子"不等于
"独立实例"。本脚本对每个规模(Sc/Mc/Lc)生成 5 个全新独立实例(种子与
头条实例不同),每个实例跑完整 GA 管线(结构生成 + 细化 + LB2 + 最优
结构 CP-SAT 证书,协议与主实验一致),输出逐实例 UB/LB/gap/时间,并
汇总均值/中位数/标准差/最差。结果写入 sci_cor_instances.json。
"""
import json
import os
import time

import numpy as np

import sci_instances as si
from sci_boundary_arc import slew_at
from sci_cont_sched import DistCache, eval_config, local_search
from sci_cpsat_compare import exact_dist_matrix
from sci_ga_multiseed import ga_one_seed
from sci_ga_structure import p_table, build_stations, link_costs
from sci_inst_sched import certify_structure

HERE = os.path.dirname(os.path.abspath(__file__))
RESDIR = os.path.join(HERE, "..", "results")
SIZES = {"Sc": (8, 5, 5), "Mc": (15, 10, 6), "Lc": (30, 20, 8)}
N_INST = 5           # 每规模独立实例数
BASE_SEED = 20261201  # 与头条实例(20261128-30)错开的种子族
CERT_LIMIT = 240.0


def run_one(inst, tag, nv, na, nb, seed):
    """单实例完整 GA 管线。返回 dict。"""
    t0 = time.time()
    import sci_lb2 as lb2m
    stats, pmin, rects, vehs, tgts = lb2m.alert_stats(inst)
    lb2, _, chains = lb2m.lb2_solve(inst, stats, pmin, nv, na,
                                    time_limit=60.0)
    lb1 = float(max(s["q"] for s in stats))
    ga_best, refined, tasks = ga_one_seed(inst, tag, nv, na, 0,
                                          save_tasks=True)
    # 最优结构 CP-SAT 证书
    tasks = {int(v): seq for v, seq in tasks.items()}
    cands, pmat, _, _, _ = p_table(inst)
    stations = build_stations(inst, cands, pmat)
    sol = {k: stations[k] for v, seq in tasks.items()
           for k in [(v, a) for a in seq]}
    m_cp, cp_opt = certify_structure(inst, tasks, sol, time_limit=CERT_LIMIT)
    ub = min(refined, m_cp) if cp_opt else refined
    rel_gap = (ub - lb2) / lb2 * 100.0
    return {"seed": seed, "lb1": round(lb1, 4), "lb2": round(lb2, 4),
            "ub": round(ub, 4), "cp": round(m_cp, 4) if cp_opt else None,
            "cp_opt": cp_opt,
            "rel_gap_pct": round(rel_gap, 2),
            "t_s": round(time.time() - t0, 1)}


def main():
    out = {}
    for tag, (nv, na, nb) in SIZES.items():
        print(f"\n[{tag}] {nv} 车 × {na} 预警,{N_INST} 个独立实例", flush=True)
        rows = []
        for k in range(N_INST):
            seed = BASE_SEED + 100 * si.TAG_SEED[tag] + k
            inst = si.gen_instance(seed, nv, na, nb)
            si.save_instance(inst, os.path.join(
                si.INSTDIR, f"cor_{tag}_{k}_{nv}v_{na}a_{nb}b.json"))
            print(f"  实例 {k + 1}/{N_INST} (seed={seed})...", flush=True)
            r = run_one(inst, tag, nv, na, nb, seed)
            rows.append(r)
            print(f"    UB {r['ub']:.4f} | LB2 {r['lb2']:.4f} | "
                  f"gap {r['rel_gap_pct']:.1f}% | OPT={r['cp_opt']} | "
                  f"{r['t_s']} s", flush=True)
            out[tag] = rows
            with open(os.path.join(RESDIR, "sci_cor_instances.json"), "w",
                      encoding="utf-8") as f:
                json.dump(out, f, ensure_ascii=False, indent=1)
        gaps = [r["rel_gap_pct"] for r in rows]
        ubs = [r["ub"] for r in rows]
        print(f"  [{tag}] 汇总: gap 均值 {np.mean(gaps):.1f}% | "
              f"中位 {np.median(gaps):.1f}% | 标准差 {np.std(gaps):.1f}% | "
              f"最差 {max(gaps):.1f}% | UB {min(ubs):.4f}–{max(ubs):.4f} s",
              flush=True)
    print("\n写入 results/sci_cor_instances.json")


if __name__ == "__main__":
    main()
