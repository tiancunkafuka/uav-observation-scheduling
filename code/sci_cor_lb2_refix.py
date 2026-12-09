# -*- coding: utf-8 -*-
"""
sci_cor_lb2_refix.py — 用修复后的 sci_lb2 重算 15 个 COR 独立实例的
LB1/LB2(2026-12-08 τ_min 方位角 bug + 条件失效网格回退修复之后)。

旧进程在修复前启动,LB2/LB1 无效(曾出现 UB < LB2 负间隙);UB 由
GA+CP-SAT 独立管线产生,有效,予以保留。本脚本只重算 LB 部分:
  读 results/instances/cor_*.json → alert_stats(修复版) + lb2_solve
  → 与旧 JSON 的 UB/cp/cp_opt 合并 → 重算 gap → 写 sci_cor_lb2_refix.json。

用法:python sci_cor_lb2_refix.py [tag:k]  # 可选:只跑某规模某实例
"""
import json
import os
import sys
import time

import numpy as np

import sci_lb2 as lb2m
import sci_instances as si

HERE = os.path.dirname(os.path.abspath(__file__))
RESDIR = os.path.join(HERE, "..", "results")
SIZES = {"Sc": (8, 5, 5), "Mc": (15, 10, 6), "Lc": (30, 20, 8)}
N_INST = 5

OUT = os.path.join(RESDIR, "sci_cor_lb2_refix.json")
OLD = os.path.join(RESDIR, "sci_cor_instances.json")


def main():
    sel = sys.argv[1] if len(sys.argv) > 1 else None
    old = json.load(open(OLD, encoding="utf-8"))
    out = {}
    for tag, (nv, na, nb) in SIZES.items():
        rows = []
        for k in range(N_INST):
            if sel and f"{tag}:{k}" not in sel and sel != tag:
                continue
            inst = si.load_instance(os.path.join(
                si.INSTDIR, f"cor_{tag}_{k}_{nv}v_{na}a_{nb}b.json"))
            t0 = time.time()
            print(f"\n[{tag} {k}] 重算 LB (修复后代码)...", flush=True)
            stats, pmin, rects, vehs, tgts = lb2m.alert_stats(inst)
            lb2, link, chains = lb2m.lb2_solve(inst, stats, pmin, nv, na,
                                               time_limit=60.0)
            lb1 = float(max(s["q"] for s in stats))
            oldrow = old[tag][k] if k < len(old.get(tag, [])) else {}
            row = {"seed": oldrow.get("seed"),
                   "lb1": round(lb1, 4), "lb2": round(lb2, 4),
                   "ub": oldrow.get("ub"), "cp": oldrow.get("cp"),
                   "cp_opt": oldrow.get("cp_opt"),
                   "rel_gap_pct": round((oldrow["ub"] - lb2) / lb2 * 100.0, 2)
                   if oldrow.get("ub") else None,
                   "t_s": oldrow.get("t_s"),
                   "lb_refix_s": round(time.time() - t0, 1)}
            print(f"  LB1 {lb1:.4f} | LB2 {lb2:.4f} | 旧UB {oldrow.get('ub')} "
                  f"| 新gap {row['rel_gap_pct']}% | {row['lb_refix_s']} s",
                  flush=True)
            rows.append(row)
        if rows:
            out[tag] = rows
            with open(OUT, "w", encoding="utf-8") as f:
                json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"\n写入 {OUT}")


if __name__ == "__main__":
    main()
