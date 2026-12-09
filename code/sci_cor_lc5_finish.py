# -*- coding: utf-8 -*-
"""
sci_cor_lc5_finish.py — 补跑 Lc 实例 5(seed=20261805)的 GA + CP-SAT 部分。

2026-12-08 旧进程在该实例的 alert_stats 阶段被打断,UB 未产出。本脚本
只补 GA 管线(结构生成 + 细化 + 最优结构 CP-SAT 证书),协议与
sci_cor_instances.run_one 一致;LB 部分由 sci_cor_lb2_refix.py 负责。
结果写 results/sci_cor_lc5.json,由合并脚本并入主 JSON。
"""
import json
import os
import time

import sci_instances as si
from sci_ga_multiseed import ga_one_seed
from sci_ga_structure import p_table, build_stations
from sci_inst_sched import certify_structure

HERE = os.path.dirname(os.path.abspath(__file__))
RESDIR = os.path.join(HERE, "..", "results")
CERT_LIMIT = 240.0

TAG, K, NV, NA, NB = "Lc", 4, 30, 20, 8
SEED = 20261805


def main():
    inst = si.load_instance(os.path.join(
        si.INSTDIR, f"cor_{TAG}_{K}_{NV}v_{NA}a_{NB}b.json"))
    t0 = time.time()
    print(f"补跑 Lc 实例 5 (seed={SEED}): GA + CP-SAT 证书", flush=True)
    ga_best, refined, tasks = ga_one_seed(inst, TAG, NV, NA, 0,
                                          save_tasks=True)
    tasks = {int(v): seq for v, seq in tasks.items()}
    cands, pmat, _, _, _ = p_table(inst)
    stations = build_stations(inst, cands, pmat)
    sol = {k: stations[k] for v, seq in tasks.items()
           for k in [(v, a) for a in seq]}
    m_cp, cp_opt = certify_structure(inst, tasks, sol,
                                     time_limit=CERT_LIMIT)
    ub = min(refined, m_cp) if cp_opt else refined
    row = {"seed": SEED, "ub": round(ub, 4),
           "cp": round(m_cp, 4) if cp_opt else None, "cp_opt": cp_opt,
           "ga_best": round(ga_best, 4), "refined": round(refined, 4),
           "t_s": round(time.time() - t0, 1)}
    print(f"  GA {ga_best:.4f} → 细化 {refined:.4f} | "
          f"CP-SAT {m_cp if cp_opt else '无证'} | UB {ub:.4f} | "
          f"{row['t_s']} s", flush=True)
    with open(os.path.join(RESDIR, "sci_cor_lc5.json"), "w",
              encoding="utf-8") as f:
        json.dump(row, f, ensure_ascii=False, indent=1)
    print("写入 results/sci_cor_lc5.json", flush=True)


if __name__ == "__main__":
    main()
