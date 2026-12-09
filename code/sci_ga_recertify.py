# -*- coding: utf-8 -*-
"""
sci_ga_recertify.py — 多种子新最优的 CP-SAT 证书(2026-12-08)。

对 sci_ga_multiseed_sc.json(Sc 种子 1-3,14.0144)与
sci_ga_multiseed_extra.json(Mc 种子 7,8.8354)的最优结构做
structure-pinned CP-SAT 证书(580 s 限时,协议同 sci_ga_structure 主实验),
并输出结果 JSON。
"""
import json
import os
import time

import numpy as np

import sci_instances as si
from sci_ga_structure import build_stations, p_table
from sci_inst_sched import certify_structure

HERE = os.path.dirname(os.path.abspath(__file__))
RESDIR = os.path.join(HERE, "..", "results")
LIMIT = 580.0
SIZES = {"Sc": (8, 5, 5), "Mc": (15, 10, 6)}


def main():
    jobs = [
        ("Sc", os.path.join(RESDIR, "sci_ga_multiseed_sc.json"), "1"),
        ("Mc", os.path.join(RESDIR, "sci_ga_multiseed_extra.json"), "7"),
    ]
    out = {}
    for tag, path, seed_key in jobs:
        nv, na, nb = SIZES[tag]
        d = json.load(open(path, encoding="utf-8"))
        tasks = {int(v): seq for v, seq in d[seed_key]["best_tasks"].items()}
        inst = si.gen_instance(20261124 + si.TAG_SEED[tag], nv, na, nb)
        cands, pmat, rects, vehs, tgts = p_table(inst)
        stations = build_stations(inst, cands, pmat)
        sol = {k: stations[k] for v, seq in tasks.items()
               for k in [(v, a) for a in seq]}
        print(f"[{tag}] seed={seed_key} 连续值 "
              f"{d[seed_key]['refined']:.4f} s, 开始证书...", flush=True)
        t0 = time.time()
        m_cp, cp_opt = certify_structure(inst, tasks, sol, time_limit=LIMIT)
        row = {"seed": seed_key, "continuous": d[seed_key]["refined"],
               "cp_value": m_cp if cp_opt else None, "cp_opt": cp_opt,
               "t_s": round(time.time() - t0, 1)}
        out[tag] = row
        print(f"[{tag}] CP-SAT: {m_cp:.4f} s OPT={cp_opt} "
              f"({row['t_s']} s)", flush=True)
        with open(os.path.join(RESDIR, "sci_ga_recertify.json"), "w",
                  encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
    print("写入 results/sci_ga_recertify.json")


if __name__ == "__main__":
    main()
