# -*- coding: utf-8 -*-
"""
sci_ga_multiseed.py — GA 结构生成多种子稳定性（2026-12-08）。

主实验 seed_off=0 的结果在 results/sci_ga_structure.json；本脚本对
seed_off ∈ {1,2,3} 各跑一遍完整 GA（初始化/交叉/变异的随机流不同，
协议与主实验一致），后处理只做 Top-4 连续细化（跳过 CP-SAT 证书，
证书已在主实验对最优结构证出）。输出 results/sci_ga_multiseed.json：
每实例每种子 GA 固定站最优 + 细化最优，用于报告种子间方差。
"""
import json
import os
import time

import numpy as np

import common as cm
import sci_instances as si
from sci_boundary_arc import slew_at
from sci_cont_sched import DistCache, local_search
from sci_ga_structure import (POP, GENS, GENS_STALL, LS_ITERS, LS_SWEEPS,
                              build_stations, crossover, decode, fitness,
                              init_population, mutate, p_table, link_costs)

HERE = os.path.dirname(os.path.abspath(__file__))
RESDIR = os.path.join(HERE, "..", "results")
SIZES = {"Sc": (8, 5, 5), "Mc": (15, 10, 6), "Lc": (30, 20, 8)}
N_TOP = 4


def ga_one_seed(inst, tag, nv, na, seed_off, save_tasks=False):
    cands, pmat, rects, vehs, tgts = p_table(inst)
    link = link_costs(cands, pmat, rects, tgts)
    rng = np.random.default_rng(20261125 + si.TAG_SEED[tag] + seed_off)
    stations = build_stations(inst, cands, pmat)
    dc = DistCache(rects=rects)
    v0 = {v: np.asarray(vehs[v], float) for v in range(nv)}
    pop = init_population(pmat=pmat, rng=rng, inst=inst, cands=cands,
                          nv=nv, na=na, tag=tag, link=link)
    fits = [fitness(g, pmat, link, stations, dc, v0, tgts)[0] for g in pop]
    best = min(fits)
    archive = {}
    for g, f in zip(pop, fits):
        if np.isfinite(f):
            archive.setdefault(tuple(g), f)
    stall = 0
    for gen in range(GENS):
        newpop = [pop[i] for i in np.argsort(fits)[:4]]
        while len(newpop) < POP:
            ia = int(min(rng.integers(POP, size=3), key=lambda i: fits[i]))
            ib = int(min(rng.integers(POP, size=3), key=lambda i: fits[i]))
            child = crossover(pop[ia], pop[ib], pmat, rng) \
                if rng.random() < 0.7 else pop[ia]
            if rng.random() < 0.3:
                child = mutate(child, pmat, rng)
            newpop.append(child)
        pop = newpop
        fits = [fitness(g, pmat, link, stations, dc, v0, tgts)[0] for g in pop]
        for g, f in zip(pop, fits):
            if np.isfinite(f):
                archive.setdefault(tuple(g), f)
        m = min(fits)
        if m < best - 1e-12:
            best = m
            stall = 0
        else:
            stall += 1
            if stall >= GENS_STALL:
                break
    top = sorted(archive.items(), key=lambda kv: kv[1])[:N_TOP]
    best_ref = np.inf
    best_tasks = None
    for g, fm in top:
        tasks = decode(list(g), pmat, link)
        sol0 = {k: stations[k] for v, seq in tasks.items()
                for k in [(v, a) for a in seq]}
        pair = {}
        for v, seq in tasks.items():
            for a in seq:
                pair.setdefault(a, []).append(v)
        st1, m1 = local_search(sol0, dc, tasks=tasks, pair=pair, v0=v0,
                               tgts=tgts, rects=rects,
                               iters=LS_ITERS, max_sweeps=LS_SWEEPS)
        if m1 < best_ref:
            best_ref, best_tasks = m1, tasks
    if save_tasks:
        return float(best), float(best_ref), {str(v): best_tasks[v]
                                              for v in best_tasks}
    return float(best), float(best_ref)


def main():
    import sys
    # 用法:python sci_ga_multiseed.py [tag] [seed_min] [seed_max]
    args = sys.argv[1:]
    tag = args[0] if args else None
    s_min = int(args[1]) if len(args) > 1 else 1
    s_max = int(args[2]) if len(args) > 2 else 3
    tags = [tag] if tag else list(SIZES)
    print("=" * 72)
    print(f"GA 多种子稳定性({tags}, seed_off = {s_min}..{s_max};"
          f"协议同主实验)")
    print("=" * 72)
    out = {}
    for tag in tags:
        nv, na, nb = SIZES[tag]
        inst = si.gen_instance(20261124 + si.TAG_SEED[tag], nv, na, nb)
        print(f"\n[{tag}] {nv} 车 × {na} 预警", flush=True)
        rows = []
        for so in range(s_min, s_max + 1):
            t0 = time.time()
            b, r, tk = ga_one_seed(inst, tag, nv, na, so, save_tasks=True)
            rows.append({"seed_off": so, "ga_fixed": b, "refined": r,
                         "t_s": round(time.time() - t0, 1),
                         "best_tasks": tk})
            print(f"  seed_off={so}: GA {b:.4f} | 细化 {r:.4f} | "
                  f"{rows[-1]['t_s']} s", flush=True)
        out[tag] = rows
        vals = [r["refined"] for r in rows]
        print(f"  [{tag}] 细化值 {min(vals):.4f}–{max(vals):.4f} "
              f"(极差 {max(vals) - min(vals):.4f} s)", flush=True)
        with open(os.path.join(RESDIR, "sci_ga_multiseed.json"), "w",
                  encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
    print("\n写入 results/sci_ga_multiseed.json")


if __name__ == "__main__":
    main()
