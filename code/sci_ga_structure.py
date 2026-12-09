# -*- coding: utf-8 -*-
"""
sci_ga_structure.py — GA 结构生成（短缺区制补短板实验，2026-12-08）。

背景：Table 5 的 Lc 实例上，原结构池（贪心 + 扰动 + LB2 引导）漏掉了
朴素基线打乱重启找到的更好结构（管线 24.2299 s vs 基线 20.0086 s），
论文将 "GA-based structure generation" 列为 future work。本脚本兑现该
承诺：在指派层上用遗传算法生成结构池，再走原有后处理（连续细化 +
逐结构 CP-SAT 证书），协议与原管线完全一致，仅替换结构池来源。

设计：
  基因组  = 每预警一个 (v1, v2) 车对（每车容量 2，每预警恰好 2 车）；
  解码    = tasks {v: [a,...]}，双班车顺序按 p + link 转移感知规则（与
            贪心池一致的局部最优规则）；
  适应度  = 站位固定在 (v,a) p-argmin 的 eval_config makespan
            （站位与结构无关 → 全部结构共享同一站位表，距离缓存复用，
             评估极快）；静态死锁结构 → inf 剔除；
  初始化  = 贪心池 + LB2 引导 + 朴素基线打乱重启 + 随机结构；
  交叉    = 逐预警继承双亲之一的车对（均匀交叉）+ 容量修复；
  变异    = 换搭档（pmat 偏置）/ 两预警换车 / 随机重建；
  选择    = 锦标赛（k=3）+ 精英保留；
  后处理  = 全程唯一结构 Top-N → local_search 连续细化 → 最优 CP-SAT 证书。

输出 results/sci_ga_structure.json：每实例 GA 终值、细化值、证书状态，
并与论文值 / 朴素基线 / LB1 / LB2 对比。
"""
import json
import os
import time

import numpy as np

import common as cm
from sci_boundary_arc import boundary_points, slew_at, observable_open
from sci_cont_sched import DistCache, eval_config, local_search
from sci_cpsat_compare import exact_dist_matrix
from sci_inst_sched import (p_table, greedy_structures, link_costs,
                            structure_deadlock, certify_structure)
import sci_instances as si
from sci_baseline_greedy import baseline_structures

HERE = os.path.dirname(os.path.abspath(__file__))
RESDIR = os.path.join(HERE, "..", "results")

# GA 参数
POP = 80          # 种群
GENS = 60         # 代数上限（连续 GENS_STALL 代无改进提前停止）
GENS_STALL = 15
N_TOP = 8         # 连续细化结构数
P_CROSS = 0.7
P_MUT = 0.3
TOUR = 3
ELITE = 4
# 后处理协议（与原管线 run_scarce_with_lb2 一致）
LS_ITERS = 1
LS_SWEEPS = 15
CERT_LIMIT = 120.0


# ----------------------------------------------------------------------
# 基因组：解码 / 修复 / 初始化
# ----------------------------------------------------------------------
def usage_counts(genome, nv):
    """每车被指派次数（基因组 = na 个 (v1,v2) 车对）。"""
    cnt = np.zeros(nv, dtype=int)
    for v1, v2 in genome:
        cnt[v1] += 1
        cnt[v2] += 1
    return cnt


def decode(genome, pmat, link):
    """基因组 → tasks {v: [a,...]}；双班车顺序按 p + link 转移感知。"""
    tasks = {}
    for a, (v1, v2) in enumerate(genome):
        tasks.setdefault(v1, []).append(a)
        tasks.setdefault(v2, []).append(a)
    for v in list(tasks):
        seq = tasks[v]
        if len(seq) == 2:
            a, b = seq
            c_ab = pmat[v, a] + (link[a, b] if link is not None else 0.0)
            c_ba = pmat[v, b] + (link[b, a] if link is not None else 0.0)
            tasks[v] = [a, b] if c_ab <= c_ba else [b, a]
        else:
            tasks[v] = [min(seq)] if len(seq) == 1 else seq
    return tasks


def repair(genome, pmat, rng):
    """容量修复：每车至多 2 任务。超容车辆在"替换收益"最大的位置被替换。"""
    genome = [list(p) for p in genome]
    nv, na = pmat.shape
    while True:
        cnt = usage_counts(genome, nv)
        over = [v for v in range(nv) if cnt[v] > 2]
        if not over:
            break
        v = over[0]
        # 找含 v 且替换收益（pmat 下降）最大的位置与替补
        best = None
        for a, (v1, v2) in enumerate(genome):
            if v not in (v1, v2):
                continue
            keep = v1 if v2 == v else v2
            cand = [u for u in range(nv) if u != keep and cnt[u] < 2]
            if not cand:
                continue
            p_old = pmat[v, a]
            gain = max(p_old - pmat[u, a] for u in cand)
            if best is None or gain > best[0]:
                best = (gain, a, keep, v)
        if best is None:
            # 无可替换位置（不应发生：2na <= 2nv 保证容量可满足）
            raise RuntimeError("repair failed: no feasible replacement")
        _, a, keep, _ = best
        cand = [u for u in range(nv) if u != keep and usage_counts(genome, nv)[u] < 2]
        weights = np.exp(-pmat[cand, a] / 1.0)
        weights /= weights.sum()
        u = int(cand[rng.choice(len(cand), p=weights)])
        genome[a] = sorted((keep, u))
    return [tuple(p) for p in genome]


def random_genome(nv, na, pmat, rng):
    """随机可行结构：每预警随机 2 车（pmat 偏置）+ 修复。"""
    pairs = []
    cnt = np.zeros(nv, dtype=int)
    for a in range(na):
        cand = [v for v in range(nv) if cnt[v] < 2]
        w = np.exp(-pmat[cand, a] / 1.0)
        w /= w.sum()
        v1 = int(cand[rng.choice(len(cand), p=w)])
        cnt[v1] += 1
        cand = [v for v in range(nv) if v != v1 and cnt[v] < 2]
        w = np.exp(-pmat[cand, a] / 1.0)
        w /= w.sum()
        v2 = int(cand[rng.choice(len(cand), p=w)])
        cnt[v2] += 1
        pairs.append(sorted((v1, v2)))
    return repair(pairs, pmat, rng)


def crossover(g1, g2, pmat, rng):
    """均匀交叉：逐预警继承双亲之一的车对 + 容量修复。"""
    child = [tuple(p1 if rng.random() < 0.5 else p2) for p1, p2 in zip(g1, g2)]
    return repair(child, pmat, rng)


def mutate(g, pmat, rng):
    """变异（三选一）：换搭档 / 两预警换车 / 随机重建。"""
    nv, na = pmat.shape
    g = [list(p) for p in g]
    op = rng.integers(3)
    if op == 0:
        # 换搭档：随机预警，换掉 p 更大的那辆车（pmat 偏置选替补）
        a = int(rng.integers(na))
        v1, v2 = g[a]
        v_out = v1 if pmat[v1, a] >= pmat[v2, a] else v2
        keep = v1 if v_out == v2 else v2
        cnt = usage_counts(g, nv)
        cand = [u for u in range(nv) if u != keep and cnt[u] < 2]
        if cand:
            w = np.exp(-pmat[cand, a] / 1.0)
            w /= w.sum()
            g[a] = sorted((keep, int(cand[rng.choice(len(cand), p=w)])))
    elif op == 1:
        # 两预警换车：a 的一辆车与 b 的一辆车交换后修复
        a, b = rng.choice(na, size=2, replace=False)
        va = int(rng.choice(2))
        vb = int(rng.choice(2))
        g[a][va], g[b][vb] = g[b][vb], g[a][va]
        g[a] = sorted(g[a])
        g[b] = sorted(g[b])
        if g[a][0] == g[a][1] or g[b][0] == g[b][1]:
            g = [list(p) for p in repair([tuple(p) for p in g], pmat, rng)]
    else:
        # 随机重建
        return random_genome(nv, na, pmat, rng)
    return repair(g, pmat, rng)


def init_population(pmat, rng, inst, cands, nv, na, tag, link=None,
                    chains=None):
    """初始种群：贪心池 + LB2 引导 + 朴素基线打乱重启 + 随机。"""
    pop = []
    seen = set()
    key_of = lambda g: tuple(sorted(g))

    def add(tasks):
        g = tuple(sorted((min(p1, p2), max(p1, p2))
                         for p1, p2 in _tasks_to_pairs(tasks)))
        if len(g) == na and key_of(g) not in seen:
            seen.add(key_of(g))
            pop.append(g)

    # 贪心池 + 扰动变体
    structs = greedy_structures(pmat, rng, n_var=4, link=link)
    for t in structs:
        add(t)
    # LB2 引导结构（若给出链覆盖）
    if chains is not None:
        from sci_inst_sched import lb2_guided_structure
        add(lb2_guided_structure(pmat, chains))
    # 朴素基线打乱重启（Table 5 的 baseline；种子与 sci_baseline_greedy
    # 一致以复现其结构——Lc 上它找到 20.0086 s 而原结构池漏掉）
    rng_b = np.random.default_rng(20261125 + si.TAG_SEED[tag])
    for m, t in baseline_structures(inst, cands, pmat, rng_b):
        add(t)
    # 随机补齐
    tries = 0
    while len(pop) < POP and tries < POP * 20:
        add(decode(random_genome(nv, na, pmat, rng), pmat, link))
        tries += 1
    return pop


def _tasks_to_pairs(tasks):
    """tasks {v: [a,...]} → [(v1,v2),...] 每预警车对（基因组形式）。"""
    pairs = {}
    for v, seq in tasks.items():
        for a in seq:
            pairs.setdefault(a, []).append(v)
    return [(pairs[a][0], pairs[a][1]) for a in sorted(pairs)]


# ----------------------------------------------------------------------
# 适应度与 GA 主循环
# ----------------------------------------------------------------------
def build_stations(inst, cands, pmat):
    """每 (v,a) 的 p-argmin 站位（全部结构共享）。"""
    vehs = np.array(inst["vehicles"], dtype=float)
    tgts = [tuple(t) for t in inst["targets"]]
    rects = np.array(inst["buildings"], dtype=float)
    nv, na = pmat.shape
    st = {}
    for v in range(nv):
        for a in range(na):
            C = cands[a]
            dmat = exact_dist_matrix(vehs[v].reshape(1, 2), C, rects=rects)[0][0]
            f = dmat / cm.VEH_SPEED + slew_at(C, tgts[a])
            st[(v, a)] = C[int(np.argmin(f))]
    return st


def fitness(genome, pmat, link, stations, dc, v0, tgts):
    tasks = decode(genome, pmat, link)
    if structure_deadlock(tasks):
        return np.inf, tasks
    pair = {}
    for v, seq in tasks.items():
        for a in seq:
            pair.setdefault(a, []).append(v)
    m, _, _ = eval_config(stations, dc, tasks=tasks, pair=pair, v0=v0, tgts=tgts)
    return m, tasks


def run_ga(inst, tag, nv, na, lb2=None, chains=None, seed_off=0):
    """GA 结构生成 + 后处理。返回结果 dict。"""
    t0 = time.time()
    cands, pmat, rects, vehs, tgts = p_table(inst)
    link = link_costs(cands, pmat, rects, tgts)
    rng = np.random.default_rng(20261125 + si.TAG_SEED[tag] + seed_off)
    stations = build_stations(inst, cands, pmat)
    dc = DistCache(rects=rects)
    v0 = {v: np.asarray(vehs[v], float) for v in range(nv)}

    pop = init_population(inst=inst, pmat=pmat, rng=rng, cands=cands,
                          nv=nv, na=na, tag=tag, link=link, chains=chains)
    # 初始评估
    fits = [fitness(g, pmat, link, stations, dc, v0, tgts)[0] for g in pop]
    best = min(fits)
    best_gen = np.argmin(fits)
    # 全程唯一结构档案（用于后处理细化）
    archive = {}
    for g, f in zip(pop, fits):
        if np.isfinite(f):
            archive.setdefault(tuple(g), f)

    stall = 0
    t_eval = 0.0
    for gen in range(GENS):
        # 精英 + 锦标赛生成子代
        newpop = [pop[i] for i in np.argsort(fits)[:ELITE]]
        while len(newpop) < POP:
            ia = int(min(rng.integers(POP, size=TOUR), key=lambda i: fits[i]))
            ib = int(min(rng.integers(POP, size=TOUR), key=lambda i: fits[i]))
            if rng.random() < P_CROSS:
                child = crossover(pop[ia], pop[ib], pmat, rng)
            else:
                child = pop[ia]
            if rng.random() < P_MUT:
                child = mutate(child, pmat, rng)
            newpop.append(child)
        pop = newpop
        t1 = time.time()
        fits = [fitness(g, pmat, link, stations, dc, v0, tgts)[0] for g in pop]
        t_eval += time.time() - t1
        for g, f in zip(pop, fits):
            if np.isfinite(f):
                archive.setdefault(tuple(g), f)
        m = min(fits)
        if m < best - 1e-12:
            best = m
            stall = 0
            print(f"  GA 代 {gen:3d}: 新最优 {best:.4f} s", flush=True)
        else:
            stall += 1
            if stall >= GENS_STALL:
                print(f"  GA 代 {gen:3d}: 连续 {stall} 代无改进，停止", flush=True)
                break
    print(f"  GA 结束: 最优 {best:.4f} s | 种群评估 {t_eval:.1f} s | "
          f"档案 {len(archive)} 个唯一结构", flush=True)

    # 后处理：档案按适应度取 Top-N → 连续细化 → 最优结构 CP-SAT 证书
    top = sorted(archive.items(), key=lambda kv: kv[1])[:N_TOP]
    best_ref = np.inf
    best_tasks = None
    best_st1 = None
    best_cp = (np.inf, False)
    n_refined = 0
    for gi, (g, fm) in enumerate(top):
        tasks = decode(list(g), pmat, link)
        sol0 = {k: stations[k] for v, seq in tasks.items() for k in
                [(v, a) for a in seq]}
        pair = {}
        for v, seq in tasks.items():
            for a in seq:
                pair.setdefault(a, []).append(v)
        st1, m1 = local_search(sol0, dc, tasks=tasks, pair=pair, v0=v0,
                               tgts=tgts, rects=rects,
                               iters=LS_ITERS, max_sweeps=LS_SWEEPS)
        n_refined += 1
        if m1 < best_ref:
            best_ref, best_tasks, best_st1 = m1, tasks, st1
        print(f"  [细化 {gi + 1}/{len(top)}] 固定站 {fm:.4f} → 连续 "
              f"{m1:.4f} s", flush=True)
    # 证书：细化最优结构
    m_cp, cp_opt = certify_structure(inst, best_tasks, best_st1,
                                     time_limit=CERT_LIMIT)
    m_final = min(best_ref, m_cp) if cp_opt else best_ref
    print(f"  最优结构细化 {best_ref:.4f} s | CP-SAT "
          f"{'OPT ' + format(m_cp, '.4f') if cp_opt else '未证'} | "
          f"总用时 {time.time() - t0:.1f} s", flush=True)
    return {"ga_fixed": best, "refined": best_ref,
            "cp_value": m_cp if cp_opt else None, "cp_opt": cp_opt,
            "final": m_final, "n_archive": len(archive),
            "n_refined": n_refined, "t_total_s": round(time.time() - t0, 1),
            "best_tasks": {str(v): best_tasks[v] for v in best_tasks}}


def main():
    print("=" * 72)
    print("GA 结构生成实验（短缺区制）— 结构池补短板")
    print("=" * 72)
    out = {}
    paper = {"Sc": 14.9290, "Mc": 18.1020, "Lc": 24.2299}
    for tag, nv, na, nb in [("Sc", 8, 5, 5), ("Mc", 15, 10, 6),
                            ("Lc", 30, 20, 8)]:
        inst = si.gen_instance(20261124 + si.TAG_SEED[tag], nv, na, nb)
        si.save_instance(inst, os.path.join(si.INSTDIR,
                                            f"inst_{tag}_{nv}v_{na}a_{nb}b.json"))
        print(f"\n[{tag}] {nv} 车 × {na} 预警 × {nb} 建筑 "
              f"(seed={inst['seed']})", flush=True)
        # LB2 下界（若可快速获得）
        lb2, chains = None, None
        try:
            import sci_lb2 as lb2m
            stats, pmin, rects, vehs, tgts = lb2m.alert_stats(inst)
            lb2, _, chains = lb2m.lb2_solve(inst, stats, pmin, nv, na)
            print(f"  LB2 = {lb2:.4f} s | 链覆盖 {sorted(chains)}", flush=True)
        except Exception as e:
            print(f"  LB2 计算跳过: {e}", flush=True)
        res = run_ga(inst, tag, nv, na, lb2=lb2, chains=chains)
        res.update({"paper": paper[tag], "lb2": lb2})
        out[tag] = res
        if res["cp_opt"]:
            print(f"  [{tag}] GA 终值 {res['final']:.4f} s vs 论文 "
                  f"{paper[tag]:.4f} s → "
                  f"{'改进 ' + format(paper[tag] - res['final'], '.4f') if res['final'] < paper[tag] else '无改进'} s")
        else:
            print(f"  [{tag}] GA 细化 {res['refined']:.4f} s vs 论文 "
                  f"{paper[tag]:.4f} s（CP-SAT 未证）")
        # 逐实例增量保存（长跑中断不丢已完成结果）
        with open(os.path.join(RESDIR, "sci_ga_structure.json"), "w",
                  encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
    with open(os.path.join(RESDIR, "sci_ga_structure.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"\n结果已写入 results/sci_ga_structure.json")


if __name__ == "__main__":
    main()
