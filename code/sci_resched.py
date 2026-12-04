# -*- coding: utf-8 -*-
"""
sci_resched.py — B1 部分重调度实验（故障场景 × 冻结/全量两臂）。

基调度 = 重播种连续最优 10.3521 s（sci_reseed_rescue.json）：
  V3: T1→T3 @ (15.0431,87.0794)/(16.7656,88.6589)；V5: T1 @ (50,93)；
  V1: T3 @ (15,14)；V2: T2 @ (72.7036,1.5058)；V4: T2 @ (88.0478,70.8003)

场景 1：V3（双班车）在 t=0 故障 → 受影响 = {T1, T3} 及 {V1, V5}；
        冻结 V2/V4（T2 不动）。可行新结构（无环）：
          A: V1: T1→T3, V5: T1→T3
          B: V1: T3→T1, V5: T3→T1
场景 2：V2（单任务车）在 t=0 故障 → 受影响 = {T2}（V4 为搭档）；
        T2 的新覆盖 = {V4+V1} / {V4+V5} / {V1+V5}（单任务，无顺序问题），
        冻结其余全部。

每场景两臂：
  部分重调度：只优化受影响 (v,a) 站位（movable 子集），其余冻结；
  全量重优化：全部站位可动。
指标：makespan、重分配任务数、被移动站位总位移 Σ|Δs|（稳定度）、耗时。
"""
import os
import time

import numpy as np

import common as cm
from sci_cont_sched import DistCache, eval_config, feasible, local_search

HERE = os.path.dirname(os.path.abspath(__file__))
RESDIR = os.path.join(HERE, "..", "results")

BASE_TASKS = {"V1": ["T3"], "V2": ["T2"], "V3": ["T1", "T3"],
              "V4": ["T2"], "V5": ["T1"]}
BASE_STATIONS = {
    ("V1", "T3"): (15.0, 14.0),
    ("V2", "T2"): (72.7, 1.5),
    ("V3", "T1"): (15.0431, 87.0794),
    ("V3", "T3"): (16.7656, 88.6589),
    ("V4", "T2"): (88.1, 70.8),
    ("V5", "T1"): (50.0, 93.0),
}
BASE_OPT = 10.3521


def pair_of(tasks):
    pair = {}
    for v, seq in tasks.items():
        for a in seq:
            pair.setdefault(a, []).append(v)
    return pair


def structure_deadlock(tasks):
    """静态死锁检测（时序无关）：每车指向当前任务；某预警的两个伙伴
    都指向它 → 联合开始并推进；无可推进且仍有未完成预警 → 死锁。
    eval_config 的不动点语义对环结构给有限值，simulate 判 Deadlock——
    环结构必须剔除（2026-11-27 修复）。"""
    seq = {v: list(s) for v, s in tasks.items()}
    idx = {v: 0 for v in seq}
    while True:
        progressed = False
        by_alert = {}
        for v, s in seq.items():
            if idx[v] < len(s):
                by_alert.setdefault(s[idx[v]], []).append(v)
        for a, vs in by_alert.items():
            if len(vs) >= 2:
                for v in vs[:2]:
                    idx[v] += 1
                progressed = True
        if not progressed:
            return any(idx[v] < len(seq[v]) for v in seq)
        if all(idx[v] >= len(seq[v]) for v in seq):
            return False


def stability(st_old, st_new, tasks_old, tasks_new):
    """结构稳定度（重分配任务数）与站位稳定度（Σ|Δs|）。"""
    n_move = 0
    for v, seq in tasks_new.items():
        for a in seq:
            if a not in tasks_old.get(v, []):
                n_move += 1
    tot_d = 0.0
    for k, s in st_new.items():
        if k in st_old:
            tot_d += float(np.hypot(s[0] - st_old[k][0], s[1] - st_old[k][1]))
        else:
            # 新任务站：以最近的旧站距离近似
            dmin = min(float(np.hypot(s[0] - q[0], s[1] - q[1]))
                       for q in st_old.values())
            tot_d += dmin
    return n_move, tot_d


def run_scenario(name, tasks, st, movable, dc, tag):
    """在结构 tasks 上，从站位 st 出发，只动 movable 子集做局部搜索。
    返回 (makespan, st_opt, t)。移动站位数按"活跃站位键"口径统计
    （活跃 = (v,a) 且 a ∈ tasks[v]；孤儿键不计）。死锁结构返回 inf。"""
    if structure_deadlock(tasks):
        print(f"  [{name}] 跳过（静态死锁：环状互等）", flush=True)
        return np.inf, st, (0, 0.0, 0.0)
    pair = pair_of(tasks)
    v0 = {v: cm.VINIT[cm.VNAMES.index(v)] for v in tasks}
    t0 = time.time()
    st_opt, m = local_search(st, dc, tasks=tasks, pair=pair, v0=v0,
                             movable=movable, iters=2, max_sweeps=30)
    dt = time.time() - t0
    n_mv, tot_d = stability(BASE_STATIONS, st_opt, BASE_TASKS, tasks)
    n_active = sum(len(seq) for seq in tasks.values())
    n_movable = sum(1 for (w, a) in movable if a in tasks.get(w, []))
    print(f"  [{name}] makespan = {m:.4f} s (基调度 {BASE_OPT}) | "
          f"重分配 {n_mv} 任务 | 站位总位移 {tot_d:.2f} m | "
          f"移动站位数 {n_movable}/{n_active} | {dt:.1f} s", flush=True)
    return m, st_opt, (n_mv, tot_d, dt)


def scenario_v3_fails(dc):
    """场景 1：双班车 V3 故障。受影响 {T1,T3}；冻结 V2/V4 的 T2。"""
    print("\n场景 1：V3 (T1→T3 双班车) t=0 故障", flush=True)
    st = {k: np.asarray(v, float) for k, v in BASE_STATIONS.items()}
    results = []
    checks = []
    # 结构 A：V1: T1→T3, V5: T1→T3
    tasksA = {"V1": ["T1", "T3"], "V2": ["T2"], "V4": ["T2"],
              "V5": ["T1", "T3"]}
    stA = dict(st)
    stA[("V1", "T1")] = np.array([15.0, 14.0])   # V1 从 v0 出发
    stA[("V5", "T3")] = np.array([50.0, 93.0])
    movable = {("V1", "T1"), ("V1", "T3"), ("V5", "T1"), ("V5", "T3")}
    m, st_opt, met = run_scenario("A 部分(冻结V2/V4)", tasksA, stA, movable,
                                  dc, "A-partial")
    if np.isfinite(m):
        results.append(("A 部分", m, met))
        checks.append(("A 部分", st_opt, tasksA, m))
    m, st_opt, met = run_scenario("A 全量", tasksA, stA, set(stA), dc,
                                  "A-full")
    if np.isfinite(m):
        results.append(("A 全量", m, met))
        checks.append(("A 全量", st_opt, tasksA, m))
    # 结构 B：V1: T3→T1, V5: T3→T1
    tasksB = {"V1": ["T3", "T1"], "V2": ["T2"], "V4": ["T2"],
              "V5": ["T3", "T1"]}
    stB = dict(st)
    stB[("V1", "T1")] = np.array([15.0, 14.0])
    stB[("V5", "T3")] = np.array([50.0, 93.0])
    m, st_opt, met = run_scenario("B 部分(冻结V2/V4)", tasksB, stB, movable,
                                  dc, "B-partial")
    if np.isfinite(m):
        results.append(("B 部分", m, met))
        checks.append(("B 部分", st_opt, tasksB, m))
    return results, checks


def scenario_v2_fails(dc):
    """场景 2：单任务车 V2 故障。受影响 {T2}；冻结其余。
    新任务挂链顺序两向都试。"""
    print("\n场景 2：V2 (T2) t=0 故障", flush=True)
    st = {k: np.asarray(v, float) for k, v in BASE_STATIONS.items()}
    results = []
    checks = []

    def try_cov(cov, orders):
        for tag2, ordmap in orders:
            tasks = {"V1": ["T3"], "V3": ["T1", "T3"], "V4": ["T2"],
                     "V5": ["T1"]}
            for v in cov:
                if "T2" not in tasks[v]:
                    tasks[v] = ordmap[v]
            # 恰好 2 车覆盖：不在 cov 的车撤出 T2（2026-11-27 修复：
            # 旧版 cov=("V1","V5") 时 V4 的 T2 未撤，T2 变 3 车覆盖，
            # 违反"每预警恰好 2 车"口径）
            for v in list(tasks):
                if "T2" in tasks[v] and v not in cov:
                    tasks[v].remove("T2")
                if not tasks[v]:
                    del tasks[v]
            stc = dict(st)
            for v in cov:
                if (v, "T2") not in stc:
                    stc[(v, "T2")] = np.array(cm.VINIT[cm.VNAMES.index(v)],
                                              dtype=float)
            movable = {(v, "T2") for v in cov}
            m, st_opt, met = run_scenario(f"T2={cov} {tag2}", tasks, stc,
                                          movable, dc, "cov")
            if not np.isfinite(m):
                continue
            results.append((f"T2={cov} {tag2}", m, met))
            if cov == ("V4", "V5") and tag2 == "V5后置":
                checks.append(("V2@0 部分", st_opt, tasks, m))
                m, st_opt, met = run_scenario("全量", tasks, stc, set(stc),
                                              dc, "full")
                if np.isfinite(m):
                    results.append(("全量", m, met))
                    checks.append(("V2@0 全量", st_opt, tasks, m))

    try_cov(("V4", "V1"), [("V1后置", {"V1": ["T3", "T2"]}),
                           ("V1前置", {"V1": ["T2", "T3"]})])
    try_cov(("V4", "V5"), [("V5后置", {"V5": ["T1", "T2"]}),
                           ("V5前置", {"V5": ["T2", "T1"]})])
    try_cov(("V1", "V5"), [("均后置", {"V1": ["T3", "T2"], "V5": ["T1", "T2"]}),
                           ("V1前置", {"V1": ["T2", "T3"], "V5": ["T1", "T2"]}),
                           ("V5前置", {"V1": ["T3", "T2"], "V5": ["T2", "T1"]}),
                           ("均前置", {"V1": ["T2", "T3"], "V5": ["T2", "T1"]})])
    return results, checks


def scenario_v3_fails_mid(dc):
    """场景 3：V3 在 T1 观测完成后故障（t≈1.55 s）。受影响只剩 {T3}。"""
    print("\n场景 3：V3 于 T1 完成后故障（仅 {T3} 受影响）", flush=True)
    st = {k: np.asarray(v, float) for k, v in BASE_STATIONS.items()}
    results = []
    checks = []
    for partner, ord2 in [("V5", ["T3"]), ("V2", ["T3"]), ("V4", ["T3"])]:
        tasks = {"V1": ["T3"], "V2": ["T2"], "V3": ["T1"], "V4": ["T2"],
                 "V5": ["T1"]}
        if partner in tasks and "T3" not in tasks[partner]:
            tasks[partner] = tasks[partner] + ["T3"]
        stc = dict(st)
        if (partner, "T3") not in stc:
            stc[(partner, "T3")] = np.array(cm.VINIT[cm.VNAMES.index(partner)],
                                            dtype=float)
        movable = {(partner, "T3")}
        m, st_opt, met = run_scenario(f"T3 由 {partner} 补位 部分", tasks,
                                      stc, movable, dc, "mid")
        if np.isfinite(m):
            results.append((f"T3 由 {partner} 补位", m, met))
            checks.append((f"T3 由 {partner} 补位", st_opt, tasks, m))
    return results, checks




# ---------------- 扩展故障场景（评审二轮：3 -> 8 场景） ----------------
# 2026-11-27 修复：旧版部分臂 movable = set(st.keys())（全键可动），
# 部分臂与全量臂完全等价，"部分=全量"是 bug 伪结论。修正为：
# 部分臂仅可动受影响预警的存活活跃站位键，其余冻结。
def scenario_extra_failures(dc):
    """V1/V4/V5 在 t=0 故障 + 两个双车同时故障组合。

    通用修复结构枚举：受影响预警 = 故障车的任务集；对每个受影响预警，
    从无故障且容量未满的车中选补位车；全部组合逐一跑部分/全量两臂。
    部分臂：仅可动受影响预警的活跃站位键（其余冻结）；
    全量臂：全部站位键可动。返回各臂最优结构与站位（供 simulate 交叉验证）。"""
    import itertools
    res = []

    def repair_structures(failed, affected):
        # 只删故障车的任务；健康搭档的覆盖保留，缺额按需补车。
        # 插入位置枚举前置/后置（2026-11-27 修复：仅后置时 V3+V2@0
        # 的两个合法结构都是环状互等死锁，前插是唯一出路）。
        tasks0 = {v: ([] if v in failed else list(seq))
                  for v, seq in BASE_TASKS.items()}
        combos = []

        def build(a_idx, tasks):
            if a_idx == len(affected):
                combos.append({v: list(seq) for v, seq in tasks.items()})
                return
            a = affected[a_idx]
            pair_now = pair_of(tasks)
            need = 2 - len(pair_now.get(a, []))
            if need < 0:
                return
            if need == 0:
                build(a_idx + 1, tasks)
                return
            cand = [v for v in cm.VNAMES if v not in failed
                    and len(tasks[v]) < 2 and a not in tasks[v]]
            import itertools as _it
            for pick in _it.combinations(cand, need):
                for inserts in _it.product([0, 1], repeat=len(pick)):
                    t2 = {w: list(seq) for w, seq in tasks.items()}
                    for v, front in zip(pick, inserts):
                        if front:
                            t2[v] = [a] + t2[v]
                        else:
                            t2[v] = t2[v] + [a]
                    build(a_idx + 1, t2)
        build(0, tasks0)
        # 去重
        uniq, seen = [], set()
        for t in combos:
            key = tuple(sorted((v, tuple(seq)) for v, seq in t.items()))
            if key not in seen:
                seen.add(key)
                uniq.append(t)
        return uniq

    def try_structure(failed, affected, name):
        combos = repair_structures(failed, affected)
        best_p = None   # 部分臂最优：(makespan, metrics, st_opt, tasks)
        best_f = None   # 全量臂最优：(makespan, metrics)
        for tasks in combos:
            # 合法性：每预警恰好 2 车（搭档 + 补位）
            pair = pair_of(tasks)
            if any(len(pair.get(a, [])) != 2 for a in pair):
                continue
            st = {k: np.asarray(v, float) for k, v in BASE_STATIONS.items()}
            st = {k: v for k, v in st.items() if k[1] in
                  [x for w, seq in tasks.items() for x in seq]}
            for w, seq in tasks.items():
                for a in seq:
                    if (w, a) not in st:
                        v0 = cm.VINIT[cm.VNAMES.index(w)]
                        st[(w, a)] = (v0.astype(float) if feasible(v0, a)
                                      else np.asarray((50.0, 50.0)))
            # 部分臂：仅可动受影响预警的活跃站位键（孤儿键与冻结键不可动）
            affected_set = set(affected)
            movable = {(w, a) for (w, a) in st
                       if a in affected_set and a in tasks.get(w, [])}
            m_p, st_p, met_p = run_scenario(f"{name} 部分", tasks, st,
                                            movable, dc, "x")
            if not np.isfinite(m_p):
                continue
            m_f, st_f, met_f = run_scenario(f"{name} 全量", tasks, st,
                                            set(st), dc, "x")
            if best_p is None or m_p < best_p[0]:
                best_p = (m_p, met_p, st_p, tasks)
            if best_f is None or m_f < best_f[0]:
                best_f = (m_f, met_f, st_f, tasks)
        return best_p, best_f

    cases = [
        (("V1",), ["T3"], "V1@0"),
        (("V4",), ["T2"], "V4@0"),
        (("V5",), ["T1"], "V5@0"),
        (("V3", "V2"), ["T1", "T3", "T2"], "V3+V2@0"),
        (("V1", "V4"), ["T3", "T2"], "V1+V4@0"),
    ]
    checks = []  # (name, st_opt, tasks, eval_makespan) 供 simulate 交叉验证
    for failed, affected, name in cases:
        try:
            best_p, best_f = try_structure(failed, affected, name)
            if best_p is not None:
                res.append((f"{name} 部分", best_p[0], best_p[1]))
                res.append((f"{name} 全量", best_f[0], best_f[1]))
                checks.append((f"{name} 部分", best_p[2], best_p[3], best_p[0]))
                checks.append((f"{name} 全量", best_f[2], best_f[3], best_f[0]))
        except Exception as e:
            print(f"  [{name}] 跳过: {type(e).__name__}: {e}", flush=True)
    return res, checks

def main():
    dc = DistCache()
    # 基调度复核
    st = {k: np.asarray(v, float) for k, v in BASE_STATIONS.items()}
    m0, _, _ = eval_config(st, dc, tasks=BASE_TASKS, pair=pair_of(BASE_TASKS))
    print(f"基调度复核: {m0:.4f} s (应 10.3521)", flush=True)
    extra_res, extra_checks = scenario_extra_failures(dc)
    r1, c1 = scenario_v3_fails(dc)
    r2, c2 = scenario_v2_fails(dc)
    r3, c3 = scenario_v3_fails_mid(dc)
    allres = r1 + r2 + r3 + extra_res
    checks = c1 + c2 + c3 + extra_checks
    print("\n" + "=" * 72)
    print("汇总（makespan / 重分配 / 总位移）:")
    for name, m, (n_mv, tot_d, dt) in allres:
        print(f"  {name:22s} {m:8.4f} s | {n_mv} 任务 | {tot_d:7.2f} m | "
              f"{dt:.1f} s")
    # simulate 交叉验证：Table 6 每个上报数字（部分+全量两臂）
    print("\nsimulate 交叉验证（eval vs simulate，应为 0 误差）:")
    import common as cm
    bestA = {"V1": [("T1", (15.0, 14.0)), ("T3", (15.0, 14.0))],
             "V2": [("T2", (72.7036, 1.5058))],
             "V4": [("T2", (88.0478, 70.8003))],
             "V5": [("T1", (50.0, 93.0)), ("T3", (50.0, 93.0))]}
    obs, _ = cm.simulate(bestA)
    print(f"  场景1 结构A(v0 站位): simulate = {max(obs.values()):.4f} "
          f"(eval 10.8296)")
    for name, st_opt, tasks, m_eval in checks:
        sched = {}
        for v, seq in tasks.items():
            sched[v] = [(a, (float(st_opt[(v, a)][0]),
                             float(st_opt[(v, a)][1]))) for a in seq]
        try:
            obs, _ = cm.simulate(sched)
            m_sim = max(obs.values())
            flag = "OK" if abs(m_sim - m_eval) < 1e-6 else "MISMATCH!"
            print(f"  {name}: simulate = {m_sim:.4f} (eval {m_eval:.4f}) "
                  f"[{flag}]")
        except Exception as e:
            print(f"  {name} simulate 失败: {type(e).__name__}: {e}")
    return allres


if __name__ == "__main__":
    main()
