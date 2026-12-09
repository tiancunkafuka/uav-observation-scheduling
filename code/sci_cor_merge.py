# -*- coding: utf-8 -*-
"""
sci_cor_merge.py — 合并 COR 独立实例最终结果(2026-12-09)。

输入:
  results/sci_cor_instances.json   旧 JSON(UB/cp/cp_opt/t_s 有效, LB 无效)
  results/sci_cor_lb2_refix.json   修复后 LB1/LB2/新 gap
  results/sci_cor_lc5.json         Lc-5 补跑的 UB/cp
输出:
  results/sci_cor_instances_final.json  逐实例完整行 + 每规模汇总统计
  控制台打印论文表格 LaTeX 片段
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESDIR = os.path.join(HERE, "..", "results")
TAGS = ["Sc", "Mc", "Lc"]


def stats(rows):
    gaps = [r["rel_gap_pct"] for r in rows]
    ubs = [r["ub"] for r in rows]
    lbs = [r["lb2"] for r in rows]
    return {"gap_mean": round(float(np.mean(gaps)), 2),
            "gap_median": round(float(np.median(gaps)), 2),
            "gap_std": round(float(np.std(gaps)), 2),
            "gap_worst": round(float(max(gaps)), 2),
            "ub_min": round(float(min(ubs)), 4),
            "ub_max": round(float(max(ubs)), 4),
            "lb2_min": round(float(min(lbs)), 4),
            "lb2_max": round(float(max(lbs)), 4),
            "opt_count": sum(1 for r in rows if r["cp_opt"])}


def main():
    old = json.load(open(os.path.join(RESDIR, "sci_cor_instances.json"),
                         encoding="utf-8"))
    refix = json.load(open(os.path.join(RESDIR, "sci_cor_lb2_refix.json"),
                           encoding="utf-8"))
    lc5 = None
    p5 = os.path.join(RESDIR, "sci_cor_lc5.json")
    if os.path.exists(p5):
        lc5 = json.load(open(p5, encoding="utf-8"))

    final = {}
    for tag in TAGS:
        rows = []
        for k, r in enumerate(refix.get(tag, [])):
            row = dict(r)
            row["ub"] = old[tag][k]["ub"] if k < len(old.get(tag, [])) \
                else None
            row["cp"] = old[tag][k]["cp"] if k < len(old.get(tag, [])) \
                else None
            row["cp_opt"] = old[tag][k]["cp_opt"] \
                if k < len(old.get(tag, [])) else None
            row["t_s"] = old[tag][k]["t_s"] if k < len(old.get(tag, [])) \
                else None
            if tag == "Lc" and k == 4 and lc5:
                row["seed"] = lc5["seed"]
                row["ub"] = lc5["ub"]
                row["cp"] = lc5["cp"]
                row["cp_opt"] = lc5["cp_opt"]
                row["t_s"] = lc5["t_s"] + row.get("lb_refix_s", 0)
            row["rel_gap_pct"] = round(
                (row["ub"] - row["lb2"]) / row["lb2"] * 100.0, 2)
            rows.append(row)
        final[tag] = {"rows": rows, "summary": stats(rows)}
    with open(os.path.join(RESDIR, "sci_cor_instances_final.json"), "w",
              encoding="utf-8") as f:
        json.dump(final, f, ensure_ascii=False, indent=1)

    # 打印论文表格 LaTeX 片段
    print("\n==== LaTeX 逐实例表(可并入 tab:random 或新表) ====")
    print("\\begin{tabular}{@{}llrrrrr@{}}\\toprule")
    print("Inst. & seed & UB & LB2 & gap(\\%) & OPT & t(s) \\\\ \\midrule")
    for tag in TAGS:
        for k, r in enumerate(final[tag]["rows"]):
            opt = "$\\checkmark$" if r["cp_opt"] else "---"
            print(f"{tag} {k+1} & {r['seed']} & {r['ub']:.4f} & "
                  f"{r['lb2']:.4f} & {r['rel_gap_pct']:.2f} & {opt} & "
                  f"{r['t_s']:.0f} \\\\")
        if tag != TAGS[-1]:
            print("\\addlinespace")
    print("\\bottomrule\\end{tabular}")

    print("\n==== 汇总统计 ====")
    for tag in TAGS:
        s = final[tag]["summary"]
        print(f"{tag}: gap 均值 {s['gap_mean']:.2f}% | 中位 {s['gap_median']:.2f}% "
              f"| 标准差 {s['gap_std']:.2f}% | 最差 {s['gap_worst']:.2f}% | "
              f"UB {s['ub_min']:.4f}–{s['ub_max']:.4f} | "
              f"LB2 {s['lb2_min']:.4f}–{s['lb2_max']:.4f} | "
              f"OPT {s['opt_count']}/5")
    print("\n写入 results/sci_cor_instances_final.json")


if __name__ == "__main__":
    main()
