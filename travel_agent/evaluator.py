
from __future__ import annotations

import json
import statistics
import time

from .baseline import run_baseline
from .config import DATA_DIR
from .data_access import load_pois
from .supervisor import run_pipeline
from .validator import validate


def _score(it, req, pool) -> dict:
    hotel_xy = (it.hotel["lat"], it.hotel["lon"])
    issues = validate(it, req, pool, hotel_xy)
    it.issues = issues
    errors = [i for i in issues if i.level == "error"]
    stops = sum(len(d.stops) for d in it.days)
    return {
        "feasible": len(errors) == 0,
        "errors": len(errors),
        "kinds": sorted({i.kind for i in errors}),
        "budget_dev": abs(it.budget.total - req.budget) / req.budget,
        "budget_usage": it.budget.total / req.budget,
        "over_budget": "超预算" in {i.kind for i in errors},
        "stops": stops,
        "per_day": stops / max(len(it.days), 1),
    }


def load_cases() -> list[dict]:
    return json.loads((DATA_DIR / "eval_cases.json").read_text(encoding="utf-8"))


def evaluate(verbose: bool = True) -> dict:
    cases = load_cases()
    all_pois = list(load_pois())
    rows: list[dict] = []

    for case in cases:
        text = case["text"]

        t0 = time.perf_counter()
        state, trace = run_pipeline(text)
        multi_ms = (time.perf_counter() - t0) * 1000
        m = _score(state["artifacts"]["itinerary"], state["artifacts"]["request"], state["artifacts"]["pool"])
        m["ms"] = multi_ms
        m["repairs"] = state.get("repair_round", 0)
        m["decisions"] = sum(1 for t in trace if t.get("next"))
        m["tools"] = sum(len(t.get("tools") or []) for t in trace)
        m["rag"] = sum(1 for t in trace if "search_notes" in (t.get("tools") or []))

        t0 = time.perf_counter()
        b_it = run_baseline(text)
        base_ms = (time.perf_counter() - t0) * 1000
        b = _score(b_it, b_it.request, all_pois)
        b["ms"] = base_ms
        b["repairs"] = 0
        b["decisions"] = 1
        b["tools"] = 0
        b["rag"] = 0

        rows.append(
            {
                "id": case["id"],
                "text": text,
                "request": state["artifacts"]["request"].summary(),
                "multi": m,
                "baseline": b,
                "trace": trace,
            }
        )

    def agg(key: str, side: str) -> float:
        return statistics.mean(r[side][key] for r in rows)

    def agg_feasible(key: str, side: str) -> float:
        vals = [r[side][key] for r in rows if r[side]["feasible"]]
        return statistics.mean(vals) if vals else float("nan")

    summary = {
        "cases": len(rows),
        "multi_feasible_rate": sum(r["multi"]["feasible"] for r in rows) / len(rows),
        "base_feasible_rate": sum(r["baseline"]["feasible"] for r in rows) / len(rows),
        "multi_avg_errors": agg("errors", "multi"),
        "base_avg_errors": agg("errors", "baseline"),
        "multi_budget_dev": agg_feasible("budget_dev", "multi"),
        "base_budget_dev": agg_feasible("budget_dev", "baseline"),
        "multi_budget_usage": agg_feasible("budget_usage", "multi"),
        "base_budget_usage": agg_feasible("budget_usage", "baseline"),
        "multi_over": sum(r["multi"]["over_budget"] for r in rows),
        "base_over": sum(r["baseline"]["over_budget"] for r in rows),
        "multi_avg_per_day": agg("per_day", "multi"),
        "base_avg_per_day": agg("per_day", "baseline"),
        "multi_avg_ms": agg("ms", "multi"),
        "base_avg_ms": agg("ms", "baseline"),
        "total_repairs": sum(r["multi"]["repairs"] for r in rows),
        "total_decisions": sum(r["multi"]["decisions"] for r in rows),
        "total_tool_calls": sum(r["multi"]["tools"] for r in rows),
        "total_rag_calls": sum(r["multi"]["rag"] for r in rows),
    }

    if verbose:
        print(f"评测用例：{summary['cases']} 条\n")
        print(f"{'用例':<5}{'多智能体':<12}{'单 Agent':<12}{'多智能体问题分布'}")
        print("-" * 62)
        for r in rows:
            mark_m = "✓可行" if r["multi"]["feasible"] else f"✗{r['multi']['errors']}项"
            mark_b = "✓可行" if r["baseline"]["feasible"] else f"✗{r['baseline']['errors']}项"
            kinds = ",".join(r["multi"]["kinds"]) or "-"
            print(f"{r['id']:<5}{mark_m:<12}{mark_b:<12}{kinds}")
        print("-" * 62)
        print(
            f"可行性率     多智能体 {summary['multi_feasible_rate']:.0%}"
            f"　基线 {summary['base_feasible_rate']:.0%}"
        )
        print(
            f"平均阻断问题 多智能体 {summary['multi_avg_errors']:.2f}"
            f"　基线 {summary['base_avg_errors']:.2f}"
        )
        print(
            f"预算利用率   多智能体 {summary['multi_budget_usage']:.0%}"
            f"　基线 {summary['base_budget_usage']:.0%}（可行样本）"
        )
        print(
            f"超预算用例   多智能体 {summary['multi_over']}/{summary['cases']}"
            f"　基线 {summary['base_over']}/{summary['cases']}"
        )
        print(
            f"日均景点数   多智能体 {summary['multi_avg_per_day']:.1f}"
            f"　基线 {summary['base_avg_per_day']:.1f}"
        )
        print(
            f"平均耗时     多智能体 {summary['multi_avg_ms']:.0f}ms"
            f"　基线 {summary['base_avg_ms']:.0f}ms"
        )
        print(
            f"调度与工具   共 {summary['total_decisions']} 次调度决策、"
            f"{summary['total_tool_calls']} 次工具调用、{summary['total_rag_calls']} 次 RAG 检索"
        )
        print(f"触发返工     共 {summary['total_repairs']} 轮")

    return {"rows": rows, "summary": summary}


if __name__ == "__main__":
    evaluate()
