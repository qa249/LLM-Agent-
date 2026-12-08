
from __future__ import annotations

import argparse
import json
import sys

from .evaluator import evaluate
from .llm import build_llm
from .render import render_itinerary, render_trace
from .supervisor import run_pipeline

DEMO_TEXTS = [
    "下周五到周日，从广州去成都玩三天，两个人，预算6500，喜欢吃的和古建筑，不想太赶",
    "从成都本地出发，一个人，两天，预算800，学生党，想多看点，主要想吃小吃",
]


def _to_json(state: dict) -> dict:
    it = state["artifacts"].get("itinerary")
    if it is None:
        return {"error": state.get("error", "未能生成行程"), "trace": state.get("trace", [])}
    return {
        "model": state.get("llm_label", ""),
        "request": it.request.to_dict(),
        "intercity": it.intercity,
        "hotel": it.hotel,
        "days": [
            {
                "day": d.index,
                "total_minutes": d.total_minutes,
                "stops": [s.__dict__ for s in d.stops],
            }
            for d in it.days
        ],
        "budget": it.budget.to_dict(),
        "issues": [i.__dict__ for i in it.issues],
        "verdict": state["artifacts"].get("verdict"),
        "feasible": it.feasible,
        "repair_round": state.get("repair_round", 0),
        "trace": state.get("trace", []),
    }


def run_one(text: str, args: argparse.Namespace) -> int:
    state, trace = run_pipeline(text, use_llm=args.llm)
    it = state["artifacts"].get("itinerary")
    if it is None:
        print(f"[错误] {state.get('error') or '未能生成行程'}")
        if trace:
            print(render_trace(trace))
        return 1

    if args.json:
        print(json.dumps(_to_json(state), ensure_ascii=False, indent=2))
        return 0

    print(render_itinerary(it))
    if not args.no_trace:
        print(render_trace(trace))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LLM 多智能体协作智能出行规划系统")
    parser.add_argument("text", nargs="*", help="自然语言出行需求")
    parser.add_argument("--demo", action="store_true", help="跑 2 个内置示例")
    parser.add_argument("--eval", action="store_true", help="跑评测集并与单 Agent 基线对比")
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    parser.add_argument("--llm", action="store_true", help="启用在线模型（需 OPENAI_API_KEY）")
    parser.add_argument("--no-trace", action="store_true", help="不打印协作轨迹")
    args = parser.parse_args(argv)

    if args.eval:
        evaluate()
        return 0

    model = build_llm(args.llm)
    print(f"[模型] {model.label}")
    if args.llm and model.label.startswith("离线"):
        print("[提示] 未检测到 OPENAI_API_KEY，已自动使用离线模拟器，交互契约与在线模型一致。")

    texts = [" ".join(args.text)] if args.text else []
    if args.demo or not texts:
        texts = DEMO_TEXTS

    for i, text in enumerate(texts, 1):
        if len(texts) > 1:
            print(f"\n{'#' * 64}\n# 示例 {i}\n{'#' * 64}")
        print(f"\n用户 > {text}\n")
        if run_one(text, args) != 0:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
