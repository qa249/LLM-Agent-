
from __future__ import annotations

import json
import time

from .agents import AGENTS, AgentResult
from .config import settings
from .llm import ChatLLM, build_llm, parse_json

ARTIFACT_ORDER = ["request", "pool", "hotel", "intercity", "itinerary", "budget", "issues", "verdict"]
REPAIR_DROP = ("itinerary", "budget", "issues", "verdict")

SUPERVISOR_SYSTEM = (
    "[ROLE:supervisor]\n"
    "你是多智能体行程规划团队的总调度。根据已完成的产物，决定下一步由哪个 Agent 执行。\n"
    "产物顺序：request(需求) → pool(候选景点) → hotel(酒店) → intercity(城际交通) → "
    "itinerary(行程) → budget(预算) → issues(校验结论) → verdict(评审结论)。\n"
    "规则：\n"
    "1. 缺哪个产物就派对应 Agent，已完成的不要重复；\n"
    "2. verdict.status 为 repair 时，按 verdict.hint 指定的方向先重做；\n"
    "3. verdict.status 为 accept 且全部产物齐备时输出 FINISH；\n"
    "4. budget 或 issues 缺失时不得直接进入 critic。\n"
    "可选 Agent：\n"
    + "\n".join(f"- {a.name}: {a.label}，产出 {a.key}，可用工具 {list(a.tools) or '无'}" for a in AGENTS.values())
    + '\n只输出 JSON：{"next":"Agent 名或 FINISH","reason":"一句话理由"}'
)


def new_state(text: str) -> dict:
    return {
        "text": text,
        "artifacts": {},
        "history": [],
        "trace": [],
        "plan_mode": "normal",
        "repair_round": 0,
        "round": 0,
        "error": "",
        "llm_label": "",
    }


def supervisor_context(state: dict) -> dict:
    have = [k for k in ARTIFACT_ORDER if k in state["artifacts"]]
    verdict = state["artifacts"].get("verdict") or {}
    return {
        "have": have,
        "missing": [k for k in ARTIFACT_ORDER if k not in state["artifacts"]],
        "plan_mode": state["plan_mode"],
        "repair_round": state["repair_round"],
        "round": state["round"],
        "max_round": settings.max_rounds,
        "verdict": verdict,
        "hint": verdict.get("hint", ""),
    }


def decide(state: dict, llm: ChatLLM) -> dict:
    try:
        raw = llm.chat(SUPERVISOR_SYSTEM, json.dumps(supervisor_context(state), ensure_ascii=False))
        data = parse_json(raw)
    except Exception as exc:
        return {"next": "FINISH", "reason": f"调度失败：{exc}"}
    nxt = str(data.get("next") or "FINISH").strip()
    if nxt not in AGENTS and nxt != "FINISH":
        nxt = "FINISH"
    return {"next": nxt, "reason": str(data.get("reason") or "")[:160]}


def _apply(state: dict, result: AgentResult) -> None:
    state["artifacts"][result.key] = result.value
    state["history"].append(
        {"agent": result.key, "note": result.note, "calls": [c["tool"] for c in result.calls]}
    )
    if result.key != "verdict":
        return
    verdict = result.value or {}
    if verdict.get("status") == "repair":
        state["repair_round"] += 1
        state["plan_mode"] = "economy"
        drop = list(REPAIR_DROP)
        if verdict.get("hint") == "hotel":
            drop.append("hotel")
        elif verdict.get("hint") == "poi":
            drop.append("pool")
        for key in drop:
            state["artifacts"].pop(key, None)
    elif verdict.get("degraded"):
        it = state["artifacts"].get("itinerary")
        if it is not None:
            it.degraded_note = str(verdict.get("reason") or "")


def run_pipeline(text: str, use_llm: bool = False, llm: ChatLLM | None = None) -> tuple[dict, list[dict]]:
    model = llm or build_llm(use_llm)
    state = new_state(text)
    state["llm_label"] = model.label
    runs: dict[str, int] = {}
    fails: dict[str, int] = {}

    for round_no in range(1, settings.max_rounds + 1):
        state["round"] = round_no
        decision = decide(state, model)
        state["trace"].append(
            {
                "round": round_no,
                "actor": "Supervisor",
                "next": decision["next"],
                "reason": decision["reason"],
                "ms": 0,
                "tools": [],
                "key": "",
            }
        )
        if decision["next"] == "FINISH":
            break

        agent = AGENTS[decision["next"]]
        started = time.perf_counter()
        try:
            result = agent.run(state, model)
        except Exception as exc:
            fails[agent.name] = fails.get(agent.name, 0) + 1
            state["trace"][-1].update(
                {"actor": agent.label, "ms": 0, "reason": f"执行失败：{exc}"}
            )
            if fails[agent.name] >= 2:
                state["error"] = f"{agent.label} 连续失败：{exc}"
                break
            continue

        elapsed = int((time.perf_counter() - started) * 1000)
        runs[agent.name] = runs.get(agent.name, 0) + 1
        _apply(state, result)
        state["trace"][-1].update(
            {
                "actor": agent.label,
                "ms": elapsed,
                "reason": result.note,
                "tools": [c["tool"] for c in result.calls],
                "key": result.key,
            }
        )
        if runs[agent.name] > settings.max_agent_runs:
            state["error"] = f"{agent.label} 重复执行超过上限，疑似调度死循环"
            break
    else:
        state["error"] = f"达到最大调度轮次 {settings.max_rounds}，流程未收敛"

    if "itinerary" not in state["artifacts"] and not state["error"]:
        state["error"] = "未能生成行程"
    return state, state["trace"]
