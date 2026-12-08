
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any

from .config import settings
from .data_access import load_cities
from .llm import parse_json
from .models import Issue, TripRequest
from .nlu import parse_offline
from .tools import ToolOutcome, call_tool, tool_manual


@dataclass
class AgentResult:
    key: str
    value: Any
    note: str
    calls: list[dict] = field(default_factory=list)
    payload: dict = field(default_factory=dict)


class BaseAgent:
    name: str = ""
    label: str = ""
    key: str = ""
    artifact_tool: str = ""
    tools: tuple[str, ...] = ()
    instruction: str = ""

    def context(self, state: dict) -> dict:
        raise NotImplementedError

    def system_prompt(self) -> str:
        manual = tool_manual(self.tools) if self.tools else "无可用工具，直接输出结果"
        return (
            f"[ROLE:{self.name}]\n"
            f"你是行程规划团队里的{self.label}。{self.instruction}\n"
            f"可用工具：\n{manual}\n"
            "每一步只输出一个 JSON 对象，不要输出解释性文字。\n"
            '要调用工具：{"thought":"判断","tool":"工具名","args":{...}}\n'
            '任务完成：{"done":true,"note":"一句话结果"}'
        )

    def build(self, decision: dict, outcomes: list[ToolOutcome], state: dict) -> tuple[Any, str]:
        chosen = next((o for o in reversed(outcomes) if o.tool == self.artifact_tool), None)
        chosen = chosen or (outcomes[-1] if outcomes else None)
        if chosen is None:
            raise ValueError(f"{self.label} 未产出结果")
        note = str(decision.get("note") or chosen.note)
        return chosen.artifact, note

    def run(self, state: dict, llm) -> AgentResult:
        ctx = self.context(state)
        outcomes: list[ToolOutcome] = []
        calls: list[dict] = []
        decision: dict = {}

        for _ in range(settings.max_tool_steps):
            decision = parse_json(llm.chat(self.system_prompt(), json.dumps(ctx, ensure_ascii=False)))
            tool = str(decision.get("tool") or "")
            if tool and tool in self.tools:
                out = call_tool(tool, decision.get("args") or {}, state)
                outcomes.append(out)
                calls.append({"tool": tool, "args": decision.get("args") or {}, "note": out.note})
                ctx = dict(ctx)
                ctx["tool_result"] = out.payload
                continue
            if tool and tool not in self.tools:
                ctx = dict(ctx)
                ctx["tool_result"] = {"error": f"工具 {tool} 不可用，可选：{list(self.tools)}"}
                continue
            break

        value, note = self.build(decision, outcomes, state)
        payload = outcomes[-1].payload if outcomes else {}
        return AgentResult(self.key, value, note, calls, payload)


class RequirementAgent(BaseAgent):
    name = "requirement"
    label = "需求 Agent"
    key = "request"
    instruction = "把用户的一句中文出行需求抽取成结构化字段，目的地未说明时默认成都。"

    def context(self, state: dict) -> dict:
        return {"text": state["text"], "known_cities": sorted(load_cities())}

    def system_prompt(self) -> str:
        return (
            f"[ROLE:{self.name}]\n"
            "你是需求抽取器。输出 JSON，字段：origin(出发城市，可为空), destination, days(1-10), "
            "people(1-10), budget(数字), preferences(数组，取值仅限 美食/古建/自然/博物馆/街区/购物), "
            "pace(轻松/标准/紧凑)。只输出 JSON，不要解释。\n"
            '示例：{"request":{"origin":"广州","destination":"成都","days":3,"people":2,'
            '"budget":6500,"preferences":["美食","古建"],"pace":"轻松"}}'
        )

    def build(self, decision: dict, outcomes: list[ToolOutcome], state: dict) -> tuple[Any, str]:
        data = decision.get("request")
        req = TripRequest.from_dict(data) if isinstance(data, dict) else parse_offline(state["text"])
        return req, f"解析出 {req.summary()}"


class PoiAgent(BaseAgent):
    name = "poi"
    label = "目的地 Agent"
    key = "pool"
    artifact_tool = "search_poi"
    tools = ("search_poi", "search_notes")
    instruction = "召回目的地的候选景点池，并检索当地游玩笔记作为取舍依据。"

    def context(self, state: dict) -> dict:
        return {
            "request": state["artifacts"]["request"].to_dict(),
            "plan_mode": state.get("plan_mode", "normal"),
        }


class HotelAgent(BaseAgent):
    name = "hotel"
    label = "住宿 Agent"
    key = "hotel"
    artifact_tool = "search_hotel"
    tools = ("search_hotel", "search_notes")
    instruction = "按预算反推每晚可承受价位，选一家具体酒店，优先满足预算而不是档次。"

    def context(self, state: dict) -> dict:
        req: TripRequest = state["artifacts"]["request"]
        return {
            "request": req.to_dict(),
            "plan_mode": state.get("plan_mode", "normal"),
            "nights": max(req.days - 1, 0),
            "rooms": math.ceil(req.people / 2),
        }


class IntercityAgent(BaseAgent):
    name = "intercity"
    label = "交通 Agent"
    key = "intercity"
    artifact_tool = "estimate_intercity"
    tools = ("estimate_intercity",)
    instruction = "估算城际往返的交通方式、耗时与总价，出发地缺失时如实说明。"

    def context(self, state: dict) -> dict:
        return {"request": state["artifacts"]["request"].to_dict()}


class RouteAgent(BaseAgent):
    name = "route"
    label = "路线 Agent"
    key = "itinerary"
    artifact_tool = "build_route"
    tools = ("build_route", "search_notes")
    instruction = "在候选池、酒店、交通三者齐备后生成逐日行程，预算吃紧时用 economy 模式。"

    def context(self, state: dict) -> dict:
        req: TripRequest = state["artifacts"]["request"]
        return {
            "request": req.to_dict(),
            "plan_mode": state.get("plan_mode", "normal"),
            "pool_size": len(state["artifacts"].get("pool") or []),
            "hotel": state["artifacts"].get("hotel"),
            "intercity": state["artifacts"].get("intercity"),
        }


class BudgetAgent(BaseAgent):
    name = "budget"
    label = "预算 Agent"
    key = "budget"
    artifact_tool = "summarize_budget"
    tools = ("summarize_budget",)
    instruction = "按统一口径汇总行程花费，不得自行改动行程。"

    def context(self, state: dict) -> dict:
        return {
            "request": state["artifacts"]["request"].to_dict(),
            "plan_mode": state.get("plan_mode", "normal"),
        }


class CheckAgent(BaseAgent):
    name = "check"
    label = "校验 Agent"
    key = "issues"
    artifact_tool = "validate_plan"
    tools = ("validate_plan",)
    instruction = "用确定性校验层复核当前行程，如实报告阻断问题，不做主观判断。"

    def context(self, state: dict) -> dict:
        return {
            "request": state["artifacts"]["request"].to_dict(),
            "plan_mode": state.get("plan_mode", "normal"),
        }


class CriticAgent(BaseAgent):
    name = "critic"
    label = "评审 Agent"
    key = "verdict"
    tools = ("min_budget",)
    instruction = (
        "阅读校验结论，判断是否需要返工。返工时给出重做方向：hotel 表示先降住宿档位，"
        "route 表示重排行程；已到返工上限或经济档仍超预算时接受并标注降级。"
    )

    def context(self, state: dict) -> dict:
        req: TripRequest = state["artifacts"]["request"]
        issues: list[Issue] = state["artifacts"].get("issues") or []
        errors = [i for i in issues if i.level == "error"]
        it = state["artifacts"].get("itinerary")
        return {
            "request": req.to_dict(),
            "plan_mode": state.get("plan_mode", "normal"),
            "repair_round": state.get("repair_round", 0),
            "max_repair": settings.max_repair,
            "errors": [{"kind": i.kind, "message": i.message} for i in errors],
            "warns": [i.message for i in issues if i.level == "warn"],
            "error_count": len(errors),
            "budget_total": getattr(it.budget, "total", 0.0) if it else 0.0,
            "user_budget": req.budget,
        }

    def build(self, decision: dict, outcomes: list[ToolOutcome], state: dict) -> tuple[Any, str]:
        issues: list[Issue] = state["artifacts"].get("issues") or []
        errors = [i for i in issues if i.level == "error"]
        kinds = {i.kind for i in errors}
        minimal = next((o.payload.get("minimal") for o in outcomes if o.tool == "min_budget"), 0)
        rounds = state.get("repair_round", 0)

        verdict = decision.get("verdict") if isinstance(decision.get("verdict"), dict) else {}
        status = str(verdict.get("status") or ("repair" if errors else "accept"))
        hint = str(verdict.get("hint") or "route")
        reason = str(verdict.get("reason") or "")
        degraded = bool(verdict.get("degraded"))

        if not errors:
            status, hint, degraded = "accept", "", False
            reason = reason or "全部硬约束通过"
        elif status == "repair" and rounds >= settings.max_repair:
            status, degraded = "accept", True
            reason = reason or f"已返工 {rounds} 轮仍未满足约束，降级输出"
        elif status == "repair" and "超预算" in kinds and state.get("plan_mode") == "economy":
            status, degraded = "accept", True
            reason = f"已降至经济档仍超预算，本行程最低需约 ¥{minimal:g}"

        result = {
            "status": status,
            "hint": hint if status == "repair" else "",
            "reason": reason,
            "degraded": degraded,
        }
        note = reason or ("接受" if status == "accept" else f"返工：重做 {hint}")
        if status == "repair":
            note = f"第 {rounds + 1} 轮返工，重做 {hint}｜{reason}"
        return result, note


AGENTS: dict[str, BaseAgent] = {
    agent.name: agent
    for agent in (
        RequirementAgent(),
        PoiAgent(),
        HotelAgent(),
        IntercityAgent(),
        RouteAgent(),
        BudgetAgent(),
        CheckAgent(),
        CriticAgent(),
    )
}

KEY_TO_AGENT = {agent.key: agent.name for agent in AGENTS.values()}
AGENT_ORDER = list(AGENTS)
