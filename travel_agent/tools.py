
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

from . import validator
from .config import settings
from .data_access import estimate_intercity, load_hotels, load_pois
from .planner import build_itinerary
from .rag import search_notes


@dataclass
class ToolOutcome:
    tool: str
    payload: dict = field(default_factory=dict)
    artifact: Any = None
    note: str = ""


TOOL_SPECS: dict[str, dict] = {
    "search_poi": {
        "desc": "按城市与偏好召回景点候选池",
        "args": {"city": "城市名", "preferences": "偏好数组，可为空"},
    },
    "search_hotel": {
        "desc": "按档次与价格上限筛选酒店",
        "args": {"level": "经济/舒适/高档", "max_price": "每晚价格上限，数字"},
    },
    "estimate_intercity": {
        "desc": "估算城际往返交通方式、耗时与费用",
        "args": {"origin": "出发城市", "destination": "目的城市", "people": "人数"},
    },
    "build_route": {
        "desc": "按约束生成逐日行程",
        "args": {"mode": "normal 或 economy"},
    },
    "summarize_budget": {
        "desc": "汇总行程五项花费与总计",
        "args": {},
    },
    "validate_plan": {
        "desc": "对当前行程做硬约束校验，返回阻断问题",
        "args": {},
    },
    "min_budget": {
        "desc": "估算还能成行的最低预算",
        "args": {},
    },
    "search_notes": {
        "desc": "检索旅行笔记与攻略片段，用于推荐理由与经验类问题",
        "args": {"query": "检索词"},
    },
}


def _req(state: dict):
    return state["artifacts"]["request"]


def _search_poi(state: dict, args: dict) -> ToolOutcome:
    city = str(args.get("city") or _req(state).destination)
    prefs = set(args.get("preferences") or _req(state).preferences or [])
    pool = [p for p in load_pois() if p.city == city]
    hit = [p for p in pool if prefs & set(p.tags) or p.type in prefs]
    ordered = hit + [p for p in pool if p not in hit] if prefs else pool
    return ToolOutcome(
        "search_poi",
        {"count": len(ordered), "items": [p.brief() for p in ordered]},
        ordered,
        f"{city}候选 {len(ordered)} 个（偏好命中 {len(hit)}，补充 {len(ordered) - len(hit)}）",
    )


def _search_hotel(state: dict, args: dict) -> ToolOutcome:
    level = str(args.get("level") or "舒适")
    max_price = args.get("max_price")
    hotels = list(load_hotels())
    if max_price is not None:
        try:
            cap = float(max_price)
        except (TypeError, ValueError):
            cap = None
        if cap:
            hotels = [h for h in hotels if h["price"] <= cap] or hotels
    same = [h for h in hotels if h["level"] == level]
    hotel = max(same, key=lambda h: h["rating"]) if same else max(hotels, key=lambda h: h["price"])
    return ToolOutcome(
        "search_hotel",
        dict(hotel),
        hotel,
        f"{hotel['level']}「{hotel['name']}」¥{hotel['price']}/晚",
    )


def _estimate_intercity(state: dict, args: dict) -> ToolOutcome:
    req = _req(state)
    info = estimate_intercity(
        str(args.get("origin") or req.origin),
        str(args.get("destination") or req.destination),
        int(args.get("people") or req.people),
    )
    return ToolOutcome("estimate_intercity", dict(info), info, info.get("note", ""))


def _build_route(state: dict, args: dict) -> ToolOutcome:
    req = _req(state)
    mode = str(args.get("mode") or state.get("plan_mode") or "normal")
    if mode not in ("normal", "economy"):
        mode = "normal"
    it = build_itinerary(
        req,
        state["artifacts"]["pool"],
        state["artifacts"]["hotel"],
        state["artifacts"]["intercity"],
        plan_mode=mode,
    )
    payload = {
        "mode": mode,
        "days": len(it.days),
        "stops": it.stop_count,
        "budget_total": it.budget.total,
        "plan": [
            {
                "day": d.index,
                "minutes": d.total_minutes,
                "stops": [f"{s.arrive}-{s.leave} {s.name}" for s in d.stops],
            }
            for d in it.days
        ],
    }
    return ToolOutcome("build_route", payload, it, f"排出 {len(it.days)} 天共 {it.stop_count} 个景点")


def _summarize_budget(state: dict, args: dict) -> ToolOutcome:
    it = state["artifacts"]["itinerary"]
    data = it.budget.to_dict()
    data["user_budget"] = _req(state).budget
    note = (
        f"交通 ¥{it.budget.transport:g} + 住宿 ¥{it.budget.hotel:g} + 门票 ¥{it.budget.tickets:g}"
        f" + 餐饮 ¥{it.budget.meals:g} + 市内 ¥{it.budget.local:g} = ¥{it.budget.total:g}"
    )
    return ToolOutcome("summarize_budget", data, data, note)


def _validate_plan(state: dict, args: dict) -> ToolOutcome:
    it = state["artifacts"]["itinerary"]
    hotel = state["artifacts"]["hotel"]
    issues = validator.validate(
        it, _req(state), state["artifacts"]["pool"], (hotel["lat"], hotel["lon"])
    )
    it.issues = issues
    errors = [i for i in issues if i.level == "error"]
    payload = {
        "errors": [{"kind": i.kind, "message": i.message} for i in errors],
        "warns": [i.message for i in issues if i.level == "warn"],
        "error_count": len(errors),
    }
    return ToolOutcome("validate_plan", payload, issues, f"{len(errors)} 个阻断问题")


def _min_budget(state: dict, args: dict) -> ToolOutcome:
    req = _req(state)
    inter = state["artifacts"].get("intercity") or {}
    cheapest = min((h["price"] for h in load_hotels()), default=0)
    nights = max(req.days - 1, 0)
    rooms = math.ceil(req.people / 2)
    meals = settings.meal_per_person_day.get(req.pace, 90.0) * req.people * req.days
    local = settings.local_transport_per_person_day * req.people * req.days
    value = round(float(inter.get("total", 0.0)) + cheapest * nights * rooms + meals + local, 1)
    return ToolOutcome("min_budget", {"minimal": value}, value, f"最低可成行预算约 ¥{value:g}")


def _search_notes(state: dict, args: dict) -> ToolOutcome:
    query = str(args.get("query") or "").strip()
    hits = search_notes(query)
    note = f"检索「{query}」命中 {len(hits)} 段笔记"
    return ToolOutcome("search_notes", {"hits": hits}, hits, note)


_HANDLERS: dict[str, Callable[[dict, dict], ToolOutcome]] = {
    "search_poi": _search_poi,
    "search_hotel": _search_hotel,
    "estimate_intercity": _estimate_intercity,
    "build_route": _build_route,
    "summarize_budget": _summarize_budget,
    "validate_plan": _validate_plan,
    "min_budget": _min_budget,
    "search_notes": _search_notes,
}


def call_tool(name: str, args: dict | None, state: dict) -> ToolOutcome:
    handler = _HANDLERS.get(name)
    if handler is None:
        return ToolOutcome(name, {"error": f"未知工具 {name}"}, None, f"未知工具 {name}")
    try:
        return handler(state, args or {})
    except Exception as exc:
        return ToolOutcome(name, {"error": str(exc)}, None, f"工具执行失败：{exc}")


def tool_manual(names: tuple[str, ...]) -> str:
    lines = []
    for name in names:
        spec = TOOL_SPECS[name]
        lines.append(f"- {name}: {spec['desc']}，参数 {spec['args']}")
    return "\n".join(lines)
