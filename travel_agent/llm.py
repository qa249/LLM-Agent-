
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Protocol

from .config import DEFAULT_BASE_URL, DEFAULT_MODEL, settings
from .nlu import parse_offline

ROLE_TAG = re.compile(r"\[ROLE:([a-z_]+)\]")


class ChatLLM(Protocol):
    label: str

    def chat(self, system: str, user: str) -> str:
        ...


def parse_json(text: str) -> dict:
    raw = (text or "").strip()
    raw = re.sub(r"^```[a-zA-Z]*", "", raw).strip()
    raw = raw.replace("```", "").strip()
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"模型未返回 JSON：{raw[:120]}")
    return json.loads(raw[start : end + 1])


class OpenAICompatLLM:
    def __init__(self, api_key: str, base_url: str, model: str) -> None:
        if not base_url.startswith(("http://", "https://")):
            raise ValueError(f"OPENAI_BASE_URL 必须是 http(s) 地址：{base_url}")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.label = f"在线模型 {model}"

    def chat(self, system: str, user: str) -> str:
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
            "stream": False,
        }
        last: Exception | None = None
        for attempt in range(1, settings.llm_retries + 1):
            try:
                return self._post(body)
            except urllib.error.HTTPError as exc:
                last = exc
                if exc.code in (408, 409, 429, 500, 502, 503, 504) and attempt < settings.llm_retries:
                    time.sleep(1.2 * attempt)
                    continue
                raise
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last = exc
                if attempt < settings.llm_retries:
                    time.sleep(1.2 * attempt)
                    continue
                raise
        raise RuntimeError(f"模型请求失败：{last}")

    def _post(self, body: dict) -> str:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(  # noqa: S310
            self.base_url + "/chat/completions",
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=settings.llm_timeout) as resp:  # noqa: S310
            payload = json.loads(resp.read().decode("utf-8"))
        message = payload["choices"][0]["message"]
        return message.get("content") or ""


class OfflineSimulator:
    """没有 API Key 时的等价替身：决策契约与在线模型完全一致。"""

    label = "离线模拟器（未配置 OPENAI_API_KEY）"

    def chat(self, system: str, user: str) -> str:
        match = ROLE_TAG.search(system or "")
        role = match.group(1) if match else "supervisor"
        try:
            ctx = json.loads(user)
        except json.JSONDecodeError:
            ctx = {}
        handler = getattr(self, f"_{role}", None)
        decision = handler(ctx) if handler else {"done": True, "reason": "无匹配角色"}
        return json.dumps(decision, ensure_ascii=False)

    def _supervisor(self, ctx: dict) -> dict:
        order = ["request", "pool", "hotel", "intercity", "itinerary", "budget", "issues", "verdict"]
        mapping = {
            "request": "requirement",
            "pool": "poi",
            "hotel": "hotel",
            "intercity": "intercity",
            "itinerary": "route",
            "budget": "budget",
            "issues": "check",
            "verdict": "critic",
        }
        have = set(ctx.get("have") or [])
        hint = str(ctx.get("hint") or "")
        if hint and hint not in have and hint in mapping:
            return {"next": mapping[hint], "reason": f"评审要求先重做 {hint}"}
        for key in order:
            if key not in have:
                return {"next": mapping[key], "reason": f"缺少产物 {key}"}
        verdict = ctx.get("verdict") or {}
        if verdict.get("status") == "repair":
            return {"next": "critic", "reason": "评审未通过，再次复核"}
        return {"next": "FINISH", "reason": "全部产物齐备且评审通过"}

    def _requirement(self, ctx: dict) -> dict:
        req = parse_offline(ctx.get("text", ""))
        return {"request": req.to_dict(), "note": f"解析完成：{req.summary()}"}

    def _poi(self, ctx: dict) -> dict:
        result = ctx.get("tool_result") or {}
        if "hits" in result:
            return {"done": True, "note": "已结合当地游玩笔记确认取舍依据"}
        if "count" in result:
            req = ctx.get("request") or {}
            prefs = " ".join(req.get("preferences") or [])
            return {
                "thought": "候选池已召回，检索游玩笔记确认时间与动线",
                "tool": "search_notes",
                "args": {"query": f"{req.get('destination', '成都')} {prefs} 游玩 时段 动线"},
            }
        req = ctx.get("request") or {}
        return {
            "thought": "先按城市与偏好召回候选景点",
            "tool": "search_poi",
            "args": {"city": req.get("destination", "成都"), "preferences": req.get("preferences") or []},
        }

    def _hotel(self, ctx: dict) -> dict:
        result = ctx.get("tool_result") or {}
        if "hits" in result:
            return {"done": True, "note": "住宿价位已与预算口径核对"}
        if "name" in result:
            return {
                "thought": "酒店已选定，核对住宿价格带的经验数据",
                "tool": "search_notes",
                "args": {"query": "住宿 价格带 预算 分配"},
            }
        req = ctx.get("request") or {}
        days = max(int(req.get("days") or 3), 1)
        people = max(int(req.get("people") or 2), 1)
        budget = float(req.get("budget") or 3000)
        nights = max(days - 1, 1)
        rooms = max(1, (people + 1) // 2)
        per_night = budget * 0.30 / nights / rooms
        if ctx.get("plan_mode") == "economy":
            level, cap = "经济", min(per_night, 200)
        elif per_night >= 520:
            level, cap = "高档", per_night
        elif per_night >= 300:
            level, cap = "舒适", per_night
        else:
            level, cap = "经济", per_night
        return {
            "thought": f"按预算反推每晚可承受 ¥{per_night:.0f}，选择{level}档",
            "tool": "search_hotel",
            "args": {"level": level, "max_price": round(cap, 1)},
        }

    def _intercity(self, ctx: dict) -> dict:
        if "tool_result" in ctx:
            return {"done": True}
        req = ctx.get("request") or {}
        return {
            "thought": "估算城际往返",
            "tool": "estimate_intercity",
            "args": {
                "origin": req.get("origin", ""),
                "destination": req.get("destination", "成都"),
                "people": req.get("people", 2),
            },
        }

    def _route(self, ctx: dict) -> dict:
        if "tool_result" in ctx:
            return {"done": True}
        return {
            "thought": "调用带约束排程生成逐日行程",
            "tool": "build_route",
            "args": {"mode": ctx.get("plan_mode", "normal")},
        }

    def _budget(self, ctx: dict) -> dict:
        if "tool_result" in ctx:
            return {"done": True}
        return {"thought": "汇总五项花费", "tool": "summarize_budget", "args": {}}

    def _check(self, ctx: dict) -> dict:
        if "tool_result" in ctx:
            return {"done": True}
        return {"thought": "交确定性校验层复核", "tool": "validate_plan", "args": {}}

    def _critic(self, ctx: dict) -> dict:
        if "tool_result" not in ctx:
            return {"thought": "先算出最低可成行预算，再判断返工是否值得", "tool": "min_budget", "args": {}}
        minimal = (ctx.get("tool_result") or {}).get("minimal", 0)
        errors = ctx.get("errors") or []
        kinds = {e.get("kind") for e in errors}
        rounds = int(ctx.get("repair_round") or 0)
        max_rounds = int(ctx.get("max_repair") or 2)

        if not errors:
            return {"done": True, "verdict": {"status": "accept", "reason": "全部硬约束通过", "degraded": False}}
        if rounds >= max_rounds:
            return {
                "done": True,
                "verdict": {
                    "status": "accept",
                    "degraded": True,
                    "reason": f"已返工 {rounds} 轮仍未满足约束，降级输出",
                },
            }
        if "超预算" in kinds and ctx.get("plan_mode") == "economy":
            return {
                "done": True,
                "verdict": {
                    "status": "accept",
                    "degraded": True,
                    "reason": f"已降至经济档仍超预算，本行程最低需约 ¥{minimal:g}",
                },
            }
        if "超预算" in kinds:
            return {
                "done": True,
                "verdict": {
                    "status": "repair",
                    "hint": "hotel",
                    "reason": "超预算，先降档住宿再重排行程",
                },
            }
        return {
            "done": True,
            "verdict": {
                "status": "repair",
                "hint": "route",
                "reason": f"检测到{'、'.join(sorted(k for k in kinds if k))}，需要重排",
            },
        }


def build_llm(use_llm: bool = False) -> ChatLLM:
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if use_llm and key:
        return OpenAICompatLLM(
            key,
            os.getenv("OPENAI_BASE_URL", DEFAULT_BASE_URL),
            os.getenv("CHAT_MODEL", DEFAULT_MODEL),
        )
    return OfflineSimulator()
