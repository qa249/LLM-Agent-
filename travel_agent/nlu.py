
from __future__ import annotations

import re

from .data_access import load_cities
from .models import TripRequest

CN_NUM = {
    "零": 0, "一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5,
    "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}

PREF_RULES: dict[str, tuple[str, ...]] = {
    "美食": ("吃", "美食", "小吃", "火锅", "串串", "川菜", "探店"),
    "古建": ("古建", "历史", "古镇", "文物", "三国", "寺庙", "人文", "古迹"),
    "自然": ("自然", "风景", "山", "熊猫", "公园", "户外", "爬山"),
    "博物馆": ("博物馆", "展览", "考古", "博物院"),
    "街区": ("逛街", "街区", "文创", "拍照", "打卡"),
    "购物": ("购物", "买", "商场", "太古里", "春熙路"),
}

PACE_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("轻松", ("轻松", "不赶", "不想太赶", "悠闲", "休闲", "慢", "带父母", "带孩子")),
    ("紧凑", ("紧凑", "特种兵", "多看点", "多玩", "赶", "尽可能")),
)


def _cn_to_int(token: str) -> int | None:
    if token.isdigit():
        return int(token)
    if token in CN_NUM:
        return CN_NUM[token]
    if "十" in token:
        left, _, right = token.partition("十")
        tens = CN_NUM.get(left, 1) if left else 1
        ones = CN_NUM.get(right, 0) if right else 0
        return tens * 10 + ones
    return None


def parse_offline(text: str) -> TripRequest:
    text = (text or "").strip()
    req = TripRequest()

    cities = load_cities()
    found = [c for c in cities if c in text]
    origin = ""
    m = re.search(r"从\s*([\u4e00-\u9fa5]{2,4})\s*(?:出发|去|到)", text)
    if m and m.group(1) in cities:
        origin = m.group(1)
    elif "出发" in text and found:
        origin = found[0]

    destination = ""
    for city in found:
        if city == origin:
            continue
        if re.search(rf"(?:去|到|游|玩)\s*{city}", text):
            destination = city
            break
    if not destination:
        remaining = [c for c in found if c != origin]
        destination = remaining[0] if remaining else "成都"

    req.origin = origin
    req.destination = destination
    if not req.origin:
        others = [c for c in found if c != destination]
        if others:
            req.origin = others[0]
    if req.origin == req.destination:
        req.origin = ""

    days = None
    m = re.search(r"([一二两三四五六七八九十\d]+)\s*(?:天|日)", text)
    if m:
        days = _cn_to_int(m.group(1))
    if days is None and "周末" in text:
        days = 2
    req.days = max(1, min(days or 3, 10))

    people = None
    if "一家三口" in text:
        people = 3
    if "一个人" in text or "单人" in text or "独自" in text:
        people = 1
    m = re.search(r"([一二两三四五六七八九十\d]+)\s*(?:个?人)", text)
    if m:
        people = _cn_to_int(m.group(1))
    req.people = max(1, min(people or 2, 10))

    budget = None
    m = re.search(r"预算\s*([\d.]+)\s*(?:元|块)?", text)
    if not m:
        m = re.search(r"([\d]{3,6})\s*(?:元|块)", text)
    if m:
        budget = float(m.group(1))
    req.budget = budget or 3000.0

    req.preferences = [p for p, words in PREF_RULES.items() if any(w in text for w in words)]

    pace = "标准"
    for label, words in PACE_RULES:
        if any(w in text for w in words):
            pace = label
            break
    req.pace = pace
    return req


__all__ = ["PREF_RULES", "parse_offline"]
