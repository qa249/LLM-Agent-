
from __future__ import annotations

import json
import math
from functools import lru_cache

from .config import DATA_DIR, settings
from .models import Poi

ROAD_FACTOR = 1.35
LEG_OVERHEAD = 6


@lru_cache(maxsize=1)
def load_pois() -> tuple[Poi, ...]:
    rows = json.loads((DATA_DIR / "pois.json").read_text(encoding="utf-8"))
    return tuple(Poi(**row) for row in rows)


@lru_cache(maxsize=1)
def load_hotels() -> tuple[dict, ...]:
    return tuple(json.loads((DATA_DIR / "hotels.json").read_text(encoding="utf-8")))


@lru_cache(maxsize=1)
def load_cities() -> dict[str, dict[str, float]]:
    return json.loads((DATA_DIR / "cities.json").read_text(encoding="utf-8"))


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def route_minutes(a: tuple[float, float], b: tuple[float, float]) -> int:
    km = haversine_km(a[0], a[1], b[0], b[1]) * ROAD_FACTOR
    if km <= 5:
        speed = 18.0
    elif km <= 15:
        speed = 24.0
    else:
        speed = 45.0
    return round(km / speed * 60 + LEG_OVERHEAD)


def estimate_intercity(origin: str, destination: str, people: int) -> dict:
    cities = load_cities()
    if not origin:
        return {
            "mode": "未提供出发地",
            "km": 0.0,
            "one_way_minutes": 0,
            "price_per_person": 0.0,
            "total": 0.0,
            "note": "未提供出发地，城际交通未计入",
        }
    if origin == destination:
        return {
            "mode": "市内出发",
            "km": 0.0,
            "one_way_minutes": 0,
            "price_per_person": 0.0,
            "total": 0.0,
            "note": "出发地与目的地相同，未计入城际交通",
        }
    if origin not in cities or destination not in cities:
        return {
            "mode": "待确认",
            "km": 0.0,
            "one_way_minutes": 0,
            "price_per_person": 0.0,
            "total": 0.0,
            "note": f"未收录城市坐标（{origin}/{destination}），需人工确认",
        }

    o, d = cities[origin], cities[destination]
    km = haversine_km(o["lat"], o["lon"], d["lat"], d["lon"])
    if km < 350:
        mode, unit_price, speed, extra = "高铁", 0.45, 200.0, 40
    else:
        mode, unit_price, speed, extra = "飞机", 0.55, 700.0, 150

    one_way = round(km / speed * 60 + extra)
    per_person = round(km * unit_price, 1)
    return {
        "mode": mode,
        "km": round(km, 1),
        "one_way_minutes": one_way,
        "price_per_person": per_person,
        "total": round(per_person * people * 2, 1),
        "note": f"{origin}→{destination} 往返 {mode}，单人单程约 ¥{per_person}",
    }


def to_minutes(hhmm: str) -> int:
    h, m = str(hhmm).split(":")
    return int(h) * 60 + int(m)


def to_hhmm(minutes: int) -> str:
    minutes = max(0, min(int(minutes), 23 * 60 + 59))
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def day_cap(pace: str) -> int:
    return settings.day_cap_minutes.get(pace, 540)


def day_start(pace: str) -> int:
    return to_minutes(settings.day_start.get(pace, "09:00"))
