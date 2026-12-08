
from __future__ import annotations

import math

from .config import settings
from .data_access import day_cap, day_start, route_minutes, to_hhmm, to_minutes
from .models import Budget, DayPlan, Itinerary, Poi, Stop, TripRequest


def _pref_bonus(poi: Poi, prefs: set[str]) -> float:
    if not prefs:
        return 0.0
    hit = prefs & set(poi.tags)
    return 2.0 if hit else (1.0 if poi.type in prefs else 0.0)


def _score(poi: Poi, travel: int, now: int, prefs: set[str]) -> float:
    s = _pref_bonus(poi, prefs)
    s += (poi.rating - 4.0) * 1.5
    s -= travel / 60.0 * 0.8
    s -= poi.ticket / 100.0 * 0.3
    if 11 * 60 <= now <= 13 * 60 + 30 and poi.type in ("美食", "休闲"):
        s += 1.2
    return s


def plan_one_day(
    day_index: int,
    candidates: list[Poi],
    start: int,
    cap: int,
    hotel_xy: tuple[float, float],
    prefs: set[str],
    max_stops: int | None = None,
) -> DayPlan:
    plan = DayPlan(index=day_index)
    now = start
    cur = hotel_xy
    used: set[str] = set()
    remaining = list(candidates)

    while remaining:
        if max_stops is not None and len(plan.stops) >= max_stops:
            break
        best: tuple[float, Poi, int, int, int] | None = None

        for poi in remaining:
            if poi.id in used:
                continue
            travel = route_minutes(cur, (poi.lat, poi.lon))
            if travel > settings.max_leg_minutes:
                continue
            arrive = max(now + travel, to_minutes(poi.open))
            leave = arrive + poi.duration
            if leave > to_minutes(poi.close):
                continue
            back = route_minutes((poi.lat, poi.lon), hotel_xy)
            if (leave - start) + back > cap:
                continue
            score = _score(poi, travel, now, prefs)
            if best is None or score > best[0]:
                best = (score, poi, travel, arrive, leave)

        if best is None:
            break

        _, poi, travel, arrive, leave = best
        plan.stops.append(
            Stop(
                poi_id=poi.id,
                name=poi.name,
                arrive=to_hhmm(arrive),
                leave=to_hhmm(leave),
                travel_from_prev=travel,
                ticket=poi.ticket,
            )
        )
        plan.travel_minutes += travel
        plan.visit_minutes += poi.duration
        used.add(poi.id)
        remaining = [p for p in remaining if p.id != poi.id]
        now, cur = leave, (poi.lat, poi.lon)

    if plan.stops:
        plan.travel_minutes += route_minutes(cur, hotel_xy)

    return plan


def build_itinerary(
    req: TripRequest,
    candidates: list[Poi],
    hotel: dict,
    intercity: dict,
    plan_mode: str = "normal",
) -> Itinerary:
    pool = list(candidates)
    if plan_mode == "economy":
        cheap = [p for p in pool if p.ticket <= 30]
        pool = cheap or pool

    start = day_start(req.pace)
    cap = day_cap(req.pace)
    hotel_xy = (hotel["lat"], hotel["lon"])
    prefs = set(req.preferences)

    days: list[DayPlan] = []
    used_ids: set[str] = set()
    for i in range(1, req.days + 1):
        remaining_pool = [p for p in pool if p.id not in used_ids]
        days_left = req.days - i + 1
        reserve = max(0, days_left - 1)
        max_stops = max(1, len(remaining_pool) - reserve)
        day = plan_one_day(i, remaining_pool, start, cap, hotel_xy, prefs, max_stops)
        days.append(day)
        used_ids |= {s.poi_id for s in day.stops}

    tickets = sum(s.ticket for d in days for s in d.stops) * req.people
    nights = max(req.days - 1, 0)
    rooms = math.ceil(req.people / 2)
    budget = Budget(
        transport=float(intercity.get("total", 0.0)),
        hotel=float(hotel["price"] * nights * rooms),
        tickets=float(tickets),
        meals=float(settings.meal_per_person_day.get(req.pace, 90.0) * req.people * req.days),
        local=float(settings.local_transport_per_person_day * req.people * req.days),
    )

    return Itinerary(
        request=req,
        days=days,
        budget=budget,
        hotel=hotel,
        intercity=intercity,
        plan_mode=plan_mode,
    )
