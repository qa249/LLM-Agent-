
from __future__ import annotations

import math

from .config import settings
from .data_access import (
    day_start,
    estimate_intercity,
    load_hotels,
    load_pois,
    route_minutes,
    to_hhmm,
    to_minutes,
)
from .models import Budget, DayPlan, Itinerary, Stop
from .nlu import parse_offline

STOPS_PER_DAY = 4


def run_baseline(text: str) -> Itinerary:
    req = parse_offline(text)
    pool = [p for p in load_pois() if p.city == req.destination]
    if req.preferences:
        hit = [p for p in pool if set(req.preferences) & set(p.tags) or p.type in req.preferences]
        pool = hit or pool
    pool.sort(key=lambda p: (-p.rating, p.ticket))

    hotels = sorted(load_hotels(), key=lambda h: h["price"])
    price_cap = req.budget * 0.3 / max(req.days - 1, 1)
    affordable = [h for h in hotels if h["price"] <= price_cap] or hotels[:1]
    hotel = max(affordable, key=lambda h: h["rating"])
    intercity = estimate_intercity(req.origin, req.destination, req.people)

    start = day_start(req.pace)
    days: list[DayPlan] = []
    cursor = 0
    for i in range(1, req.days + 1):
        day = DayPlan(index=i)
        now = start
        cur_xy = (hotel["lat"], hotel["lon"])
        for poi in pool[cursor : cursor + STOPS_PER_DAY]:
            travel = route_minutes(cur_xy, (poi.lat, poi.lon))
            arrive = max(now + travel, to_minutes(poi.open))
            leave = arrive + poi.duration
            if leave > to_minutes(poi.close):
                continue
            day.stops.append(
                Stop(
                    poi_id=poi.id,
                    name=poi.name,
                    arrive=to_hhmm(arrive),
                    leave=to_hhmm(leave),
                    travel_from_prev=travel,
                    ticket=poi.ticket,
                )
            )
            day.travel_minutes += travel
            day.visit_minutes += poi.duration
            now, cur_xy = leave, (poi.lat, poi.lon)
        cursor += STOPS_PER_DAY
        days.append(day)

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
        plan_mode="baseline",
    )
