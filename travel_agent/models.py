
from __future__ import annotations

from dataclasses import asdict, dataclass, field

PREFERENCE_SET = ("美食", "古建", "自然", "博物馆", "街区", "购物")
PACE_SET = ("轻松", "标准", "紧凑")


@dataclass
class TripRequest:
    origin: str = ""
    destination: str = "成都"
    days: int = 3
    people: int = 2
    budget: float = 3000.0
    preferences: list[str] = field(default_factory=list)
    pace: str = "标准"
    start_date: str = ""

    def summary(self) -> str:
        return (
            f"{self.origin or '本地'}→{self.destination}　{self.days}天　{self.people}人　"
            f"预算 ¥{self.budget:g}　偏好：{'/'.join(self.preferences) or '不限'}　节奏：{self.pace}"
        )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> TripRequest:
        try:
            days = int(float(data.get("days") or 3))
        except (TypeError, ValueError):
            days = 3
        try:
            people = int(float(data.get("people") or 2))
        except (TypeError, ValueError):
            people = 2
        try:
            budget = float(data.get("budget") or 3000)
        except (TypeError, ValueError):
            budget = 3000.0
        prefs = [str(p) for p in (data.get("preferences") or []) if str(p) in PREFERENCE_SET]
        pace = str(data.get("pace") or "标准")
        origin = str(data.get("origin") or "").strip()
        destination = str(data.get("destination") or "成都").strip() or "成都"
        if origin == destination:
            origin = ""
        return cls(
            origin=origin,
            destination=destination,
            days=max(1, min(days, 10)),
            people=max(1, min(people, 10)),
            budget=max(0.0, budget) or 3000.0,
            preferences=prefs,
            pace=pace if pace in PACE_SET else "标准",
            start_date=str(data.get("start_date") or ""),
        )


@dataclass
class Poi:
    id: str
    name: str
    city: str
    type: str
    lat: float
    lon: float
    open: str
    close: str
    duration: int
    ticket: float
    rating: float
    tags: list[str] = field(default_factory=list)

    def brief(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "type": self.type,
            "open": self.open,
            "close": self.close,
            "duration": self.duration,
            "ticket": self.ticket,
            "rating": self.rating,
            "tags": self.tags,
        }


@dataclass
class Stop:
    poi_id: str
    name: str
    arrive: str
    leave: str
    travel_from_prev: int
    ticket: float
    note: str = ""


@dataclass
class DayPlan:
    index: int
    stops: list[Stop] = field(default_factory=list)
    travel_minutes: int = 0
    visit_minutes: int = 0

    @property
    def total_minutes(self) -> int:
        return self.travel_minutes + self.visit_minutes


@dataclass
class Budget:
    transport: float = 0.0
    hotel: float = 0.0
    tickets: float = 0.0
    meals: float = 0.0
    local: float = 0.0

    @property
    def total(self) -> float:
        return round(self.transport + self.hotel + self.tickets + self.meals + self.local, 2)

    def to_dict(self) -> dict:
        return {
            "transport": self.transport,
            "hotel": self.hotel,
            "tickets": self.tickets,
            "meals": self.meals,
            "local": self.local,
            "total": self.total,
        }


@dataclass
class Issue:
    level: str
    kind: str
    message: str

    def __str__(self) -> str:
        mark = "✗" if self.level == "error" else "!"
        return f"{mark} [{self.kind}] {self.message}"


@dataclass
class Itinerary:
    request: TripRequest
    days: list[DayPlan] = field(default_factory=list)
    budget: Budget = field(default_factory=Budget)
    hotel: dict | None = None
    intercity: dict | None = None
    issues: list[Issue] = field(default_factory=list)
    plan_mode: str = "normal"
    degraded_note: str = ""

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.level == "error"]

    @property
    def feasible(self) -> bool:
        return not self.errors

    @property
    def stop_count(self) -> int:
        return sum(len(d.stops) for d in self.days)
