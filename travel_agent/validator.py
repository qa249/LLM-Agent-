
from __future__ import annotations

from .config import settings
from .data_access import day_cap, route_minutes, to_hhmm, to_minutes
from .models import Issue, Itinerary, Poi, TripRequest


def validate(
    it: Itinerary,
    req: TripRequest,
    pool: list[Poi],
    hotel_xy: tuple[float, float],
) -> list[Issue]:
    issues: list[Issue] = []
    poi_map = {p.id: p for p in pool}
    cap = day_cap(req.pace)
    seen: dict[str, int] = {}

    for day in it.days:
        if not day.stops:
            issues.append(Issue("warn", "空行程", f"第{day.index}天没有安排任何景点"))
            continue

        if day.total_minutes > cap:
            issues.append(
                Issue(
                    "error",
                    "超时长",
                    f"第{day.index}天共 {day.total_minutes} 分钟，"
                    f"超出 {req.pace}节奏上限 {cap} 分钟（超出 {day.total_minutes - cap}）",
                )
            )

        prev_leave: int | None = None
        prev_xy: tuple[float, float] | None = None
        for stop in day.stops:
            poi = poi_map.get(stop.poi_id)
            if poi is None:
                issues.append(
                    Issue("error", "景点不存在", f"第{day.index}天的「{stop.name}」不在数据池中")
                )
                continue

            arrive, leave = to_minutes(stop.arrive), to_minutes(stop.leave)

            if arrive < to_minutes(poi.open):
                issues.append(
                    Issue(
                        "error",
                        "未开门",
                        f"第{day.index}天 {stop.arrive} 到达「{poi.name}」，但其 {poi.open} 才开放",
                    )
                )
            if leave > to_minutes(poi.close):
                issues.append(
                    Issue(
                        "error",
                        "已闭园",
                        f"第{day.index}天 {stop.leave} 仍在「{poi.name}」，但其 {poi.close} 已闭园",
                    )
                )

            if prev_leave is not None and prev_xy is not None:
                leg = route_minutes(prev_xy, (poi.lat, poi.lon))
                if arrive < prev_leave + leg:
                    issues.append(
                        Issue(
                            "error",
                            "时间冲突",
                            f"第{day.index}天 {stop.arrive} 到「{poi.name}」，但上一站 "
                            f"{to_hhmm(prev_leave)} 离开后需 {leg} 分钟车程",
                        )
                    )
            prev_leave = leave
            prev_xy = (poi.lat, poi.lon)

            if poi.id in seen:
                issues.append(
                    Issue("error", "重复安排", f"「{poi.name}」已在第{seen[poi.id]}天安排过")
                )
            else:
                seen[poi.id] = day.index

    limit = req.budget * settings.budget_tolerance
    if it.budget.total > limit:
        issues.append(
            Issue(
                "error",
                "超预算",
                f"总花费 ¥{it.budget.total:g} 超出预算 ¥{req.budget:g}"
                f"（超出 {(it.budget.total / req.budget - 1) * 100:.1f}%）",
            )
        )

    short_days = [d.index for d in it.days if 0 < d.total_minutes < 180]
    if short_days:
        issues.append(
            Issue("warn", "行程偏空", f"第{'、'.join(map(str, short_days))}天安排较空，可补充景点")
        )

    return issues
