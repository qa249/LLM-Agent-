
from __future__ import annotations

from .data_access import day_cap, to_minutes
from .models import Itinerary


def _line_gap(prev_leave: str, arrive: str) -> str:
    gap = to_minutes(arrive) - to_minutes(prev_leave)
    return f"        ↓ 车程约 {gap} 分钟" if gap > 0 else "        ↓"


def render_itinerary(it: Itinerary) -> str:
    req = it.request
    out: list[str] = []
    out.append("=" * 66)
    title = f"{req.origin} → {req.destination}" if req.origin else f"{req.destination}（本地出发）"
    out.append(f"  出行方案：{title}")
    out.append(f"  {req.summary()}")
    out.append("=" * 66)

    if it.intercity:
        out.append(f"【城际交通】{it.intercity.get('note', '')}")
    if it.hotel:
        nights = max(req.days - 1, 0)
        out.append(
            f"【住宿】{it.hotel['name']}（{it.hotel['level']}，¥{it.hotel['price']}/晚，共 {nights} 晚）"
        )

    cap = day_cap(req.pace)
    for day in it.days:
        out.append("")
        out.append(f"── Day {day.index} " + "─" * 48)
        if not day.stops:
            out.append("  （今日无安排，可自由活动或追加景点）")
            continue
        for i, stop in enumerate(day.stops):
            if i > 0:
                out.append(_line_gap(day.stops[i - 1].leave, stop.arrive))
            price = f"¥{stop.ticket:g}" if stop.ticket else "免费"
            out.append(
                f"  {stop.arrive}-{stop.leave}  {stop.name}"
                f"（{to_minutes(stop.leave) - to_minutes(stop.arrive)}′，{price}）"
            )
        out.append(
            f"  当日合计：游览 {day.visit_minutes}′ + 车程 {day.travel_minutes}′ "
            f"= {day.total_minutes}′ / 上限 {cap}′"
        )

    b = it.budget
    out.append("")
    out.append("── 预算 " + "─" * 50)
    out.append(
        f"  交通 ¥{b.transport:g}　住宿 ¥{b.hotel:g}　门票 ¥{b.tickets:g}　"
        f"餐饮 ¥{b.meals:g}　市内 ¥{b.local:g}"
    )
    remain = req.budget - b.total
    tail = f"余 ¥{remain:.0f}" if remain >= 0 else f"超支 ¥{-remain:.0f}"
    out.append(f"  合计 ¥{b.total:g} / 预算 ¥{req.budget:g}　{tail}")

    out.append("")
    out.append("── 校验 " + "─" * 50)
    errors = [i for i in it.issues if i.level == "error"]
    warns = [i for i in it.issues if i.level == "warn"]
    if not errors:
        out.append("  ✓ 时间冲突 0 处｜营业时间违规 0 处｜重复安排 0 处｜超预算 0 项")
    else:
        out.append(f"  ✗ 发现 {len(errors)} 个阻断问题：")
        for issue in errors:
            out.append(f"    {issue}")
    for issue in warns:
        out.append(f"  {issue}")

    if it.degraded_note:
        out.append(f"  说明：{it.degraded_note}")
    return "\n".join(out)


def render_trace(trace: list[dict]) -> str:
    lines = ["", "── 协作轨迹 " + "─" * 46]
    for item in trace:
        if item.get("next") == "FINISH":
            lines.append(f"  {item['round']:>2}. Supervisor        收尾  {item.get('reason', '')}")
            continue
        tools = " → ".join(item.get("tools") or []) or "—"
        lines.append(
            f"  {item['round']:>2}. {item.get('actor', ''):<14}{item.get('ms', 0):>4}ms  {item.get('reason', '')}"
        )
        lines.append(f"      ↳ 工具：{tools}")
    return "\n".join(lines)
