
from __future__ import annotations

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from travel_agent.baseline import run_baseline
from travel_agent.data_access import day_cap, load_pois, route_minutes
from travel_agent.evaluator import evaluate
from travel_agent.llm import OfflineSimulator
from travel_agent.nlu import parse_offline
from travel_agent.rag import load_chunks, search_notes
from travel_agent.render import render_itinerary
from travel_agent.supervisor import run_pipeline
from travel_agent.validator import validate

CASE = "下周五到周日，从广州去成都玩三天，两个人，预算6500，喜欢吃的和古建筑，不想太赶"


def test_nlu() -> None:
    req = parse_offline(CASE)
    assert req.origin == "广州" and req.destination == "成都", req
    assert req.days == 3 and req.people == 2, req
    assert req.budget == 6500 and req.pace == "轻松", req
    assert "美食" in req.preferences and "古建" in req.preferences, req

    req2 = parse_offline("从成都本地出发，一个人，两天，预算800，学生党，想多看点")
    assert req2.origin == "", req2
    assert req2.people == 1 and req2.days == 2 and req2.pace == "紧凑", req2
    print(f"  [ok] 需求解析：{req.origin}→{req.destination} {req.days}天 {req.people}人 ¥{req.budget:g}")


def test_supervisor_ordering() -> None:
    state, trace = run_pipeline(CASE)
    keys = [t["key"] for t in trace if t.get("key")]
    assert keys[0] == "request", keys
    for earlier, later in (("pool", "itinerary"), ("hotel", "itinerary"), ("issues", "verdict")):
        assert keys.index(earlier) < keys.index(later), keys
    assert keys.count("request") == 1, keys
    assert state["artifacts"]["verdict"]["status"] == "accept", state["artifacts"]["verdict"]
    assert trace[-1]["next"] == "FINISH", trace[-1]
    print(f"  [ok] 调度链：{' → '.join(keys)} → FINISH")


def test_agent_uses_llm_decided_tools() -> None:
    state, trace = run_pipeline(CASE)
    used = [tool for item in trace for tool in item.get("tools") or []]
    for expected in ("search_poi", "search_hotel", "build_route", "validate_plan", "search_notes"):
        assert expected in used, f"未调用 {expected}：{used}"
    assert state["llm_label"].startswith("离线"), state["llm_label"]
    print(f"  [ok] 工具调用：共 {len(used)} 次，模型自行选择 search_poi/search_notes/build_route 等")


def test_planner_constraints() -> None:
    state, _ = run_pipeline(CASE)
    it = state["artifacts"]["itinerary"]
    req = state["artifacts"]["request"]

    assert it.feasible, [str(i) for i in it.issues]
    assert it.stop_count >= 6, it.stop_count

    cap = day_cap(req.pace)
    for day in it.days:
        assert day.total_minutes <= cap, (day.index, day.total_minutes, cap)

    seen: set[str] = set()
    for day in it.days:
        for stop in day.stops:
            assert stop.poi_id not in seen, f"重复安排 {stop.name}"
            seen.add(stop.poi_id)
    print(f"  [ok] 排程约束：{req.days}天 {len(seen)}景点，时长/开放/去重全部满足")


def test_validator_detects_bad_plan() -> None:
    bad = run_baseline(CASE)
    issues = validate(bad, bad.request, list(load_pois()), (bad.hotel["lat"], bad.hotel["lon"]))
    errors = [i for i in issues if i.level == "error"]
    assert errors, "校验层没能发现基线的缺陷"
    print(f"  [ok] 校验层：从基线行程中抓出 {len(errors)} 个问题（{errors[0].kind}）")


def test_repair_loop() -> None:
    text = "从成都本地出发，两个人，三天，预算1200，住便宜点"
    state, trace = run_pipeline(text)
    it = state["artifacts"]["itinerary"]
    assert state["repair_round"] >= 1, "未触发返工"
    assert state["plan_mode"] == "economy", state["plan_mode"]
    assert it.budget.hotel <= 420 * 2, f"住宿未降档：{it.budget.hotel}"
    assert it.budget.total <= 1200 * 1.05 + 1, f"返工后仍超支：{it.budget.total}"
    actors = [t["actor"] for t in trace]
    assert actors.count("住宿 Agent") >= 2, actors
    print(f"  [ok] 返工闭环：{state['repair_round']} 轮后总花费 ¥{it.budget.total:g}")


def test_rag_retrieval() -> None:
    assert load_chunks(), "知识库为空"
    hits = search_notes("熊猫基地 几点去 最好")
    assert hits, "RAG 未召回内容"
    assert any("熊猫" in h["text"] for h in hits), hits[0]
    assert not search_notes("比特币 挖矿 显卡"), "无关查询不应命中"
    print(f"  [ok] RAG：知识库 {len(load_chunks())} 段，命中「{hits[0]['title']}」")


def test_multiday_no_empty_day() -> None:
    state, _ = run_pipeline("从成都出发，一个人，四天，预算3000，只看古建筑")
    it = state["artifacts"]["itinerary"]
    empty = [d.index for d in it.days if not d.stops]
    assert not empty, f"出现空行程：{empty}"
    print(f"  [ok] 候选池兜底：4 天行程无空日（{it.stop_count} 个景点）")


def test_render() -> None:
    state, _ = run_pipeline(CASE)
    text = render_itinerary(state["artifacts"]["itinerary"])
    assert "Day 1" in text and "校验" in text and "预算" in text
    print("  [ok] 渲染包含日程、预算与校验结论")


def test_route_estimate_sane() -> None:
    mins = route_minutes((30.6699, 104.0575), (30.6696, 104.0543))
    assert 5 <= mins <= 30, mins
    far = route_minutes((30.6520, 104.0800), (30.9020, 103.5670))
    assert 60 <= far <= 140, far
    print(f"  [ok] 车程估算：近距 {mins} 分钟，远距 {far} 分钟")


class _MockHandler(BaseHTTPRequestHandler):
    calls = 0

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        system = body["messages"][0]["content"]
        user = body["messages"][1]["content"]
        content = OfflineSimulator().chat(system, user)
        _MockHandler.calls += 1
        data = json.dumps(
            {"choices": [{"message": {"role": "assistant", "content": content}}]},
            ensure_ascii=False,
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args) -> None:
        return


def test_llm_http_transport() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]

    old = {k: os.environ.get(k) for k in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "CHAT_MODEL")}
    os.environ["OPENAI_API_KEY"] = "test-key"
    os.environ["OPENAI_BASE_URL"] = f"http://127.0.0.1:{port}/v1"
    os.environ["CHAT_MODEL"] = "mock-model"
    try:
        state, _ = run_pipeline(CASE, use_llm=True)
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        server.shutdown()
        server.server_close()

    assert state["llm_label"].startswith("在线模型"), state["llm_label"]
    assert _MockHandler.calls >= 8, _MockHandler.calls
    it = state["artifacts"]["itinerary"]
    assert it.feasible, [str(i) for i in it.issues]
    print(f"  [ok] 在线链路：走完 {_MockHandler.calls} 次 HTTP 请求，行程可行")


def test_eval_contract() -> None:
    result = evaluate(verbose=False)
    s = result["summary"]
    assert s["cases"] == 12
    assert s["multi_feasible_rate"] > s["base_feasible_rate"], "多智能体未优于基线"
    assert s["multi_avg_errors"] < s["base_avg_errors"]
    assert s["total_tool_calls"] > s["total_decisions"], "工具调用未生效"
    assert s["total_rag_calls"] > 0, "RAG 未被使用"
    print(
        f"  [ok] 对照实验：可行性 {s['multi_feasible_rate']:.0%} vs 基线 "
        f"{s['base_feasible_rate']:.0%}；平均问题 {s['multi_avg_errors']:.2f} vs "
        f"{s['base_avg_errors']:.2f}；RAG {s['total_rag_calls']} 次"
    )


if __name__ == "__main__":
    print("开始冒烟测试（离线为主，含一次本地 HTTP 链路验证）\n")
    tests = [
        test_nlu,
        test_supervisor_ordering,
        test_agent_uses_llm_decided_tools,
        test_planner_constraints,
        test_validator_detects_bad_plan,
        test_repair_loop,
        test_rag_retrieval,
        test_multiday_no_empty_day,
        test_render,
        test_route_estimate_sane,
        test_llm_http_transport,
        test_eval_contract,
    ]
    for t in tests:
        print(f"-> {t.__name__}")
        t()
    print(f"\n全部 {len(tests)} 项测试通过 ✅")
