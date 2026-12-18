"""문제 B(묻지 않은 도구 호출) 전후 비교 실험. 도구 선택 단계만 실제 모델로 다시 돌린다.

데이터셋 두 가지:
- data/eval/extra_tools.json: 항목이 실제 트레이스 ID 다. 그 트레이스의 choose-tools 입력 중 사용자 쪽 내용
  (시각·달력·최근 대화·메시지)을 그대로 다시 넣는다. 대화 원문은 저장소에 두지 않고 Langfuse 데이터셋에만 넣는다.
- data/eval/extra_tools_holdout.json: 규칙을 만들 때 보지 않은 새 문장(직접 쓴 가상 문장). 앱과 같은 형식으로 입력을 만든다.
시스템 쪽은 --code-root 코드의 router_prompt() 를 쓰고, 응답 처리도 그 코드의 함수를 그대로 쓴다.
그래서 같은 스크립트로 baseline·시도2·시도3 코드(git worktree)를 똑같이 잴 수 있다.
- tool-set-match: 고른 도구 이름 집합이 기대 집합과 같으면 true (allowed_extra 는 더 골라도 통과)
- unrequested-reminder: 기대하지 않은 create_reminder 를 골랐으면 true (나쁜 쪽)
결과는 Langfuse 데이터셋 실험(run)으로 남기고, 화면에 문제/정상 항목별 통과율을 출력한다.

실행(.env 의 LLM_API_KEY, LANGFUSE_* 사용, 호출 수 = 항목 수 x repeats, 비용 발생):
  python scripts/eval_extra_tools.py --label 시도3 --spec data/eval/extra_tools_holdout.json --out C:/.../결과.json
  python scripts/eval_extra_tools.py --label baseline --code-root C:/.../baseline-worktree --spec ... --out ...
"""
import argparse
import json
import os
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

parser = argparse.ArgumentParser()
parser.add_argument("--label", required=True, help="실험 이름. 예: baseline, 시도3")
parser.add_argument("--repeats", type=int, default=5)
parser.add_argument("--out", required=True, help="결과 JSON(저장소 밖)")
parser.add_argument("--spec", default=str(ROOT / "data/eval/extra_tools.json"), help="데이터셋 정의 JSON")
parser.add_argument("--code-root", default=str(ROOT), help="잴 앱 코드 폴더(git worktree). .env 는 이 저장소 것을 쓴다")
ARGS = parser.parse_args()

sys.path.insert(0, str(Path(ARGS.code_root).resolve()))

from app.config import load_dotenv  # noqa: E402

os.environ.setdefault("LLM_MODEL", "gpt-4o-mini")  # 배포 서버와 같은 모델로 잰다(.env 값보다 먼저 정해야 덮이지 않는다)
load_dotenv(ROOT / ".env")

import httpx  # noqa: E402
from langfuse import Evaluation, Langfuse  # noqa: E402

import app.router as router  # noqa: E402
from app import when  # noqa: E402
from app.config import load_settings  # noqa: E402
from app.llm import make_llm  # noqa: E402
from app.tools import TOOLS  # noqa: E402

SPEC = json.loads(Path(ARGS.spec).read_text(encoding="utf-8"))


def router_user_from_trace(trace_id):
    """트레이스의 choose-tools 관찰 단위에서 사용자 쪽 입력 문자열을 읽는다."""
    auth = (os.environ["LANGFUSE_PUBLIC_KEY"], os.environ["LANGFUSE_SECRET_KEY"])
    with httpx.Client(base_url=os.environ["LANGFUSE_BASE_URL"].rstrip("/"), auth=auth, timeout=120) as client:
        response = client.get("/api/public/v2/observations",
                              params={"traceId": trace_id, "name": "choose-tools", "limit": 5, "fields": "core,io"})
        response.raise_for_status()
    value = response.json()["data"][0]["input"]
    while isinstance(value, str):
        value = json.loads(value)
    return value["user"]


def router_user_from_text(item):
    """새 문장 항목으로 앱(app/router.py model_choose)과 같은 형식의 입력을 만든다."""
    now = datetime.fromisoformat(SPEC["now"])
    recent = f"user: {item['previous']}\nassistant: 응, 확인해 볼게." if item.get("previous") else "(없음)"
    return (f"[지금] {now.isoformat()} ({when.WEEKDAYS[now.weekday()]}요일)\n[달력]\n{when.calendar_hint(now)}\n"
            f"[사용자 지역] {SPEC['location']}\n[최근 대화]\n{recent}\n\n[메시지]\n{item['message']}")


def ensure_dataset(lf):
    """데이터셋과 항목을 만든다. 항목 id 를 고정해 두 번 실행해도 중복되지 않는다."""
    name = SPEC["name"]
    try:
        lf.get_dataset(name)
    except Exception:
        lf.create_dataset(name=name, description=SPEC["description"])
    for item in SPEC["items"]:
        user = router_user_from_trace(item["trace"]) if item.get("trace") else router_user_from_text(item)
        lf.create_dataset_item(
            dataset_name=name, id=f"{name}-{item['id']}",
            input={"router_user": user},
            expected_output={"tools": item["expect"], "allowed_extra": item.get("allowed_extra", [])},
            metadata={"item": item["id"], "kind": item["kind"], "note": item.get("note", item.get("message", ""))},
            source_trace_id=item.get("trace"),
        )
    lf.flush()
    return lf.get_dataset(name)


def split_router_input(router_user):
    """choose-tools 입력 문자열에서 (메시지, 최근 대화의 user 말 목록)을 꺼낸다. 형식은 model_choose() 와 같다."""
    head, _, message = router_user.partition("[메시지]\n")
    recent = head.split("[최근 대화]\n", 1)[-1]
    users = [line[len("user: "):] for line in recent.splitlines() if line.startswith("user: ")]
    return message.strip(), users


def pick_tools(reply, router_user):
    """--code-root 코드가 모델 응답을 처리하는 방식 그대로 도구를 고른다. (도구 이름 목록, 뺀 도구 이름 목록)"""
    message, users = split_router_input(router_user)
    if hasattr(router, "parse_model_reply"):            # 시도3: 근거 구절 확인
        tools, dropped = router.parse_model_reply(reply, message, users)
    else:                                               # baseline·시도2: 이름만 확인
        tools = [{"name": t["name"], "args": {}} for t in (reply.get("tools") or [])
                 if isinstance(t, dict) and t.get("name") in TOOLS][:router.MAX_TOOLS]
        dropped = []
        if hasattr(router, "drop_unasked_tools"):       # 시도2: 키워드 검사
            tools, dropped = router.drop_unasked_tools(tools, message, users[-1] if users else None)
    return [t["name"] for t in tools], dropped


def make_task(llm):
    def task(*, item, **kwargs):
        data = item.input if hasattr(item, "input") else item["input"]
        started = time.perf_counter()
        reply = llm.complete_json(router.router_prompt(), data["router_user"])
        names, dropped = pick_tools(reply, data["router_user"])
        confidence = float(reply.get("confidence", 0) or 0)
        if confidence < router.CONFIDENCE_THRESHOLD:   # choose() 의 안전장치와 같게: 확신이 낮으면 도구를 쓰지 않는다
            names = []
        evidence = [str(t.get("evidence", ""))[:60] for t in (reply.get("tools") or []) if isinstance(t, dict)]
        return {"tools": sorted(names), "dropped": sorted(dropped), "evidence": evidence, "confidence": confidence,
                "reason": str(reply.get("reason", ""))[:200], "seconds": round(time.perf_counter() - started, 3)}
    return task


def tool_set_match(*, output, expected_output, **kwargs):
    got = set(output["tools"])
    need = set(expected_output["tools"])
    ok = need <= got and not (got - need - set(expected_output.get("allowed_extra", [])))
    return Evaluation(name="tool-set-match", value=ok, data_type="BOOLEAN",
                      comment=f"골라야 할 것 {sorted(need)}, 고른 것 {sorted(got)}")


def unrequested_reminder(*, output, expected_output, **kwargs):
    bad = "create_reminder" in output["tools"] and "create_reminder" not in expected_output["tools"]
    return Evaluation(name="unrequested-reminder", value=bad, data_type="BOOLEAN")


def summarize(rows):
    def rate(kind):
        part = [r for r in rows if r["kind"] == kind]
        return round(100 * sum(r["match"] for r in part) / len(part), 1), len(part)
    return {"problem_pass_pct": rate("problem"), "normal_pass_pct": rate("normal"),
            "unrequested_reminder": sum(r["reminder"] for r in rows),
            "median_seconds": round(statistics.median(r["seconds"] for r in rows), 3)}


def main():
    lf = Langfuse()
    dataset = ensure_dataset(lf)
    llm = make_llm(load_settings())
    task = make_task(llm)
    rows = []
    for n in range(1, ARGS.repeats + 1):
        result = lf.run_experiment(
            name=SPEC["name"], run_name=f"{ARGS.label}-{n}", data=dataset.items, task=task,
            evaluators=[tool_set_match, unrequested_reminder], max_concurrency=6,
            metadata={"label": ARGS.label, "model": llm.model},
        )
        for r in result.item_results:
            meta = r.item.metadata if hasattr(r.item, "metadata") else r.item["metadata"]
            scores = {e.name: e.value for e in r.evaluations}
            rows.append({"repeat": n, "item": meta["item"], "kind": meta["kind"], "tools": r.output["tools"],
                         "dropped": r.output["dropped"], "evidence": r.output["evidence"],
                         "match": bool(scores["tool-set-match"]), "reminder": bool(scores["unrequested-reminder"]),
                         "seconds": r.output["seconds"]})
    lf.flush()
    summary = summarize(rows)
    Path(ARGS.out).write_text(json.dumps({"label": ARGS.label, "spec": SPEC["name"], "model": llm.model,
                                          "summary": summary, "rows": rows}, ensure_ascii=False, indent=1),
                              encoding="utf-8")
    print(json.dumps({"label": ARGS.label, "spec": SPEC["name"], "model": llm.model, **summary}, ensure_ascii=False))
    fails = {}
    for r in rows:
        if not r["match"]:
            fails.setdefault(r["item"], []).append("+".join(r["tools"]) or "(없음)")
    for item, picks in sorted(fails.items()):
        print(f" 실패 {item}: {len(picks)}/{ARGS.repeats}회 {picks}")


if __name__ == "__main__":
    main()
