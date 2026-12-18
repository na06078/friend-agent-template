"""가상 사용자 대화 만들기. 과제(로그와 피드백으로 개선하기)의 '모으기' 단계에서 트레이스를 쌓는 용도다.

시나리오 파일(data/sim/*.json)의 사용자 유형마다 다음을 한다.
  1. (선택) 데이터 초기화 — AUTH=none 이면 모든 요청이 개발용 사용자 한 명이라,
     다른 유형의 기억이 섞이지 않게 유형마다 대화·기억을 지운다(--reset).
  2. 앱을 연 것처럼 /api/greeting 을 부른다.
  3. 정해 둔 메시지를 차례로 /api/chat 에 보내고 답을 끝까지 받는다.
  4. 사용자 반응을 흉내 낸다.
     - 암묵적 반응: 시나리오에 dislike_prev 가 true 인 턴은 직전 답에 별로예요를 누른다.
     - 명시적 반응: 시뮬레이터 모델이 그 유형의 사용자라면 좋아요/별로예요/무반응 중 무엇을 누를지 고른다(--judge).
       대부분의 실제 사용자는 반응을 남기지 않으므로 무반응을 기본으로 하도록 지시한다.

대화 원문이 담긴 결과 파일은 --out 으로 저장소 밖에 둔다(저장소에 올리지 않는다).
실제 개인정보는 쓰지 않는다. 시나리오의 이름·일정은 모두 지어낸 것이다.

실행 예:
  python scripts/simulate_users.py --scenarios data/sim/collect.json --out C:/.../수집.jsonl --reset --judge
  (Cloud Run 비공개 서비스) --base-url https://... --bearer-env ID_TOKEN
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import load_dotenv  # noqa: E402  .env 를 환경변수로만 읽는다(값을 출력하지 않는다)

JUDGE_SYSTEM = """너는 AI 친구 앱을 쓰는 가상의 사용자다. 아래 사용자 유형과 바라는 것을 기준으로,
방금 받은 답에 버튼을 누를지 정한다. 실제 사용자는 대부분 아무 버튼도 누르지 않는다.
- 답이 바라는 것을 분명히 어겼거나(지어낸 정보, 틀린 기억, 요청 무시, 지나치게 긴 답 등) 불쾌하면 dislike
- 아주 만족스러울 때만 like
- 그 밖에는 none
JSON 하나로만 답한다: {"feedback": "like|dislike|none", "why": "한 문장"}"""


def read_stream(response):
    """ndjson 스트림을 끝까지 읽어 답 글자와 done 이벤트를 돌려준다."""
    reply, done, error = "", {}, None
    for line in response.iter_lines():
        if not line.strip():
            continue
        event = json.loads(line)
        kind = event.get("type")
        if kind == "delta":
            reply += event.get("text", "")
        elif kind == "done":
            done = event
        elif kind == "error":
            error = event.get("message")
    return reply, done, error


def make_judge(model):
    load_dotenv(ROOT / ".env")
    if os.environ.get("LLM_PROVIDER", "openai") != "openai" or not os.environ.get("LLM_API_KEY"):
        sys.exit("시뮬레이터 판단(--judge)은 LLM_PROVIDER=openai 와 LLM_API_KEY 가 있어야 합니다.")
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["LLM_API_KEY"], timeout=60)

    def judge(persona, goal, message, reply):
        today = datetime.now(timezone(timedelta(hours=9)))
        response = client.chat.completions.create(
            model=model,
            response_format={"type": "json_object"},
            messages=[{"role": "system", "content": JUDGE_SYSTEM},
                      {"role": "user", "content": f"[오늘] {today:%Y-%m-%d} ({'월화수목금토일'[today.weekday()]}요일, 한국 시간)\n"
                                                  f"[사용자 유형] {persona}\n[바라는 것] {goal}\n"
                                                  f"[내가 보낸 말] {message}\n[받은 답] {reply}"}],
        )
        try:
            data = json.loads(response.choices[0].message.content or "{}")
        except json.JSONDecodeError:
            return "none", "판단 형식 오류"
        value = data.get("feedback", "none")
        return (value if value in ("like", "dislike", "none") else "none"), str(data.get("why", ""))[:200]

    return judge


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", required=True)
    parser.add_argument("--out", required=True, help="대화 원문이 담기므로 저장소 밖 경로")
    parser.add_argument("--base-url", default="http://127.0.0.1:8790")  # 8080 은 로컬 LLM 서버가 쓴다
    parser.add_argument("--bearer-env", help="Cloud Run 비공개 서비스용 ID 토큰이 든 환경변수 이름")
    parser.add_argument("--reset", action="store_true", help="유형마다 대화·기억 초기화(AUTH=none 전용)")
    parser.add_argument("--judge", action="store_true", help="시뮬레이터 모델로 좋아요/별로예요 결정")
    parser.add_argument("--judge-model", default="gpt-4o-mini")
    parser.add_argument("--only", help="이 이름이 들어간 유형만")
    args = parser.parse_args()

    out = Path(args.out)
    if ROOT in out.resolve().parents:
        sys.exit("--out 은 저장소 밖에 두세요(대화 원문이 저장소에 올라가지 않게).")
    out.parent.mkdir(parents=True, exist_ok=True)

    headers = {}
    if args.bearer_env:
        headers["Authorization"] = f"Bearer {os.environ[args.bearer_env]}"
    judge = make_judge(args.judge_model) if args.judge else None
    scenarios = json.loads(Path(args.scenarios).read_text(encoding="utf-8"))
    counts = {"turns": 0, "errors": 0, "like": 0, "dislike": 0, "report": 0}

    with httpx.Client(base_url=args.base_url, headers=headers, timeout=180) as client, \
            out.open("a", encoding="utf-8") as sink:
        for scenario in scenarios:
            persona, goal = scenario["persona"], scenario["goal"]
            if args.only and args.only not in persona:
                continue
            if args.reset:
                client.delete("/api/data").raise_for_status()
            greeting = client.post("/api/greeting").json().get("greeting")
            prev_id = None
            for turn in scenario["turns"]:
                if turn.get("dislike_prev") and prev_id:
                    client.post("/api/feedback", json={"message_id": prev_id, "value": "dislike"}).raise_for_status()
                    counts["dislike"] += 1
                started = time.perf_counter()
                with client.stream("POST", "/api/chat", json={"message": turn["text"]}) as response:
                    response.raise_for_status()
                    reply, done, error = read_stream(response)
                seconds = round(time.perf_counter() - started, 2)
                counts["turns"] += 1
                counts["errors"] += bool(error)
                feedback, why = "none", ""
                if judge and done.get("message_id") and not error:
                    feedback, why = judge(persona, goal, turn["text"], reply)
                    if feedback != "none":
                        client.post("/api/feedback", json={"message_id": done["message_id"], "value": feedback}).raise_for_status()
                        counts[feedback] += 1
                prev_id = done.get("message_id")
                sink.write(json.dumps({
                    "at": datetime.now(timezone.utc).isoformat(), "persona": persona, "message": turn["text"],
                    "reply": reply, "error": error, "message_id": prev_id, "trace_id": done.get("trace_id"),
                    "seconds": seconds, "feedback": feedback, "why": why,
                    "implicit_dislike_prev": bool(turn.get("dislike_prev")), "greeting": bool(greeting),
                }, ensure_ascii=False) + "\n")
                print(f"[{persona}] {seconds}s feedback={feedback} error={bool(error)}", flush=True)
    print(json.dumps(counts, ensure_ascii=False))


if __name__ == "__main__":
    main()
