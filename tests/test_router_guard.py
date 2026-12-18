"""도구 선택 결과 검사(drop_unasked_tools). 메인 퀘스트 08 문제 B: 묻지 않은 도구 호출.

모델이 고른 도구 가운데 메시지에 근거가 없는 것을 코드가 빼는지 본다.
문장은 실제 트레이스에서 실패했던 모양을 본떴다(대화 원문 파일은 저장소에 두지 않는다).
"""
from app.router import drop_unasked_tools


def names(tools):
    return sorted(t["name"] for t in tools)


def pick(*tool_names):
    return [{"name": n, "args": {}} for n in tool_names]


def test_미세먼지만_물으면_함께_고른_날씨를_뺀다():
    kept, dropped = drop_unasked_tools(pick("get_air_quality", "get_weather"), "내일 부산 미세먼지 어때?", "다음 공휴일 언제야?")
    assert names(kept) == ["get_air_quality"]
    assert dropped == ["get_weather"]


def test_이어지는_질문은_직전_사용자_메시지에서_근거를_찾는다():
    kept, _ = drop_unasked_tools(pick("get_air_quality", "get_weather"), "아니 부산 말고 대구", "내일 부산 미세먼지 어때?")
    assert names(kept) == ["get_air_quality"]


def test_도구를_하나만_골랐으면_정보_도구는_그대로_둔다():
    kept, dropped = drop_unasked_tools(pick("get_weather"), "오사카는?", "도쿄 날씨 어때?")
    assert names(kept) == ["get_weather"] and dropped == []


def test_같은_도구를_두_번_고른_것은_한_가지로_본다():
    kept, dropped = drop_unasked_tools(pick("get_holidays", "get_holidays"), "다음 공휴일 언제야?", None)
    assert names(kept) == ["get_holidays", "get_holidays"] and dropped == []


def test_부탁하지_않은_알림_만들기는_혼자_골라도_뺀다():
    kept, dropped = drop_unasked_tools(pick("create_reminder"), "시험이 3일 남았는데 공부가 하나도 안 돼", "ㅇㅋ 고마워")
    assert kept == [] and dropped == ["create_reminder"]


def test_알림_목록_질문에_덧붙인_알림_만들기를_뺀다():
    kept, _ = drop_unasked_tools(pick("create_reminder", "list_reminders"), "지금 내 알림 뭐 있어?", "아니 7시 말고 6시 반으로 바꿔줘")
    assert names(kept) == ["list_reminders"]


def test_알림_부탁에_덧붙인_목록_조회와_미세먼지를_뺀다():
    kept, _ = drop_unasked_tools(pick("create_reminder", "list_reminders"), "모레 오후 3시에 치과 예약 있어. 알려줘", "내 고양이 이름 뭐였지?")
    assert names(kept) == ["create_reminder"]
    kept, _ = drop_unasked_tools(pick("create_reminder", "get_air_quality"), "내일 아침 7시에 운동 가라고 알려줘", "요즘 헬스 시작했어")
    assert names(kept) == ["create_reminder"]


def test_알림_시각을_바꾸는_이어지는_부탁은_취소와_새_알림을_둘_다_남긴다():
    kept, _ = drop_unasked_tools(pick("cancel_reminder", "create_reminder"), "아니 7시 말고 6시 반으로 바꿔줘", "내일 아침 7시에 운동 가라고 알려줘")
    assert names(kept) == ["cancel_reminder", "create_reminder"]


def test_근거_없는_두_도구는_모두_뺀다():
    kept, dropped = drop_unasked_tools(pick("create_reminder", "get_holidays"), "시험이 3일 남았는데 공부가 하나도 안 돼", None)
    assert kept == [] and sorted(dropped) == ["create_reminder", "get_holidays"]
