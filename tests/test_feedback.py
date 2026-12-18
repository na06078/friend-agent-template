"""피드백·신고의 사용자별 권한과 점수 전송 계약."""
import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.store.memory_store import MemoryStore


class Scores:
    def __init__(self):
        self.calls = []
        self.flushes = 0

    def create_score(self, **kwargs):
        self.calls.append(kwargs)

    def flush(self):
        self.flushes += 1


@pytest.fixture
def setup(monkeypatch):
    store = MemoryStore()
    scores = Scores()
    monkeypatch.setattr(main, "store", store)
    # 새 기능에서 주입하는 클라이언트. 아직 없더라도 HTTP 권한 단계를 검증한다.
    monkeypatch.setattr(main, "langfuse_client", scores, raising=False)
    own = store.add_message("local-user", "assistant", "reply", {"trace_id": "a" * 32})
    other = store.add_message("other-user", "assistant", "other", {"trace_id": "b" * 32})
    user_message = store.add_message("local-user", "user", "hello", {"trace_id": "c" * 32})
    return TestClient(main.app), scores, own, other, user_message


@pytest.mark.parametrize("endpoint,body", [
    ("/api/feedback", {"value": "like"}),
    ("/api/report", {"reason": "문제"}),
])
@pytest.mark.parametrize("target", ["other", "missing", "user_message"])
def test_rejects_unowned_nonexistent_or_nonassistant_without_score(setup, endpoint, body, target):
    client, scores, own, other, user_message = setup
    ids = {"other": other["id"], "missing": 999999, "user_message": user_message["id"]}
    response = client.post(endpoint, json={"message_id": ids[target], **body})
    assert response.status_code in (403, 404)
    assert scores.calls == []
    assert scores.flushes == 0


@pytest.mark.parametrize("endpoint,body,name,value,comment", [
    ("/api/feedback", {"value": "like"}, "user-feedback", 1, None),
    ("/api/feedback", {"value": "dislike"}, "user-feedback", 0, None),
    ("/api/report", {"reason": "문제"}, "report", 1, "문제"),
])
def test_own_assistant_scores_and_flushes(setup, endpoint, body, name, value, comment):
    client, scores, own, _, _ = setup
    response = client.post(endpoint, json={"message_id": own["id"], **body})
    assert response.status_code == 200
    assert response.json() == {"ok": True}
    assert len(scores.calls) == 1
    score = scores.calls[0]
    assert (score["name"], score["value"], score["data_type"], score["trace_id"]) == (name, value, "BOOLEAN", "a" * 32)
    if comment is not None:
        assert score["comment"] == comment
    assert scores.flushes == 1


def test_report_comment_masks_personal_data(setup):
    client, scores, own, _, _ = setup
    response = client.post("/api/report", json={"message_id": own["id"], "reason": "전화 010-1234-5678 test@example.com"})
    assert response.status_code == 200
    assert scores.calls[0]["comment"] == "전화 [PHONE] [EMAIL]"


@pytest.mark.parametrize("endpoint,body", [
    ("/api/feedback", {"value": "like"}),
    ("/api/report", {"reason": "문제"}),
])
def test_without_keys_own_assistant_succeeds_without_score(setup, monkeypatch, endpoint, body):
    client, scores, own, _, _ = setup
    monkeypatch.setattr(main, "langfuse_client", None)
    response = client.post(endpoint, json={"message_id": own["id"], **body})
    assert response.status_code == 200
    assert response.json() == {"ok": True}
    assert scores.calls == []
    assert scores.flushes == 0
