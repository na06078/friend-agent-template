"""실제 SDK와 메모리 exporter로 외부 전송 없이 관측 계약을 검사한다."""
import json
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from langfuse import Langfuse
from langfuse.span_filter import is_langfuse_span
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import app.main as main
from app.observability import mask_pii
from app.store.memory_store import MemoryStore


@pytest.fixture
def instrumented(monkeypatch):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    client = Langfuse(public_key=f"pk-test-{uuid4().hex}", secret_key="sk-test-observability",
                      base_url="http://127.0.0.1:1", tracer_provider=provider,
                      span_exporter=exporter, mask=mask_pii, should_export_span=is_langfuse_span)
    monkeypatch.setattr(main, "langfuse_client", client)
    monkeypatch.setattr(main, "store", MemoryStore())
    yield TestClient(main.app), exporter, provider
    client.shutdown()
    provider.shutdown()


def test_mask_pii_nested():
    data = mask_pii({"items": ["010-1234-5678 x@example.com 4111 1111 1111 1111"]})
    assert data == {"items": ["[PHONE] [EMAIL] [CARD]"]}


def test_chat_real_sdk_trace_links_and_masks(instrumented):
    client, exporter, _ = instrumented
    response = client.post("/api/chat", json={"message": "안녕 test@example.com 010-1234-5678"})
    assert response.status_code == 200
    events = [json.loads(line) for line in response.text.splitlines()]
    done = next(event for event in events if event["type"] == "done")
    history = client.get("/api/messages").json()
    saved = next(message for message in history if message["id"] == done["message_id"])
    assert saved["meta"]["trace_id"] == done["trace_id"] and len(done["trace_id"]) == 32
    spans = exporter.get_finished_spans()
    by_name = {span.name: span for span in spans}
    assert {"chat-turn", "safety", "choose-tools", "reply", "memory-update"} <= set(by_name)
    # 요약할 만큼 메시지가 쌓이지 않은 턴에는 memory-summary 를 남기지 않는다.
    assert "memory-summary" not in by_name
    root = by_name["chat-turn"]
    assert all(span.context.trace_id == root.context.trace_id for span in spans)
    assert all(span.parent.span_id == root.context.span_id for span in spans if span is not root)
    for span in spans:
        assert span.attributes["user.id"] == "local-user"
        assert span.attributes["session.id"].startswith("local-user-")
        assert span.attributes["langfuse.environment"] == "test"
        assert span.attributes["langfuse.version"] == "local"
        assert span.attributes["langfuse.trace.metadata.safety_response"] == "false"
    assert "test@example.com" not in str([s.attributes for s in spans])
    assert "010-1234-5678" not in str([s.attributes for s in spans])
    assert by_name["reply"].attributes["langfuse.observation.model.name"] == "fake"
    assert json.loads(by_name["reply"].attributes["langfuse.observation.usage_details"]) == {"input": 0, "output": 0}
    assert "langfuse.observation.completion_start_time" in by_name["reply"].attributes


def test_safety_and_greeting_trace(instrumented):
    client, exporter, _ = instrumented
    greeting = client.post("/api/greeting").json()["greeting"]
    history = client.get("/api/messages").json()
    assert next(m for m in history if m["id"] == greeting["id"])["meta"]["trace_id"]
    response = client.post("/api/chat", json={"message": "죽고 싶어"})
    done = next(json.loads(line) for line in response.text.splitlines() if json.loads(line)["type"] == "done")
    assert done["trace_id"]
    roots = {span.name: span for span in exporter.get_finished_spans() if span.name in ("greeting", "chat-turn")}
    assert set(roots) == {"greeting", "chat-turn"}
    assert "safety" in str(roots["chat-turn"].attributes)


def test_tool_metadata_and_third_party_filter(instrumented):
    client, exporter, provider = instrumented
    with provider.get_tracer("unrelated-library").start_as_current_span("third-party"):
        from app.observability import Trace
        independent = Trace(main.langfuse_client, "independent", "local-user")
        independent.finish()
    response = client.post("/api/chat", json={"message": "내 약속 뭐 있어?"})
    assert response.status_code == 200
    spans = exporter.get_finished_spans()
    assert "third-party" not in {s.name for s in spans}
    by_name = {s.name: s for s in spans}
    assert by_name["independent"].parent is None
    assert "tool:list_reminders" in by_name
    assert json.loads(by_name["tool:list_reminders"].attributes["langfuse.observation.output"])["success"] is True
    for span in spans:
        if span.name == "independent":
            continue
        assert "list_reminders" in span.attributes["langfuse.trace.tags"]
        assert json.loads(span.attributes["langfuse.trace.metadata.chosen_tools"]) == ["list_reminders"]


def test_supabase_message_round_trip_and_owner_filter(monkeypatch):
    from app.store.supabase_store import SupabaseStore
    store = SupabaseStore("http://127.0.0.1:1", "dummy")
    captured = {}
    def insert(table, row):
        captured.update(row)
        return {"id": 123, "created_at": "2026-01-01T00:00:00+00:00", **row}
    def get(table, **filters):
        assert filters["user_id"] == "eq.owner" and filters["id"] == "eq.123"
        return [{"id": 123, "created_at": "2026-01-01T00:00:00+00:00", **captured}]
    monkeypatch.setattr(store, "_insert", insert)
    monkeypatch.setattr(store, "_get", get)
    assert store.add_message("owner", "assistant", "answer", {"trace_id": "a" * 32})["meta"]["trace_id"] == "a" * 32
    assert store.get_message("owner", 123)["meta"]["trace_id"] == "a" * 32
