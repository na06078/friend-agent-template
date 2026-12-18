"""LLM_REASONING_EFFORT: 추론 모델의 추론 강도를 설정으로 넘긴다. 실제 OpenAI API는 부르지 않는다.

메인 퀘스트 08 시도4: gpt-4o-mini(2027-01-14 종료) 대신 gpt-5.6-luna 를 추론 없이(none) 쓴다.
설정이 없으면 예전처럼 reasoning_effort 를 보내지 않는다(gpt-4o-mini 는 이 값을 받지 않는다).
"""
from types import SimpleNamespace

from app import config
from app.llm import OpenAICompatibleLLM


def fake_client(calls, content='{"tools": []}', stream=False):
    def create(**kwargs):
        calls.append(kwargs)
        if kwargs.get("stream"):
            return iter([])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))], usage=None)
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def test_추론_강도를_정하면_모든_호출에_보낸다():
    calls = []
    llm = OpenAICompatibleLLM(api_key="test-key", model="gpt-5.6-luna", reasoning_effort="none")
    llm.client = fake_client(calls)
    llm.complete_json("도구를 고른다", "안녕")
    llm.complete_text([{"role": "user", "content": "안녕"}])
    list(llm.chat_stream([{"role": "user", "content": "안녕"}]))
    assert [c.get("reasoning_effort") for c in calls] == ["none", "none", "none"]


def test_추론_강도를_정하지_않으면_보내지_않는다():
    calls = []
    llm = OpenAICompatibleLLM(api_key="test-key", model="gpt-4o-mini")
    llm.client = fake_client(calls)
    llm.complete_json("도구를 고른다", "안녕")
    assert "reasoning_effort" not in calls[0]


def test_설정은_환경변수에서_읽고_비어_있으면_None(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_REASONING_EFFORT", "none")
    assert config.load_settings().reasoning_effort == "none"
    monkeypatch.setenv("LLM_REASONING_EFFORT", "")
    assert config.load_settings().reasoning_effort is None
