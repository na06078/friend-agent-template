"""제공자 응답 대역으로 토큰 수집을 검증한다. 실제 모델 호출은 없다."""
from types import SimpleNamespace as Obj

from app.llm import OpenAICompatibleLLM, ClaudeLLM
from app.observability import generation_call


class Recorder:
    def __init__(self):
        self.updates = []

    def update(self, **values):
        self.updates.append(values)


def test_openai_stream_and_nonstream_report_provider_usage():
    class Completions:
        def create(self, **kwargs):
            if kwargs.get("stream"):
                assert kwargs["stream_options"] == {"include_usage": True}
                return iter([Obj(choices=[Obj(delta=Obj(content="안녕"))], usage=None),
                             Obj(choices=[], usage=Obj(prompt_tokens=12, completion_tokens=4))])
            return Obj(choices=[Obj(message=Obj(content="응답"))], usage=Obj(prompt_tokens=9, completion_tokens=3))
    llm = OpenAICompatibleLLM.__new__(OpenAICompatibleLLM)
    llm.model = "model-test"
    llm.client = Obj(chat=Obj(completions=Completions()))
    observation = Recorder()
    with generation_call(observation):
        assert llm.complete_text([{"role": "user", "content": "hello"}]) == "응답"
        assert list(llm.chat_stream([{"role": "user", "content": "hello"}])) == ["안녕"]
    assert any(update.get("usage_details") == {"input": 9, "output": 3} for update in observation.updates)
    assert any(update.get("usage_details") == {"input": 12, "output": 4} for update in observation.updates)


def test_claude_stream_and_nonstream_report_provider_usage():
    response = Obj(stop_reason="end_turn", content=[Obj(type="text", text="답")], usage=Obj(input_tokens=11, output_tokens=2))
    class Stream:
        text_stream = ["답"]
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def get_final_message(self): return response
    class Messages:
        def create(self, **kwargs): return response
        def stream(self, **kwargs): return Stream()
    llm = ClaudeLLM.__new__(ClaudeLLM)
    llm.model = "claude-test"
    llm.client = Obj(beta=Obj(messages=Messages()))
    observation = Recorder()
    with generation_call(observation):
        assert llm.complete_text([{"role": "user", "content": "hello"}]) == "답"
        assert list(llm.chat_stream([{"role": "user", "content": "hello"}])) == ["답"]
    assert sum(update.get("usage_details") == {"input": 11, "output": 2} for update in observation.updates) == 2
