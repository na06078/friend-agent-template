"""Langfuse 관측 경계. 로그에는 대화 원문을 남기지 않는다."""
import os
import re
import time
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from zoneinfo import ZoneInfo

from langfuse import Langfuse, propagate_attributes
from langfuse.span_filter import is_langfuse_span
from opentelemetry.trace import use_span
from opentelemetry.context import Context, attach, detach

from app.logs import log

_active_generation = ContextVar("active_generation", default=None)
_EMAIL = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
_PHONE = re.compile(r"(?<!\d)(?:\+82[ -]?(?:0[ -]?)?|0)(?:1[016789]|2|[3-6][1-5])[ -]?\d{3,4}[ -]?\d{4}(?!\d)")


def mask_pii(data, **kwargs):
    if isinstance(data, str):
        data = _EMAIL.sub("[EMAIL]", data)
        data = _CARD.sub("[CARD]", data)
        return _PHONE.sub("[PHONE]", data)
    if isinstance(data, dict):
        return {mask_pii(k) if isinstance(k, str) else k: mask_pii(v) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return [mask_pii(v) for v in data]
    return data


def make_client():
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        return None
    try:
        # 점수(score)도 트레이스와 같은 환경으로 기록되게 클라이언트 기본 환경을 맞춘다.
        return Langfuse(mask=mask_pii, should_export_span=is_langfuse_span,
                        environment=os.getenv("ENV") or "local")
    except Exception as error:
        log("WARNING", "관측 클라이언트 초기화 실패", error=type(error).__name__)
        return None


@contextmanager
def isolated_context():
    token = attach(Context())
    try:
        yield
    finally:
        detach(token)


@contextmanager
def generation_call(observation):
    token = _active_generation.set(observation)
    try:
        yield
    finally:
        _active_generation.reset(token)


def record_llm(**values):
    observation = _active_generation.get()
    if observation:
        observation.update(**values)


def usage_from(response):
    usage = getattr(response, "usage", None)
    if not usage:
        return None
    result = {}
    for target, names in (("input", ("prompt_tokens", "input_tokens")), ("output", ("completion_tokens", "output_tokens"))):
        value = next((getattr(usage, name, None) for name in names if getattr(usage, name, None) is not None), None)
        if value is not None:
            result[target] = value
    return result or None


class Trace:
    """명시적 부모 연결로 스트리밍 yield 사이의 OTel 문맥 변경을 피한다."""
    def __init__(self, client, name, uid, input=None):
        self.client = client
        self.root = None
        self.pending = []
        self.names = []
        self.confidence = None
        self.safety = False
        self.attrs = dict(user_id=uid, session_id=f"{uid}-{datetime.now(ZoneInfo('Asia/Seoul')):%Y-%m-%d}",
                          environment=os.getenv("ENV") or "local",
                          version=os.getenv("K_REVISION") or os.getenv("APP_VERSION") or "local",
                          trace_name=name)
        self.commit = os.getenv("COMMIT_SHA")
        if client:
            with isolated_context(), propagate_attributes(**self.attrs, metadata=self.metadata()):
                self.root = client.start_observation(name=name, as_type="span", input=input)
        self.trace_id = self.root.trace_id if self.root else None

    def metadata(self):
        result = {"chosen_tools": self.names, "tool_choice_confidence": self.confidence if self.confidence is not None else "not-applicable",
                  "safety_response": self.safety}
        if self.commit:
            result["commit"] = self.commit
        return result

    def start(self, name, as_type="span", **kwargs):
        if not self.root:
            return None
        if kwargs.get("model") == "fake" and as_type == "generation":
            kwargs.setdefault("usage_details", {"input": 0, "output": 0})
        tags = self.names + (["safety"] if self.safety else [])
        with isolated_context(), propagate_attributes(**self.attrs, metadata=self.metadata(), tags=tags):
            return self.root.start_observation(name=name, as_type=as_type, **kwargs)

    def end(self, observation, **values):
        if observation:
            observation.update(**values)
            self.pending.append((observation, time.time_ns()))

    def finish(self, output=None):
        if not self.root:
            return
        self.root.update(output=output)
        metadata = self.metadata()
        tags = self.names + (["safety"] if self.safety else [])
        # SDK v5에는 update_trace가 없다. 공식 propagate_attributes를 각 활성 span에
        # 적용하고, 실제 작업 종료 시각을 보존한 채 마지막에 내보낸다.
        for observation, end_time in self.pending:
            with use_span(observation._otel_span), propagate_attributes(**self.attrs, metadata=metadata, tags=tags):
                pass
            observation.end(end_time=end_time)
        with use_span(self.root._otel_span), propagate_attributes(**self.attrs, metadata=metadata, tags=tags):
            pass
        self.root.end()
        self.client.flush()
