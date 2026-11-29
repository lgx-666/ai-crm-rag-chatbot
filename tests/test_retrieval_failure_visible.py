# -*- coding: utf-8 -*-
"""P6 守卫：检索失败必须可见（提示词降级声明＋遥测 error）；正常路径逐字不受影响。"""
import response_generator as rg
from config import COLLECTION_MARKET, COLLECTION_COURSE


class _SpanRec:
    def __init__(self):
        self.ends = []

    def end(self, output=None, usage=None, error=None, metadata=None):
        self.ends.append({"output": output, "error": error})


def _setup(monkeypatch, java_fail):
    rec = _SpanRec()
    captured = []
    monkeypatch.setattr(rg, "span", lambda name, input=None: rec)
    monkeypatch.setattr(rg, "get_user_info_from_db", lambda phone: None)
    monkeypatch.setattr(rg, "rerank_topk", lambda q, d, m, k: (d[:k], m[:k]))

    def fake_query(coll, query, n_results=4):
        if coll == COLLECTION_COURSE and java_fail:
            raise RuntimeError("boom")
        return ["%s-doc1" % coll, "%s-doc2" % coll], [{"source": coll + ".pdf"}] * 2

    monkeypatch.setattr(rg, "query_collection", fake_query)

    def fake_stream(messages, temperature, max_tokens):
        captured.append(messages)
        yield "x"

    monkeypatch.setattr(rg, "_stream_llm", fake_stream)
    return rec, captured


def test_检索失败时提示词降级声明且遥测记error(monkeypatch):
    rec, captured = _setup(monkeypatch, java_fail=True)
    list(rg.stream_response_from_vectorstore("wait 和 sleep 的区别", "000"))
    prompt = captured[0][0]["content"]
    assert "检索失败" in prompt and COLLECTION_COURSE in prompt
    assert COLLECTION_MARKET + "-doc1" in prompt
    assert COLLECTION_COURSE + "-doc1" not in prompt
    assert rec.ends[0]["error"] is not None


def test_正常路径提示词不含降级声明且遥测无error(monkeypatch):
    rec, captured = _setup(monkeypatch, java_fail=False)
    list(rg.stream_response_from_vectorstore("wait 和 sleep 的区别", "000"))
    prompt = captured[0][0]["content"]
    assert "检索失败" not in prompt
    assert COLLECTION_MARKET + "-doc1" in prompt and COLLECTION_COURSE + "-doc1" in prompt
    assert rec.ends[0]["error"] is None