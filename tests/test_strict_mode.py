# -*- coding: utf-8 -*-
# 开关工单守卫：strict 硬措辞 / 默认软措辞逐字不变 / 缓存 scope 含 strict 防串答案。
import response_generator as rg


def _run(monkeypatch, strict):
    captured = {}

    class S:
        def end(self, *a, **k):
            pass

    monkeypatch.setattr(rg, "span", lambda *a, **k: S())
    monkeypatch.setattr(rg, "query_collection", lambda *a, **k: (["块内容"], [{"source": "s.pdf"}]))
    monkeypatch.setattr(rg, "rerank_topk", lambda q, d, m, k: (d, m))
    monkeypatch.setattr(rg, "get_user_info_from_db", lambda p: None)

    def fake_stream(messages, temperature, max_tokens):
        captured["prompt"] = messages[0]["content"]
        return iter([])

    monkeypatch.setattr(rg, "_stream_llm", fake_stream)
    list(rg.stream_response_from_vectorstore("q", "13800000000", strict=strict))
    return captured["prompt"]


def test_strict硬措辞(monkeypatch):
    p = _run(monkeypatch, True)
    assert "只能依据上方知识库内容作答" in p
    assert "不得使用自身通用知识" in p
    assert "尽量引用" not in p


def test_默认软措辞逐字不变(monkeypatch):
    p = _run(monkeypatch, False)
    assert "尽量引用知识库中的内容" in p
    assert "只能依据上方知识库内容作答" not in p


def test_缓存scope含strict(monkeypatch):
    import graph_flow as gf
    monkeypatch.setattr(gf, "profile_scope", lambda p: "SIG")
    monkeypatch.setattr(gf, "fetch_chat_history", lambda *a, **k: [])
    monkeypatch.setattr(gf, "count_chat_history", lambda *a, **k: 1)
    monkeypatch.setattr(gf, "update_and_get_summary", lambda p: "")
    monkeypatch.setattr(gf, "update_chat_history", lambda *a, **k: None)
    monkeypatch.setattr(gf, "trace_meta", lambda *a, **k: None)
    s_on = gf.prepare({"phone_number": "p", "query": "q", "strict": True})["scope"]
    s_off = gf.prepare({"phone_number": "p", "query": "q", "strict": False})["scope"]
    assert s_on == "SIG|strict"
    assert s_off == "SIG"


def test_rag_node传strict(monkeypatch):
    import graph_flow as gf
    captured = {}

    def fake(query, phone_number, history=None, summary="", strict=False):
        captured["strict"] = strict
        return iter([])

    monkeypatch.setattr(gf, "stream_response_from_vectorstore", fake)
    monkeypatch.setattr(gf, "_stream_out", lambda gen: "".join(gen))
    gf.rag_node({"query": "q", "phone_number": "p", "history": [], "summary": "", "strict": True})
    assert captured["strict"] is True