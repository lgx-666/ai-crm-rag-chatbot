# -*- coding: utf-8 -*-
# 工单7 守卫：导入回执须区分提交数与实际新增数（chroma 静默跳过旧 ID）。
import import_knowledge
import qa_cache


def _setup(monkeypatch, tmp_path, counts, chunks):
    f = tmp_path / "x.txt"
    f.write_text("hello", encoding="utf-8")
    monkeypatch.setattr(import_knowledge, "load_and_chunk_file", lambda *a, **k: list(chunks))
    monkeypatch.setattr(import_knowledge, "add_documents_to_collection", lambda *a, **k: None)

    class C:
        def __init__(self):
            self.it = iter(counts)

        def count(self):
            return next(self.it)

    c = C()
    monkeypatch.setattr(import_knowledge, "get_market_collection", lambda: c)
    monkeypatch.setattr(import_knowledge, "get_course_collection", lambda: c)
    monkeypatch.setattr(qa_cache, "enabled", lambda: False)
    return str(tmp_path)


def test_全跳过_实际新增0(monkeypatch, tmp_path, capsys):
    d = _setup(monkeypatch, tmp_path, [5, 5], ["aaa", "bbb"])
    import_knowledge.import_files(d, import_knowledge.COLLECTION_MARKET)
    out = capsys.readouterr().out
    assert "实际新增 0" in out
    assert "跳过已存在 2" in out


def test_正常新增_差值正确(monkeypatch, tmp_path, capsys):
    d = _setup(monkeypatch, tmp_path, [5, 7], ["aaa", "bbb"])
    import_knowledge.import_files(d, import_knowledge.COLLECTION_MARKET)
    out = capsys.readouterr().out
    assert "实际新增 2" in out
    assert "跳过已存在 0" in out