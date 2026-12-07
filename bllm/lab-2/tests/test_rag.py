import json
from unittest.mock import patch

import numpy as np
import pytest
from bs4 import BeautifulSoup
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from rag import assistant, corpus, search
from rag.tools import run_tool


@pytest.fixture(scope="module")
def index():
    # These offline checks use the saved index and do not encode new questions.
    with patch.object(search, "Encoder", autospec=True):
        return search.Search()


def test_all_indexes_resolve_exact_lines_and_real_anchors(index):
    pages = corpus.read_json(corpus.DATA / "sources.json")
    assert len(pages) == 13
    anchors = {p["url"]: {el["id"] for el in BeautifulSoup(
        (corpus.DATA / "raw" / (p["url"].rsplit("/",1)[1])).read_text(), "html.parser").select("[id]")}
        for p in pages}
    for name in ("fixed","structure"):
        rows = corpus.read_json(corpus.INDEX/f"{name}.json")
        assert np.load(corpus.INDEX/f"{name}.npy").shape == (len(rows),384)
        assert rows == corpus.chunks(name)
        assert len({r["id"] for r in rows}) == len(rows)
        for row in rows:
            lines = (corpus.CORPUS/row["path"]).read_text().splitlines()
            assert row["text"] == "\n".join(lines[row["start"]-1:row["end"]])
            for url in row["urls"]:
                page, sep, fragment = url.partition("#")
                assert page in anchors and (not sep or fragment in anchors[page])
    first = index.rows[0]
    assert first in index.mapped(first["path"], first["start"], first["end"])
    assert index.words("BitmapAnd")[0]["id"] in index.by_id


@pytest.mark.parametrize("name,args", [
    ("read_file", {"path":"../raw/indexes-intro.html"}), ("list_dir",{"path":"/tmp"}),
    ("grep_corpus",{"pattern":"(","regular_expression":True}), ("read_file",{"path":"missing.md"}),
    ("search_docs",{"query":" "}), ("read_file",{"path":"docs/indexes/indexes-types.md","start":0})
])
def test_bad_tool_arguments(index,name,args):
    outcome, rows = run_tool(index,name,args)
    assert outcome.get("error") and rows == []


def test_navigation_and_reverse_mapping(index):
    entries, rows = run_tool(index,"list_dir",{"path":"docs/indexes"})
    assert not rows and "indexes-types.md" in entries["entries"]
    path = "docs/indexes/indexes-types.md"
    result, rows = run_tool(index,"read_file",{"path":path,"start":38,"end":43})
    assert len(rows) >= 2 and result["ids"] == [r["id"] for r in rows]
    hits, rows = run_tool(index,"grep_corpus",{"pattern":"BitmapAnd","directory":"docs/query-plans"})
    assert hits["hits"] and all(h["ids"] for h in hits["hits"])
    assert run_tool(index,"grep_corpus",{"pattern":"unfindable_xyz_765"}) == ({"hits":[]},[])


def test_budget_and_validation(index):
    row = index.rows[0]
    dropped = dict(row, id="omitted", text="z"*assistant.BUDGET)
    _, ids = assistant.pack([row, row, dropped])
    assert ids == [row["id"]]
    for ids, status in [(["omitted"],"answered"),([],"partial")]:
        model = RunnableLambda(lambda _: AIMessage(content=json.dumps(
            dict(answer="Ответ",source_ids=ids,status=status))))
        log = {"llm_calls":0}
        assistant.finish("?",[row,dropped],model,log)
        assert log["validation"]=="invalid_answer" and log["llm_calls"]==1
    log = {"llm_calls":0}
    assistant.finish("?",[],None,log)
    assert log["validation"]=="empty_retrieval" and log["llm_calls"]==0


def test_agent_stops_at_limit(index,monkeypatch):
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    class Scripted(FakeMessagesListChatModel):
        def bind_tools(self,tools,**kwargs):
            return self
    action = AIMessage(content="",tool_calls=[dict(id="sample",name="list_dir",args={"path":"."})])
    model = Scripted(responses=[action])
    monkeypatch.setattr(assistant,"MAX_CALLS",2)
    log = {"events":[], "llm_calls":0}
    assert assistant.gather("?",index,model,log)==[]
    assert log["stop"]=="tool_limit" and len(log["events"])==2


def test_sql_and_plan_survive_conversion():
    html = (corpus.DATA / "raw" / "using-explain.html").read_text()
    sample = BeautifulSoup(html, "html.parser").select_one("div.sect1 pre").get_text().strip("\n")
    document = (corpus.CORPUS / "docs/query-plans/using-explain.md").read_text()
    assert "EXPLAIN SELECT * FROM tenk1;" in sample and "Seq Scan on tenk1" in sample
    assert sample in document


def test_saved_assessment_and_navigation():
    from rag.review import summarize

    assert summarize() == corpus.read_json(corpus.ART / "summary.json")
    demo = corpus.read_json(corpus.ART / "demo-navigation.json")
    listing, reading = demo["events"]
    assert listing["tool"] == "list_dir" and reading["tool"] == "read_file"
    path = reading["arguments"]["path"]
    assert path.rsplit("/", 1)[0] == listing["arguments"]["path"]
    assert path.rsplit("/", 1)[1] in listing["result"]["entries"]
    assert not listing["ids"] and set(demo["answer"]["source_ids"]) <= set(reading["ids"])
    assert demo["validation"] == "valid" and demo["answer"]["status"] == "answered"


def test_baseline_invalid_json_is_not_retried(index):
    calls = []

    def invalid_response(prompt):
        calls.append(prompt)
        return AIMessage(content='{"answer": true}')

    with patch.object(index, "vector", return_value=index.rows[:1]) as retrieve:
        result = assistant.run("Вопрос?", "baseline", index, RunnableLambda(invalid_response))
    retrieve.assert_called_once_with("Вопрос?")
    assert len(calls) == result["llm_calls"] == 1
    assert result["validation"] == "invalid_answer" and result["answer"] is None


def test_benchmark_resumes_only_with_matching_protocol(tmp_path):
    from rag.__main__ import benchmark

    for path in (corpus.ART / "runs").glob("*-Q*.json"):
        (tmp_path / path.name).symlink_to(path)
    with pytest.raises(SystemExit, match="without their protocol"):
        benchmark(None, None, tmp_path)
    manifest = tmp_path / "protocol.json"
    manifest.write_bytes((corpus.ART / "runs" / manifest.name).read_bytes())
    with patch.object(assistant, "run") as generate:
        benchmark(None, None, tmp_path)
        generate.assert_not_called()
    corpus.write_json(manifest, {"settings": {}})
    with pytest.raises(SystemExit, match="Protocol changed"):
        benchmark(None, None, tmp_path)
