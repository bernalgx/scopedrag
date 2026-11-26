import pytest

from scopedrag import (
    ScopedStore,
    build_context,
    chunk_id_for,
    chunk_text,
    contains_secret,
    determine_k,
    index_folder,
    iter_text_chunks,
    retrieve,
    route_call,
    Policy,
)


def test_chunk_text_keeps_fenced_code_together_and_respects_size():
    text = "# A\n\nintro\n\n```py\nx = 1\n\ny = 2\n```\n\n# B\n\n" + ("word " * 400)
    chunks = chunk_text(text, chunk_chars=300, overlap=20)
    assert all(len(c) <= 300 for c in chunks)
    assert any("x = 1\n\ny = 2" in c for c in chunks)


def test_chunk_text_empty():
    assert chunk_text("  \n\n ") == []


def test_chunk_id_is_stable():
    assert chunk_id_for("a.md", "hi") == chunk_id_for("a.md", "hi")
    assert chunk_id_for("a.md", "hi") != chunk_id_for("b.md", "hi")


@pytest.mark.parametrize(
    "text",
    [
        "AKIAABCDEFGHIJKLMNOP",
        "password = hunter22!",
        "postgres://user:pw12345@host/db",
        "-----BEGIN RSA PRIVATE KEY-----",
    ],
)
def test_contains_secret_true(text):
    assert contains_secret(text)


def test_contains_secret_false():
    assert not contains_secret("Chunking splits markdown into sections.")


def test_iter_text_chunks_skips_secrets_and_hidden(tmp_path):
    (tmp_path / "ok.md").write_text("# Title\n\nhello world\n")
    (tmp_path / ".env").write_text("API_KEY=abcdefghijklmnop1234\n")
    (tmp_path / "creds.md").write_text("Some notes\n\npassword = hunter22!\n")
    (tmp_path / ".hidden").mkdir()
    (tmp_path / ".hidden" / "x.md").write_text("hidden")
    records = {p.name: chunks for p, chunks in iter_text_chunks(tmp_path)}
    assert "ok.md" in records
    assert ".env" not in records and "x.md" not in records
    assert all("hunter22" not in c for c, _, _ in records.get("creds.md", []))


def test_determine_k_escalates_when_uncertain():
    assert determine_k("ab") == 5
    assert determine_k("a long enough question", []) == 5
    assert determine_k("a long enough question", [{"distance": 0.9}]) == 5
    assert determine_k("a long enough question", [{"distance": 0.1}, {"distance": 0.11}]) == 5
    assert determine_k("a long enough question", [{"distance": 0.1}, {"distance": 0.3}]) == 3


def test_build_context_truncates_and_marks():
    ctx, truncated = build_context(["a" * 100, "b" * 100], budget_tokens=40)  # cap = 140 chars
    assert truncated and ctx.startswith("a" * 100) and "b" * 100 not in ctx
    ctx, truncated = build_context(["short"], budget_tokens=100)
    assert (ctx, truncated) == ("short", False)
    assert build_context([]) == ("", False)


def test_gate_defaults_to_local_and_requires_opt_in():
    assert route_call(Policy(), "p", "reasoning").target == "local"
    assert route_call(Policy.from_dict({"sensitivity": "cloud_allowed"}), "p", "reasoning").target == "local"
    policy = Policy.from_dict({"sensitivity": "cloud_allowed", "cloud": {"reasoning": "big-model"}})
    assert route_call(policy, "p", "memory").target == "local"
    decision = route_call(policy, "p", "reasoning", ["c1"])
    assert decision.target == "cloud" and decision.model == "big-model"
    assert decision.permit and decision.permit.chunk_ids == ["c1"]


def test_gate_bad_config_falls_back_to_local():
    assert Policy.from_dict("nope").sensitivity == "local_only"
    assert Policy.from_dict({"sensitivity": "yes please"}).sensitivity == "local_only"


def test_store_requires_scope_and_filters_by_it(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# Alpha\n\nalpha secret-free content\n")
    store = ScopedStore(tmp_path / "idx")
    assert index_folder(docs, store, {"project_id": "one"}) == {"added": 1, "skipped": 0}
    # idempotent re-ingest
    assert index_folder(docs, store, {"project_id": "one"}) == {"added": 0, "skipped": 1}
    with pytest.raises(ValueError):
        store.query("alpha")
    assert store.query("alpha", scope={"project_id": "two"}) == []
    result = retrieve(store, "alpha content please", {"project_id": "one"})
    assert result["hits"] and "Alpha" in result["context"]
    assert result["hits"][0]["start_line"] >= 1
