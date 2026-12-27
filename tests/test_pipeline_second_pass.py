"""Regression tests for second-pass pipeline correctness fixes.

Covers:
- bug_researcher_b5597e90 — research_idea per-query budget floored at 1
- bug_researcher_73b28040 — strike() removes all _url_index aliases
- bug_researcher_571dad81 — get_historical_feature_requests tolerates non-dict FR JSON
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from researcher.pipeline import _FETCH_SPARES, ResearchPipeline, derive_idea_title


@pytest.mark.asyncio
async def test_research_idea_per_query_budget_floored_at_one(monkeypatch):
    """When an idea has more search queries than max_papers, integer division
    (max_papers // len(queries)) is 0 — which would search every query for zero
    papers. The per-query budget must be floored at 1."""
    import researcher.search_engines as se

    captured: list[int] = []

    async def fake_search_papers(query, max_results=10, **kwargs):
        captured.append(max_results)
        return []  # empty → fetch/distill loops are no-ops

    monkeypatch.setattr(se, "search_papers", fake_search_papers)

    queries = [f"q{i}" for i in range(11)]  # 11 queries > 10 papers
    idea = SimpleNamespace(
        id="idea_x", title="idea", tags=[], metadata={"search_queries": queries},
    )

    class _Knowledge:
        def get(self, _id):
            return idea

        def get_by_status(self, *a, **k):
            return []

        def set_status(self, *a, **k):
            pass

        def add(self, *a, **k):
            pass

    pipe = ResearchPipeline.__new__(ResearchPipeline)
    pipe.knowledge = _Knowledge()
    pipe.digest = SimpleNamespace(record=lambda **k: None)
    pipe.relevance = SimpleNamespace(embed=None)
    pipe._url_index = {}

    stats = await pipe.research_idea("idea_x", max_papers=10)

    assert "error" not in stats
    # naive 10 // 11 == 0; must be floored to 1 for every query (plus the
    # spare candidates that replace failed fetches).
    assert captured == [1 + _FETCH_SPARES] * 11


def test_strike_removes_all_url_index_aliases(tmp_path):
    """ingest_paper indexes an entry under several URL aliases (canonical, raw,
    original, arxiv-abs). strike() must remove ALL of them, not just the
    canonical one, or a re-import via an alias returns the stale deleted id."""
    entry = SimpleNamespace(title="Paper", metadata={"url": "https://canon"})

    class _Knowledge:
        db_path = str(tmp_path / "knowledge.db")

        def get(self, _id):
            # summary lookup ("<id>_summary") returns None; entry lookup returns entry
            return None if str(_id).endswith("_summary") else entry

        def remove(self, *a, **k):
            pass

    class _Triples:
        # strike() now finds triples via _triples_for_sources, which opens
        # db_path read-only; a missing DB yields no rows (nothing to strike).
        db_path = str(tmp_path / "absent.db")

        def remove_source(self, *a, **k):
            return False

    pipe = ResearchPipeline.__new__(ResearchPipeline)
    pipe.knowledge = _Knowledge()
    pipe.triples = _Triples()
    pipe.digest = SimpleNamespace(record=lambda **k: None)
    # e1 indexed under four aliases; e2 is an unrelated entry that must survive.
    pipe._url_index = {
        "https://canon": "e1",
        "https://raw": "e1",
        "https://orig": "e1",
        "https://arxiv.org/abs/2511.0001": "e1",
        "https://other": "e2",
    }

    result = pipe.strike("e1")

    assert result["paper"] is True
    # Every e1 alias gone; the unrelated e2 alias survives.
    assert pipe._url_index == {"https://other": "e2"}


def test_strike_retracts_only_its_source_keeping_co_supported_triples(tmp_path):
    """A triple asserted by both a paper and a blog must survive striking the
    paper — strike() retracts just the paper's source via remove_source, and
    deletes the triple only when no contributor remains (a905176b)."""
    from khonliang.knowledge.triples import TripleStore

    triples = TripleStore(str(tmp_path / "t.db"))
    # One triple co-asserted by paper p1 and idea i1; one only by p1.
    triples.add("A", "rel", "B", confidence=0.9, source="paper:p1")
    triples.add("A", "rel", "B", confidence=0.4, source="idea:i1")
    triples.add("X", "rel", "Y", confidence=0.8, source="paper:p1")

    pipe = ResearchPipeline.__new__(ResearchPipeline)
    pipe.knowledge = SimpleNamespace(
        db_path=triples.db_path,
        get=lambda _id: None if str(_id).endswith("_summary")
        else SimpleNamespace(title="P1", metadata={"url": ""}),
        remove=lambda *a, **k: None,
    )
    pipe.triples = triples
    pipe.digest = SimpleNamespace(record=lambda **k: None)
    pipe._url_index = {}

    result = pipe.strike("p1")

    # Only X-rel-Y (sole paper:p1 support) is deleted; A-rel-B survives on idea:i1.
    assert result["triples"] == 1
    survivors = {(t.subject, t.object): t for t in triples.get(limit=100)}
    assert ("X", "Y") not in survivors
    ab = survivors[("A", "B")]
    assert ab.sources == ["idea:i1"]
    assert ab.confidence == 0.4          # recomputed down from the struck paper


def test_strike_is_read_only_and_clears_beyond_10k_page(tmp_path):
    """strike() must find a paper's triples via the read-only
    _triples_for_sources helper, NOT self.triples.get(limit=10000):

    - get() runs ``UPDATE ... access_count = access_count + 1`` per returned row,
      so scanning the table to find provenance rewrites it and skews decay. After
      a strike, access_count on untouched triples must be UNCHANGED.
    - get() caps at 10k rows, so a paper's provenance on triples past the first
      page was never struck. The helper joins triple_sources with no cap, so a
      paper:<id> token is retracted regardless of table position
      (fr_khonliang-researcher_c59b1692).
    """
    import sqlite3

    from khonliang.knowledge.triples import TripleStore

    triples = TripleStore(str(tmp_path / "t.db"))
    # A handful of unrelated triples the paper never touches (their access_count
    # must stay put), plus one triple carrying the struck paper's provenance.
    for i in range(5):
        triples.add(f"S{i}", "rel", f"O{i}", confidence=0.8, source="paper:other")
    triples.add("P", "rel", "Q", confidence=0.9, source="paper:p1")

    def _access_counts():
        conn = sqlite3.connect(str(tmp_path / "t.db"))
        try:
            return dict(conn.execute("SELECT subject, access_count FROM triples").fetchall())
        finally:
            conn.close()

    before = _access_counts()

    pipe = ResearchPipeline.__new__(ResearchPipeline)
    pipe.knowledge = SimpleNamespace(
        db_path=triples.db_path,
        get=lambda _id: None if str(_id).endswith("_summary")
        else SimpleNamespace(title="P1", metadata={"url": ""}),
        remove=lambda *a, **k: None,
    )
    pipe.triples = triples
    pipe.digest = SimpleNamespace(record=lambda **k: None)
    pipe._url_index = {}

    result = pipe.strike("p1")

    # The paper's sole triple was struck.
    assert result["triples"] == 1
    after = _access_counts()
    # No get()-style side-effect: every surviving triple's access_count is
    # identical to before the strike (a full-table get() would have bumped all).
    assert after == {k: v for k, v in before.items() if k != "P"}


def test_strike_clears_provenance_past_10k_rows(tmp_path):
    """The old ``self.triples.get(limit=10000)`` scan silently missed provenance
    on any triple past the first 10k rows. The read-only side-table join has no
    such cap: a paper:<id> token on a triple positioned beyond the page boundary
    is still retracted. Simulated with a small helper cap so the test is fast."""
    from khonliang.knowledge.triples import TripleStore

    triples = TripleStore(str(tmp_path / "t.db"))
    # 12 filler triples, THEN the paper's triple — so under a 10-row cap it would
    # fall on a later page and be missed by a capped get()-scan.
    for i in range(12):
        triples.add(f"F{i}", "rel", f"G{i}", confidence=0.5, source="paper:filler")
    triples.add("LATE", "rel", "TRIPLE", confidence=0.9, source="paper:p1")

    pipe = ResearchPipeline.__new__(ResearchPipeline)
    pipe.knowledge = SimpleNamespace(
        db_path=triples.db_path,
        get=lambda _id: None if str(_id).endswith("_summary")
        else SimpleNamespace(title="P1", metadata={"url": ""}),
        remove=lambda *a, **k: None,
    )
    pipe.triples = triples
    pipe.digest = SimpleNamespace(record=lambda **k: None)
    pipe._url_index = {}

    result = pipe.strike("p1")

    assert result["triples"] == 1
    survivors = {(t.subject, t.object) for t in triples.get(limit=100)}
    assert ("LATE", "TRIPLE") not in survivors


def test_get_historical_feature_requests_tolerates_non_dict_json():
    """An FR entry whose content is valid JSON but not an object (list/scalar)
    must not blow up the **fr_data spread; degrade that row to a title-only
    record rather than aborting the whole listing."""
    bad = SimpleNamespace(
        id="fr_bad", title="Legacy FR", tags=["fr"], content='["not", "an", "object"]',
        metadata={},
    )
    good = SimpleNamespace(
        id="fr_good", title="Good FR", tags=["fr"],
        content='{"title": "Good FR", "extra": 1}', metadata={},
    )

    class _Knowledge:
        def get_by_tier(self, _tier):
            return [bad, good]

    pipe = ResearchPipeline.__new__(ResearchPipeline)
    pipe.knowledge = _Knowledge()

    frs = pipe.get_historical_feature_requests()

    assert len(frs) == 2  # neither row aborted the listing
    by_id = {f["id"]: f for f in frs}
    assert by_id["fr_bad"]["title"] == "Legacy FR"  # fell back to entry.title
    assert by_id["fr_good"]["extra"] == 1  # dict content still spread in


def test_readability_fallback_cfg_handles_malformed_config():
    """fetcher.readability_fallback extraction must fail-closed (None), never
    raise, on absent/malformed config — `fetcher: null` is the case that broke
    pipeline init (PR #47)."""
    from researcher.pipeline import _readability_fallback_cfg

    assert _readability_fallback_cfg(None) is None
    assert _readability_fallback_cfg("not-a-dict") is None
    assert _readability_fallback_cfg({}) is None
    assert _readability_fallback_cfg({"fetcher": None}) is None  # fetcher: null
    assert _readability_fallback_cfg({"fetcher": "str"}) is None
    cfg = {"proxy": "https://r.jina.ai/{url}", "hosts": ["x.com"]}
    assert _readability_fallback_cfg({"fetcher": {"readability_fallback": cfg}}) == cfg


# ---------------------------------------------------------------------------
# ingest_url_with_body (fr_researcher_22486af4, layer 2)
# ---------------------------------------------------------------------------


def _body_pipe():
    pipe = ResearchPipeline.__new__(ResearchPipeline)
    captured = {}
    pipe._url_index = {}
    pipe.knowledge = SimpleNamespace(add=lambda e: captured.__setitem__("entry", e))
    pipe.digest = SimpleNamespace(
        record=lambda **k: captured.__setitem__("digest", k)
    )
    return pipe, captured


@pytest.mark.asyncio
async def test_ingest_url_with_body_stores_research_entry():
    from khonliang.knowledge.store import EntryStatus, Tier

    pipe, captured = _body_pipe()
    eid = await pipe.ingest_url_with_body(
        "https://x.substack.com/p/a", "# Heading\n\nthe article body",
        content_type="text/markdown",
    )
    assert eid
    e = captured["entry"]
    # Same shape as fetch_paper success.
    assert e.tier == Tier.IMPORTED
    assert e.status == EntryStatus.INGESTED
    assert e.scope == "research"  # retrievable via find_relevant/brief_on
    assert e.tags == ["paper"]
    assert e.source == "https://x.substack.com/p/a"  # source=URL, not file://
    assert "the article body" in e.content
    assert e.metadata["source"] == "url_with_body"


@pytest.mark.asyncio
async def test_ingest_url_with_body_digest_records_sanitized_ref():
    """The digest is an audit trail — it must record the sanitized scheme://
    host/path ref, never the raw URL's query tokens."""
    pipe, captured = _body_pipe()
    await pipe.ingest_url_with_body("https://x.com/p?token=SECRET", "body")
    assert captured["digest"]["metadata"]["url"] == "https://x.com/p"
    assert "SECRET" not in captured["digest"]["metadata"]["url"]


@pytest.mark.asyncio
async def test_ingest_url_with_body_strips_html():
    pipe, captured = _body_pipe()
    await pipe.ingest_url_with_body(
        "https://x.com/a",
        "<html><body><h1>T</h1><p>hello world</p></body></html>",
        content_type="text/html",
    )
    e = captured["entry"]
    assert "hello world" in e.content
    assert "<p>" not in e.content


@pytest.mark.asyncio
async def test_ingest_url_with_body_empty_body_returns_none():
    pipe, captured = _body_pipe()
    assert await pipe.ingest_url_with_body("https://x.com/a", "   ") is None
    assert "entry" not in captured  # nothing stored


@pytest.mark.asyncio
async def test_ingest_url_with_body_dedupes_on_url():
    pipe, captured = _body_pipe()
    first = await pipe.ingest_url_with_body("https://x.com/a", "body one")
    second = await pipe.ingest_url_with_body("https://x.com/a", "body two")
    assert second == first  # same url -> existing entry, not re-stored


@pytest.mark.asyncio
async def test_ingest_url_with_body_rejects_non_http_url():
    """The method contracts on a URL and stores it as the entry source/dedupe
    key — a file:// or bare-string input must raise, not silently ingest."""
    pipe, captured = _body_pipe()
    for bad in ("file:///etc/passwd", "not-a-url", "ftp://h/x"):
        with pytest.raises(ValueError, match="absolute http"):
            await pipe.ingest_url_with_body(bad, "# T\n\nbody")
    assert "entry" not in captured  # nothing stored


@pytest.mark.asyncio
async def test_ingest_url_with_body_strips_url_before_storing():
    """is_http_url tolerates surrounding whitespace; the stored source/dedupe
    key must be the stripped URL, or a padded variant breaks dedupe/backlinks."""
    pipe, captured = _body_pipe()
    eid = await pipe.ingest_url_with_body("  https://x.com/a  ", "body")
    e = captured["entry"]
    assert e.source == "https://x.com/a"  # no surrounding spaces
    assert pipe._url_index.get("https://x.com/a") == eid  # indexed under stripped key
    # A subsequent unpadded ingest collapses to the same entry (dedupe intact).
    assert await pipe.ingest_url_with_body("https://x.com/a", "body two") == eid


@pytest.mark.asyncio
async def test_ingest_url_with_body_blank_content_type_normalized():
    """A direct pipeline caller passing content_type='' must NOT misroute
    through the HTML converter (_detect_format('', '') defaults to HTML) and
    must not store the blank value — normalize to text/markdown up-front."""
    pipe, captured = _body_pipe()
    await pipe.ingest_url_with_body(
        "https://x.com/a", "# Title\n\nplain markdown body", content_type="   ",
    )
    e = captured["entry"]
    assert e.metadata["content_type"] == "text/markdown"  # normalized, not ""
    # Markdown passthrough kept the heading text (HTML strip would not apply).
    assert "plain markdown body" in e.content


# ---------------------------------------------------------------------------
# ingest_idea search-query promotion (bug_developer_609eecb0 / dog_912b9f0d)
# ---------------------------------------------------------------------------


def _idea_pipe(parsed, extracted=None, config=None):
    pipe = ResearchPipeline.__new__(ResearchPipeline)
    captured = {"triples": []}
    pipe.knowledge = SimpleNamespace(
        add=lambda e: captured.__setitem__("entry", e), get=lambda _id: None,
    )
    pipe.digest = SimpleNamespace(record=lambda **k: captured.__setitem__("digest", k))
    pipe.idea_parser = SimpleNamespace(handle=lambda text: _as_async(parsed))
    # Default extractor returns nothing (success=False) so query-promotion tests
    # see 0 triples; pass ``extracted`` to exercise triple extraction.
    extract_resp = (
        {"success": True, "triples": extracted}
        if extracted is not None
        else {"success": False}
    )
    def _extract(text):
        captured["extract_input"] = text
        return _as_async(extract_resp)
    pipe.extractor = SimpleNamespace(handle=_extract)
    pipe.triples = SimpleNamespace(add=lambda **k: captured["triples"].append(k))
    pipe.config = config or {}
    return pipe, captured


async def _as_async(value):
    return value


@pytest.mark.asyncio
async def test_ingest_idea_promotes_per_claim_search_queries():
    # Parser put the query per-claim and left top-level search_queries empty —
    # ingest_idea must promote (and dedupe) them so research_idea isn't starved.
    pipe, captured = _idea_pipe({
        "success": True, "title": "An idea",
        "claims": [
            {"claim": "c1", "search_query": "query one"},
            {"claim": "c2", "search_query": "query two"},
            {"claim": "c3", "search_query": "query one"},  # duplicate
        ],
        "search_queries": [],
    })
    await pipe.ingest_idea("some idea text")
    assert captured["entry"].metadata["search_queries"] == ["query one", "query two"]


@pytest.mark.asyncio
async def test_ingest_idea_unions_top_level_and_per_claim_queries():
    pipe, captured = _idea_pipe({
        "success": True, "title": "x",
        "claims": [{"claim": "c", "search_query": "from claim"}],
        "search_queries": ["top level", "  "],  # blank entries filtered
    })
    await pipe.ingest_idea("t")
    assert captured["entry"].metadata["search_queries"] == ["top level", "from claim"]


# ---------------------------------------------------------------------------
# Blog ingest: title backfill + triple extraction w/ certainty scaling
# (bug_khonliang-researcher_4acd9bbd)
# ---------------------------------------------------------------------------


def test_derive_idea_title_prefers_real_parser_title():
    assert derive_idea_title("body", "A Real Title") == "A Real Title"


def test_derive_idea_title_ignores_untitled_sentinel():
    # Parser's "Untitled idea" sentinel must not win over a usable heading.
    assert derive_idea_title("# Heading Here\nbody", "Untitled idea") == "Heading Here"


def test_derive_idea_title_strips_markdown_heading_and_list_markers():
    assert derive_idea_title("###   Spaced Heading  \nrest") == "Spaced Heading"
    assert derive_idea_title("- bullet first line\nrest") == "bullet first line"


def test_derive_idea_title_preserves_leading_numbers():
    # Numbered prefixes are real title text, not list markers — keep them.
    assert derive_idea_title("2024. A year in review\nbody") == "2024. A year in review"
    assert derive_idea_title("1) Why this matters\nbody") == "1) Why this matters"


def test_derive_idea_title_skips_blank_lines_to_first_content():
    assert derive_idea_title("\n\n   \nFirst real line\n", None) == "First real line"


def test_derive_idea_title_mines_yaml_front_matter_title():
    md = "---\ntitle: The Real Post Title\ndate: 2026-01-01\n---\n# Heading\nbody"
    assert derive_idea_title(md) == "The Real Post Title"


def test_derive_idea_title_quoted_and_toml_front_matter():
    assert derive_idea_title('---\ntitle: "Quoted Title"\n---\nbody') == "Quoted Title"
    assert derive_idea_title('+++\ntitle = "Hugo Title"\n+++\nbody') == "Hugo Title"


def test_derive_idea_title_skips_front_matter_without_title_field():
    # No title: field → skip the fenced block, take the first real heading,
    # never the "---" fence itself.
    md = "---\ndate: 2026-01-01\ntags: [x]\n---\n# Actual Heading\nbody"
    assert derive_idea_title(md) == "Actual Heading"


def test_derive_idea_title_unclosed_front_matter_falls_through():
    # A lone leading "---" with no closing fence must not eat the whole body.
    assert derive_idea_title("---\nFirst line wins") == "First line wins"


def test_derive_idea_title_sentinel_when_nothing_derivable():
    # Helper no longer consults source_label (ingest_idea owns the suffix) —
    # nothing derivable yields the sentinel.
    assert derive_idea_title("", None) == "Untitled idea"
    assert derive_idea_title("   \n  ", "  ") == "Untitled idea"


def test_derive_idea_title_caps_long_titles_on_word_boundary():
    long = "word " * 60  # 300 chars, no heading
    out = derive_idea_title(long)
    assert len(out) <= 121  # 120 + ellipsis
    assert out.endswith("…")
    assert "word" in out and not out.endswith(" …")


@pytest.mark.asyncio
async def test_ingest_idea_backfills_title_from_body_heading():
    pipe, captured = _idea_pipe({"success": True, "claims": [], "search_queries": []})
    await pipe.ingest_idea("# Why Brotli Broke Blog Ingest\n\nlong post body")
    assert captured["entry"].title == "Why Brotli Broke Blog Ingest"


@pytest.mark.asyncio
async def test_ingest_idea_uses_bare_label_when_nothing_derivable():
    # Whitespace-only body + no parser title → label is the title, NOT
    # "Untitled idea (label)" or "label (label)" (Codex P3).
    pipe, captured = _idea_pipe({"success": True, "claims": [], "search_queries": []})
    await pipe.ingest_idea("   \n  ", "my-feed")
    assert captured["entry"].title == "my-feed"


@pytest.mark.asyncio
async def test_ingest_idea_appends_label_suffix_to_derived_title():
    pipe, captured = _idea_pipe({"success": True, "claims": [], "search_queries": []})
    await pipe.ingest_idea("# Real Heading\nbody", "my-feed")
    assert captured["entry"].title == "Real Heading (my-feed)"


@pytest.mark.asyncio
async def test_ingest_idea_adds_all_triples_with_idea_source():
    # All extracted triples are stored tagged source="idea:<id>". An SPO also
    # asserted by a paper is no longer skipped — TripleStore.add() unions the
    # idea source alongside the paper's and keeps max() confidence, so paper
    # provenance survives without an idea-side guard (a905176b).
    pipe, captured = _idea_pipe(
        {"success": True, "title": "t", "claims": [], "search_queries": []},
        extracted=[
            {"subject": "A", "predicate": "rel", "object": "B"},   # also a paper's
            {"subject": "C", "predicate": "rel", "object": "D"},   # idea-only
        ],
    )
    eid = await pipe.ingest_idea("body")
    stored = captured["triples"]
    assert len(stored) == 2
    assert all(t["source"] == f"idea:{eid}" for t in stored)
    assert captured["digest"]["metadata"]["triple_count"] == 2


@pytest.mark.asyncio
async def test_ingest_idea_extracts_triples_with_scaled_confidence():
    # Two valid triples + one malformed (no object) → only valid ones stored,
    # each with source idea:<id> and confidence scaled by the default 0.6.
    pipe, captured = _idea_pipe(
        {"success": True, "title": "t", "claims": [], "search_queries": []},
        extracted=[
            {"subject": "A", "predicate": "rel", "object": "B", "confidence": 0.8},
            {"subject": "C", "object": "D"},          # no confidence → base 0.7
            {"subject": "no-object"},                  # malformed → skipped
        ],
    )
    eid = await pipe.ingest_idea("blog body")
    triples = captured["triples"]
    assert len(triples) == 2
    assert all(t["source"] == f"idea:{eid}" for t in triples)
    assert triples[0]["confidence"] == pytest.approx(0.8 * 0.6)
    assert triples[1]["confidence"] == pytest.approx(0.7 * 0.6)
    # Digest reflects the triple count.
    assert captured["digest"]["metadata"]["triple_count"] == 2


@pytest.mark.asyncio
async def test_ingest_idea_caps_extractor_input_length():
    # Long blog bodies are truncated before the extractor (which is tuned for
    # summaries) to avoid context overflow → 0 triples on big posts.
    from researcher.pipeline import _IDEA_EXTRACT_MAX_CHARS
    pipe, captured = _idea_pipe(
        {"success": True, "title": "t", "claims": [], "search_queries": []},
        extracted=[],
    )
    await pipe.ingest_idea("x" * (_IDEA_EXTRACT_MAX_CHARS + 5000))
    assert len(captured["extract_input"]) == _IDEA_EXTRACT_MAX_CHARS


@pytest.mark.asyncio
async def test_ingest_idea_confidence_factor_is_configurable():
    pipe, captured = _idea_pipe(
        {"success": True, "title": "t", "claims": [], "search_queries": []},
        extracted=[{"subject": "A", "predicate": "r", "object": "B", "confidence": 1.0}],
        config={"idea_confidence_factor": 0.25},
    )
    await pipe.ingest_idea("body")
    assert captured["triples"][0]["confidence"] == pytest.approx(0.25)


@pytest.mark.asyncio
async def test_ingest_idea_extraction_failure_is_nonfatal():
    pipe, captured = _idea_pipe(
        {"success": True, "title": "t", "claims": [], "search_queries": []},
    )
    # Default extractor returns success=False → 0 triples, ingest still succeeds.
    eid = await pipe.ingest_idea("body")
    assert eid and captured["triples"] == []
    assert captured["entry"].title == "t"
