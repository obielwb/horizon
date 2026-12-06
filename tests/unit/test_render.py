from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest

from horizon.domain.models import Dimension, MarketFinding, MarketReport, RunResult
from horizon.report.render import (
    CSV_COLUMNS,
    inline_md,
    md_text,
    render_html,
    render_markdown,
    safe_url,
    to_csv,
    write_run_artifacts,
)
from tests.unit._run_result_factory import cite, run_result, scored_startup

# --------------------------------------------------------------------------- safe_url


@pytest.mark.parametrize(
    "url",
    [
        "https://pampa.example/",
        "http://pampa.example/a?b=1#c",
        "HTTPS://PAMPA.EXAMPLE/",
        "  https://pampa.example/  ",
    ],
)
def test_safe_url_accepts_absolute_http_urls(url: str) -> None:
    assert safe_url(url) == url.strip()


@pytest.mark.parametrize(
    "url",
    [
        "javascript:alert(1)",
        "JavaScript:alert(1)",
        "  javascript:alert(1)",
        "java\tscript:alert(1)",
        "java\nscript:alert(1)",
        "\x00javascript:alert(1)",
        "data:text/html;base64,PHNjcmlwdD5hbGVydCgxKTwvc2NyaXB0Pg==",
        "DATA:text/html,<script>alert(1)</script>",
        "vbscript:msgbox(1)",
        "file:///etc/passwd",
        "//evil.example/x",
        "/relative/path",
        "https://",
        "https://evil.example/a b",
        "",
        None,
    ],
)
def test_safe_url_rejects_unsafe_or_malformed(url: str | None) -> None:
    assert safe_url(url) is None


def test_inline_md_escapes_html_and_drops_unsafe_links() -> None:
    html = str(inline_md("<b>x</b> [ok](https://a.example) [bad](javascript:alert(1)) *em*"))
    assert "<b>" not in html and "&lt;b&gt;" in html
    assert '<a href="https://a.example">ok</a>' in html
    assert 'href="javascript' not in html
    assert "[bad](javascript:alert(1))" in html  # left as inert text
    assert "<em>em</em>" in html


def test_inline_md_does_not_render_images() -> None:
    html = str(inline_md("![pixel](https://tracker.example/p.gif)"))
    assert "<img" not in html


def test_md_text_neutralizes_tables_html_and_unsafe_links() -> None:
    text = md_text("a | b\n<script>x</script> [click](javascript:alert(1)) [ok](https://a.example)")
    assert "\n" not in text
    assert "a \\| b" in text
    assert "<script>" not in text
    assert "javascript:" not in text
    assert "[ok](https://a.example)" in text


# --------------------------------------------------------------------------- markdown


def test_markdown_has_metadata_summary_and_sections() -> None:
    md = render_markdown(run_result())
    assert md.startswith("# Horizon report: AI startups in Brazil")
    for expected in (
        "| Model | `gpt-4.1-mini` |",
        "| Cost | US$0.0334 |",
        "| Duration | 95.0 s |",
        "| Status | success |",
        "## Executive summary",
        "## Rejected candidates",
        "E-commerce agency; no AI product.",
        "## Method and limitations",
        "Verify the facts against primary sources",
    ):
        assert expected in md
    assert "Warning" not in md


def test_markdown_ranks_by_score() -> None:
    md = render_markdown(run_result())
    assert "| 1 | [Pampa Robotics](#startup-1) | Tier 1 | 81.5 | 80% |" in md
    assert "| 2 | [Cafezal Vision](#startup-2) | Tier 2 | 62.0 |" in md
    assert md.index("## 1. Pampa Robotics") < md.index("## 2. Cafezal Vision")


def test_markdown_numbers_and_links_citations_with_quotes() -> None:
    md = render_markdown(run_result())
    section = md.split("## 1. Pampa Robotics")[1].split("## 2.")[0]
    assert (
        '1. [https://pampa.example/](<https://pampa.example/>): "Pampa Robotics builds AI" '
        "(quote verified)" in section
    )
    assert (
        '3. [https://news.example.org/pampa-seed](<https://news.example.org/pampa-seed>): "raised'
        in (section)
    )
    # dimension rationale and funding fact point at the same numbered sources
    assert "| Technology & innovation | 4/5 | Trains its own vision models" in section
    assert "[[1]](<https://pampa.example/>) |" in section
    assert "Seed, US$2.5M, 2024 (investors: Fictional Ventures) [[3]]" in section


def test_markdown_dimension_scores_and_red_flags() -> None:
    md = render_markdown(run_result())
    for label in (
        "Technology & innovation",
        "Market potential",
        "Team strength",
        "Funding attractiveness",
        "NVIDIA alignment",
        "Traction",
    ):
        assert f"| {label} |" in md
    assert "### Red flags\n\n- Revenue figures not disclosed." in md


def test_markdown_marks_unverified_and_unsafe_citations() -> None:
    startup = scored_startup(
        "Sertao Labs",
        domain="sertao.example",
        score=55,
        citations=[cite("javascript:alert(1)", "evil", verified=False)],
    )
    md = render_markdown(run_result(startups=[startup]))
    assert "(link removed: unsupported URL)" in md
    assert "(quote not verified)" in md
    assert "](<javascript" not in md


@pytest.mark.parametrize("status", ["budget_exceeded", "failed", "running"])
def test_warning_banner_when_run_did_not_succeed(status: str) -> None:
    result = run_result(status=status, error="budget of $2.00 reached")  # type: ignore[arg-type]
    md = render_markdown(result)
    html = render_html(result)
    assert f"**Warning: {status.replace('_', ' ')}.**" in md
    assert "budget of $2.00 reached" in md
    assert "Warning:" in html


def test_markdown_handles_empty_run() -> None:
    md = render_markdown(run_result(status="failed", startups=[]))
    assert "No startup passed every check in this run." in md


def test_method_section_describes_the_crew() -> None:
    md = render_markdown(run_result())
    html = render_html(run_result())
    for text in (md, html):
        assert "Six specialist agents (CrewAI" in text
        assert "Code, not the agents, verified every quote and computed the scores." in text
        assert "pipeline" not in text.lower()


# --------------------------------------------------------------------------- market context


def _with_market(market: MarketReport | None) -> RunResult:
    return run_result(market=market)


MARKET = MarketReport(
    summary="Brazil concentrates most LatAm AI funding, led by São Paulo.",
    findings=[
        MarketFinding(
            claim="AI startups raised more in 2025 than in 2024.",
            citation=cite("https://news.example.org/ai-2025", "raised more in 2025"),
        ),
        MarketFinding(
            claim="Agtech is the largest AI vertical.",
            citation=cite("https://report.example.org/agtech", "largest vertical", verified=False),
        ),
        MarketFinding(  # same source and quote as the first finding: shares number [1]
            claim="Growth was driven by later-stage rounds.",
            citation=cite("https://news.example.org/ai-2025", "raised more in 2025"),
        ),
    ],
)


def test_market_section_only_when_the_run_has_one() -> None:
    for render in (render_markdown, render_html):
        assert "Market context" not in render(_with_market(None))
        assert "Market context" in render(_with_market(MARKET))


def test_markdown_market_findings_cite_numbered_sources() -> None:
    md = render_markdown(_with_market(MARKET))
    section = md.split("## Market context")[1].split("## 1. Pampa Robotics")[0]
    assert "Brazil concentrates most LatAm AI funding" in section
    assert (
        "- AI startups raised more in 2025 than in 2024. [[1]](<https://news.example.org/ai-2025>)"
        in section
    )
    assert (
        "- Agtech is the largest AI vertical. [[2]](<https://report.example.org/agtech>)" in section
    )
    assert "- Growth was driven by later-stage rounds. [[1]]" in section
    assert (
        "1. [https://news.example.org/ai-2025](<https://news.example.org/ai-2025>): "
        '"raised more in 2025" (quote verified)' in section
    )
    assert "2. [https://report.example.org/agtech]" in section
    assert '"largest vertical" (quote not verified)' in section
    assert "3. " not in section
    # placed between the executive summary and the per-startup sections
    assert md.index("## Executive summary") < md.index("## Market context")


def test_markdown_market_with_summary_only() -> None:
    md = render_markdown(_with_market(MarketReport(summary="Early-stage market.")))
    section = md.split("## Market context")[1].split("## 1. Pampa Robotics")[0]
    assert "Early-stage market." in section
    assert "Market sources" not in section


def test_html_market_findings_link_to_anchored_sources() -> None:
    html = render_html(_with_market(MARKET))
    section = html.split("Market context")[1].split("1. Pampa Robotics")[0]
    assert section.count('href="#market-c1"') == 2
    assert 'href="#market-c2"' in section
    assert 'id="market-c1"' in section and 'id="market-c2"' in section
    assert '<a href="https://news.example.org/ai-2025"' in section
    assert "&ldquo;raised more in 2025&rdquo;" in section
    assert "quote not verified" in section


def test_market_text_from_the_agents_is_escaped_and_unsafe_links_dropped() -> None:
    hostile = MarketReport(
        summary="<script>alert('m')</script> [x](javascript:alert(1))",
        findings=[
            MarketFinding(
                claim="<img src=x onerror=alert(1)> | pipe",
                citation=cite("javascript:alert(1)", "<b>q</b>"),
            )
        ],
    )
    html = render_html(_with_market(hostile))
    assert "<script>" not in html and "<img" not in html and "<b>q</b>" not in html
    assert 'href="javascript' not in html.lower()
    assert "link removed: unsupported url" in html.lower()

    md = render_markdown(_with_market(hostile))
    section = md.split("## Market context")[1].split("## 1. Pampa Robotics")[0]
    assert "<script>" not in section and "<img" not in section
    assert "](<javascript" not in section and "](javascript" not in section
    assert "(link removed: unsupported URL)" in section


# --------------------------------------------------------------------------- html


def _hostile_result() -> RunResult:
    startup = scored_startup(
        "<script>alert('name')</script>",
        domain="hostile.example",
        score=70,
        description="Great <img src=x onerror=alert(1)> [click](javascript:alert(1))",
        rationale='Uses <script>steal()</script> and [docs](https://docs.hostile.example) "q"',
        citations=[
            cite("javascript:alert(document.cookie)", "<b>quoted</b>"),
            cite(" JaVaScRiPt:alert(1)", "q2"),
            cite("data:text/html,<script>alert(1)</script>", "q3"),
        ],
        red_flags=["<iframe src=https://evil.example></iframe>"],
    )
    return run_result(startups=[startup])


def test_html_escapes_llm_text() -> None:
    html = render_html(_hostile_result())
    assert "<script>" not in html
    assert "<img" not in html
    assert "<iframe" not in html
    assert "<b>quoted</b>" not in html
    assert "&lt;script&gt;alert(&#39;name&#39;)&lt;/script&gt;" in html
    assert "&lt;script&gt;steal()&lt;/script&gt;" in html


def test_html_never_links_unsafe_schemes() -> None:
    html = render_html(_hostile_result()).lower()
    assert 'href="javascript' not in html
    assert 'href=" javascript' not in html
    assert 'href="data:' not in html
    assert html.count("link removed: unsupported url") == 3


def test_html_keeps_safe_markdown_links_from_llm_text() -> None:
    html = render_html(_hostile_result())
    assert '<a href="https://docs.hostile.example">docs</a>' in html


def test_html_is_email_safe_and_branded() -> None:
    html = render_html(run_result())
    assert html.startswith("<!DOCTYPE html>")
    assert "#76b900" in html
    assert "<style" not in html  # inline CSS only
    assert "<script" not in html
    assert 'role="presentation"' in html
    # numbered footnotes link to anchored source rows with the quote shown
    assert 'href="#startup-1-c1"' in html
    assert 'id="startup-1-c1"' in html
    assert '<a href="https://pampa.example/"' in html
    assert "&ldquo;Pampa Robotics builds AI&rdquo;" in html


# --------------------------------------------------------------------------- csv


def test_csv_columns_and_rows() -> None:
    rows = list(csv.DictReader(io.StringIO(to_csv(run_result()))))
    assert tuple(rows[0].keys()) == CSV_COLUMNS
    assert [r["name"] for r in rows] == ["Pampa Robotics", "Cafezal Vision"]
    first = rows[0]
    assert first["rank"] == "1"
    assert first["tier"] == "tier_1"
    assert first["weighted_score"] == "81.5"
    assert first[Dimension.TECHNOLOGY_INNOVATION.value] == "4"
    assert first[Dimension.TRACTION.value] == "3"
    assert first["n_citations"] == "4"


def test_csv_quotes_commas_in_names() -> None:
    startup = scored_startup("Acme, Inc.", domain="acme.example", score=50)
    rows = list(csv.reader(io.StringIO(to_csv(run_result(startups=[startup])))))
    assert rows[1][1] == "Acme, Inc."


# --------------------------------------------------------------------------- artifacts


def test_write_run_artifacts_creates_every_file(tmp_path: Path) -> None:
    result = run_result()
    paths = write_run_artifacts(result, tmp_path)

    run_dir = tmp_path / "20261103-brazil-abc123"
    assert set(paths) == {"result", "manifest", "markdown", "html", "csv"}
    assert {p.name for p in run_dir.iterdir()} == {
        "result.json",
        "manifest.json",
        "report.md",
        "report.html",
        "startups.csv",
    }
    assert all(p.parent == run_dir for p in paths.values())
    assert RunResult.model_validate_json(paths["result"].read_text()) == result
    assert json.loads(paths["manifest"].read_text())["run_id"] == "20261103-brazil-abc123"


def test_write_run_artifacts_is_idempotent(tmp_path: Path) -> None:
    write_run_artifacts(run_result(), tmp_path)
    paths = write_run_artifacts(run_result(), tmp_path)
    assert paths["markdown"].read_text().startswith("# Horizon report")
