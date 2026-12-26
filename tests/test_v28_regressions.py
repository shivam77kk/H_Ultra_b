"""V28 regression tests: dead-host exclusion, dynamic proceedings edition, B9 encryption/memory/microVM, multihop."""

from __future__ import annotations

from engine.multihop import is_multihop_query
from engine.rank import HybridRanker
from engine.slice import PageSlice


def test_v28_blocked_host_excluded_when_healthy_mirror_exists() -> None:
    """Known 400/403 blocked hosts are excluded from ranking when healthy HTTP 200 mirrors exist."""
    ranker = HybridRanker()
    docs = [
        {"url": "https://blocked.example.gov/press_kit/", "title": "Telescope Launch Press Kit", "text": "launched 2003", "blocked_host": True},
        {"url": "https://en.wikipedia.org/wiki/Sample_Telescope", "title": "Sample Telescope", "text": "launched on 25 August 2003", "blocked_host": False},
    ]
    r = ranker.rank_documents("Sample Space Telescope launch year", docs)
    assert [docs[rc.index]["url"] for rc in r] == ["https://en.wikipedia.org/wiki/Sample_Telescope"]


def test_v28_edition_before_most_recent_not_split_multihop() -> None:
    """A single-pair 'edition before the most recent' prompt stays a clean release lookup, not multi-hop."""
    assert not is_multihop_query("ACL main conference proceedings front matter of the edition before the most recent: papers accepted")


def test_v28_dynamic_proceedings_edition_selection() -> None:
    """Dynamically pick newest YYYY.acl-long.0 (or 2nd newest on prior edition) with no hardcoded years."""
    ranker = HybridRanker()
    docs = [
        {"url": "https://aclanthology.org/2027.acl-long.0.pdf", "title": "ACL 2027 Front Matter", "text": "ACL main conference proceedings accepted papers"},
        {"url": "https://aclanthology.org/2026.acl-long.0.pdf", "title": "ACL 2026 Front Matter", "text": "ACL main conference proceedings accepted papers"},
        {"url": "https://aclanthology.org/2025.acl-long.0.pdf", "title": "ACL 2025 Front Matter", "text": "ACL main conference proceedings accepted papers"},
    ]
    r_new = ranker.rank_documents("most recent ACL main conference proceedings front matter", docs)
    assert "2027.acl-long.0" in docs[r_new[0].index]["url"]
    r_prev = ranker.rank_documents("ACL main conference proceedings front matter of the edition before the most recent", docs)
    assert "2026.acl-long.0" in docs[r_prev[0].index]["url"]


def test_v28_proceedings_accepted_count_slice_boost() -> None:
    """Front-matter slice stating accepted main conference count beats preface filler."""
    ranker = HybridRanker()
    slices = [
        PageSlice("s-pref", "section", "Preface", "Welcome to the annual conference held this summer.", 12, "Preface", raw_order=0),
        PageSlice("s-cnt", "section", "Program Chairs", "Overall, we received 12,148 submissions and accepted 2,296 at the main conference and 2,163 as findings.", 24, "Program Chairs", raw_order=1),
    ]
    top = ranker.rank_slices("most recent main conference proceedings front matter accepted papers", slices, max_items=2)
    assert slices[top[0]].slice_id == "s-cnt"


def test_v28_b9_cloud_run_microvm_and_free_tier_slices() -> None:
    """Security picks 2nd-gen microVM/Sandbox2 over overview; finance picks 2M free tier over GiB-s explainer."""
    ranker = HybridRanker()
    fin = [
        PageSlice("s-exp", "section", "Pricing tables", "The following pricing tables use the GiB-second unit. Running a 1 GiB instance for 1 second.", 22, "Pricing tables", raw_order=0),
        PageSlice("s-free", "section", "Free tier", "Free tier (based on us-central1 active pricing): Requests - 2 million free per month.", 18, "Free tier", raw_order=1),
    ]
    assert fin[ranker.rank_slices("production review", fin, role="finance", max_items=2)[0]].slice_id == "s-free"

    sec = [
        PageSlice("s-ov", "section", "Overview", "This chapter covers security and shared responsibility between AWS and you.", 15, "Overview", raw_order=0),
        PageSlice("s-vm", "section", "Execution environments", "The second generation execution environment is based on Linux microVMs with seccomp and Sandbox2 Linux namespaces.", 24, "Execution environments", raw_order=1),
    ]
    assert sec[ranker.rank_slices("production review", sec, role="security", max_items=2)[0]].slice_id == "s-vm"
