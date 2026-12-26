"""V30 regression tests: B10 gender/infobox/earliest-prize/inductees/namesake & B9 add-on/mirror/patch-gap."""

from __future__ import annotations

from engine.rank import HybridRanker
from engine.slice import PageSlice


def test_v30_nobel_male_colaureate_and_earliest_org_award() -> None:
    """Distinguish male vs female co-laureate /facts/ pages and pick earliest award year on 'first'/'before joint'."""
    ranker = HybridRanker()
    docs_pair = [
        {"url": "https://www.nobelprize.org/prizes/chemistry/1935/joliot-curie/facts/", "title": "Irène Joliot-Curie — Facts", "text": "Nobel Prize 1935. Born 1897. She was the daughter of Marie Curie and wife of Frédéric."},
        {"url": "https://www.nobelprize.org/prizes/chemistry/1935/joliot/facts/", "title": "Frédéric Joliot — Facts", "text": "Nobel Prize 1935. Born 1900. He was the husband of Irène Joliot-Curie."},
    ]
    r_m = ranker.rank_documents("Nobel chemistry synthesis male co-laureate birth", docs_pair)
    assert "/joliot/facts/" in docs_pair[r_m[0].index]["url"]

    docs_org = [
        {"url": "https://www.nobelprize.org/prizes/peace/1963/red-cross/facts/", "title": "Red Cross — 1963", "text": "Nobel Peace Prize 1963"},
        {"url": "https://www.nobelprize.org/prizes/peace/1917/red-cross/facts/", "title": "Red Cross — 1917", "text": "Nobel Peace Prize 1917"},
    ]
    r_o = ranker.rank_documents("International Committee first Nobel Peace Prize before joint", docs_org)
    assert "/1917/red-cross/" in docs_org[r_o[0].index]["url"]


def test_v30_bio_suppresses_wikipedia_infobox_and_inductees() -> None:
    """Bio queries demote Wikipedia infobox tables even with dates/numbers and demote /inductees/ behind /facts/."""
    ranker = HybridRanker()
    slices = [
        PageSlice("s-info", "table", "Table: Scientist X - Wikipedia — Table", "Table: Scientist X\n| Born | 19 June 1906 | Died 1979 | 1945 Prize |", 22, "Scientist X", raw_order=0),
        PageSlice("s-lead", "section", "Scientist X (1/3)", "Scientist X (19 June 1906 – 12 August 1979) was a German-born British biochemist.", 20, "Scientist X", raw_order=1),
    ]
    assert slices[ranker.rank_slices("Nobel medicine Berlin born laureate birth", slices, max_items=2)[0]].slice_id == "s-lead"

    docs = [
        {"url": "https://www.invent.org/inductees/person-a", "title": "Person A", "text": "Born 1910 London Nobel transistor"},
        {"url": "https://www.nobelprize.org/prizes/physics/1956/person-a/facts/", "title": "Person A — Facts", "text": "Born: 13 February 1910, London. Nobel Prize 1956."},
    ]
    r = ranker.rank_documents("Nobel transistor London born birth year", docs)
    assert "/facts/" in docs[r[0].index]["url"]


def test_v30_b9_ephemeral_disk_subscription_and_cn_mirror() -> None:
    """Finance drops Ephemeral Disk and Monthly requests example; engineering drops .amazonaws.cn mirrors."""
    ranker = HybridRanker()
    fin = [
        PageSlice("s-eph", "table", "Table: Ephemeral Disk", "Table: Ephemeral Disk\n| Resource | Default USD |\n| --- | --- |\n| Disk | $0.001 |", 20, "Disk", raw_order=0),
        PageSlice("s-req", "section", "Free tier (Request-based billing)", "Free tier (based on us-central1): Requests - 2 million free per month.", 18, "Free tier", raw_order=1),
    ]
    assert fin[ranker.rank_slices("production review", fin, role="finance", max_items=2)[0]].slice_id == "s-req"

    cf_fin = [
        PageSlice("s-cnt", "table", "Table: Containers", "Table: Containers\n| Workers Paid | 25 GiB-hours included |", 18, "Containers", raw_order=0),
        PageSlice("s-ex1", "table", "Table: Example 1", "Table: Example 1\n| Subscription | $5.00 |\n| Requests | $1.50 (additional $0.30/million) |", 24, "Example 1", raw_order=1),
    ]
    assert cf_fin[ranker.rank_slices("Workers paid plan", cf_fin, role="finance", max_items=2)[0]].slice_id == "s-ex1"

    eng_docs = [
        {"url": "https://docs.amazonaws.cn/en_us/lambda/latest/dg/gettingstarted-limits.html", "title": "Quotas", "text": "10,240 MB memory"},
        {"url": "https://docs.aws.amazon.com/lambda/latest/dg/gettingstarted-limits.html", "title": "Quotas", "text": "10,240 MB memory"},
    ]
    r_e = ranker.rank_documents("launch review", eng_docs, role="engineering")
    assert "docs.aws.amazon.com" in eng_docs[r_e[0].index]["url"]
