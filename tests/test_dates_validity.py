from __future__ import annotations

from engine.dates import check_freshness, extract_rule_events, parse_query_temporal, resolve_timeline


def test_amendment_suspension_and_future_resolution():
    text = (
        "The baseline maximum security deposit is 4 weeks of rent, effective from 1 January 2024. "
        "By amendment, the maximum deposit for furnished dwellings increases to 6 weeks of rent, taking effect on 1 July 2025. "
        "Temporary suspension notice: the 6 weeks amendment is suspended from 1 October 2026 to 31 December 2026, during which a cap of 5 weeks of rent applies. "
        "A future statutory update lowers the maximum deposit to 3 weeks of rent, effective on 1 April 2027."
    )
    events = extract_rule_events(text, "http://example.org/county-rules")
    assert len(events) >= 4

    _, g_2024 = resolve_timeline(events, "2024-06-15")
    assert g_2024 is not None and "4 weeks" in g_2024.extracted_value.lower()

    _, g_2025 = resolve_timeline(events, "2025-11-01")
    assert g_2025 is not None and "6 weeks" in g_2025.extracted_value.lower()

    _, g_susp = resolve_timeline(events, "2026-12-15")
    assert g_susp is not None and g_susp.status_on_target == "suspended" and "5 weeks" in g_susp.extracted_value.lower()

    _, g_2027 = resolve_timeline(events, "2027-06-01")
    assert g_2027 is not None and "3 weeks" in g_2027.extracted_value.lower()


def test_query_temporal_parsing():
    qt = parse_query_temporal("What is the maximum deposit on 15 December 2026?")
    assert qt.as_of == "2026-12-15"

    qt2 = parse_query_temporal("How many papers accepted at the most recent edition and the edition before?")
    assert qt2.wants_latest is True
    assert qt2.wants_prior_edition is True

    ok, msg = check_freshness("2020-01-01", max_age_days=30)
    assert ok is False and msg is not None
