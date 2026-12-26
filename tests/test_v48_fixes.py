from __future__ import annotations

import json

from engine.slice import analyze_page


def test_v48_cap_opinion_json_preserves_majority_dissent_and_date():
    payload = {
        "name": "Alpha v. Beta",
        "name_abbreviation": "Alpha v. Beta",
        "decision_date": "2008-08-05",
        "casebody": {
            "opinions": [
                {
                    "type": "majority",
                    "text": "We hold that there is no right under the Fifth Amendment in this context.",
                },
                {
                    "type": "dissent",
                    "text": "I respectfully dissent from the majority holding.",
                },
            ]
        },
    }
    analysis = analyze_page(
        json.dumps(payload),
        "https://static.case.law/f3d/999/cases/0001-01.json",
        content_type="application/json",
    )
    assert analysis.doc_date == "2008-08-05"
    assert len(analysis.slices) == 2
    assert analysis.slices[0].provenance == "official-opinion"
    assert "Majority opinion" in analysis.slices[0].title
    assert analysis.slices[1].provenance == "court-dissent"
    assert analysis.slices[0].date == "2008-08-05"
