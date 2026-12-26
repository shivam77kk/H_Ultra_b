from __future__ import annotations

from engine.dates import extract_document_date


def test_v46_iam_policy_version_date_not_used_as_doc_date():
    html = (
        "<html><body><h1>Service Encryption Docs</h1>"
        "<pre><code>{\"Version\":\"2012-10-17\",\"Statement\":[{\"Effect\":\"Allow\"}]}</code></pre>"
        "<p>Configure customer managed keys for environment variable encryption.</p></body></html>"
    )
    assert extract_document_date(html, "https://docs.example.com/service/encryption.html") is None
