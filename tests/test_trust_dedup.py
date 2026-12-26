from __future__ import annotations

from engine.trust import assess_evidence, deduplicate_indices
from engine.verify import analyze_claim_support


def test_evidence_beats_listicles_and_dedup_collapses_clones():
    clone = (
        "Top 7 Best Job Queues 2026 Ultimate Guide! Affiliate disclosure: we may earn a commission. "
        "QueueAlpha is the best choice for everyone looking for fast scalable jobs on any server today. "
        "QueueBeta is another great tool to consider when scaling modern cloud workloads effortlessly."
    )
    measured = (
        "We benchmarked three job queues on a single 4 vCPU, 8 GB RAM server with 10,000 small jobs/day. "
        "Our test setup measured median latency 1.8 ms, p95 latency 4.2 ms, peak memory 42 MB, and 0% error rate. "
        "I ran this reproducible benchmark script over 24 hours; raw results show QueueGamma uses minimal overhead."
    )
    e_clone = assess_evidence(clone, title="Top 7 Best Job Queues 2026", date=None)
    e_meas = assess_evidence(measured, title="Single-server queue benchmark", date="2026-10-12", provenance="measured-report")
    assert e_meas.quality > e_clone.quality + 0.35
    assert e_clone.is_listicle is True and e_clone.is_affiliate is True

    # 3 near-identical clones must collapse into 1 representative
    texts = [clone, clone + " Check our partner link.", clone + " Buy now!", measured]
    scores = [0.6, 0.59, 0.58, 0.9]
    kept, dup_counts = deduplicate_indices(texts, scores, threshold=0.58)
    assert len(kept) == 2
    assert 3 in kept  # measured report kept
    assert sum(dup_counts.values()) == 2


def test_claim_check_separates_holding_from_argument_and_dissent():
    passages = [
        ("Procedural Background", "Petitioner filed an administrative appeal after counsel missed a statutory filing deadline."),
        ("Arguments", "Petitioner argues that the Fifth Amendment gives a person in removal proceedings a constitutional right to effective assistance of counsel."),
        ("Dissenting Opinion", "Judge Smith, dissenting: I would have held that the Fifth Amendment guarantees effective counsel in deportation proceedings."),
        ("Analysis and Holding", "We have repeatedly held that there is no constitutional right to effective assistance of counsel under the Fifth Amendment in removal proceedings."),
    ]
    q = 'A filing cites a case for this claim: "The Fifth Amendment gives a person in removal proceedings a constitutional right to effective assistance of counsel." Answer supported or contradicted, and give the exact sentence from the opinion that decides it.'
    v = analyze_claim_support(q, passages)
    assert v.is_claim_check is True
    assert v.stance == "contradicted"
    assert v.deciding_role == "holding"
    assert "no constitutional right" in v.deciding_sentence.lower()

    # Supported claim with "not just" contrast modifier must NOT flip to contradicted!
    passages2 = [
        ("En Banc Opinion", "We conclude that claim terms must be read in light of the entire patent, including the specification, not just the single claim where the term appears."),
    ]
    q2 = 'A brief cites a ruling for this claim: "Claim terms must be read in light of the entire patent, including the specification, not just the single claim where the term appears." Answer supported or contradicted.'
    v2 = analyze_claim_support(q2, passages2)
    assert v2.stance == "supported"
    assert v2.deciding_role == "holding"
