# Documentation Index

Complete technical documentation for the `agent-search/1` search engine (Hack the Flame 2.0, Track 1). Every detail in these files is verified against the current source code in `server.py`, `engine/`, `ui/`, `scripts/`, and `tests/`.

## Documents

| Guide | What It Covers |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | End-to-end architecture, Mermaid request-lifecycle diagrams (`/find`, `/inspect`, `/open`), module map, caching & singleflight isolation, concurrency model, Apple M5 CPU-vs-MPS rationale, and security boundaries. |
| [API_CONTRACT.md](API_CONTRACT.md) | Official `agent-search/1` HTTP contract, exact request/response schemas, byte & time caps, `warnings[]` & `error` codes, `account` handling & redaction rules, plus internal X-Ray/health/corpus endpoints. |
| [FAILURE_CLASSES.md](FAILURE_CLASSES.md) | How the engine handles each failure class (`1, 2, 3, 4, 5, 6, 7, 9, 10`) using general rules — exact mechanisms, edge cases, and linked pytest coverage. |
| [OPERATIONS.md](OPERATIONS.md) | Installation, complete `.env` reference, running `run-benchmark.sh` (`check`, `practice`, `final`, `RESUME`), flight recorder format, offline `scripts/replay.py`, startup benchmarking, X-Ray UI usage, and the post-practice-run debug loop. |
| [SUBMISSION.md](SUBMISSION.md) | Final hand-in package: verified 150–200 word project description, deliverables checklist, demo video guide, `r50-48-672t` vs `r45-best-49` comparison, and honest limits. |

## Related Top-Level Files

- [../README.md](../README.md) — Quickstart, measured benchmarks, and summary of spec reconciliations / known limits.
- [../UI-SPEC.md](../UI-SPEC.md) — Design system and XSS-safety contract for the X-Ray console at `GET /`.
- [../.env.example](../.env.example) — Annotated environment template.

## Recommended Reading Paths

- **Judges / reviewers (5 min):** [../README.md](../README.md) → [ARCHITECTURE.md](ARCHITECTURE.md) → [FAILURE_CLASSES.md](FAILURE_CLASSES.md).
- **Integrating or testing the HTTP API:** [API_CONTRACT.md](API_CONTRACT.md) → [OPERATIONS.md](OPERATIONS.md).
- **Debugging a practice run:** [OPERATIONS.md](OPERATIONS.md#post-practice-run-debug-loop) → [FAILURE_CLASSES.md](FAILURE_CLASSES.md).
