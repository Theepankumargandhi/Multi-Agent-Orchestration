# Dependency audit exceptions

The October 19, 2026 follow-up raised both application and service constraints to
`cryptography>=50.0.2,<51`. The fresh Python 3.11 service-requirements audit reports
no findings for `cryptography` 50.0.2. The existing CI policy passes; its five
ignored entries still correspond to the four ChromaDB advisories below. The
unwaived companion scan still fails on those ChromaDB findings. See the
[validation record](../validation-2026-10-19.md) for compatibility checks and scope.
No exception was added or renewed during this upgrade.

Reviewed: 2026-09-06. Re-review by: 2026-10-06.

Status observed on 2026-10-16: **re-review overdue**. The release-readiness scan
did not renew this risk acceptance or add exceptions. Do not treat a CI pass
with the existing ignores as an unqualified security clearance.

## orjson 3.13.0 (added 2026-12-18, re-review by 2027-01-18)

The CI audit temporarily ignores `PYSEC-2026-4403`, `PYSEC-2026-4404`, `PYSEC-2026-4405` and
`PYSEC-2026-4406` for orjson 3.13.0, the latest release; no fixed version exists on PyPI at
review time.

| ID | Problem |
|---|---|
| PYSEC-2026-4403 | hash collisions in `orjson.loads()` can substitute one object key for another |
| PYSEC-2026-4404 | heap buffer overflow in `orjson.dumps()` for strings followed by numbers |
| PYSEC-2026-4405 | use-after-free in `orjson.loads()` on a released memoryview |
| PYSEC-2026-4406 | heap buffer overflow in `orjson.dumps()` when closing nested arrays |

CiteRight does not import orjson. It arrives through ChromaDB, LangSmith, `langgraph-sdk` and
`langgraph-checkpoint-postgres`. In the installed versions, ChromaDB uses it only in its HTTP
client and server, which this project never starts (Chroma runs embedded, see below), and
LangSmith uses it to send traces, which is off unless `LANGSMITH_TRACING=true`. With tracing on,
user text is serialised by `orjson.dumps()`, so keep tracing off on any deployment that accepts
untrusted input until a fixed orjson is installed. The default SQLite checkpointer does not use
orjson.

Remove these four ignores as soon as a fixed orjson release is available.

## ChromaDB 1.5.9

The CI audit temporarily ignores `PYSEC-2026-311`, `CVE-2026-45830`, `CVE-2026-45831`, and `CVE-2026-45833` for ChromaDB 1.5.9 because no fixed PyPI release exists at review time.

The reported attack paths are Chroma's network FastAPI collection-management and multi-tenant authorization endpoints. This project uses Chroma only as an embedded `PersistentClient` through `langchain-chroma`; it does not start, mount, or expose the Chroma HTTP server. Only authenticated application ingestion scripts create/update collections, and the Kubernetes network policy exposes only the application API.

This is a time-bounded mitigation, not a claim that the dependency is safe in every mode. Remove the exceptions as soon as a fixed version is available. Do not deploy Chroma's Python HTTP server from this repository. A production multi-tenant version should prefer a patched managed vector store or an isolated Qdrant/Postgres-pgvector service with its own authentication and network policy.

The [original research advisory](https://www.hiddenlayer.com/sai-security-advisory/2026-06-chromadb-5)
describes the collection-update model-loading path for CVE-2026-45833. The
[reviewed advisory](https://github.com/advisories/GHSA-36p7-vc44-83pf), checked on
2026-10-16, still lists 0.4.17 through 1.5.9 as affected and no patched version.
Embedded-only use is a deployment-scope mitigation, not proof that every use of
the dependency is safe. An owner must re-evaluate the complete waiver set and
deployment constraints before a production release; this scan checked two
advisories directly, not every dependency or transitive vulnerability.
