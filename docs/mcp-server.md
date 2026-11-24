# CiteRight as an MCP server

Chat assistants answer questions about your documents from whatever they retrieved or remember, and
nothing checks the answer against the documents. CiteRight's MCP server lets any MCP client
(Claude Desktop, Claude Code, Cursor, ...) search your documents with page citations and check an
answer, from any model or person, claim by claim.

```bash
python run_mcp.py   # stdio; clients start it themselves, see "Connect a client"
```

It runs locally against the same document store as the app. With `RAG_EMBEDDING_BACKEND=local`
it needs no API key, and checking calls no model: it is the app's deterministic grounding checker.

## Tools

| Tool | Input | Returns |
|---|---|---|
| `search_documents` | `query`, `limit` (≤ 10) | Passages, each with `source`, `page` and `text` |
| `check_answer` | `answer`, optional `question` | Per claim: `supported`, `unsupported` or `contradicted`, with the deciding passage; the overall verdict; `verified_answer` with only the supported sentences |
| `add_document` | `path` to a local PDF, Markdown or text file | The indexed file (pages, chunks); a file with the same name replaces the old one |
| `list_documents` | – | Files indexed with `add_document` |

`check_answer` retrieves evidence for the question and for each claim (at most 12), then checks:

- **Support:** the claim's words and phrasing overlap a retrieved passage.
- **Contradiction:** a passage about the same subject states a different number, the negation, or
  an opposite word (rose/fell, enabled/disabled). Figures computed from two stated numbers
  ("up 0.48 million" from 4.82 and 4.34) are not contradictions.
- **Stated reasons:** a "because ..." or "due to ..." must itself be in the evidence.

Example, against the answer evaluation's fictional annual report:

```text
check_answer("Revenue was 4.82 million euro in 2025, up 0.48 million euro from 2024.
              The Clifden site was offline for 12 days after an inverter failure.
              The battery storage pilot was delayed because the supplier went bankrupt.
              Tidewater paid 212,000 euro in member dividends.")

verdict: partly_supported (2/4 supported)
  supported     Revenue was 4.82 million euro in 2025, up 0.48 ...   report.pdf p.3
  contradicted  ... offline for 12 days ...                          report.pdf p.4 says 9 days
  unsupported   ... because the supplier went bankrupt               report.pdf p.4 gives the real reason
  supported     Tidewater paid 212,000 euro in member dividends.     report.pdf p.3
```

## Connect a client

Use the Python of the environment where CiteRight's requirements are installed, and absolute
paths. On Windows, `<python>` is `<repo>\.venv\Scripts\python.exe`; elsewhere `<repo>/.venv/bin/python`.

**Claude Code**

```bash
claude mcp add citeright -- <python> <repo>/run_mcp.py
```

**Claude Desktop** (`claude_desktop_config.json`) and **Cursor** (`.cursor/mcp.json`):

```json
{
  "mcpServers": {
    "citeright": {
      "command": "<python>",
      "args": ["<repo>/run_mcp.py"]
    }
  }
}
```

Then ask, for example: "Add C:\reports\annual.pdf to CiteRight, then check this summary against it."

## Whose documents

The tools read the shared docs indexed for the app and the uploads of one owner:
`CITERIGHT_MCP_OWNER`, or the app's local user when unset. The server has no login: anyone who can
start it on your machine reads that owner's uploads, as anyone who can read the store's files can.

## Limits

The checker compares words, not meaning. A correct claim paraphrased with entirely different words
comes back `unsupported`, and a wrong claim that reuses the passage's words and has no different
number, negation or opposite word comes back `supported`. Treat `supported` as "the documents say
something very close to this, here", and read the passage. Only two-number arithmetic is
recognised, and units are not converted.

The answer evaluation measures the same checker inside the app; see
[answer-evaluation.md](answer-evaluation.md) and [grounding-verification.md](grounding-verification.md).
