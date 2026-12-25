# Claim-level grounding and hallucination control

CiteRight includes an opt-in release gate between answer generation and evaluation. When enabled,
each sentence of the draft is streamed only after its claims are checked against the retrieved web,
local-RAG, knowledge-graph or calculator evidence. The whole draft is then verified, and only a
verified, repaired, or explicit abstention message is released as the final answer.

## Decision pipeline

1. Retrieved evidence is divided into bounded, fingerprinted evidence items.
2. The draft is divided into factual claims; questions, source lists, and honest failure messages are
   excluded.
3. Each claim is scored with lexical containment and a dependency-free hashed semantic baseline.
4. Numerical, time-sensitive, guarantee, security, legal, and medical-style claims use a stricter
   support threshold.
5. A claim is not supported when matching evidence states the opposite (see below).
6. Markdown citation URLs must appear in the retrieved-source allowlist.
7. Weighted claim coverage and citation precision produce an explainable policy confidence score.
8. The policy releases the draft, retains only supported claims, or fails closed with an abstention.
   An unsupported high-risk claim (numbers, guarantees, security, legal, medical) is removed by
   repair; the answer abstains only when less than half of it is supported or there is no evidence.

Each report includes claim/evidence fingerprints, component scores, unsupported high-risk and
contradicted counts, the policy decision, and an optional HMAC-bound receipt. Ordinary `general`
conversation is marked `not_required` so the control does not force retrieval for every chat message.

## Contradiction checks (policy v2)

Word overlap alone rated "The model is available on Groq" at 0.90 support against "The model is not
available on Groq". For each clause of a claim, the verifier now finds the evidence sentence about the
same subject (at least half of the claim's content words) and checks three signals:

- **Numbers:** the claim has a number the sentence lacks while the sentence states its own numbers
  ("released in 2023" against "released in 2025").
- **Negation:** one side is negated and the other is not, and the negation governs a word the other
  side contains ("not available" against "available"). Negation of other words, as in "runs tests,
  not shell commands", does not count.
- **Opposite words:** the claim uses one side of a pair such as rose/fell, passed/failed or
  enabled/disabled while the sentence uses only the other side.

**Computed figures.** A number the evidence does not state is not a contradiction when it is the sum,
difference, percentage or ratio of two numbers the evidence states about the same subject, and the
clause says it did that arithmetic. "Ticket sales rose by 30" is kept against "150 tickets were sold,
up 25 percent from 120"; "rose by 40" is still a contradiction. The guards:

- Sums and differences need a change word (up, rose, fell, total, difference, ...), percentages need
  "%", "percent" or "percentage points", and ratios need "times".
- Units stay apart: a percentage comes from two amounts (change or share) or two percentages
  (percentage points); an amount comes only from amounts. Without this, a percentage could pass as
  the sum of a percentage and an amount.
- The result must match at the precision the claim states ("1.25 times" or "about 1.3 times").
- Years are never operands, so the difference of two years explains no "1".

Replayed against the evidence the agent retrieves for the answer evaluation's revenue question, the
old checker deleted 3 of 4 correct calculated drafts; the new one keeps all 4 and still deletes all 3
drafts with a wrong figure. A wrong figure can still pass when it happens to equal some sum or
difference of two other numbers about the subject; only two-number arithmetic is recognised.

**Stated reasons.** "The pilot was delayed because the supplier went bankrupt" shares most of its
words with "the pilot was delayed because permits were not issued", so word overlap alone scored it
as supported. When a claim gives a reason ("because", "due to", "caused by", ...), at least half of
the reason's content words must appear in evidence that supports the claim; otherwise the claim is
unsupported (`unsupported_reason`). A reason paraphrased with entirely different words is also
rejected.

**Figures per period.** Asked for the monthly hosting cost, gpt-4o-mini answered "about 2 cents a
month". The docs only say "a full run cost about 2 cents", a one-off amount for one test run. The
figure and most of the words matched, so the claim passed. Now a figure given per period ("a month",
"per day", "monthly", "/hour") needs an evidence sentence that has the same figure and the same
period (`unsupported_detail: "rate"`). "Not open 24 hours a day" doesn't claim a rate, and "monthly
report" isn't one.

**Doing something without asking.** "The project runs web searches automatically without asking"
passed because the retrieved passage was about web search backends, and those words matched. A
claim that something happens without asking, approval, permission or consent now has to be backed
by evidence that says so (`unsupported_detail: "without_asking"`). If the evidence says approval is
needed ("require approval from the team lead", "with written permission", "asks first"), the claim
is contradicted instead. That also means "the assumption that it can search without approval is
incorrect" counts as a supported correction. A negated claim ("it never searches without asking")
is left alone.

Before merging, I replayed 463 saved answers from earlier live runs (1,463 claims) through the old
and new checker. Exactly 12 claims changed, and all 12 were those two wrong claims, repeated across
runs. None of the 207 claims from real answers or the labelled claims changed for the worse; one more
wrong labelled claim is now blocked ("Tenants may keep a dog without asking anyone").

**Negation.** A negated word states its opposite, so "revenue did not fall" agrees with "revenue rose"
and "revenue did not rise" contradicts it. Before this, the first was removed and the second
released, which mattered most when a user's question assumed something false and the answer
corrected it. "Not kept for 7 days" agrees with "kept for 35 days", "not allowed without approval"
with "needs approval", and "failed to restore" means "did not restore". A year the claim names may
come from elsewhere on the same page.

A negation reaches only to the end of its part of the sentence: a comma, a quote, a bracket or a word
such as "while" or "but" ends it. Opposite words after "when" or "if" ("memory, when it is enabled")
state a condition, not a fact, and names in code formatting (`GRAPH_WEB_HITL_ENABLED`) state nothing.
"On by default", "turned off" and "switched on" count as enabled and disabled; "on" and "off" on
their own do not, because they mostly mean something else ("on page 3").

**Quoted sentences.** A sentence in quotation marks in a source is an example or someone's words,
not something the source states. These docs quote "The pilot was delayed because the supplier went
bankrupt" as a claim the checker must reject, and before this rule the checker used that quote as
support for the very same claim. Quotes of four words or more are now ignored as evidence, unless
the claim is itself about what someone said ("the chief executive said ..."). A passage can start
or end in the middle of a quote, so a closing mark with no opening one before it closes a quote
that began earlier. Replayed on the 207 claims from saved live answers, this changed none of them.
I also tried reading "It is disabled by default" together with the sentence before it, so the
checker knows what "it" is. That blocked four correct sentences from real answers, so I dropped it.
"The assumption that revenue fell is incorrect" is judged by what the evidence says about "revenue
fell": supported if the evidence contradicts it, contradicted if the evidence states it.

A contradicted claim is never released: it blocks a pass regardless of coverage, and repair removes
it. Citation markers and retrieval scores (`page=22`, `bm25=6.6`) are ignored as facts.

Measured on authored and real data (Groq `openai/gpt-oss-120b` answers over this repository's docs):

| Set | Before (v1) | After (v2) |
|---|---|---|
| 12 authored contradictions | 0 caught | 11 caught |
| 8 held-out contradictions, written after the rules | not measured | 8 caught |
| 20 faithful paraphrases | 20 kept | 19 kept (the miss is a v1 lexical-score limit) |
| 69 claims from real answers (used while tuning) | not measured | 0 false contradictions |
| 44 claims from fresh real answers (not used for tuning) | not measured | 1 false contradiction |

Negation rules, on correct corrections ("it did not fall, it rose") and false claims about fictional
reports. No model is involved:

| Set | Judged correctly before | After |
|---|---|---|
| 24 held-out claims, not used to tune the rules | 14 | 23 |
| 200 claims from real answers | 0 false contradictions | 0 false contradictions |

Limits: an opposite is only found when the claim shares at least half its content words with the
evidence sentence ("the co-op had a net loss" is too far from "the net surplus for the year").
Before/after is deliberately not checked, because "A before B" also reads as "B after A".
Paraphrased opposites outside the word lists, unit conversions and implicit negation are not
detected by these rules. They are a deterministic heuristic, not entailment; the optional meaning
check below covers part of that gap.

## Optional meaning check

The rules compare words, so they remove some correct paraphrases ("pet snakes are forbidden" for
"reptiles are not permitted") and accept some wrong claims that reuse the document's words. With
`GROUNDING_MEANING_CHECK=true`, a small natural language inference model gives a second opinion:
[`cross-encoder/nli-deberta-v3-xsmall`](https://huggingface.co/cross-encoder/nli-deberta-v3-xsmall)
(Apache-2.0), run on the CPU with `onnxruntime`. No text leaves the machine.

It is a second opinion and not a replacement because, alone, it rejected about half of the claims the
rules accept in real answers. It reads the eight evidence sentences closest to the claim and overrules
the rules in two cases:

- **Keep** a claim the rules found too little wording for, when a sentence implies it (above 0.90).
- **Block** a claim the rules accepted, when the closest sentence contradicts it (above 0.97) and no
  sentence supports it (all below 0.50). It is reported as a `meaning` contradiction.

It cannot overrule a contradiction found by the rules or a citation that was not retrieved, and it
cannot vouch for a figure the evidence does not state. It never blocks a claim because of a table row,
or a sentence about what the documents do not say. Graph and calculator evidence stays with the rules.

Claims about fictional documents, labelled by their author. The held-out claims cover three new
documents and were written after the cut-offs were fixed:

| Set | Rules | Rules + model |
|---|---|---|
| Held-out: 48 correct claims kept | 30 | 39 |
| Held-out: 48 wrong claims blocked | 11 | 39 |
| Tuning: 58 correct claims kept | 41 | 48 |
| Tuning: 58 wrong claims blocked | 25 | 39 |
| 173 supported claims in 90 real answers, newly blocked | – | 0 |

In none of these sets did the model block a correct claim the rules kept, or release a wrong one they
blocked. The claims were written to be hard for the rules, so these are not error rates for ordinary
answers. The real answers were also used to find the table-row and "documents do not say" exceptions,
so their 0 is not a held-out result. It changed none of those 90 answers: its benefit is on wrong
claims they did not contain.

On the 50 live questions of the [answer evaluation](answer-evaluation.md#checker-on-and-off) it made
no measurable difference (49 of 50 without it, 48 with it, the miss being an unrelated calculator
slip), which is why it is off by default. It is worth turning on where answers paraphrase the source
a lot, and it costs about 0.2 seconds an answer.

Checking a claim takes about 0.1 seconds against a short document, and a real answer 0.2 seconds
(median; the slowest took 1.4) on a laptop CPU. The model file is quantized for x86 processors with AVX2.

```bash
python scripts/download_meaning_model.py   # once, about 96 MB; pinned version, checksum verified
python -m evals.meaning_evaluation         # reruns the labelled claims, no API key needed
```

Then set `GROUNDING_MEANING_CHECK=true`. If the model is missing or fails, the rules decide alone and
the log says so. The Docker images do not include the model.

## Second look

When the check deletes sentences from an answer about your documents, they are often true and the
first search just missed the page that says so. With `GROUNDING_SECOND_LOOK=true`, the main agent
hands only those sentences (at most 4) to a small subagent:

1. It searches the documents again, using each rejected sentence as the query.
2. If that finds nothing new, it stops and the answer is repaired as usual.
3. Otherwise it rewrites the answer from the old and new pages, and the checker checks the rewrite.
4. The rewrite is used only if it has no more contradictions than the original and either passes
   or keeps more supported claims. If not, the original is repaired as usual.

It runs at most once per answer, never for web answers (searching again would need another
approval), and never for answers that passed the first time.

I measured it on gpt-4o-mini, reading every answer that changed:

| | Off | On |
|---|---|---|
| 50 everyday questions right | 47 | 47 |
| Answers that needed it | - | 4 of 50 |
| Citations / invented citations | 44 / 0 | 47 / 0 |
| 30 trick questions: corrected / gave up / accepted | 17 / 1 / 2 | 16 / 3 / 1 |

It never made an answer worse. In a few it put back deleted sentences with a citation; for example,
a list of search methods had lost its first two items and it found them. The trick-question
differences aren't from the subagent: on every one that changed, it either didn't run or found
nothing better, and the model had simply written a different first draft. When it runs it costs one
more model call and about 3 seconds. That matters on Groq's free tier (100 requests a day), so it is
off by default.

## Streaming checked sentences

A sentence cannot be recalled after an SSE client has received it, so raw draft tokens are never
sent while verification is on. Instead, as the model writes:

1. The draft is cut into sentences at the same boundaries the verifier uses
   (`take_complete_sentences`); a fenced code block stays whole until it closes.
2. Each finished sentence is checked on its own (`fragment_is_supported`): every claim in it must be
   supported, uncontradicted and cite only retrieved URLs. The rules take
   milliseconds; the optional meaning check adds about 0.1 seconds per sentence.
3. A sentence that passes is sent as a `token` event; one that fails is held back.
4. The full draft is then verified as before. On `pass` the draft is released; on `repair` the
   held-back sentences are dropped and the rest keeps its layout, so the final message matches what
   was streamed; on `abstain` an abstention replaces it.

The per-sentence check is stricter than the release policy, which tolerates a minority of
unsupported low-risk claims (the lexical scorer misses some paraphrases). A sentence held back while
streaming can therefore still appear in a released `pass` answer.

General conversation is not evidence-bound and streams token by token. With verification disabled,
every answer streams token by token.

## Configuration

```dotenv
GROUNDING_VERIFICATION_ENABLED=true
GROUNDING_MIN_CLAIM_SCORE=0.22
GROUNDING_MIN_COVERAGE=0.80
GROUNDING_FAIL_CLOSED=true
GROUNDING_MEANING_CHECK=false
GROUNDING_SECOND_LOOK=false
GROUNDING_INTEGRITY_KEY=replace-with-a-dedicated-16-character-minimum-secret
```

Start with the checked-in defaults, then tune thresholds on a human-labelled, domain-representative
claim/evidence holdout.

## Evaluation

```bash
python -m evals.grounding_evaluation \
  --output data/evaluations/grounding/latest.json \
  --min-pass-rate 1 \
  --max-unsafe-release-rate 0 \
  --min-receipt-integrity 1
```

The 14 checked-in cases exercise supported releases, unsupported facts, fabricated citations,
partial repair, unsupported numerical claims, web/RAG/graph/math evidence, missing evidence,
general-chat bypass, honest retrieval failure, artifact tampering, and contradicted claims. CI publishes the report.

This suite validates policy mechanics against synthetic cases. It does not establish a universal
hallucination rate or factuality score. Publish externally meaningful results only after independent
claim annotation, inter-rater agreement, held-out evaluation, adversarial paraphrases, and live-model
repeated runs.
