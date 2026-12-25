import { useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { ApiClient } from './api';
import type { CheckResult, CheckedClaim } from './types';
import { Badge, Empty, Notice, PageHeading, errorText, isAbort } from './components';

const MAX_CHARS = 8000;
const HEADLINES: Record<CheckResult['verdict'], string> = {
  supported: 'Everything checked is backed by your documents.',
  partly_supported: 'Parts of this answer are not backed by your documents.',
  not_supported: 'Most of this answer is not backed by your documents.',
  no_claims: 'There is nothing factual here to check.',
};
const WHY_CONTRADICTED: Record<string, string> = {
  numeric: 'Your documents give a different figure.',
  negation: 'Your documents say the opposite.',
  opposite: 'Your documents say the reverse (for example "rose" where this says "fell").',
  meaning: 'Your documents say something different.',
};

const WHY_MISSING: Record<string, string> = {
  reason: 'Your documents cover this, but not the reason it gives.',
  rate: 'Your documents give this figure, but not for the period it states.',
  without_asking: "Your documents cover this, but don't say it happens without asking.",
};

function status(claim: CheckedClaim): { label: string; tone: string; why: string } {
  if (claim.status === 'supported') return { label: 'Supported', tone: 'green', why: '' };
  if (claim.status === 'contradicted')
    return {
      label: 'Contradicted',
      tone: 'red',
      why: WHY_CONTRADICTED[claim.contradiction ?? ''] ?? 'Your documents say otherwise.',
    };
  return {
    label: 'Not in your documents',
    tone: 'amber',
    why:
      WHY_MISSING[claim.unsupported_detail ?? (claim.unsupported_reason ? 'reason' : '')] ??
      'Nothing in your documents says this.',
  };
}

export function CheckAnswer({ api }: { api: ApiClient }) {
  const [answer, setAnswer] = useState('');
  const [question, setQuestion] = useState('');
  const [result, setResult] = useState<CheckResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [copied, setCopied] = useState(false);
  const active = useRef<AbortController | null>(null);

  async function check(event: FormEvent) {
    event.preventDefault();
    if (busy || !answer.trim()) return;
    active.current?.abort();
    const controller = new AbortController();
    active.current = controller;
    setBusy(true);
    setError('');
    setCopied(false);
    try {
      const value = await api.request<CheckResult>('/check', {
        method: 'POST',
        body: { answer: answer.trim(), question: question.trim() },
        signal: controller.signal,
        // The first check after a restart loads the search index.
        timeoutMs: 60_000,
      });
      setResult(value);
    } catch (e) {
      if (!isAbort(e)) setError(errorText(e));
    } finally {
      setBusy(false);
    }
  }
  async function copy() {
    if (!result) return;
    try {
      await navigator.clipboard.writeText(result.verified_answer);
      setCopied(true);
    } catch {
      setError('Copying failed. Select the text and copy it instead.');
    }
  }
  const unsupported = result ? result.total_claims - result.supported_claims : 0;
  return (
    <>
      <PageHeading eyebrow="CITERIGHT" title="Check an answer.">
        Paste an answer from another chatbot, a colleague or a draft. Each sentence is checked
        against your documents and the project docs, and you see the page that decides it.
      </PageHeading>
      <div className="workspace-grid">
        <section className="panel check-panel" aria-label="Paste an answer">
          <form onSubmit={check}>
            <label htmlFor="check-answer">Answer to check</label>
            <textarea
              id="check-answer"
              value={answer}
              onChange={(e) => setAnswer(e.target.value)}
              maxLength={MAX_CHARS}
              rows={9}
              placeholder="Paste the answer here…"
              disabled={busy}
            />
            <label htmlFor="check-question">
              The question it answers{' '}
              <span className="muted">(optional, helps find the pages)</span>
            </label>
            <input
              id="check-question"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              maxLength={1000}
              disabled={busy}
            />
            <div className="composer-footer">
              <span className="muted small-text">
                {answer.length.toLocaleString()} / {MAX_CHARS.toLocaleString()} characters. No AI
                model is called, so checking is free and gives the same result every time.
              </span>
              <button className="button" disabled={busy || !answer.trim()}>
                {busy ? 'Checking…' : 'Check against my documents'}
              </button>
            </div>
          </form>
          {error && <Notice error>{error}</Notice>}
        </section>
        <section className="panel check-results" aria-label="Check results" aria-live="polite">
          {!result ? (
            <Empty title="Results appear here.">
              Upload the documents the answer should be based on first, on the Ask page.
            </Empty>
          ) : (
            <>
              <div className="section-title">
                <h2>{HEADLINES[result.verdict]}</h2>
              </div>
              {result.total_claims > 0 && (
                <p className="muted small-text">
                  {result.supported_claims} of {result.total_claims} claims supported
                  {result.contradicted_claims > 0 && `, ${result.contradicted_claims} contradicted`}
                  {unsupported - result.contradicted_claims > 0 &&
                    `, ${unsupported - result.contradicted_claims} not found`}
                  .
                  {result.skipped_claims > 0 &&
                    ` Only the first ${result.total_claims} were checked; ${result.skipped_claims} more were left out.`}
                </p>
              )}
              <ol className="claim-list">
                {result.claims.map((claim, index) => {
                  const { label, tone, why } = status(claim);
                  return (
                    <li key={index} className={`claim ${claim.status}`}>
                      <div className="claim-head">
                        <Badge tone={tone}>{label}</Badge>
                        {why && <span className="muted small-text">{why}</span>}
                      </div>
                      <p>{claim.claim}</p>
                      {claim.evidence && (
                        <blockquote className="claim-evidence">
                          <span>
                            {claim.evidence.source}
                            {claim.evidence.page ? `, page ${claim.evidence.page}` : ''}
                          </span>
                          {claim.evidence.text}
                        </blockquote>
                      )}
                    </li>
                  );
                })}
              </ol>
              {result.total_claims > 0 && (
                <div className="verified-answer">
                  <div className="section-title">
                    <h2>Only the supported sentences</h2>
                    {result.verified_answer && (
                      <button className="button secondary small" onClick={() => void copy()}>
                        {copied ? 'Copied' : 'Copy'}
                      </button>
                    )}
                  </div>
                  {result.verified_answer ? (
                    <p className="verified-text">{result.verified_answer}</p>
                  ) : (
                    <p className="muted small-text">
                      None of the sentences is backed by your documents.
                    </p>
                  )}
                </div>
              )}
            </>
          )}
        </section>
      </div>
    </>
  );
}
