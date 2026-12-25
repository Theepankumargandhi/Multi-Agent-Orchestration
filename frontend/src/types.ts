export type ChatMessage = {
  type: 'human' | 'ai' | 'tool';
  content: string;
  run_id?: string | null;
  tool_call_id?: string | null;
  tool_calls?: { id: string; name: string; args: unknown }[];
};
export type Capabilities = {
  models: { id: string; label: string }[];
  features: Record<string, boolean>;
  demo?: { enabled: boolean; questions_per_hour: number; max_documents: number };
};
export type Session = { access_token: string; user_id: string; expires_in: number };
export type UploadedDocument = {
  document_id: string;
  file_name: string;
  pages: number;
  chunk_count: number;
  uploaded_at: number;
};
export type Passage = {
  source: string;
  page: number;
  section: string;
  text: string;
  truncated: boolean;
};
export type CheckedClaim = {
  claim: string;
  status: 'supported' | 'unsupported' | 'contradicted';
  contradiction: 'numeric' | 'negation' | 'opposite' | 'meaning' | null;
  unsupported_reason: boolean;
  unsupported_detail?: 'reason' | 'rate' | 'without_asking' | null;
  evidence: { source: string; page: number | null; text: string } | null;
};
export type CheckResult = {
  verdict: 'supported' | 'partly_supported' | 'not_supported' | 'no_claims';
  total_claims: number;
  supported_claims: number;
  contradicted_claims: number;
  skipped_claims: number;
  claims: CheckedClaim[];
  verified_answer: string;
};
export type Thread = { thread_id: string; last_message_preview?: string; message_count?: number };
