// src/lib/inference.ts
//
// ── Step 3: Inference Interface Contract ─────────────────────────────────────
//
// LOCKED 2026-03-13. Do not modify shapes without updating schema + Step 7.
//
// Two distinct objects are defined here that must never be conflated:
//
//   RoutingDecision  — internal to Next.js, never sent to the model server.
//                      Used to drive context assembly and written to the
//                      routing log.
//
//   InferenceRequest — the actual OpenAI-compatible HTTP payload sent to
//                      Ollama (Phase 1) or vLLM (Phase 2). No extra fields.
//
// Phase 2 swap is two env var changes only — no code changes:
//   INFERENCE_URL: http://localhost:11434 → http://localhost:8000
//   MODEL:         qwen2.5:3b            → qwen-72b-awq
//   TOKEN_BUDGET:  32000                 → 128000

// ── Token budget config ───────────────────────────────────────────────────────
// Parameterized so Phase 2 is an env var change only.

export const CONTEXT_CONFIG = {
  tokenBudget:            parseInt(process.env.TOKEN_BUDGET          ?? '32000'),
  maxRecentMessages:      parseInt(process.env.MAX_RECENT_MESSAGES   ?? '20'),
  summarisationThreshold: parseInt(process.env.SUMMARISE_AFTER       ?? '50'),
  toonTokensPerConcept:   parseInt(process.env.TOON_TOKENS_PER_CONCEPT ?? '350'),
} as const;

export type ContextConfig = typeof CONTEXT_CONFIG;

// ── RoutingDecision ───────────────────────────────────────────────────────────
// Internal to Next.js. Never sent to the model server.
// Written to routing_log.jsonl on every request.

export type EscalationDepth = 'toon' | 'jsonc' | 'md';
// toon  = concept already in context via ToON corpus, no extra file load needed
// jsonc = load atomic facts file for this concept
// md    = load full prose file (rare, only when min_confidence exceeded)

export type SessionContinuity = 'new' | 'continuation';
// Determined by DB query (messages table has rows for this chat_id?).
// Zero inference cost — no model call required.

export interface RoutingDecision {
  /** Phase 1: always 'general'. Phase 2: 'math_physics'|'code'|'finance'|etc. */
  expert: string;

  /** 0–1 confidence in the expert classification */
  confidence: number;

  /**
   * Human-readable reasoning — written to routing log only, never sent to model.
   * Phase 1: stub explanation. Phase 2: real classifier reasoning.
   */
  reasoning: string;

  /**
   * Per-concept escalation decisions.
   * Keys are concept_ids from the vault ToON corpus.
   */
  escalation: Record<string, EscalationDepth>;

  /** Number of tokens allocated to this routing decision's context assembly */
  tokensAllocated: number;

  /** Determined by DB: does this chat_id already have rows in messages table? */
  sessionContinuity: SessionContinuity;
}

// ── Assembled message (used inside InferenceRequest) ─────────────────────────

export interface AssembledMessage {
  role: 'system' | 'user' | 'assistant';
  content: string;
}

// ── InferenceRequest ──────────────────────────────────────────────────────────
// The actual OpenAI-compatible HTTP payload.
// Must be valid OpenAI format — no extra top-level fields.
// Sent to: process.env.INFERENCE_URL (default: http://localhost:11434)

export interface InferenceRequest {
  /** env: MODEL — Phase 1: 'qwen2.5:3b', Phase 2: 'qwen-72b-awq' */
  model: string;

  /** Fully assembled context window — built by assembleContext() */
  messages: AssembledMessage[];

  /** Always true — we stream all chat responses */
  stream: true;

  temperature?: number;

  /**
   * Only set if hard truncation is required.
   * Prefer the token budget algorithm over hard limits where possible.
   */
  max_tokens?: number;
}

// ── InferenceResponseChunk ────────────────────────────────────────────────────
// Standard OpenAI streaming delta chunk.
// Received from: the model server's SSE stream.

export interface InferenceResponseChunk {
  choices: [{
    delta: { content: string | null };
    finish_reason: 'stop' | 'length' | null;
  }];
}

// ── AssembledContext ──────────────────────────────────────────────────────────
// Return type of assembleContext().
// Contains the fully assembled message array ready for InferenceRequest,
// plus diagnostics written to the routing log.

export interface AssembledContext {
  messages: AssembledMessage[];
  tokensUsed: number;

  /**
   * Layers dropped due to token budget exhaustion.
   * Layers are always dropped whole — never truncated mid-content.
   * Used in routing log and warnings.
   */
  droppedLayers: string[];

  /** Non-fatal warnings (e.g. concept ToON parse failure, fallback used) */
  warnings: string[];
}

// ── Context window layer labels ───────────────────────────────────────────────
// Used in droppedLayers and routing log. Defined as constants to prevent typos.

export const CONTEXT_LAYERS = {
  TOON_CORPUS:       'toon_corpus',       // never dropped
  ESCALATED_JSONC:   'escalated_jsonc',
  ESCALATED_MD:      'escalated_md',
  PINNED_VAULT:      'pinned_vault',
  PROJECT_PROMPT:    'project_prompt',
  MATERIAL_SUMMARIES:'material_summaries',
  CHAT_HISTORY:      'chat_history',
  EXTENDED_VAULT:    'extended_vault',    // dropped first
} as const;

export type ContextLayer = typeof CONTEXT_LAYERS[keyof typeof CONTEXT_LAYERS];

// ── assembleContext signature ─────────────────────────────────────────────────
// Pure function — no DB reads inside.
// All inputs are injected by the caller (Step 7 API route).
// Fully unit-testable before any model is connected.
//
// Assembly order (layers dropped whole if budget exhausted, never mid-content):
//   1. [system] ToON corpus              — entire corpus, always included
//   2. [system] Escalated JSONC          — escalation === 'jsonc', tier-order
//   3. [system] Escalated MD             — escalation === 'md', tier-order
//   4. [system] Pinned vault notes       — user-pinned, project-scoped
//   5. [system] Project system prompt    — if projectId set
//   6. [system] Material summaries       — extracted metadata, not full content
//   7. [user/assistant] Chat history     — last 20 full, older compressed
//   8. [system] Extended vault notes     — auto-suggested, dropped first

import type { ChatMessage } from './types';
import type { AssemblyInputs } from './context/loader';

// Re-export from the pure implementation in context/assemble.ts.
// The signature is extended with an optional `inputs` parameter —
// backward-compatible, and allows unit testing without the filesystem.
export { assembleContext } from './context/assemble';
export type { AssemblyInputs };

// ── preprocessMessages ────────────────────────────────────────────────────────
// Runs before assembleContext.
// Strips mode_flag system messages.
// voice inputMode: Phase 1 = include as-is (raw transcript), then Phase 2 hook: apply voiceLogMode ('transcript'|'compressed'|'summary').

import type { VoiceLogMode } from './types';

export function preprocessMessages(
  messages: ChatMessage[],
  _voiceLogMode: VoiceLogMode = 'transcript'
): ChatMessage[] {
  return messages.filter(m => m.subtype !== 'mode_flag');
  // Phase 2: add voice compression/summarisation pass here
}

// ── RoutingLog entry ──────────────────────────────────────────────────────────
// Written as one JSON object per line to routing_log.jsonl.
// Phase 1 stub decisions vs Phase 2 real decisions on identical queries
// are the primary comparison baseline for measuring classification improvement.

export interface RoutingLogEntry {
  timestamp: string;            // ISO 8601
  chatId: string;
  projectId: string | null;
  query: string;
  routingDecision: RoutingDecision;
  tokensUsed: number;
  droppedLayers: string[];
  durationMs: number;
}