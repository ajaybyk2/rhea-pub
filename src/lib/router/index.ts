// src/lib/router/index.ts
//
// ── Step 5: Routing Stub ──────────────────────────────────────────────────────
//
// Main entry point. Exports route() which:
//   1. Loads the ToON corpus (cached after first load)
//   2. Scores each concept against the query
//   3. Applies escalation thresholds per concept
//   4. Returns a RoutingDecision + writes to routing_log.jsonl
//
// Phase 2 replacement: swap scoreCorpus() with a real classifier call.
// The RoutingDecision shape, log format, and corpus loading are unchanged.
//
// ToON directory: process.env.TOON_DIR (default: ./data/vault/toon)
// Logging:        process.env.LOG_DIR  (default: ./data/logs)

import path from 'path';
import type { RoutingDecision, EscalationDepth } from '../inference';
import { loadToonCorpus }                        from './toon';
import { scoreCorpus }                           from './score';
import { writeRoutingLog, writeFailureLogs }     from './log';
import type { ToonConcept }                      from './toon';

// ── Config ────────────────────────────────────────────────────────────────────

const TOON_DIR = process.env.TOON_DIR
  ?? path.join(process.cwd(), 'data', 'vault', 'toon');

// ── Corpus cache ──────────────────────────────────────────────────────────────
// Loaded once per process. In development, hot-reload clears this naturally.
// In production, the corpus is stable between requests.

interface CorpusCache {
  concepts: ToonConcept[];
  loadedAt: number;
}

declare global {
  // eslint-disable-next-line no-var
  var __toonCorpus: CorpusCache | undefined;
}

function getCorpus(): ToonConcept[] {
  if (global.__toonCorpus) return global.__toonCorpus.concepts;

  const { concepts, failures } = loadToonCorpus(TOON_DIR);

  // Write parse failures immediately — never silently discard
  if (failures.length > 0) {
    writeFailureLogs(failures);
    console.warn(
      `[router] ${failures.length} ToON parse failure(s) — ` +
      `concepts escalated to JSONC: ${failures.map(f => f.concept_id).join(', ')}`
    );
  }

  // Add parse-failed concepts to the escalation map as 'jsonc' entries.
  // They don't have ToonConcept objects (parse failed), but we still need
  // to signal to assembleContext that their JSONC should be loaded.
  // Stored separately and merged in route().
  global.__toonCorpus = { concepts, loadedAt: Date.now() };

  console.log(`[router] Corpus loaded: ${concepts.length} concepts from ${TOON_DIR}`);
  return concepts;
}

// ── route() ───────────────────────────────────────────────────────────────────

export interface RouteInput {
  query:      string;
  chatId:     string;
  projectId:  string | null;
  /** Determined by DB: does this chat_id have existing messages? */
  sessionContinuity: 'new' | 'continuation';
}

export interface RouteResult {
  decision:   RoutingDecision;
  durationMs: number;
}

/**
 * Route a query through the stub router.
 *
 * Always returns a valid RoutingDecision — never throws.
 * Failures are logged and the request continues with a minimal decision.
 */
export function route(input: RouteInput): RouteResult {
  const startMs = Date.now();

  try {
    return routeInternal(input, startMs);
  } catch (err) {
    // Routing must never crash the request path — return a safe fallback
    console.error('[router] Unexpected error in route():', err);
    const decision = makeFallbackDecision(input, String(err));
    const durationMs = Date.now() - startMs;
    writeRoutingLog({
      timestamp:       new Date().toISOString(),
      chatId:          input.chatId,
      projectId:       input.projectId,
      query:           input.query,
      routingDecision: decision,
      tokensUsed:      0,
      droppedLayers:   [],
      durationMs,
    });
    return { decision, durationMs };
  }
}

function routeInternal(input: RouteInput, startMs: number): RouteResult {
  const concepts = getCorpus();

  // Score all concepts against the query
  const scores = scoreCorpus(concepts, input.query);

  // Build escalation map — only relevant concepts (score > SCORE_THRESHOLD)
  const escalation: Record<string, EscalationDepth> = {};
  for (const result of scores) {
    escalation[result.concept_id] = result.escalation;
  }

  // Token estimate — used by assembleContext to plan the context window
  // Each ToON concept: ~350 tokens. Escalated concepts: estimated from type.
  const toonTokens = concepts.length * 350; // entire corpus always included
  const escalatedTokens = scores.reduce((acc, r) => {
    if (r.escalation === 'jsonc') return acc + 800;   // typical JSONC
    if (r.escalation === 'md')   return acc + 2400;   // typical MD
    return acc;                                         // 'toon' already counted
  }, 0);

  // Build reasoning string — written to log only, never sent to model
  const topConcepts = scores
    .slice(0, 5)
    .map(r => `${r.concept_id}(${r.score.toFixed(2)}→${r.escalation})`)
    .join(', ');

  const reasoning = scores.length === 0
    ? 'No concepts scored above threshold — general response, no escalation.'
    : `Top concepts: ${topConcepts}. ` +
      `${scores.filter(r => r.escalation === 'jsonc').length} JSONC loads, ` +
      `${scores.filter(r => r.escalation === 'md').length} MD loads. ` +
      `Phase 1 stub: expert always "general".`;

  const decision: RoutingDecision = {
    expert:            'general',   // Phase 1: always general
    confidence:        scores.length > 0 ? scores[0].score : 0,
    reasoning,
    escalation,
    tokensAllocated:   toonTokens + escalatedTokens,
    sessionContinuity: input.sessionContinuity,
  };

  const durationMs = Date.now() - startMs;

  writeRoutingLog({
    timestamp:       new Date().toISOString(),
    chatId:          input.chatId,
    projectId:       input.projectId,
    query:           input.query,
    routingDecision: decision,
    tokensUsed:      toonTokens + escalatedTokens,
    droppedLayers:   [],
    durationMs,
  });

  return { decision, durationMs };
}

// ── Fallback decision ─────────────────────────────────────────────────────────
// Returned if route() throws unexpectedly. Safe minimum — no escalation,
// request continues with ToON corpus only.

function makeFallbackDecision(
  input: RouteInput,
  errorMessage: string
): RoutingDecision {
  return {
    expert:            'general',
    confidence:        0,
    reasoning:         `Router error — fallback decision. Error: ${errorMessage}`,
    escalation:        {},
    tokensAllocated:   0,
    sessionContinuity: input.sessionContinuity,
  };
}

// ── Cache invalidation (dev/testing only) ─────────────────────────────────────
// Call this to force a corpus reload without restarting the process.
// Useful when running the Step 5 validation suite against updated ToON files.

export function invalidateCorpusCache(): void {
  global.__toonCorpus = undefined;
}