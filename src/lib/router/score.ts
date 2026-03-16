// src/lib/router/score.ts
//
// ── Routing scorer ────────────────────────────────────────────────────────────
//
// Phase 1 stub implementation: keyword overlap scoring.
// Scores each concept against the query using the three fields and
// priority_weights defined in the ToON schema.
//
// Phase 2 replacement: swap scoreConceptAgainstQuery() with a real
// classifier call (Qwen 72B AWQ). The rest of the routing pipeline
// (escalation, logging) is unchanged.

import type { ToonConcept } from './toon';
import type { EscalationDepth } from '../inference';

// ── Score result ──────────────────────────────────────────────────────────────

export interface ConceptScore {
  concept_id:     string;
  score:          number;   // weighted overlap, 0–1
  escalation:     EscalationDepth;
  domain_contrib: number;   // contribution from domain_match
  topic_contrib:  number;   // contribution from topic_match
  task_contrib:   number;   // contribution from task_match
}

// ── Token extraction ──────────────────────────────────────────────────────────
// Normalise the query into a set of lowercase tokens for overlap comparison.
// Strips punctuation, splits on whitespace, filters short tokens.

export function tokenise(text: string): Set<string> {
  return new Set(
    text
      .toLowerCase()
      .replace(/[^\w\s]/g, ' ')
      .split(/\s+/)
      .filter(t => t.length >= 3)  // ignore 'a', 'is', 'of', etc.
  );
}

// ── Overlap measure ───────────────────────────────────────────────────────────
// Jaccard-style: intersection / union, but we use a soft version that
// divides by the concept's field size (not the query size) so that
// short concept fields aren't penalised against long queries.

function fieldOverlap(queryTokens: Set<string>, fieldValues: string[]): number {
  if (fieldValues.length === 0) return 0;
  const fieldTokens = new Set(fieldValues.map(v => v.toLowerCase()));
  let hits = 0;
  for (const token of queryTokens) {
    // Exact match first, then substring match (handles e.g. 'probabilistic' ⊇ 'probability')
    if (fieldTokens.has(token)) {
      hits++;
    } else {
      for (const fv of fieldTokens) {
        if (fv.includes(token) || token.includes(fv)) {
          hits += 0.5;  // partial credit for substring match
          break;
        }
      }
    }
  }
  return Math.min(hits / fieldValues.length, 1.0);
}

// ── Summary tiebreaker ────────────────────────────────────────────────────────
// Used only when weighted score is below threshold — gives a small bonus
// for concepts whose summary text matches the query well.

function summaryOverlap(queryTokens: Set<string>, summary: string): number {
  const summaryTokens = tokenise(summary);
  let hits = 0;
  for (const token of queryTokens) {
    if (summaryTokens.has(token)) hits++;
  }
  return summaryTokens.size > 0
    ? Math.min(hits / summaryTokens.size, 1.0) * 0.2  // max 0.2 bonus
    : 0;
}

// ── Score a single concept ────────────────────────────────────────────────────

export function scoreConcept(
  concept: ToonConcept,
  queryTokens: Set<string>
): ConceptScore {
  const pw = concept.priority_weights;

  const domainContrib = fieldOverlap(queryTokens, concept.domains)    * pw.domain_match;
  const topicContrib  = fieldOverlap(queryTokens, concept.topic_tags) * pw.topic_match;
  const taskContrib   = fieldOverlap(queryTokens, concept.task_types) * pw.task_match;

  const rawScore    = domainContrib + topicContrib + taskContrib;
  const tiebreaker  = rawScore > 0 ? summaryOverlap(queryTokens, concept.summary) : 0;
  const score       = Math.min(rawScore + tiebreaker, 1.0);

  const escalation  = determineEscalation(concept, score);

  return {
    concept_id:     concept.concept_id,
    score,
    escalation,
    domain_contrib: domainContrib,
    topic_contrib:  topicContrib,
    task_contrib:   taskContrib,
  };
}

// ── Escalation decision ───────────────────────────────────────────────────────
// Per the ToON schema v2 clarification:
//   score >= min_confidence → 'toon'   (no extra file load needed)
//   score <  min_confidence → 'jsonc'  (load atomic facts)
//   source_needed === true  → 'md'     (load full prose — rare)
//
// Concepts with score === 0 are excluded from the escalation map entirely
// by the caller (scoreCorpus) — irrelevant concepts are not loaded.

function determineEscalation(
  concept: ToonConcept,
  score: number
): EscalationDepth {
  const { min_confidence, source_needed } = concept.confidence_requirements;

  if (source_needed) return 'md';
  if (score >= min_confidence) return 'toon';
  return 'jsonc';
}

// ── Score entire corpus ───────────────────────────────────────────────────────
// Returns only concepts with score > 0, sorted descending by score.
// Concepts with score === 0 are irrelevant — excluded from escalation map.

export const SCORE_THRESHOLD = 0.05; // minimum score to be considered relevant

export function scoreCorpus(
  concepts: ToonConcept[],
  query: string
): ConceptScore[] {
  const queryTokens = tokenise(query);

  return concepts
    .map(c => scoreConcept(c, queryTokens))
    .filter(r => r.score > SCORE_THRESHOLD)
    .sort((a, b) => b.score - a.score);
}