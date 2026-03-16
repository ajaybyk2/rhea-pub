// src/lib/router/router.test.ts
//
// ── Step 5: Routing stub validation suite ────────────────────────────────────
//
// Validates that route() produces expected escalation decisions for a fixed
// set of test queries. These same queries become the Phase 2 regression
// baseline — compare stub decisions vs real router decisions to measure
// classification accuracy and isolate errors.
//
// Run with:
//   npx tsx src/lib/router/router.test.ts
//   # or, once Jest is set up:
//   npx jest src/lib/router/router.test.ts
//
// Note: Tests pass trivially until Step 2 (vault generation) produces real
// ToON files. The suite is written now so it runs immediately once files exist.
// Before ToON files exist, all tests assert the empty-corpus behaviour (no
// escalation, no crash).

import { route, invalidateCorpusCache } from './index';
import { tokenise, scoreConcept }       from './score';
import type { EscalationDepth }         from '../inference';

// ── Test harness ──────────────────────────────────────────────────────────────

let passed  = 0;
let failed  = 0;
const errors: string[] = [];

function assert(
  condition: boolean,
  label: string,
  detail?: string
): void {
  if (condition) {
    console.log(`  ✓ ${label}`);
    passed++;
  } else {
    console.error(`  ✗ ${label}${detail ? ` — ${detail}` : ''}`);
    failed++;
    errors.push(label);
  }
}

function describe(label: string, fn: () => void): void {
  console.log(`\n${label}`);
  fn();
}

// ── Query fixtures ────────────────────────────────────────────────────────────
// Each fixture defines:
//   query            — the user input string
//   expectEscalation — concept_ids expected to appear in escalation map
//                      (empty = assert no escalation, i.e. clean empty corpus)
//   minScore         — if concept appears, assert score >= minScore
//   maxDepth         — if concept appears, assert escalation <= this depth
//
// Depth ordering: toon < jsonc < md (less loading is shallower)

const DEPTH_ORDER: Record<EscalationDepth, number> = {
  toon:  0,
  jsonc: 1,
  md:    2,
};

interface Fixture {
  query:            string;
  expectEscalation: Array<{
    concept_id:  string;
    maxDepth:    EscalationDepth;
    minScore?:   number;
  }>;
  expectNoEscalation?: string[];  // concept_ids that must NOT appear
}

// These queries mirror the domains and task_types defined in the ToON schema.
// Adjust expected concept_ids once Step 2 produces real ToON files.
const FIXTURES: Fixture[] = [
  {
    query: 'prove that the limit of a sequence is unique',
    expectEscalation: [
      // Tier 0/1 concepts likely to match: Limit, Proof, Uniqueness
      // Fill in concept_ids after Step 2 — left as illustrative patterns
    ],
    expectNoEscalation: [],
  },
  {
    query: 'design a two-sided market platform with network effects',
    expectEscalation: [],
    expectNoEscalation: [],
  },
  {
    query: 'debug a Python function that sorts a list incorrectly',
    expectEscalation: [],
    expectNoEscalation: [],
  },
  {
    query: 'explain the difference between correlation and causation',
    expectEscalation: [],
    expectNoEscalation: [],
  },
  {
    query: 'derive the Black-Scholes equation from first principles',
    expectEscalation: [],
    expectNoEscalation: [],
  },
];

// ── Unit tests: tokeniser ─────────────────────────────────────────────────────

describe('tokenise()', () => {
  const tokens = tokenise('Prove that the limit of a sequence is unique');
  assert(tokens.has('prove'),    'extracts "prove"');
  assert(tokens.has('limit'),    'extracts "limit"');
  assert(tokens.has('sequence'), 'extracts "sequence"');
  assert(tokens.has('unique'),   'extracts "unique"');
  assert(!tokens.has('of'),      'filters short token "of"');
  assert(!tokens.has('a'),       'filters short token "a"');
  assert(!tokens.has('the'),     'filters short token "the"');
});

// ── Unit tests: empty corpus behaviour ───────────────────────────────────────

describe('route() — empty corpus (before Step 2)', () => {
  invalidateCorpusCache();

  const result = route({
    query:             'any query',
    chatId:            'test-chat',
    projectId:         null,
    sessionContinuity: 'new',
  });

  assert(result.decision.expert === 'general',
    'expert is always "general" in Phase 1');
  assert(Object.keys(result.decision.escalation).length === 0,
    'empty corpus → empty escalation map');
  assert(result.decision.confidence === 0,
    'empty corpus → confidence 0');
  assert(typeof result.durationMs === 'number' && result.durationMs >= 0,
    'durationMs is a non-negative number');
});

// ── Integration tests: fixture queries ───────────────────────────────────────

describe('route() — fixture queries', () => {
  for (const fixture of FIXTURES) {
    invalidateCorpusCache();

    const result = route({
      query:             fixture.query,
      chatId:            'test-chat',
      projectId:         null,
      sessionContinuity: 'new',
    });

    // Always valid structure
    assert(
      result.decision.expert === 'general',
      `[${fixture.query.slice(0, 40)}] expert === "general"`
    );

    // Check expected escalations (only meaningful after Step 2)
    for (const expected of fixture.expectEscalation) {
      const depth = result.decision.escalation[expected.concept_id];
      assert(
        depth != null,
        `[${expected.concept_id}] appears in escalation map`,
        `got: ${depth ?? 'not present'}`
      );
      if (depth != null) {
        assert(
          DEPTH_ORDER[depth] <= DEPTH_ORDER[expected.maxDepth],
          `[${expected.concept_id}] depth <= ${expected.maxDepth}`,
          `got: ${depth}`
        );
      }
    }

    // Check excluded concepts
    for (const excluded of (fixture.expectNoEscalation ?? [])) {
      const depth = result.decision.escalation[excluded];
      assert(
        depth == null,
        `[${excluded}] does NOT appear in escalation map`,
        `got: ${depth}`
      );
    }
  }
});

// ── scoreConcept() unit test ──────────────────────────────────────────────────

describe('scoreConcept() — synthetic concept', () => {
  const syntheticConcept = {
    concept_id: 'test_limit',
    title: 'Limit',
    tier: 0,
    domains: ['math', 'analysis'],
    topic_tags: ['limit', 'sequence', 'convergence'],
    task_types: ['prove', 'derive'],
    complexity: 2,
    priority_weights: { domain_match: 0.4, topic_match: 0.35, task_match: 0.25, recency_decay: 0.1 },
    confidence_requirements: { min_confidence: 0.6, source_needed: false },
    parse_failure_fallback: { on_parse_error: 'escalate_jsonc' as const, log_failure: true },
    summary: 'The limit of a sequence defines convergence in analysis.',
    _filePath: '/synthetic',
  };

  const queryTokens = tokenise('prove that the limit of a sequence is unique');
  const result = scoreConcept(syntheticConcept, queryTokens);

  assert(result.score > 0,          'scores above zero for relevant query');
  assert(result.domain_contrib > 0, 'domain "math" contributes');
  assert(result.topic_contrib > 0,  '"limit" and "sequence" contribute to topic');
  assert(result.task_contrib > 0,   '"prove" contributes to task');

  const irrelevantTokens = tokenise('deploy a kubernetes cluster');
  const irrelevant = scoreConcept(syntheticConcept, irrelevantTokens);
  assert(irrelevant.score < result.score, 'irrelevant query scores lower');
});

// ── Summary ───────────────────────────────────────────────────────────────────

console.log(`\n── Results: ${passed} passed, ${failed} failed ──`);
if (failed > 0) {
  console.error('Failed:', errors.join(', '));
  process.exit(1);
} else {
  console.log('All tests passed.');
  process.exit(0);
}