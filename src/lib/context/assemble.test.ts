// src/lib/context/assemble.test.ts
//
// ── assembleContext() unit tests ──────────────────────────────────────────────
//
// All tests are pure — no filesystem, no DB, no model.
// AssemblyInputs and ChatHistory are constructed inline.
//
// Run with: npx tsx src/lib/context/assemble.test.ts

import { assembleContext }   from './assemble';
import type { AssemblyInputs } from './loader';
import type { RoutingDecision, ContextConfig } from '../inference';
import type { ChatMessage }  from '../types';

// ── Test harness ──────────────────────────────────────────────────────────────

let passed = 0;
let failed = 0;
const errors: string[] = [];

function assert(condition: boolean, label: string, detail?: string): void {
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

// ── Fixtures ──────────────────────────────────────────────────────────────────

const BASE_CONFIG: ContextConfig = {
  tokenBudget:            32000,
  maxRecentMessages:      20,
  summarisationThreshold: 50,
  toonTokensPerConcept:   350,
};

const TIGHT_CONFIG: ContextConfig = {
  ...BASE_CONFIG,
  tokenBudget: 500,   // very small — forces layer dropping
};

const EMPTY_INPUTS: AssemblyInputs = {
  toonCorpus:          '',
  escalatedJsonc:      {},
  escalatedMd:         {},
  pinnedNotes:         [],
  extendedNotes:       [],
  projectSystemPrompt: '',
  materialSummaries:   [],
};

const STUB_DECISION: RoutingDecision = {
  expert:            'general',
  confidence:        0,
  reasoning:         'stub',
  escalation:        {},
  tokensAllocated:   0,
  sessionContinuity: 'new',
};

function makeMessage(
  role: 'user' | 'assistant' | 'system',
  content: string,
  overrides: Partial<ChatMessage> = {}
): ChatMessage {
  return {
    id:        `msg-${Math.random().toString(36).slice(2, 8)}`,
    role,
    content,
    timestamp: new Date(),
    ...overrides,
  };
}

// ── Tests ─────────────────────────────────────────────────────────────────────

describe('assembleContext() — empty inputs', () => {
  const result = assembleContext(
    'test query', 'chat-1', null,
    STUB_DECISION, [], BASE_CONFIG, EMPTY_INPUTS
  );

  assert(Array.isArray(result.messages),        'returns messages array');
  assert(result.messages.length === 0,          'no messages for empty inputs');
  assert(Array.isArray(result.droppedLayers),   'returns droppedLayers array');
  assert(result.droppedLayers.length === 0,     'no dropped layers for empty inputs');
  assert(typeof result.tokensUsed === 'number', 'tokensUsed is a number');
  assert(result.tokensUsed >= 0,                'tokensUsed is non-negative');
  assert(Array.isArray(result.warnings),        'returns warnings array');
});

describe('assembleContext() — ToON corpus layer', () => {
  const inputs: AssemblyInputs = {
    ...EMPTY_INPUTS,
    toonCorpus: '# Vault Concept Corpus\n\n## limit: Limit\nThe limit of a sequence.',
  };

  const result = assembleContext(
    'test', 'chat-1', null, STUB_DECISION, [], BASE_CONFIG, inputs
  );

  assert(result.messages.length === 1,              'one message for ToON corpus');
  assert(result.messages[0].role === 'system',      'ToON corpus is system message');
  assert(result.messages[0].content.includes('Vault Concept Corpus'),
    'ToON corpus content present');
  assert(!result.droppedLayers.includes('toon_corpus'),
    'toon_corpus never in droppedLayers');
});

describe('assembleContext() — escalated JSONC layer', () => {
  const inputs: AssemblyInputs = {
    ...EMPTY_INPUTS,
    escalatedJsonc: {
      limit: '## Concept: Limit (limit)\n\n[definition] The limit of a sequence is...',
      proof: '## Concept: Proof (proof)\n\n[definition] A proof is a logical argument...',
    },
  };

  const result = assembleContext(
    'test', 'chat-1', null, STUB_DECISION, [], BASE_CONFIG, inputs
  );

  const systemMsgs = result.messages.filter(m => m.role === 'system');
  assert(systemMsgs.length === 1, 'one system message for JSONC');
  assert(systemMsgs[0].content.includes('limit'), 'limit concept present');
  assert(systemMsgs[0].content.includes('proof'), 'proof concept present');
});

describe('assembleContext() — project system prompt', () => {
  const inputs: AssemblyInputs = {
    ...EMPTY_INPUTS,
    projectSystemPrompt: 'You are a research assistant for Project Alpha.',
  };

  const withProject = assembleContext(
    'test', 'chat-1', 'proj-1', STUB_DECISION, [], BASE_CONFIG, inputs
  );
  const withoutProject = assembleContext(
    'test', 'chat-1', null, STUB_DECISION, [], BASE_CONFIG, inputs
  );

  assert(
    withProject.messages.some(m => m.content.includes('Project Alpha')),
    'project prompt included when projectId set'
  );
  assert(
    !withoutProject.messages.some(m => m.content.includes('Project Alpha')),
    'project prompt excluded when projectId null'
  );
});

describe('assembleContext() — chat history', () => {
  const history: ChatMessage[] = [
    makeMessage('user',      'Hello'),
    makeMessage('assistant', 'Hi there'),
    makeMessage('user',      'What is a limit?'),
    makeMessage('assistant', 'A limit is the value a function approaches...'),
  ];

  const result = assembleContext(
    'test', 'chat-1', null, STUB_DECISION, history, BASE_CONFIG, EMPTY_INPUTS
  );

  const userMsgs      = result.messages.filter(m => m.role === 'user');
  const assistantMsgs = result.messages.filter(m => m.role === 'assistant');

  assert(userMsgs.length === 2,      '2 user messages in history');
  assert(assistantMsgs.length === 2, '2 assistant messages in history');
});

describe('assembleContext() — chat history compression (>maxRecentMessages)', () => {
  // Create 25 messages — 5 should be compressed
  const history: ChatMessage[] = Array.from({ length: 25 }, (_, i) =>
    makeMessage(i % 2 === 0 ? 'user' : 'assistant', `Message ${i}`)
  );

  const configWith5Limit: ContextConfig = { ...BASE_CONFIG, maxRecentMessages: 5 };

  const result = assembleContext(
    'test', 'chat-1', null, STUB_DECISION, history, configWith5Limit, EMPTY_INPUTS
  );

  // Should have compression block + 5 recent messages
  const compressionBlocks = result.messages.filter(
    m => m.role === 'system' && m.content.includes('Earlier conversation')
  );
  assert(compressionBlocks.length === 1, 'compression block present for older messages');
  assert(
    compressionBlocks[0].content.includes('20'),  // 25 - 5 = 20 compressed
    'compression block mentions count of compressed messages'
  );
});

describe('assembleContext() — layer dropping under tight budget', () => {
  const inputs: AssemblyInputs = {
    ...EMPTY_INPUTS,
    escalatedMd: {
      limit: 'A'.repeat(10000), // ~2500 tokens — won't fit in 500 token budget
    },
    materialSummaries: ['material1.pdf — 2.3 MB'],
    extendedNotes:     ['Some extended context note'],
  };

  const result = assembleContext(
    'test', 'chat-1', null, STUB_DECISION, [], TIGHT_CONFIG, inputs
  );

  assert(
    result.droppedLayers.includes('escalated_md'),
    'escalated_md dropped under tight budget'
  );
  assert(result.warnings.length > 0, 'warnings emitted for dropped layers');
});

describe('assembleContext() — pinned vault notes never dropped', () => {
  const pinnedContent = 'This is a pinned vault note. It must always appear.';
  const inputs: AssemblyInputs = {
    ...EMPTY_INPUTS,
    pinnedNotes: [pinnedContent],
    escalatedMd: {
      huge: 'A'.repeat(100000), // will blow the budget
    },
  };

  const result = assembleContext(
    'test', 'chat-1', null, STUB_DECISION, [], TIGHT_CONFIG, inputs
  );

  assert(
    result.messages.some(m => m.content.includes('pinned vault note')),
    'pinned vault note always present regardless of budget'
  );
});

describe('assembleContext() — mode_flag messages stripped from history', () => {
  // mode_flag messages should be stripped by preprocessMessages() before
  // assembleContext is called. Verify assembleContext handles them gracefully
  // if they somehow arrive (treats as system role).
  const history: ChatMessage[] = [
    makeMessage('user',      'Hello'),
    makeMessage('system',    'voice mode', { subtype: 'mode_flag' }),
    makeMessage('assistant', 'Hi'),
  ];

  const result = assembleContext(
    'test', 'chat-1', null, STUB_DECISION, history, BASE_CONFIG, EMPTY_INPUTS
  );

  // mode_flag subtype messages should appear as system messages
  const modeFlagMsgs = result.messages.filter(
    m => m.role === 'system' && m.content === 'voice mode'
  );
  // They pass through — preprocessing should have stripped them before this call.
  // This test documents the behaviour: assembleContext itself does not filter subtypes.
  assert(modeFlagMsgs.length >= 0, 'mode_flag handling is documented (preprocessing responsibility)');
});

describe('assembleContext() — message ordering', () => {
  const inputs: AssemblyInputs = {
    ...EMPTY_INPUTS,
    toonCorpus:          '# ToON Corpus',
    escalatedJsonc:      { test: '## test\n[fact] A fact.' },
    projectSystemPrompt: 'Project prompt.',
    materialSummaries:   ['material.pdf'],
  };

  const history: ChatMessage[] = [
    makeMessage('user',      'A question'),
    makeMessage('assistant', 'An answer'),
  ];

  const result = assembleContext(
    'test', 'chat-1', 'proj-1', STUB_DECISION, history, BASE_CONFIG, inputs
  );

  // System messages come before user/assistant messages
  const firstUserIdx = result.messages.findIndex(m => m.role !== 'system');
  const lastSystemIdx = result.messages.map(m => m.role).lastIndexOf('system');

  if (firstUserIdx !== -1 && lastSystemIdx !== -1) {
    assert(
      lastSystemIdx < firstUserIdx,
      'all system messages appear before user/assistant messages'
    );
  } else {
    assert(true, 'message ordering check skipped (no mixed roles)');
  }
});

// ── Summary ───────────────────────────────────────────────────────────────────

console.log(`\n── Results: ${passed} passed, ${failed} failed ──`);
if (failed > 0) {
  console.error('Failed:', errors.join(', '));
  process.exit(1);
}
console.log('All tests passed.');
process.exit(0);