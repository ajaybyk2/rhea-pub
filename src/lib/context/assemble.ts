// src/lib/context/assemble.ts
//
// ── assembleContext() — pure implementation ───────────────────────────────────
//
// Builds the context window for an inference request.
// Pure function — no DB reads, no file I/O. All content is injected.
// Fully unit-testable without filesystem or model.
//
// Assembly order (layers dropped WHOLE on budget exhaustion, never mid-content):
//   1. [system] ToON corpus              — always included, never dropped
//   2. [system] Escalated JSONC          — escalation==='jsonc', tier-order
//   3. [system] Escalated MD             — escalation==='md', tier-order
//   4. [system] Pinned vault notes       — user-pinned, always included
//   5. [system] Project system prompt    — if projectId set
//   6. [system] Material summaries       — extracted metadata only
//   7. [user/assistant] Chat history     — last 20 full, older compressed
//   8. [system] Extended vault notes     — auto-suggested, dropped first
//
// Dropping priority (first to go when budget is tight):
//   Extended vault → Material summaries → Escalated MD → Chat history (compress)
//   Pinned vault and ToON corpus are never dropped.

import type { ChatMessage }                    from '../types';
import type { RoutingDecision, AssembledContext,
              AssembledMessage, ContextConfig } from '../inference';
import { CONTEXT_LAYERS }                      from '../inference';
import type { AssemblyInputs }                 from './loader';
import { estimateTokens, estimateMessageTokens } from './tokens';

// ── Public entry point ────────────────────────────────────────────────────────

/**
 * Assemble the context window for an inference request.
 *
 * @param query            The user's current query (used for compression summaries)
 * @param chatId           Chat identifier (general | project id)
 * @param projectId        Project identifier or null for general chat
 * @param routingDecision  Output of route() — determines escalation
 * @param chatHistory      Pre-fetched from DB by caller, already preprocessed
 * @param config           Token budget and thresholds
 * @param inputs           Pre-loaded vault/project content from loadAssemblyInputs()
 */
export function assembleContext(
  query:           string,
  _chatId:         string,
  projectId:       string | null,
  routingDecision: RoutingDecision,
  chatHistory:     ChatMessage[],
  config:          ContextConfig,
  inputs:          AssemblyInputs,
): AssembledContext {
  const messages:      AssembledMessage[] = [];
  const droppedLayers: string[]           = [];
  const warnings:      string[]           = [];

  let remainingTokens = config.tokenBudget;

  // ── Helper: push a system message, return tokens consumed ────────────────
  const pushSystem = (content: string): number => {
    const t = estimateMessageTokens('system', content);
    messages.push({ role: 'system', content });
    remainingTokens -= t;
    return t;
  };

  // ── Layer 1: ToON corpus — NEVER dropped ─────────────────────────────────
  if (inputs.toonCorpus) {
    pushSystem(inputs.toonCorpus);
  }
  // No else — empty corpus (Step 2 deferred) is valid, just skipped silently.

  // ── Layer 8: Extended vault — drop FIRST to make room ────────────────────
  // Attempt to reserve space for it at the end; if budget too tight, skip.
  const extendedVaultContent = inputs.extendedNotes.join('\n\n');
  const extendedVaultTokens  = extendedVaultContent
    ? estimateTokens(extendedVaultContent)
    : 0;

  // Reserve space for extended vault only if it fits with margin
  const reserveExtended = extendedVaultTokens > 0
    && remainingTokens - extendedVaultTokens > config.tokenBudget * 0.15;

  // ── Layer 2: Escalated JSONC (tier-order) ─────────────────────────────────
  const jsoncEntries = Object.entries(inputs.escalatedJsonc);
  if (jsoncEntries.length > 0) {
    const combined = jsoncEntries.map(([, content]) => content).join('\n\n');
    const tokens   = estimateTokens(combined);
    if (tokens <= remainingTokens) {
      pushSystem(`# Escalated Concepts (JSONC)\n\n${combined}`);
    } else {
      droppedLayers.push(CONTEXT_LAYERS.ESCALATED_JSONC);
      warnings.push(
        `${CONTEXT_LAYERS.ESCALATED_JSONC} dropped — ` +
        `needs ${tokens} tokens, ${remainingTokens} remaining`
      );
    }
  }

  // ── Layer 3: Escalated MD (tier-order) ────────────────────────────────────
  const mdEntries = Object.entries(inputs.escalatedMd);
  if (mdEntries.length > 0) {
    const combined = mdEntries.map(([, content]) => content).join('\n\n---\n\n');
    const tokens   = estimateTokens(combined);
    if (tokens <= remainingTokens) {
      pushSystem(`# Escalated Concepts (Full Prose)\n\n${combined}`);
    } else {
      droppedLayers.push(CONTEXT_LAYERS.ESCALATED_MD);
      warnings.push(
        `${CONTEXT_LAYERS.ESCALATED_MD} dropped — ` +
        `needs ${tokens} tokens, ${remainingTokens} remaining`
      );
    }
  }

  // ── Layer 4: Pinned vault notes — NEVER dropped ───────────────────────────
  if (inputs.pinnedNotes.length > 0) {
    const combined = inputs.pinnedNotes.join('\n\n---\n\n');
    pushSystem(`# Pinned Vault Notes\n\n${combined}`);
    // If this causes overflow, budget was already exceeded — warn but continue.
    if (remainingTokens < 0) {
      warnings.push('Pinned vault notes exceeded token budget — context may be truncated');
    }
  }

  // ── Layer 5: Project system prompt ────────────────────────────────────────
  if (projectId && inputs.projectSystemPrompt) {
    const tokens = estimateTokens(inputs.projectSystemPrompt);
    if (tokens <= remainingTokens) {
      pushSystem(inputs.projectSystemPrompt);
    } else {
      droppedLayers.push(CONTEXT_LAYERS.PROJECT_PROMPT);
      warnings.push(`${CONTEXT_LAYERS.PROJECT_PROMPT} dropped — budget exhausted`);
    }
  }

  // ── Layer 6: Material summaries ───────────────────────────────────────────
  if (inputs.materialSummaries.length > 0) {
    const combined = inputs.materialSummaries.join('\n');
    const tokens   = estimateTokens(combined);
    if (tokens <= remainingTokens) {
      pushSystem(`# Project Materials\n\n${combined}`);
    } else {
      droppedLayers.push(CONTEXT_LAYERS.MATERIAL_SUMMARIES);
      warnings.push(`${CONTEXT_LAYERS.MATERIAL_SUMMARIES} dropped — budget exhausted`);
    }
  }

  // ── Layer 7: Chat history ─────────────────────────────────────────────────
  const historyMessages = buildChatHistory(
    chatHistory,
    query,
    config,
    remainingTokens - (reserveExtended ? extendedVaultTokens : 0),
    warnings,
    droppedLayers,
  );
  for (const msg of historyMessages) {
    messages.push(msg);
    remainingTokens -= estimateMessageTokens(msg.role, msg.content);
  }

  // ── Layer 8: Extended vault (best-effort) ─────────────────────────────────
  if (extendedVaultContent && reserveExtended) {
    if (estimateTokens(extendedVaultContent) <= remainingTokens) {
      pushSystem(`# Extended Vault Context\n\n${extendedVaultContent}`);
    } else {
      droppedLayers.push(CONTEXT_LAYERS.EXTENDED_VAULT);
    }
  } else if (extendedVaultContent && !reserveExtended) {
    droppedLayers.push(CONTEXT_LAYERS.EXTENDED_VAULT);
  }

  const tokensUsed = config.tokenBudget - remainingTokens;

  return { messages, tokensUsed, droppedLayers, warnings };
}

// ── Chat history builder ──────────────────────────────────────────────────────
// - Pinned messages: always included regardless of recency
// - Recent messages (last maxRecentMessages): included in full
// - Older messages: compressed into a single summary block
//   Phase 1: simple count summary ("N earlier messages")
//   Phase 2: real compression via secondary model call

function buildChatHistory(
  history:         ChatMessage[],
  _query:          string,
  config:          ContextConfig,
  budgetForHistory: number,
  warnings:        string[],
  droppedLayers:   string[],
): AssembledMessage[] {
  if (history.length === 0) return [];

  // Split into pinned, recent, and older
  const pinned = history.filter(m => (m as ChatMessage & { pinned?: boolean }).pinned);
  const unpinned = history.filter(m => !(m as ChatMessage & { pinned?: boolean }).pinned);

  const recentUnpinned = unpinned.slice(-config.maxRecentMessages);
  const olderUnpinned  = unpinned.slice(0, -config.maxRecentMessages);

  const assembled: AssembledMessage[] = [];

  // Compression block for older messages (always system role)
  if (olderUnpinned.length > 0) {
    const compressionBlock = buildCompressionBlock(olderUnpinned);
    const tokens = estimateTokens(compressionBlock);
    if (tokens <= budgetForHistory) {
      assembled.push({ role: 'system', content: compressionBlock });
      budgetForHistory -= tokens;
    }
    // If compression block itself is too large, skip silently
    // (this would be extremely unusual in Phase 1)
  }

  // Pinned messages (never dropped)
  for (const msg of pinned) {
    assembled.push(toAssembledMessage(msg));
  }

  // Recent messages — try to fit as many as possible within budget
  const recentAssembled: AssembledMessage[] = [];
  let recentTokens = 0;

  for (const msg of recentUnpinned) {
    const am     = toAssembledMessage(msg);
    const tokens = estimateMessageTokens(am.role, am.content);
    if (recentTokens + tokens <= budgetForHistory) {
      recentAssembled.push(am);
      recentTokens += tokens;
    } else {
      // Budget exhausted mid-history — drop remaining
      warnings.push(
        `Chat history truncated — ${recentUnpinned.length - recentAssembled.length} ` +
        `recent messages dropped due to token budget`
      );
      droppedLayers.push(CONTEXT_LAYERS.CHAT_HISTORY);
      break;
    }
  }

  assembled.push(...recentAssembled);
  return assembled;
}

/** Phase 1 compression: count summary only. Phase 2: real summary. */
function buildCompressionBlock(messages: ChatMessage[]): string {
  const userCount      = messages.filter(m => m.role === 'user').length;
  const assistantCount = messages.filter(m => m.role === 'assistant').length;
  return (
    `[Earlier conversation: ${messages.length} messages — ` +
    `${userCount} from user, ${assistantCount} from assistant. ` +
    `Full history available in database. Summary compression will be ` +
    `implemented in Phase 2.]`
  );
}

function toAssembledMessage(msg: ChatMessage): AssembledMessage {
  const role: AssembledMessage['role'] =
    msg.role === 'user' || msg.role === 'assistant' ? msg.role : 'system';
  return { role, content: msg.content };
}