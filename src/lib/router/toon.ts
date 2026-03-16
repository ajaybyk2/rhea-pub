// src/lib/router/toon.ts
//
// ── ToON type definitions and corpus loader ───────────────────────────────────
//
// ToON (YAML) files are the router's primary working surface.
// The entire corpus is loaded once and kept hot — every concept's ToON
// is read on every request (~300–400 tokens each, fits in context always).
//
// Prerequisites (add to package.json):
//   npm install js-yaml
//   npm install -D @types/js-yaml

import fs from 'fs';
import path from 'path';
import yaml from 'js-yaml';
import type { RoutingFailureEntry } from './log';

// ── ToON schema types ─────────────────────────────────────────────────────────
// Mirrors EXPLICIT MEMORY ToON SCHEMA.md (v2, 2026-03-13)

export interface ToonPriorityWeights {
  domain_match: number;   // 0–1
  topic_match:  number;   // 0–1
  task_match:   number;   // 0–1
  recency_decay: number;  // 0–1
}

export interface ToonConfidenceRequirements {
  /** If router score < min_confidence → escalate to JSONC */
  min_confidence: number; // 0–1
  /** If true → always load source (escalate to MD) */
  source_needed: boolean;
}

export interface ToonParseFailureFallback {
  on_parse_error: 'escalate_jsonc';
  log_failure: boolean;
}

export interface ToonConcept {
  concept_id:  string;
  title:       string;
  tier:        number;          // 0 | 1 | 2 | 3 | 4
  domains:     string[];
  topic_tags:  string[];
  task_types:  string[];
  complexity:  number;          // 1–5
  recency?:    string;          // ISO timestamp
  priority_weights:         ToonPriorityWeights;
  confidence_requirements:  ToonConfidenceRequirements;
  parse_failure_fallback:   ToonParseFailureFallback;
  summary:     string;

  // Populated by loader — not in the YAML file itself
  _filePath:   string;
}

// ── Corpus loader ─────────────────────────────────────────────────────────────

export interface LoadCorpusResult {
  concepts:  ToonConcept[];
  failures:  RoutingFailureEntry[];
}

/**
 * Load and parse all ToON YAML files from a directory (recursive).
 *
 * Parse failures are collected rather than thrown — each failing concept
 * is escalated to JSONC per the parse_failure_fallback spec, and the
 * failure is appended to routing_failures.jsonl (done by caller via
 * the returned failures array).
 *
 * Returns an empty corpus gracefully if the directory doesn't exist yet
 * (Step 2 vault generation is deferred — router must not crash without it).
 */
export function loadToonCorpus(toonDir: string): LoadCorpusResult {
  const concepts: ToonConcept[] = [];
  const failures: RoutingFailureEntry[] = [];

  if (!fs.existsSync(toonDir)) {
    // Vault not generated yet (Step 2 deferred) — return empty corpus.
    // Router will produce a minimal RoutingDecision with empty escalation map.
    return { concepts, failures };
  }

  const files = collectYamlFiles(toonDir);

  for (const filePath of files) {
    try {
      const raw = fs.readFileSync(filePath, 'utf-8');
      const parsed = yaml.load(raw) as Record<string, unknown>;

      const concept = validateAndNormalize(parsed, filePath);
      concepts.push(concept);
    } catch (err) {
      const conceptId = path.basename(filePath, path.extname(filePath));
      failures.push({
        concept_id:  conceptId,
        error_type:  err instanceof yaml.YAMLException ? 'yaml_parse_error' : 'schema_validation_error',
        timestamp:   new Date().toISOString(),
        raw_excerpt: readExcerpt(filePath),
        message:     err instanceof Error ? err.message : String(err),
      });
    }
  }

  return { concepts, failures };
}

// ── Internal helpers ──────────────────────────────────────────────────────────

function collectYamlFiles(dir: string): string[] {
  const results: string[] = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      results.push(...collectYamlFiles(full));
    } else if (entry.isFile() && /\.(ya?ml)$/.test(entry.name)) {
      results.push(full);
    }
  }
  return results;
}

function validateAndNormalize(
  raw: Record<string, unknown>,
  filePath: string
): ToonConcept {
  // Required fields — throw if missing so the failure is caught and logged
  const required = ['concept_id', 'title', 'priority_weights', 'confidence_requirements'];
  for (const field of required) {
    if (raw[field] == null) {
      throw new Error(`Missing required field: ${field}`);
    }
  }

  const pw = raw['priority_weights'] as Record<string, unknown>;
  const cr = raw['confidence_requirements'] as Record<string, unknown>;
  const pf = (raw['parse_failure_fallback'] as Record<string, unknown> | undefined) ?? {
    on_parse_error: 'escalate_jsonc',
    log_failure:    true,
  };

  return {
    concept_id:  String(raw['concept_id']),
    title:       String(raw['title']),
    tier:        Number(raw['tier'] ?? 1),
    domains:     toStringArray(raw['domains']),
    topic_tags:  toStringArray(raw['topic_tags']),
    task_types:  toStringArray(raw['task_types']),
    complexity:  Number(raw['complexity'] ?? 2),
    recency:     raw['recency'] != null ? String(raw['recency']) : undefined,
    priority_weights: {
      domain_match:  Number(pw['domain_match']  ?? 0.4),
      topic_match:   Number(pw['topic_match']   ?? 0.35),
      task_match:    Number(pw['task_match']    ?? 0.25),
      recency_decay: Number(pw['recency_decay'] ?? 0.1),
    },
    confidence_requirements: {
      min_confidence: Number(cr['min_confidence'] ?? 0.65),
      source_needed:  Boolean(cr['source_needed'] ?? false),
    },
    parse_failure_fallback: {
      on_parse_error: 'escalate_jsonc',
      log_failure:    Boolean(pf['log_failure'] ?? true),
    },
    summary:   String(raw['summary'] ?? ''),
    _filePath: filePath,
  };
}

function toStringArray(val: unknown): string[] {
  if (!val) return [];
  if (Array.isArray(val)) return val.map(String);
  return [String(val)];
}

function readExcerpt(filePath: string): string {
  try {
    return fs.readFileSync(filePath, 'utf-8').slice(0, 200);
  } catch {
    return '';
  }
}