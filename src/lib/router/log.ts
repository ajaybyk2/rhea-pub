// src/lib/router/log.ts
//
// ── Routing log writers ───────────────────────────────────────────────────────
//
// Two append-only JSONL files:
//
//   routing_log.jsonl    — one entry per request, always written.
//                          Phase 1 stub decisions vs Phase 2 real decisions
//                          on identical queries are the primary comparison
//                          baseline for measuring classification improvement.
//
//   routing_failures.jsonl — one entry per ToON parse failure.
//                            Gives real failure rate data before fully
//                            committing to the ToON layer.
//
// Both files are written synchronously (better-sqlite3 is sync, keeping
// the same pattern here avoids mixing sync and async in the request path).

import fs from 'fs';
import path from 'path';
import type { RoutingDecision } from '../inference';

// ── Log directory ─────────────────────────────────────────────────────────────

const LOG_DIR = process.env.LOG_DIR
  ?? path.join(process.cwd(), 'data', 'logs');

function ensureLogDir() {
  if (!fs.existsSync(LOG_DIR)) {
    fs.mkdirSync(LOG_DIR, { recursive: true });
  }
}

// ── RoutingLogEntry ───────────────────────────────────────────────────────────
// One JSON object per line, appended to routing_log.jsonl.
// This is the locked format from the Step 3 contract.

export interface RoutingLogEntry {
  timestamp:       string;          // ISO 8601
  chatId:          string;
  projectId:       string | null;
  query:           string;
  routingDecision: RoutingDecision;
  tokensUsed:      number;
  droppedLayers:   string[];
  durationMs:      number;
}

export function writeRoutingLog(entry: RoutingLogEntry): void {
  try {
    ensureLogDir();
    const line = JSON.stringify(entry) + '\n';
    fs.appendFileSync(path.join(LOG_DIR, 'routing_log.jsonl'), line, 'utf-8');
  } catch (err) {
    // Log write failure must never crash the request path
    console.error('[router/log] Failed to write routing_log.jsonl:', err);
  }
}

// ── RoutingFailureEntry ───────────────────────────────────────────────────────
// One JSON object per line, appended to routing_failures.jsonl.
// Written when a ToON file cannot be parsed or fails schema validation.
// The failing concept is escalated to JSONC automatically (never skipped).

export interface RoutingFailureEntry {
  concept_id:  string;
  error_type:  'yaml_parse_error' | 'schema_validation_error' | 'unknown';
  timestamp:   string;          // ISO 8601
  raw_excerpt: string;          // first 200 chars of the failing file
  message:     string;          // error message
}

export function writeFailureLog(entry: RoutingFailureEntry): void {
  try {
    ensureLogDir();
    const line = JSON.stringify(entry) + '\n';
    fs.appendFileSync(path.join(LOG_DIR, 'routing_failures.jsonl'), line, 'utf-8');
  } catch (err) {
    console.error('[router/log] Failed to write routing_failures.jsonl:', err);
  }
}

export function writeFailureLogs(entries: RoutingFailureEntry[]): void {
  for (const entry of entries) {
    writeFailureLog(entry);
  }
}