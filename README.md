# RHEA — Routed Heterogeneous Executive Agent

A personal AI assistant built ground-up for a specific architecture: a tiered knowledge vault, a structural routing layer, and a heterogeneous expert model backend. The full system runs locally with no cloud dependencies.

This repository contains selected architectural components and highlights key engineering decisions. The full private codebase is available on request.

---

## Abstract

RHEA is a multi-project AI workspace. Each project has its own scoped chat, materials, and context. A general channel can pull context from any project. Everything runs locally — the model, the vector store, the database.

The design goal is not to wrap an existing API. It is to build a system where the context window is assembled with precision, routing is structural rather than model-classified, and the full stack is swappable via configuration rather than rewrites.

---

## Architecture

```
Browser (Next.js)
    │
    ├── Multi-pane material workspace (PDF, code, markdown, data, Figma)
    ├── Project-scoped chat with persistent streaming state
    └── General channel with cross-project context pull

Next.js API Layer
    │
    ├── route()               ← ToON corpus scoring → RoutingDecision
    ├── loadAssemblyInputs()  ← vault file I/O, project prompt, materials
    ├── assembleContext()     ← token budget algorithm, layer ordering
    └── fetch(INFERENCE_URL)  ← OpenAI-compatible stream to Ollama / vLLM

SQLite (better-sqlite3)
    ├── messages              ← chat history keyed by chat_id
    ├── projects + materials
    └── vault_concepts        ← ToON/JSONC/MD path index + Chroma vector_id refs

Chroma (Phase 1) / Qdrant (Phase 2)
    └── atomic_facts embeddings ← bge-large-en-v1.5, keyed by vector_id

Ollama (Phase 1) / vLLM (Phase 2)
    └── qwen3:4b now → Qwen 72B AWQ + 8 fine-tuned expert LoRA adapters

Knowledge Vault (Obsidian, filesystem volume)
    ├── Knowledge/   ← tiered concept corpus (ToON + JSONC + MD)
    ├── System/      ← behavioral guidelines (ToON + MD)
    ├── User/        ← always-hot user profile (MD only)
    └── Projects/    ← per-project synthesized context (ToON + JSONC)
```

---

## Key Engineering Decisions

### 1. Structural routing via ToON

Rather than asking the model to classify its own inputs, routing is done structurally. Every vault concept has a ToON (YAML) file — ~350 tokens — containing routing metadata: `domains`, `topic_tags`, `task_types`, `priority_weights`, and escalation thresholds. The entire corpus loads hot on every request. The router scores each concept against the query using weighted keyword overlap and produces a `RoutingDecision` with a per-concept escalation map (`toon | jsonc | md`).

This means routing is deterministic and auditable in Phase 1. The Phase 2 swap is a single function replacement — the `RoutingDecision` interface, context assembly algorithm, and log format are unchanged.

```typescript
interface RoutingDecision {
  expert:            string;                        // Phase 1: always 'general'
  confidence:        number;
  reasoning:         string;                        // log only, never sent to model
  escalation:        Record<string, EscalationDepth>;
  tokensAllocated:   number;
  sessionContinuity: 'new' | 'continuation';        // DB query, zero inference cost
}
```

### 2. Two-stage escalation

Most requests never touch the full markdown prose. The escalation path is:

```
ToON (always hot, ~350 tokens)
  → JSONC if score < min_confidence     (~800 tokens, atomic facts)
    → MD if source_needed or similarity < threshold  (~2400 tokens, full prose)
```

JSONC files contain structured atomic facts with confidence scores, embedding metadata linking to Chroma, and a `relevance_model` block that governs the JSONC → MD decision independently. The two thresholds are intentional — most requests terminate at JSONC.

### 3. Pure context assembly with a token budget algorithm

`assembleContext()` is a pure function — no DB reads, no file I/O, fully unit-testable without a model. All content is injected by the caller. It assembles a context window within a configurable token budget, ordering eight named layers and dropping them whole (never truncating mid-content) on overflow:

```
1. User context           — always included, never dropped
2. System guidelines      — routed by request type
3. Knowledge ToON corpus  — always included, never dropped
4. Escalated JSONC        — on demand, tier-ordered
5. Escalated MD           — on demand, tier-ordered
6. Pinned vault notes     — always included
7. Project system prompt  — when projectId is set
8. Material summaries     — dropped on overflow
   Chat history           — last 20 full, older compressed
   Extended vault notes   — dropped first
```

`droppedLayers` and `tokensUsed` are returned alongside the assembled messages on every request and written to the routing log. The token budget is a single env var — Phase 2 changes it from 32K to 128K with no code changes.

### 4. Store-owned streaming state

Each chat's in-flight generation is owned by the Zustand store keyed by `chatId`, not by the `ChatPane` component. Switching projects while a response is generating does not cancel it — the stream continues accumulating in `activeStreams[chatId]` and the component picks up wherever it is when it remounts. Each chat has its own `AbortController` so cancellation is per-chat, not per-view.

```typescript
interface StreamEntry {
  content:     string;
  isStreaming: boolean;
  abort:       () => void;        // callable from anywhere — future stop button
}

activeStreams: Record<string, StreamEntry>;
```

This reflects the underlying data model correctly: projects own chats, chats own messages and streams, panes are windows onto chats. Switching panes changes the view, nothing else.

### 5. Phase 2 is configuration, not development

Every interface is designed against the final architecture. The Phase 2 swap is:

| What changes | How |
|---|---|
| `INFERENCE_URL` | `localhost:11434` → `localhost:8000` |
| `MODEL` | `qwen3:4b` → `Qwen/Qwen2.5-72B-Instruct-AWQ` |
| `TOKEN_BUDGET` | `32000` → `128000` |
| Routing scorer | keyword overlap fn → Qwen 72B classifier |
| Expert dispatch | always `'general'` → 8 LoRA adapter dispatch table |
| Vector store | Chroma → Qdrant (same API, Docker image swap) |

`RoutingDecision`, `InferenceRequest`, `assembleContext` signature, and routing log format are locked. The Phase 1 routing log (stub decisions on a fixed test query set) becomes the Phase 2 regression baseline for measuring classification accuracy.

---

## Knowledge Vault

The vault is a tiered concept corpus built from first principles — organized by derivational dependency, not by academic discipline. The core principle is that human-made domains (mathematics, physics, computer science) are treated as emergent views, not primary organizing principles.

| Tier | Name | Contents |
|------|------|----------|
| 0 | Conceptual Primitives | 16 domain-agnostic building blocks — Abstraction, Causation, Identity, Relation, etc. |
| 1 | Formal Machinery | ~95 concepts across Logic, Structure, Variables, Measurement, Systems, Time |
| 2 | Bridge Concepts | 16 cross-domain structural patterns — Invariance, Tradeoff, Robustness, Compositionality, etc. |
| 3 | Domain Models | Planned |
| 4 | Methods & Applications | Sociology stubs only (excluded from routing) |

Every Tier 0–2 concept has three files: a Markdown prose note, a JSONC atomic facts file, and a ToON routing metadata file. The router reads ToON on every request and loads JSONC or MD only when the escalation threshold is crossed.

The vault has four namespaces with different loading behaviour:

| Namespace | Layer count | Loading behaviour |
|---|---|---|
| `Knowledge/` | ToON + JSONC + MD | Scored by router on every request |
| `System/` | ToON + MD | Scored by request type — coding guidelines don't load for math requests |
| `User/` | MD only | Always-hot — loaded unconditionally on every request |
| `Projects/` | ToON + JSONC | Loaded by exact `projectId` match, no scoring |

---

## Phase 2 Target Architecture

```
Hardware:  2× RTX 5090 (64GB VRAM total)
Inference: vLLM with continuous batching + per-sequence attention masking

Router:        Qwen 72B AWQ Q4  (~10GB VRAM)
Expert models: 8× fine-tuned LoRA adapters on Qwen 72B base
  ├── math_physics
  ├── code
  ├── finance_econ
  ├── statistics
  ├── legal
  ├── psych_neuro
  ├── biology
  └── chemistry

VRAM management: dynamic expert loading/unloading at 85% threshold
Concurrent requests: hardware-isolated via per-sequence KV cache —
  no application-level isolation needed, no bleed between sessions
```

Training data: ~89,000 instruction-response pairs across 8 domains, curated in parallel with Phase 1 build.

---

## Stack

| Layer | Phase 1 | Phase 2 |
|---|---|---|
| Frontend | Next.js 16, React 19, Zustand 5, Framer Motion, Three.js/R3F | unchanged |
| API | Next.js App Router, better-sqlite3 | unchanged |
| Inference | Ollama + qwen3:4b | vLLM + Qwen 72B AWQ + LoRA experts |
| Vector store | Chroma + bge-large-en-v1.5 | Qdrant (same API) |
| Database | SQLite | unchanged |
| Containerisation | Docker Compose + Tailscale | unchanged |
| STT | Web Speech API | Whisper (local) |
| TTS | Web Speech Synthesis API | Kokoro / Parler-TTS (local) |

---

## Project Status

Phase 1 (laptop build) is complete and running. The full pipeline — UI, routing, context assembly, SQLite persistence, Ollama streaming — is validated end-to-end. Vault generation (Step 2) and Chroma embedding (Step 6) are in progress as an independent workstream.

Phase 2 begins when the RTX 5090s arrive.