# Agent-Controlled Accessibility-Tree Search

Status: runtime implementation in progress on `agent-controlled-tree-search`; the code path is added but has not yet been built or run on macOS.

## Decision

Use agent-controlled embedding retrieval as the primary search path. Do not introduce a dedicated autonomous `SEARCH_MODEL` in the first implementation. Keep `SEARCH_VERIFIER_MODEL` optional and use it only to rerank/check candidates after embedding retrieval.

The main agent remains the sole decision-maker and action executor.

## Runtime contract

The main agent may emit one or more search directives in a planning turn. Each directive contains:
- a natural-language query;
- a requested top-K (bounded by runtime configuration);
- an optional scope hint, defaulting to the complete current accessibility snapshot.

The runner batches all directives from one response and executes their embedding queries concurrently. It embeds the current snapshot's semantic element descriptions once per snapshot, embeds all requested queries in one batch where supported, scores cosine similarity, and returns the best K candidates per query. Results are deduplicated by stable element ID while preserving each query's score and rationale.

Candidate descriptions should include role, title, label, value, identifier, semantic parent context, and app/window identity. Candidate IDs are valid only for the snapshot timestamp that produced them. Before an action, the runner must refresh/rebind the candidate against the current snapshot; stale IDs must never be clicked.

The agent receives structured search results in its next planning context. It may search again with a refined query, request a screenshot, or act using a returned exact ID. Search is read-only and must never execute an action.

## Verifier

If `SEARCH_VERIFIER_MODEL` is configured, the agent may request verification. The verifier receives the original user intent, the search query, current app/window, and candidate metadata returned by embeddings. It returns candidate IDs with relevance judgments and concise evidence. It must not invent candidates or produce actions.

The verifier is not a substitute for missing source data. In particular, semantic similarity cannot prove temporal ordering ("newest"), numeric ordering, file type, or spatial position unless those attributes are explicitly present in the accessibility data. If those facts are absent, the agent must request a screenshot or another authoritative observation rather than accepting a verifier guess.

## Screenshot vs. tree-search policy

Use embedding search when:
- the requested control or content is likely represented somewhere in the current accessibility tree;
- the agent has too many elements or labels to inspect manually;
- the user describes an element semantically rather than using its exact visible label;
- the first search is inconclusive and a narrower or alternate query may find a candidate.

Request a screenshot when:
- the target depends on geometry, relative position, visual grouping, icon appearance, color, or canvas content;
- the accessibility tree omits the relevant content or lacks the attributes needed to establish the requested fact;
- multiple candidates remain ambiguous after retrieval;
- a visual action must be grounded or its result verified.

Do not repeatedly search an incomplete tree. After a small bounded number of unsuccessful searches, request visual observation or ask the user if the task remains ambiguous.

## Finder and file-management requirements

The native accessibility observer must expose file-list content, not only toolbar controls. Preserve rows/cells and useful descendants (filename, date, kind, size) with bounds and semantic parent context. Keep the collection bounded and prioritize visible file-list content over decorative controls.

"Newest" must be grounded in an explicit date/time attribute or a verified Finder sort order. The agent must not assume that the first two rows are newest merely because they are at the top. If the tree does not expose sufficient ordering evidence, request a screenshot and inspect the visible column/sort state.

Selection and deletion remain separate from retrieval. Moving files to Trash must use a dedicated, policy-gated operation with mandatory confirmation and post-action verification. Permanent deletion remains blocked by default.

## Configuration

- Existing embedding endpoint/model configuration should be reused initially (`EMBED_MODEL`, with existing endpoint discovery/fallback behavior).
- `SEARCH_VERIFIER_MODEL` is optional; when unset, skip verification.
- A future `SEARCH_MODEL` may be added as an optional query-expansion fallback only if benchmarks show embedding retrieval misses semantic targets. It must not replace the primary embedding path.

## Latency and evaluation

Avoid embedding the same snapshot elements once per query. Cache element embeddings by snapshot identity/content hash, and batch all query embeddings. Run independent query searches concurrently.

Benchmark:
- retrieval recall@K against manually labelled target elements;
- precision@K and verifier precision;
- time to first usable candidate;
- screenshot-request rate and unnecessary screenshot rate;
- stale-target rejection rate;
- end-to-end task success, separately for AX-rich apps, browser apps, and canvas/icon-heavy apps.

A verifier should be enabled only if its accuracy improvement justifies its extra inference latency.

## Implemented runtime slice

The first runtime slice now includes the following:
- Planner DSL directives: `search <top_k> <query>` and `verify_search <question>`.
- Up to four search requests per planning turn, with each top-K clamped to 1–20.
- One batched query-embedding call per search turn, and cached accessibility-element vectors keyed by app/process, element ID, and semantic descriptor.
- Search results grouped by query, deduplicated by element ID, and capped at 28 unique candidates / 7,200 characters per planner turn.
- Compact historical search hints capped at 1,800 characters inside a task loop. Historical IDs are hints only; the planner is instructed not to act on them unless they reappear in a fresh result and current snapshot.
- At most two search rounds on an unchanged task before the runner forces visual observation.
- Optional verifier through `SEARCH_VERIFIER_MODEL`, with `SEARCH_VERIFIER_URL` falling back to `PLANNER_URL` and `OMLX_URL`. It reranks only supplied candidate IDs; it is skipped when unset.
- Accessibility capture now includes described AX rows/cells/columns/headers and list-contained static text, with a larger but bounded observer collection budget.

The current observer emits at most 240 collected elements and the embedding index currently processes at most 2,000 elements. Search results disclose when this indexing cap truncates a larger snapshot. The current observer budget is normally the tighter bound.

Search scoring is performed locally after one query batch, rather than spawning one model request per query. This is deliberate: it avoids queuing many simultaneous embedding requests against a single local model. The verifier is one reranking pass over the combined candidate set, not a second autonomous agent.

## Context-window policy

Keep the full tree and raw search hits out of the planner prompt. The embedding cache remains in the semantic router for its lifetime. For each search round, only the bounded candidate summary is placed in the next planner turn; a much smaller rolling summary survives later replans. When a new search is requested, the previous verbose result is replaced rather than appended indefinitely.

The character limits are practical caps, not an exact tokenizer budget. They should be calibrated against the configured planner model's context limit and measured prompt-token counts. The runner must retain a safety margin for the current screen state, session instructions, and screenshots/OCR.

## Verification status and remaining work

This branch has not yet been compiled or executed against a live macOS Accessibility tree. The Finder row capture change increases the chance that file rows are searchable, but Finder's exact row/date/sort attributes still need an on-device capture test. The end-to-end test must confirm that:
1. visible file rows/cells appear in the snapshot with useful names and metadata;
2. the requested ID is still present after a forced refresh before any action;
3. row selection is only attempted through an exposed AX action, otherwise the agent switches to visual grounding;
4. "newest" is never inferred without a date attribute or verified sort state;
5. retrieval precision, latency, and screenshot fallback rates improve over the current actionable-only prompt.

The context caps and cache sizes are initial defaults, not benchmark-derived optimums.
