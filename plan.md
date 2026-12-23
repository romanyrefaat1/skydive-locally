# Skydive: Verification, Waiting, and Observation Architecture

**Target branch:** `back-to-working`  
**Baseline commit inspected:** `c629d239f689fc6e500bd3f2713e8814c386a6b2`  
**Status:** Phases 0 and 1 complete; Phase 2 (fast-path verifiability resolver) is next  
**Working rule:** Complete one phase at a time, test it, review the diff, and commit before moving on.

---


## 1. Objective

Make Skydive reliably understand and manage the state it is acting on. The goal is not to make the planner repeat instructions more carefully. The goal is to make the runtime expose accurate evidence, enforce valid command structures, track action outcomes, and return the planner to the screen only at meaningful decision boundaries.

The architecture must remain generic. It must not contain special cases for chess, Excalidraw, Facebook, or any other particular website or application.

The system should divide responsibilities clearly:

- **Planner:** decides what the user wants, what actions to take, and when to reconsider the broader task. It does not choose or invoke action-verification mechanisms.
- **Command grammar and parser:** constrain action, wait, and observation commands. There is no agent-facing action named `verify`.
- **Executor:** validates targets, dispatches native actions, and invokes automatic action-level verification when a meaningful contract is available.
- **Action verifiability resolver:** examines each proposed action in its current UI context and determines which evidence, if any, can establish its effect.
- **Verification subsystem:** evaluates the resolver's contracts and records evidence. It is deterministic-first and does not require a model call for ordinary action checks.
- **Observation manager:** obtains and reuses fresh evidence at the smallest useful scope.
- **Task checkpoint verifier:** preserves the existing periodic checkpoint mechanism (for example, stopping the agent after six actions and asking it to assess whether the intended progress or goal has been achieved).
- **Optional verifier model:** may interpret ambiguous evidence at a task checkpoint when needed. It does not classify every action, execute UI actions, or turn an unobservable effect into a confirmed one.
- **Orchestrator:** enforces action boundaries, checkpoints, waits, interruptions, persistence, retries, and task continuation consistently.

Action-level verification and task-level checkpoint verification are separate:

- **Action-level verification** asks whether a specific, observable postcondition of one action occurred.
- **Task-level checkpoint verification** asks whether the broader intended progress or goal has been achieved across multiple actions.

A successful native dispatch is not proof that the intended UI effect occurred. Conversely, missing AX or pixel evidence is not proof that dispatch failed.


## 2. Automatic, context-sensitive action verification

There is no planner-facing `verify` command. Action verification is an internal executor capability: the runtime decides what can be checked, performs any justified check automatically, and records the result.

The central rule is:

> Verifiability belongs to an action in its current UI context, not to an action type in isolation.

A click is not automatically verifiable. Clicking an accessible checkbox may expose a deterministic checked-state transition; clicking an arbitrary point on an opaque canvas may expose no reliable semantic result. A drag can be verifiable when the dragged object exposes an identity and geometry, but not when the object exists only inside a custom-rendered canvas.

The resolver must be conservative. Incorrectly classifying an action as verifiable can make the system confidently trust a false result. Classifying an action as unavailable only leaves that individual effect unknown; the existing task checkpoint can still assess broader progress.

### 2.1 Resolver inputs

Before dispatch, the resolver receives:

- The proposed action and its arguments.
- The target AX ID, if one was supplied.
- The current observation and its freshness/generation metadata.
- The owning app/window identity and coordinate-frame metadata.
- The target's AX role, parent/child relationships, exposed value/state, frame, enabled state, and supported actions where available.
- A hit-test result when the action is coordinate-based.
- The action's explicit semantic payload when one exists, such as text to enter or a requested value to set.

For coordinate-based actions, attempt an accessibility hit test and resolve the deepest relevant element plus its actionable ancestor. If the coordinates land on a canvas or other opaque surface with no accessible representation of the manipulated object, do not invent an object identity.

The resolver must not use application names, website names, hardcoded screen coordinates, or special natural-language phrases. It should not call an LLM to decide whether an action is verifiable.

### 2.2 Verifiability classes

The resolver returns one of three availability classes:

1. **Semantic** — a deterministic property or relationship can establish the specific expected postcondition. Examples: a checkbox becomes checked, a text field contains the requested text, or an accessible object's frame moves to the requested destination.
2. **Effect-only** — the runtime can detect a relevant scoped change, but that evidence cannot establish the intended semantic result. A localized screenshot diff may prove that pixels changed; it does not by itself prove that the correct canvas object moved.
3. **Unavailable** — there is no reliable, sufficiently scoped observation contract for the individual action. Do not capture screenshots or poll merely to manufacture a result.

A candidate visual contract is useful only when the runtime can identify a relevant region and the result will add evidence. A generic full-screen pixel change is not a semantic postcondition and must never be reported as one.

### 2.3 Internal verification contract

When a meaningful check exists, the resolver creates an internal contract. The contract is not generated by the planner and is not a command the planner can invoke.

A contract should contain, as appropriate:

- Action ID and action type.
- Stable target identity and owning window identity.
- Verification method: AX property/state, AX geometry/relationship, native state, or scoped visual change.
- The exact property or region to inspect.
- Baseline value or evidence reference.
- Expected postcondition, including tolerance where geometry is involved.
- Observation scope and coordinate-frame generation.
- A bounded evaluation/settling policy.
- Evidence references and the reason this method is considered adequate.

The contract must describe what the runtime can actually establish. For example, if a generic button exposes no post-action state or identifiable destination, the runtime must not invent an expected outcome merely because the AX role is `button`.

### 2.4 Action outcome states

Keep native dispatch state separate from verification state.

Suggested internal types (adapt them to existing repository conventions):

```rust
enum DispatchStatus {
    Accepted,
    Rejected,
    Failed,
    Unknown,
}

enum VerificationAvailability {
    Semantic,
    EffectOnly,
    Unavailable,
}

enum ActionVerificationStatus {
    Confirmed,
    EffectObserved,
    NotObserved,
    Unavailable,
    Indeterminate,
}
```

Meanings:

- **Confirmed:** the contract's specific expected postcondition was observed.
- **EffectObserved:** relevant evidence changed, but it does not establish the intended semantic result.
- **NotObserved:** a valid contract was evaluated, but its expected postcondition was not detected within the bounded check. This is not proof that dispatch failed.
- **Unavailable:** no meaningful action-level contract could be produced.
- **Indeterminate:** a contract existed, but evidence capture failed, became stale, or conflicted.

Do not collapse these into a boolean success/failure value. Do not automatically retry an action because it is `NotObserved`, `Unavailable`, or `Indeterminate`.

### 2.5 Generic action-to-contract rules

Use generic target capabilities and action semantics, not application-specific branches.

| Action and current target | Candidate contract | Important limitation |
|---|---|---|
| Click an accessible checkbox | Compare its checked state before and after | Confirm only the expected state transition |
| Click an accessible radio button | Compare selected state | A click on an already-selected radio may have no state transition |
| Click a link | Compare exposed URL/document/window identity when available | A generic tree change alone may only be effect evidence |
| Click a generic button | Inspect exposed state or a uniquely identifiable result if one exists | Do not assume every button has a predictable semantic postcondition |
| Type into an accessible text field | Compare the exposed value with the requested text | Handle secure fields without retaining/logging secret contents |
| Drag an accessible movable element | Compare the same element's frame/position with the intended destination | Require stable identity and a meaningful geometry property |
| Drag an accessible window | Compare the same window's frame | Do not infer success from unrelated screen movement |
| Drag on an opaque canvas | Usually no semantic AX contract; a scoped visual change may be effect-only | A pixel change does not prove the correct object moved |
| Scroll an exposed scroll container | Compare scroll offset or visible-child range | Use the relevant container, not a full-screen diff |
| Keyboard action | Inspect a known affected state/property where exposed | Generic keypresses may have no inferable postcondition |

These are candidate rules, not unconditional classifications. The same action can receive different classifications depending on its target and current observation.

### 2.6 Execution and cost policy

For each action:

1. Resolve the target and inspect its current capabilities.
2. Generate zero or more truthful contracts.
3. Reuse fresh AX/native/screenshot evidence already available as the baseline.
4. Capture a new baseline only when a selected contract requires one and no adequate fresh evidence exists.
5. Dispatch the action.
6. Evaluate the contract using the cheapest adequate observation.
7. Record dispatch and verification outcomes independently.
8. Return the outcome in ordinary execution feedback.

Do not make action verification mean unconditional screenshot capture. Prefer direct AX/native property reads for semantic contracts. Use a scoped screenshot only when an effect-only visual contract is useful and the region is grounded. Do not make a VLM call for ordinary action checks.

Do not repeatedly poll without evidence of an in-flight transition or an explicit wait request. Use only bounded settling when there is a concrete reason to expect a delayed state update. Reuse fresh observations instead of recapturing them.

If no reliable contract exists, record `Unavailable` and continue according to the normal execution/checkpoint policy. Do not turn lack of observability into failure, and never blindly replay a potentially non-idempotent action.

### 2.7 Zero-redundancy call budget

To prevent verification from introducing latency creep on normal tasks, every action category must obey this hard call budget:

| Action category | AX reads | Screenshot captures | VLM turns | Verification outcome |
|---|---|---|---|---|
| Non-UI (`reply`, `ask`, `remember`) | 0 | 0 | 0 | `NotApplicable` |
| AX-verifiable (`type` on AX input, `open`/`open_url`, `open_folder`, movable AX element) | Reuse post-action snapshot (0 extra if fresh) | **0** | 0 | `Confirmed` / `NotObserved` |
| Intermediate script step (e.g. tool select before `drag`, `click` before `type`) | 0 extra polling | **0** (defer to script boundary/checkpoint) | 0 | `Unavailable` / `EffectObserved` |
| Opaque canvas / unidentifiable coordinate click or drag | 0 extra polling | **0 new captures** (only diff if a `screenshot mark` baseline already exists) | 0 | `EffectObserved` / `Unavailable` |
| Explicit `screenshot region ...` / `check visual ...` | Existing only | 1 scoped crop (already requested) | 1 (existing checkpoint) | Ground truth for the preceding batch |

Do **not** add an AX poll, screenshot capture, or VLM turn that isn't required by an explicit, grounded contract.


## 3. Action ledger and outcome feedback

The executor must track every dispatched action, whether or not the resolver found a verification contract. This is runtime instrumentation, not a planner command.

For every action, record at least:

- Action ID and type.
- Target identity and coordinate frame, if applicable.
- Relevant before-observation reference.
- Native dispatch acknowledgement/error.
- Verification availability class and selected contract, if any.
- Post-dispatch AX/native/visual evidence actually collected.
- Action verification status and evidence references.
- Whether the specific intended postcondition was confirmed, only an effect was observed, not observed, unavailable, or indeterminate.

Keep these concepts distinct:

- `dispatched`: the native bridge accepted/executed the input operation.
- `effect_observed`: evidence indicates a relevant UI change.
- `intended_effect_confirmed`: the evidence supports the specific expected postcondition.

A dispatched action with no detectable change must not automatically become a definitive task failure. An unavailable contract must not be treated as a failed action. Never blindly repeat a potentially non-idempotent action.

Expose compact, structured outcomes to the planner in normal execution feedback. The planner should not have to issue a separate command to retrieve them. The existing task checkpoint may use the accumulated action ledger and current observation to assess broader progress.

Keep the rich internal enums (`ActionOutcome`, `VerificationContract`, `DispatchStatus`, `ActionVerificationStatus`) inside the ledger, traces, and tests. Translate them into terse, action-oriented facts for the model (for example, `typed "API" (confirmed)` or `dragged 150,300->300,400 (no AX change)`) — never leak raw enum jargon such as `ActionVerificationStatus::Unavailable` into prompts, which causes local quantized models to hesitate or waste extra VLM turns re-checking completed work.


## 4. Unified wait model; remove `watch`

The current `watch` path is a separate long-lived orchestration path. It waits for screen changes and user updates, but its natural-language condition is not itself evaluated by the native wait mechanism. The current script `wait`, `wait diff`, and `watch` have different continuation semantics.

Replace `watch` with a unified `wait` family. The exact grammar and timeout defaults must be finalized in Phase 1, but the intended forms are:

```text
wait 2
wait full_screen
wait focused_app
wait region X1 Y1 X2 Y2 TIMEOUT_SECONDS
wait region_text X1 Y1 X2 Y2 TIMEOUT_SECONDS
```

`wait region` is the clearer name for the current pixel-diff wait. Keep `wait diff` only as a migration alias for a transition period, then remove it after compatibility tests and prompt/tool migrations pass.

### 4.1 Semantics

- `wait N`: sleep for the requested duration, then return through the normal observation/planning boundary.
- `wait full_screen`: wait for a relevant display change, then refresh the requested observation. Preserve interruption, user-update, and persistent-session behavior currently supported by `watch`.
- `wait focused_app`: wait for a relevant change in the active application, then refresh the focused-app observation.
- `wait region ...`: compare pixels in the specified normalized region, wake on change or timeout, then return the resulting observation (automatically attaching any zero-extra-capture OCR text delta).
- `wait region_text ...`: agent-callable OCR text diff wait on a specified normalized region. Compares normalized `ocr_elements` text returned by scoped crop captures and wakes only when visible text inside the region is added, removed, or changed — ignoring pure pixel flicker, animations, cursors, or hover highlights.

Every wait is a **planning boundary**: stop the current script, carry the wait result and fresh observation context into the orchestrator, and then return to the planner. Do not let the model continue executing later script lines against state that changed while it was waiting.

A wait does not invoke an agent-facing verification command and does not repeat every previous action check. Action-level contracts are evaluated by the executor when their actions run. At a wait boundary, refresh the requested observation and run a task checkpoint only when the existing checkpoint policy says one is due or the orchestration policy explicitly requires it.

A wait timeout is a structured result; report it explicitly and let the planner decide what to do. Do not treat timeout as proof that nothing happened.

### 4.2 Pixel change is only a wake-up signal

A pixel difference does not prove that a transition is complete. It may be caused by an animation, a selection highlight, a cursor, a loading indicator, or an intermediate frame.

For event-driven and region waits:

1. Capture a baseline for the requested scope.
2. Wait for a change or timeout.
3. Apply a bounded stability/debounce check (consecutive sufficiently similar frames or a well-defined settle signal).
4. Capture the stable current observation.
5. Return the wait result and observation to the planner; run a task-level checkpoint only if due.

Stability thresholds and sample counts must be measured and configurable. Avoid expensive repeated full-resolution captures when a small region or native screen-change generation is enough.

Because scoped crop captures (`capture_ocr_scoped_timeout(..., Some(rect), ...)`) already return `ocr_elements` alongside `image_base64`, region waits can compute a **zero-extra-capture OCR diff** (`added` / `removed` normalized text tokens) between baseline and settled frames. Expose this both automatically inside `wait region` (supplementary feedback) and as an explicit agent-callable `wait region_text X1 Y1 X2 Y2 [TIMEOUT]` action when the agent specifically wants to wake on a text transition instead of any pixel movement.

Typical use cases for `wait region_text`:
- **Loading and completion states:** waiting for a status label or button inside a crop to transition (e.g., `"Loading..."` / `"Saving..."` → `"Ready"` / `"Saved"` / `"Complete"`).
- **Turn-taking and state banners:** watching a compact status indicator where text switches to signal a state/turn change (e.g., `"Waiting..."` → `"Your turn"`), avoiding false wake-ups from animations or unrelated visual changes elsewhere on screen.
- **Live counters, builds, and badges:** waking only when a visible number, toast, log line, or notification label changes text.

## 5. Explicit screenshot scopes; no bare `screenshot`

A bare `screenshot` is ambiguous and currently defaults to a focused-application capture. It also appears repeatedly in model output despite instructions to prefer cropped observations.

Remove the no-argument form from the command grammar and parser. Require an explicit scope:

```text
screenshot full_screen
screenshot focused_app
screenshot region X1 Y1 X2 Y2 [PADDING]
screenshot element AX_ID [PADDING]
screenshot diff
screenshot mark
```

The exact argument set should reuse existing capture capabilities where possible. If `mark` and `diff` are retained, define them clearly as baseline/compare operations, not scopes. Do not overload a command form in a way that makes its meaning unclear.

The observation manager should maintain a reusable `ObservationScope` containing:

- Scope kind (display, focused app, region, or element).
- Owning window/process identity where relevant.
- Normalized region and coordinate-frame metadata.
- Crop-to-window transform.
- Observation timestamp/generation.
- Evidence references and freshness.

A known region should be reused only while its window identity and geometry remain valid. If the window moves/resizes or the scope becomes stale, refresh/recompute it. Never silently reuse stale crop coordinates.

The planner should request the smallest scope that can establish the relevant premise or outcome. For a board/canvas-like UI, the initial observation can establish a region and later observations can reuse it without application-specific rules.


## 6. XGrammar and command contracts

The existing `build_action_grammar()` dynamically constrains observed AX IDs and target numbers. Keep that foundation, but make the grammar a genuine enforcement layer rather than just a loose syntax hint.

### 6.1 One command definition source

Create a typed command/action specification as the source of truth for:

- Command name and argument types.
- Valid enum values and dynamic target constraints.
- Parser validation.
- XGrammar generation.
- Hosted function-tool schemas.
- Model-facing compact command reference.
- Help/examples and regression tests where practical.

Avoid independently maintaining subtly different copies in the parser, prompt, EBNF, and hosted tools.

### 6.2 Grammar should enforce

- There is no planner-facing `verify` statement; it must not be emitted or accepted as an executable command.
- `watch` is no longer emitted or accepted after migration.
- Every `wait` variant has valid arguments and well-defined scope.
- A screenshot scope is mandatory; bare `screenshot` is invalid.
- Coordinates are syntactically restricted to the supported normalized range 0–1000 (the current `coordinate` rule allows values up to 9999 and needs correction).
- AX IDs and target numbers are from the current observation only.
- Invalid argument combinations are rejected before execution.
- Wait and checkpoint boundaries stop streaming before later actions can run.

### 6.3 Verification is a runtime policy, not a grammar command

The grammar must not ask the planner to choose an action verification method or emit verification arguments. The action verifiability resolver uses the current action, target, and observations to generate internal contracts.

The runtime decides whether the available evidence supports a semantic check, an effect-only check, or no action-level check. The planner receives the outcome through normal execution feedback.

XGrammar can constrain command shape and dynamic target IDs. It cannot determine whether a visual premise is true, whether coordinates represent the intended object, or whether an application has completed a semantic transition. Those require runtime evidence and, for broader task progress, the existing task checkpoint mechanism.

Do not create a giant app-specific grammar. Use typed action metadata, observed target constraints, and a small number of generic state/effect classes.


## 7. Remove prompt contradictions and teach capabilities, not magic words

The current local prompt includes contradictory or unsupported directions, including:

- It says there is no `done` command even though the parser implements `done`.
- It tells the model to use `verify` even though verification is now automatic runtime behavior and must not be an agent command.
- It gives examples of bare `screenshot` while elsewhere requiring a scoped screenshot.
- It tells the model to use `watch` for games/ongoing tasks even when the user explicitly asks for pixel-diff waiting.
- It describes `wait`, `watch`, and screenshot checkpoint behavior inconsistently.
- Some instructions use `check visual` / `check ax` as verification while the intended architecture has automatic action contracts and separate task checkpoints.

After the runtime contract is implemented, regenerate the prompt from the canonical command specification. Keep it short and hierarchical:

1. What the agent can observe.
2. Available command signatures and their precise semantics.
3. How action outcomes are reported automatically.
4. How the existing periodic task checkpoint works and what it asks the agent to assess.
5. How waits behave and what observations are returned afterward.
6. Screenshot scope rules.
7. Safety and confirmation rules.

Teach the planner that action-level evidence is collected automatically when reliable contracts exist. The planner must not emit `verify`, choose AX versus screenshot verification arguments, or assume that an unavailable action contract means the action failed. It should use the reported evidence and the normal checkpoint feedback to decide what to do next.

Use examples that illustrate general behavior. Do not accumulate another long list of application-specific or repetitive prohibitions. Remove `check visual` and `check ax` if the unified design makes them redundant; otherwise define their distinct observation role and avoid overlapping action-verification semantics.


## 8. Unify orchestration and streaming behavior

The current repository has two UI-TARS execution paths:

- `run_task_loop()` in `core/src/loop_runner.rs`.
- `run_ui_tars_task()` in `core/src/ui_tars.rs`.

They currently handle waits, failures, checkpoints, and continuation differently. The new automatic action-verification and wait semantics must not be implemented twice.

Introduce shared services/state for:

- Action ledger and dispatch/effect evidence.
- Action verifiability resolver and internal verification contracts.
- Bounded contract evaluation.
- Observation scope and fresh evidence references.
- Task-level checkpoint evaluation using the existing checkpoint cadence.
- Wait scheduling/results.

Either route both execution paths through the same shared coordinator or consolidate them where appropriate after understanding their differences. Do not force a risky wholesale rewrite before tests demonstrate equivalent behavior.

Streaming is a critical correctness boundary:

- Action contracts are resolved and evaluated inside the execution path; they are not emitted as planner commands or streaming boundaries.
- When the model emits a `wait` command, stop consuming/executing later script lines.
- When the existing action-count/task checkpoint becomes due, stop the stream, gather the checkpoint observation and action ledger, and run the existing task-level completion/progress assessment.
- Preserve unexecuted lines only if the continuation model can safely re-evaluate them; never blindly replay them after a state change.
- Return structured action outcomes, wait results, and checkpoint findings to the planner.
- Let the planner decide the next actions using current evidence.

The existing stream executor currently stops early for some checkpoints but not consistently for all wait forms. Add regression tests for every wait command, checkpoint boundary, and both text/hosted-tool modes.

Preserve interruption, persistent activity/session resumption, user updates, and timeout semantics currently handled by the watch path.


## 9. Replace the 300 ms binary action check with contract-based evaluation

Replace the current binary pointer-action postcondition check that waits only 300 ms for a screen-change generation and otherwise relies on an AX diff.

The new behavior should:

- Record native dispatch success/error separately.
- Run the action verifiability resolver against the current target and observation before dispatch.
- Select a semantic, effect-only, or unavailable result based on actual target capabilities and action context.
- Reuse fresh pre-action evidence; do not capture a new screenshot unless a selected contract needs one.
- Evaluate a semantic contract against the specific expected property, not against a generic screen change.
- Treat a scoped pixel difference as `EffectObserved` at most unless an independent check establishes the intended semantic outcome.
- Allow bounded settling only when there is evidence of an in-flight transition or a concrete expected delayed update.
- Recognize that canvas/custom-rendered interfaces may not expose useful AX changes.
- Mark a missing or ambiguous result as `NotObserved`, `Unavailable`, or `Indeterminate`, as appropriate; none of these alone proves dispatch failure.
- Never claim an intended semantic result based only on a generic screen change.
- Never automatically retry a potentially non-idempotent action because its result was not observed.

The action ledger supplies these results to normal planner feedback and to the existing task checkpoint. The checkpoint can assess a broader canvas or task result even when individual primitive actions were not semantically verifiable.

Do not increase the old 300 ms timeout and retain the same binary success/failure assumption. The important change is the contract and evidence model, not a larger polling window.


## 10. Implementation phases

Each phase must end with tests passing, a reviewed `git diff`, and a dedicated commit. Do not combine all phases into one large patch.

### Phase 0 — Establish a clean baseline and regression fixtures

**Files likely involved:** `core/src/executor.rs`, `core/src/script.rs`, `core/src/ui_tars.rs`, `core/src/loop_runner.rs`, `core/tests/*`.

**Status:** Complete. The focused `phase0_regression_fixtures` integration test passed 7/7 on the user's Mac. The full unit suite retained the same eight pre-existing failures recorded in `core/tests/phase0_baseline.md`; the build succeeded. These fixtures characterize current behavior and are not evidence that the runtime problems have already been fixed.

Completed work includes:

- Confirmed the `back-to-working` branch and recorded the baseline test/build status.
- Added focused regression fixtures for delayed pointer updates, canvas-like changes without AX diffs, no-op input, action continuation after failure, intermediate-frame wait behavior, wait/watch continuation, and local/hosted grammar parity.
- Documented baseline failures separately from newly introduced regressions.

**Exit criteria:** Baseline behavior and known pre-existing failures are recorded; targeted characterization fixtures pass.

### Phase 1 — Define canonical action, verification, and state contracts

**Files changed:** `core/src/action_verification.rs`, `core/src/command_spec.rs`, `core/src/lib.rs`, `core/src/script.rs`, `core/src/ui_tars.rs`, `core/tests/phase1_contracts.rs`.

**Status:** Complete. All 9/9 `phase1_contracts` tests pass (after rejecting bare `screenshot element` / `screenshot region` missing arguments), and `--lib` remains at the exact **76 passed / 8 failed** baseline with zero new regressions. `core/src/executor.rs`, `core/src/loop_runner.rs` (`MAX_CHECKPOINT_ACTIONS`), `core/src/schema.rs` (legacy `ActionResult`), and the native Swift bridge remain untouched.

Completed work includes:

- Added `VerificationAvailability`, `VerificationMethod`, `ActionVerificationStatus`, `DispatchStatus`, `CoordinateFrame`, `WindowIdentity`, `AccessibilityCapabilities` (strictly mirroring `UiElement`'s exposed fields), `TargetIdentity`, `ObservationReference`, `ExpectedPostcondition`, `VerificationContract` (capping `ScreenshotRegionDiff` at `EffectObserved`), `VerificationRuleInput`, `ActionOutcome`, `VerificationBoundaryPolicy`, and typed `WaitSpec` / `WaitOutcome` (`0.1–2.0s` fixed, `30s` default / `1–120s` region).
- Added `CANONICAL_COMMANDS` in `core/src/command_spec.rs` as the single source of truth for allowlist validation, syntax reference, XGrammar (`0..=1000` coordinate rule), and hosted tool parity (including `wait_diff`, with no `verify` command).
- Rejected bare `screenshot` (plus missing-arg `screenshot element` / `screenshot region`) in parser, `is_special_screenshot_command`, grammar, and hosted tools while retaining legacy aliases during migration.
- Replaced the prompt instruction telling the model to emit `verify` with a note that action outcomes are collected automatically, and updated example 5 from bare `screenshot` to `screenshot focused_app`.

**Exit criteria:** Met. Every action outcome and verification status has one documented meaning; internal contracts are separate from planner commands; invalid command structures are rejected; local XGrammar and hosted tools expose equivalent capabilities.

### Phase 2 — Implement the fast-path action verifiability resolver (Rust only, 0 new captures)

**Files likely involved:** `core/src/action_verification.rs` (pure resolver + evaluator), `core/src/script.rs`, `core/src/executor.rs`, and tests.

**Hard latency guardrail:** Phase 2 adds **zero** new `capture_ocr` IPC calls and **zero** extra `GetSnapshot` polls. It reuses only the snapshot already captured around execution and any existing `screenshot mark` baseline. It replaces `soft_unverified_press` and `soft_unverified_type` string-matching workarounds in `script.rs` with structured `ActionOutcome` handling, and translates outcomes into terse, model-friendly feedback (never leaking enum names).

Tasks:

- Resolve AX targets and actionable ancestors from current observations.
- Implement coordinate hit testing against the current accessibility tree where possible.
- Inspect generic target capabilities: role, state/value, enabled/actions, parent/child identity, geometry, window/process ownership, and freshness.
- Generate semantic contracts only when the expected postcondition is mechanically meaningful.
- Generate effect-only visual contracts only when the relevant region is grounded and the resulting evidence is useful; otherwise return unavailable.
- Implement generic action rules for click, type, drag, scroll, and keyboard actions without app-specific branches.
- Reuse fresh pre-action evidence; capture a baseline only when required by a selected contract.
- Evaluate contracts after dispatch using the cheapest adequate observation and bounded settling.
- Keep `Confirmed`, `EffectObserved`, `NotObserved`, `Unavailable`, and `Indeterminate` distinct.
- Ensure no contract failure or missing evidence automatically triggers a duplicate action.
- Add tests proving that identical action types can receive different classifications for different targets/contexts.

**Exit criteria:** Tests prove the resolver is context-sensitive, never invents target identity or semantic postconditions, never treats generic pixel changes as semantic confirmation, records unavailable/indeterminate outcomes without retrying actions, and asserts `capture_ocr` / `GetSnapshot` call counts do not increase on AX-only or multi-step canvas scripts.

### Phase 3 — Replace `watch` with unified wait boundaries

**Files likely involved:** `script.rs`, `loop_runner.rs`, `ui_tars.rs`, bridge wait APIs, tests.

Tasks:

- Implement `wait N`, `wait full_screen`, `wait focused_app`, and `wait region ... timeout`.
- Route every wait through one wait coordinator and one observation return path.
- Reuse existing screen-change primitives where suitable.
- Add bounded stable-frame/debounce logic after event/pixel changes inside the *requested crop region only* (no repeated full-screen captures); keep fixed `wait` free of AX/screenshot calls.
- Add a pure, zero-extra-capture `region_ocr_diff(before, after)` helper in `wait_coordinator.rs` that compares `ocr_elements` already returned by `capture_ocr_scoped_timeout`, surfaces terse added/removed text tokens in `WaitExecutionResult` feedback, and backs an agent-callable `wait region_text X1 Y1 X2 Y2 [TIMEOUT]` action (parser, XGrammar, hosted tool) that wakes only on text changes rather than pixel flicker/animations.
- Preserve user interruption, user updates, session resumption, and bounded/infinite wait policy.
- Make timeout a structured result returned to the planner.
- Do not rerun all previous action contracts at a wait boundary; only perform due/pending bounded work and refresh the requested observation.
- Migrate and then remove `watch`; remove `wait diff` alias after compatibility tests pass.

**Exit criteria:** Every wait variant stops script execution, returns the correct fresh observation and wait result, and resumes the planner exactly once. No action after a wait runs prematurely.

### Phase 4 — Minimal native Swift AX sensor enrichment (highest accuracy ROI)

**Files likely involved:** `MacAgentNative` `AccessibilityObserver.swift`, `core/src/schema.rs` (`UiElement`), `core/src/action_verification.rs` (`AccessibilityCapabilities`).

Tasks:

- Extend `AccessibilityObserver.swift` and `UiElement` with only the smallest high-leverage optional fields: `is_checked: Option<bool>` and `is_selected: Option<bool>` (plus `ax_window_id` only if multi-window identity proves necessary).
- Feed those fields straight into `AccessibilityCapabilities` and Phase 2's existing resolver — no new Rust architecture or extra screenshot captures required.
- Avoid a broad Swift bridge rewrite.

**Exit criteria:** Checkboxes, toggles, radio buttons, and active tabs upgrade from `Unavailable` / `EffectObserved` to zero-screenshot semantic `Confirmed`.

### Phase 5 — Make observation scopes explicit and reusable

**Files likely involved:** `loop_runner.rs`, `ui_tars.rs`, screenshot capture helpers, bridge/snapshot types.

Tasks:

- Remove bare `screenshot` from grammar/parser after migration.
- Implement explicit full-screen, focused-app, region, element, diff, and baseline forms as agreed.
- Add persistent observation scope and crop coordinate transforms.
- Invalidate/recompute scopes when window identity or geometry changes.
- Ensure a wait returns a fresh image/snapshot at the requested scope without requiring a redundant screenshot command.
- Allow internal action contracts to reuse an existing fresh scoped observation when its identity and generation still match.
- Prefer the smallest relevant crop when the scope is known and valid.

**Exit criteria:** The model cannot request an implicit screenshot scope; repeated scoped observations do not accidentally fall back to full-app captures; coordinate mapping survives crop/re-observation tests; automatic action checks do not cause unnecessary full-screen captures.

### Phase 6 — Integrate automatic action verification with checkpoints and execution

**Files likely involved:** both execution paths, executor, action ledger, checkpoint orchestration, UI-TARS grammar and hosted tools.

Tasks:

- Invoke the shared resolver/evaluator inside the executor for every action.
- Ensure both text and hosted-tool actions use the same action metadata and contract evaluation.
- Return compact structured action outcomes through normal execution feedback.
- Preserve the existing periodic action-count checkpoint and make its job explicitly task-level: assess whether the intended progress/goal has been achieved, not retroactively claim every primitive action was verified.
- At a checkpoint, provide the current scoped observation, relevant action ledger entries, and unresolved/unavailable action outcomes.
- Use the verifier model only when deterministic checkpoint evidence is insufficient and a model interpretation is justified.
- Keep wait boundaries and task checkpoints distinct; a wait does not silently become an expensive VLM checkpoint unless policy says one is due.
- Ensure `done` after UI modifications is gated by the existing completion/evidence checks.
- Ensure unresolved or unavailable action outcomes return to normal planning, never to a blind retry loop.
- Remove any remaining agent-facing `verify` tool, parser form, grammar rule, and prompt examples.

**Exit criteria:** Tests prove action-level checks happen automatically when valid contracts exist, unavailable actions do not cause false failures, the existing checkpoint still assesses multi-step progress, and neither execution path duplicates completed actions.

### Phase 7 — Unify paths, remove contradictions, cut over legacy types, and tune performance

Tasks:

- Route both `run_task_loop()` and `run_ui_tars_task()` through shared action-verification, wait, observation, and checkpoint components or document and test any intentional difference.
- Remove old `check visual`/`check ax` forms if no longer needed; otherwise define their distinct observation role and avoid overlapping action-verification semantics.
- Generate prompt instructions from the canonical command/action contract.
- Remove stale `watch`, bare screenshot, temporary screenshot syntax aliases (`coordinates`, `dom item`), agent-facing `verify`, false `done` wording, and contradictory examples.
- Migrate remaining callers off legacy binary `ActionResult` booleans so only one outcome representation is maintained long-term.
- Clear or update the 8 baseline unit-test failures recorded in `core/tests/phase0_baseline.md` if still open.
- Ensure local XGrammar and hosted function tools stay in sync.
- Benchmark the existing VLM checkpoint path before testing a smaller dedicated verifier model.
- Tune capture resolution, crop sizing, stability thresholds, model calls, and concurrency using measured latency and accuracy.

**Exit criteria:** No known prompt/parser/grammar/tool contradiction; local and hosted paths behave equivalently; performance and accuracy metrics improve against the Phase 0 baseline.


## 11. Test matrix and acceptance metrics

Test generic interfaces and states, not application-specific code paths:

- Same click action against an accessible checkbox versus an opaque canvas coordinate, producing different resolver results.
- Accessible checkbox/radio state transition.
- Typing into an AX text field with a readable value, including secure-field handling.
- Generic button whose semantic outcome is not exposed.
- Accessible drag target with stable identity and exposed geometry.
- Canvas/custom-rendered drag where the manipulated object has no AX representation.
- Scroll container with exposed offset/visible children versus one without useful scroll state.
- Coordinate hit testing, actionable-ancestor resolution, and stale target IDs.
- A delayed visual update after a pointer action.
- A no-op input where dispatch succeeds but the expected postcondition is not observed.
- A relevant pixel change that must be recorded as effect-only rather than semantic confirmation.
- A control that toggles on each press, to prove missing evidence does not trigger a duplicate click.
- A moved/resized window invalidating a prior crop transform.
- An animation that changes pixels several times before settling.
- A wait whose region never changes and times out.
- A full-screen wait interrupted by a user update.
- A wait that resumes a persistent session.
- Existing six-action checkpoint evaluating several actions, including actions with unavailable individual contracts.
- A model emitting an action after a wait/checkpoint boundary in the same streamed response.
- A redundant screenshot command after a wait.
- Local XGrammar and hosted-tool equivalent outputs.
- Ambiguous checkpoint-model output.
- Capture failure and native daemon errors.

Track at least:

- False semantic-confirmation rate (especially false `Confirmed` results).
- Resolver false-positive and false-negative rates by verification availability class.
- Dispatch acknowledgement versus confirmed-effect rates.
- Duplicate action rate.
- Correct `Unavailable` and `Indeterminate` classification rate.
- Task checkpoint accuracy on multi-step goals.
- Unnecessary AX refreshes, screenshots, and verifier-model calls.
- Screenshot count and proportion of full-screen captures.
- Average action-to-contract-evaluation latency.
- Average checkpoint latency and wait-to-observation latency.
- Planner turns per completed task.
- End-to-end task completion rate.

The most important safety/accuracy metric is the rate of false semantic confirmations. A fast resolver that confidently misclassifies an opaque or ambiguous action makes the system worse.


## 12. Non-goals and design constraints

- Do not hardcode chess, drawing apps, websites, app names, or literal natural-language phrases to trigger behavior.
- Do not expose action-level verification as a planner command.
- Do not ask the verifier/checkpoint model to execute UI actions.
- Do not call an LLM merely to classify whether a primitive action is verifiable.
- Do not make every primitive action cause a separate expensive VLM call.
- Do not capture a screenshot after every action by default.
- Do not make every wait depend on a natural-language condition.
- Do not treat any pixel change as proof that an intended operation completed.
- Do not treat no immediate pixel/AX change as proof that an action was not dispatched or did not work.
- Do not treat unavailable evidence as an action failure.
- Do not silently retry uncertain non-idempotent actions.
- Do not collapse dispatch acknowledgement, observed effect, and confirmed intended effect into one boolean.
- Do not remove or weaken the existing multi-action task checkpoint; it complements, rather than duplicates, action-level verification.
- Do not add a second model to memory until benchmark results justify it.
- Do not replace the entire orchestration loop in one untested refactor.
- Do not use XGrammar as a substitute for runtime target resolution or semantic checks.


## 13. Immediate next steps

Phases 0 and 1 are complete and committed on `back-to-working`.

Start with **Phase 2 only**:

1. Implement the pure `resolve_contract(&VerificationRuleInput) -> Option<VerificationContract>` resolver and contract evaluator with **zero** new `capture_ocr` calls or extra `GetSnapshot` polls.
2. Replace `soft_unverified_press` / `soft_unverified_type` string-matching hacks with structured `ActionOutcome` handling while keeping model-facing feedback terse.
3. Add call-count regression tests verifying zero added captures on AX-only and multi-step canvas scripts.
4. Review the focused diff and commit it before starting Phase 3 (unified wait coordinator) or Phase 4 (minimal Swift `is_checked` / `is_selected` enrichment).

---

## Appendix A — Relevant baseline code inspected

The plan is grounded in the `back-to-working` baseline and these existing areas:

- `core/src/ui_tars.rs`
  - `SCRIPT_COMMANDS`, `LOCAL_SYSTEM_PROMPT`, `HOSTED_SYSTEM_PROMPT`
  - `build_action_grammar()`
  - `build_action_tools()` / `tool_calls_to_output()`
  - `run_ui_tars_task()`
- `core/src/script.rs`
  - `ScriptStmt`, `ScriptStopReason`, `parse_script_line()`
  - `wait diff` parsing and `run_script_with_mark()`
- `core/src/executor.rs`
  - `AgentExecutor::execute()`
  - `verify_postconditions()` and the current 300 ms pointer screen-change check
- `core/src/loop_runner.rs`
  - persistent `watch` handling
  - `pending_screenshot_request` / `force_visual_next_turn`
  - streaming execution/checkpoint handling
  - visual checkpoint feedback and action-failure replanning
- `core/src/llm.rs`
  - local XGrammar structured-output configuration and hosted tool-call mode

This appendix identifies inspection locations, not an exhaustive list of every file that future implementation may touch.
