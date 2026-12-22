# Skydive: Verification, Waiting, and Observation Architecture

**Target branch:** `back-to-working`  
**Baseline commit inspected:** `c629d239f689fc6e500bd3f2713e8814c386a6b2`  
**Status:** Design and implementation plan — not yet implemented  
**Working rule:** Complete one phase at a time, test it, review the diff, and commit before moving on.

---

## 1. Objective

Make Skydive reliably understand and manage the state it is acting on. The goal is not to make the planner repeat instructions more carefully. The goal is to make the runtime expose accurate evidence, enforce valid command structures, reconcile incorrect execution assumptions when it can do so safely, and send the planner back to the screen only when a meaningful decision is needed.

The architecture must remain generic. It must not contain special cases for chess, Excalidraw, Facebook, or any other particular website or application.

The system should divide responsibilities clearly:

- **Planner:** decides what the user wants, what assumptions the next step depends on, and what to do next.
- **Command grammar and parser:** constrain the commands and argument structures the planner can emit.
- **Executor:** dispatches native actions and records what actually happened at the execution layer.
- **Observation manager:** obtains the right fresh evidence, using the smallest useful scope.
- **`verify`:** checks whether the premises needed for the next planned operation are true, and deterministically reconciles them when safe.
- **Verifier model:** optionally interprets ambiguous visual or semantic evidence. It does not execute UI actions.
- **Orchestrator:** enforces boundaries, interruptions, persistence, retries, and task continuation consistently.

A successful dispatch is not proof that the intended UI effect occurred. Conversely, a missing immediate AX or pixel change is not proof that dispatch failed.

## 2. The exact meaning of `verify`

`verify` is a **premise-validation and state-reconciliation barrier**. It is not merely a command to ask whether the last action succeeded.

The planner emits:

```text
verify
```

It has no natural-language arguments. The runtime builds a verification request from the current task, the planner's recent plan/action context, the action ledger, the current observation, and the next-step context available at the verification boundary.

### 2.1 What is a premise?

A premise is a fact that must be true for the next operation to be safe and likely to work. Examples include:

- The intended application/window is active.
- The screenshot and coordinate frame being used are current.
- The crop-to-window coordinate transform is valid.
- A target still exists and its bounds are still valid.
- An AX target is enabled and supports the requested action.
- The expected control, tool, menu, or input is selected/focused.
- A dialog, menu, or transient state has reached the state the next action assumes.
- A previous state transition has actually completed before dependent actions proceed.
- The relevant region is visible and the observation contains enough evidence to ground the next action.

The verifier must distinguish observable facts from assumptions. It must not invent a premise simply to produce a confident result.

### 2.2 Three results

The internal verification result should be structured, not free-form:

1. **Satisfied** — every required premise is supported by current evidence.
2. **Reconciled** — one or more premises were initially false, the runtime performed safe deterministic corrections, and a fresh check confirms they are now true.
3. **Unresolved** — a premise is false, ambiguous, or cannot be corrected safely. Return evidence and the unresolved premise to the planner for replanning or a clarification if genuinely necessary.

A useful internal shape is:

```rust
enum PremiseStatus {
    Satisfied,
    Reconciled,
    Unresolved,
}

struct PremiseVerificationResult {
    status: PremiseStatus,
    checks: Vec<PremiseCheck>,
    repairs: Vec<ReconciliationRecord>,
    observation: ObservationReference,
}
```

The final types should be designed around existing repository types; this is illustrative, not an instruction to copy these definitions verbatim.

### 2.3 What may be corrected deterministically?

The runtime may correct operational state only when the intended correction is unambiguous and safe. Candidate examples:

- Refresh a stale AX snapshot.
- Re-capture a stale screenshot or crop.
- Recompute coordinate transformations from a fresh capture.
- Wait for a known transition to settle.
- Restore focus to the already-identified intended application/window when doing so is safe.
- Re-resolve a stale target from current accessibility data when identity is unambiguous.
- Focus a known editable element when the plan requires it and the target is unambiguous.
- Bring a known off-screen target into view only when the runtime can do so using its observed geometry and without changing the user's intended context.

The runtime must **not** guess semantic intent or perform arbitrary UI mutations to force a premise to become true. For example, it must not guess which chess piece the user intends to move, guess a drawing tool from an ambiguous toolbar, repeatedly click a control that might toggle state, or silently substitute a different target.

If the intended correction is not deterministic, return `Unresolved` and let the planner decide.

### 2.4 Role of a smaller verifier model

Use deterministic checks first. A verifier model is an optional second-stage evidence interpreter for premises that cannot be established from AX, native state, geometry, or pixel measurements alone.

Its input should be compact and structured:

- User task and relevant recent planner context.
- Premise/action context available at the `verify` boundary.
- Before/after or current scoped image evidence.
- Relevant AX state and target metadata.
- Deterministic checks already performed and their results.

Its output must use a strict schema and distinguish `satisfied`, `not_satisfied`, and `uncertain`, with evidence references. It must not issue mouse/keyboard commands or claim that a premise was repaired. Only the runtime performs deterministic reconciliation.

Do not load another model by default. First implement the verifier interface and benchmark the existing VLM. Then test whether a smaller dedicated model improves latency, memory use, and accuracy enough to justify model switching or concurrent residency.

## 3. Automatic action outcome tracking is separate from `verify`

The executor still needs to track every dispatched action. That is runtime instrumentation, not the meaning of the planner's `verify` command.

For every action, record at least:

- Action ID and type.
- Target and coordinate frame, if applicable.
- Relevant before-observation reference.
- Native dispatch acknowledgement/error.
- Post-dispatch AX/pixel/native evidence.
- Whether the intended effect is confirmed, not observed, or uncertain.

Do not equate these concepts:

- `dispatched`: the native bridge accepted/executed the input operation.
- `effect_observed`: there is evidence the UI changed.
- `intended_effect_confirmed`: the evidence supports the specific expected outcome.

A dispatched action with no detectable change must not automatically become a definitive task failure. It should be marked uncertain/not observed, the state should be refreshed, and the planner should receive the evidence needed to decide whether to inspect, verify premises, or replan. Never blindly repeat a potentially non-idempotent action.

The current 300 ms pointer-change test in `core/src/executor.rs` is too weak as a universal definition of success. It must be replaced with action-aware, bounded evidence collection and explicit uncertainty. Do not merely increase the timeout and keep the same binary success/failure assumption.

## 4. Unified wait model; remove `watch`

The current `watch` path is a separate long-lived orchestration path. It waits for screen changes and user updates, but its natural-language condition is not itself evaluated by the native wait mechanism. The current script `wait`, `wait diff`, and `watch` have different continuation semantics.

Replace `watch` with a unified `wait` family. The exact grammar and timeout defaults must be finalized in Phase 1, but the intended forms are:

```text
wait 2
wait full_screen
wait focused_app
wait region X1 Y1 X2 Y2 TIMEOUT_SECONDS
```

`wait region` is the clearer name for the current pixel-diff wait. Keep `wait diff` only as a migration alias for a transition period, then remove it after compatibility tests and prompt/tool migrations pass.

### 4.1 Semantics

- `wait N`: sleep for the requested duration, then enter the verification/observation boundary.
- `wait full_screen`: wait for a relevant display change, then refresh and verify. Preserve interruption, user-update, and persistent-session behavior currently supported by `watch`.
- `wait focused_app`: wait for a relevant change in the active application, then refresh and verify.
- `wait region ...`: compare pixels in the specified normalized region, wake on change or timeout, then verify the resulting state.

Every wait is a **planning boundary**: stop the current script, carry the wait result and observation context into the orchestrator, perform the required verification/observation work, and then return to the planner. Do not let the model continue executing later script lines against state that changed while it was waiting.

The user specifically wants every wait type to trigger the same verifier handoff, not only `watch`. A wait timeout is also a meaningful result; report timeout explicitly and let the planner decide what to do. Do not treat timeout as proof that nothing happened.

### 4.2 Pixel change is only a wake-up signal

A pixel difference does not prove that a transition is complete. It may be caused by an animation, a selection highlight, a cursor, a loading indicator, or an intermediate frame.

For event-driven and region waits:

1. Capture a baseline for the requested scope.
2. Wait for a change or timeout.
3. Apply a bounded stability/debounce check (consecutive sufficiently similar frames or a well-defined settle signal).
4. Capture the stable current observation.
5. Run premise verification using that evidence.
6. Return to the planner with the wait result, observation, and verification outcome.

Stability thresholds and sample counts must be measured and configurable. Avoid expensive repeated full-resolution captures when a small region or native screen-change generation is enough.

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

- `verify` is a no-argument statement.
- `watch` is no longer emitted or accepted after migration.
- Every `wait` variant has valid arguments and well-defined scope.
- A screenshot scope is mandatory; bare `screenshot` is invalid.
- Coordinates are syntactically restricted to the supported normalized range 0–1000 (the current `coordinate` rule allows values up to 9999 and needs correction).
- AX IDs and target numbers are from the current observation only.
- Invalid argument combinations are rejected before execution.
- Verification boundaries stop streaming before later actions can run.

### 6.3 Verification requirements in grammar

The model should almost always use `verify` when the next step relies on uncertain or state-dependent premises. This must not be implemented as a simplistic rule that forces `verify` after every primitive action.

Define action classes and verification policies, then generate grammar constraints for the cases that are mechanically knowable. Examples:

- A state-dependent action sequence must pass through a verification boundary before dependent actions execute.
- A wait automatically creates a verification boundary; a redundant adjacent `verify` should not be required.
- An action batch may contain several operations when their preconditions are already established and remain valid, but it must verify before relying on a state transition that could invalidate those premises.
- High-impact or irreversible actions require their own explicit precondition verification and existing confirmation safeguards.
- Pure replies and operations that do not depend on UI state do not need `verify`.

XGrammar can constrain the shape and placement of commands. It cannot determine whether a visual premise is true, whether coordinates represent the intended object, or whether the application has completed a semantic transition. Those require runtime evidence and, where needed, the verifier model.

Do not create a giant app-specific grammar. Use typed action metadata, observed target constraints, and a small number of generic state/effect classes.

## 7. Remove prompt contradictions and teach capabilities, not magic words

The current local prompt includes contradictory or unsupported directions, including:

- It says there is no `done` command even though the parser implements `done`.
- It tells the model to use `verify` although the current command catalogue does not implement it.
- It gives examples of bare `screenshot` while elsewhere requiring a scoped screenshot.
- It tells the model to use `watch` for games/ongoing tasks even when the user explicitly asks for pixel-diff waiting.
- It describes `wait`, `watch`, and screenshot checkpoint behavior inconsistently.
- Some instructions use `check visual` / `check ax` as verification while the intended new `verify` semantics are different.

After the runtime contract is implemented, regenerate the prompt from the canonical command specification. Keep it short and hierarchical:

1. What the agent can observe.
2. Available command signatures and their precise semantics.
3. When to use `verify` based on premises and dependencies.
4. How waits behave and what gets returned after them.
5. Screenshot scope rules.
6. Safety and confirmation rules.

Use examples that illustrate general behavior. Do not accumulate another long list of application-specific or repetitive prohibitions. Remove `check visual` and `check ax` if the unified design makes them redundant; otherwise explicitly distinguish their semantics from `verify`. Do not retain two competing verification mechanisms without a demonstrated need.

## 8. Unify orchestration and streaming behavior

The current repository has two UI-TARS execution paths:

- `run_task_loop()` in `core/src/loop_runner.rs`.
- `run_ui_tars_task()` in `core/src/ui_tars.rs`.

They currently handle waits, failures, checkpoints, and continuation differently. The new verifier and wait semantics must not be implemented twice.

Introduce shared services/state for:

- Action ledger and dispatch/effect evidence.
- Observation scope and fresh evidence references.
- Premise verification and reconciliation.
- Wait scheduling/results.
- Verification policy and pending boundary state.

Either route both execution paths through the same shared coordinator or consolidate them where appropriate after understanding their differences. Do not force a risky wholesale rewrite before tests demonstrate equivalent behavior.

Streaming is a critical correctness boundary. When the model emits `verify` or any `wait` command:

- Stop consuming/executing later script lines.
- Preserve unexecuted lines only if the continuation model can safely re-evaluate them; never blindly replay them after a state change.
- Run verification/wait orchestration.
- Send the result and fresh observation to the planner.
- Let the planner decide the next actions.

The existing stream executor currently stops early for some checkpoints but not consistently for all wait forms. Add regression tests for every command and both text/hosted-tool modes.

Preserve interruption, persistent activity/session resumption, user updates, and timeout semantics currently handled by the watch path.

## 9. Action verification and the 300 ms problem

Replace the current binary pointer-action postcondition check that waits only 300 ms for a screen-change generation and otherwise relies on an AX diff.

The new behavior should:

- Record native dispatch success/error separately.
- Use action-type-aware evidence collection.
- Allow bounded settling and delayed observations.
- Recognize that canvas/custom-rendered interfaces may not expose useful AX changes.
- Avoid treating unchanged pixels as proof of failure when the action may have been accepted but its result is not observable yet.
- Mark ambiguous results as uncertain and escalate to fresh scoped observation / planner verification rather than blindly retrying.
- Never claim an intended semantic result based only on a generic screen change.

`verify` does not replace this automatic instrumentation. The two systems interact: automatic action tracking supplies evidence to the premise verifier and planner, while `verify` checks whether the world is in the state needed for the next step.

## 10. Implementation phases

Each phase must end with tests passing, a reviewed `git diff`, and a dedicated commit. Do not combine all phases into one large patch.

### Phase 0 — Establish a clean baseline and regression fixtures

**Files likely involved:** `core/src/executor.rs`, `core/src/script.rs`, `core/src/ui_tars.rs`, `core/src/loop_runner.rs`, `core/tests/*`.

Tasks:

- Confirm branch and clean working tree.
- Run the existing Rust test suite and build; record baseline failures separately.
- Add focused tests reproducing delayed pointer UI updates (>300 ms), canvas-like actions with no AX diff, no-op input, a wait that sees an intermediate animation frame, screenshot scope parsing, and wait/watch continuation.
- Add tests showing that a failed postcondition does not cause an automatic duplicate action.
- Add tests for local grammar and hosted-tool parity.

**Exit criteria:** Tests reproduce the current failures or explicitly document why a case requires a native integration test. Baseline build/test status is recorded.

### Phase 1 — Define the canonical command and state contracts

**Files likely involved:** `core/src/ui_tars.rs`, `core/src/script.rs`, and shared schema/types.

Tasks:

- Define typed `verify`, `wait`, and screenshot-scope commands.
- Define generic action effect/verification classes and premise/result enums.
- Specify exact `wait` timeout and interruption behavior.
- Remove bare screenshot from the intended grammar; make all screenshot scopes explicit.
- Make coordinate grammar enforce 0–1000.
- Introduce a canonical command specification from which parser/reference/grammar/hosted schemas can be generated or validated.
- Keep `watch` temporarily as a deprecated migration alias only if needed to keep existing tests/sessions working; do not expose it to the model once migration is active.
- Add parser, grammar, hosted schema, and round-trip tests.

**Exit criteria:** Every command has one documented meaning; invalid structures are rejected; local XGrammar and hosted tools expose equivalent capabilities.

### Phase 2 — Implement the premise verifier and safe reconciliation layer

**Files likely involved:** new verifier module plus `executor.rs`, schema, and tests.

Tasks:

- Define `VerificationRequest`, `PremiseCheck`, `ReconciliationRecord`, and `VerificationResult` using existing repository conventions.
- Build requests from task context, planner/action context, action ledger, observation scope, and current AX/native state.
- Implement deterministic checks first: foreground app/window identity, snapshot freshness, target identity/bounds/enabled/action support, coordinate-frame freshness, focus/selection state where exposed, and observation adequacy.
- Implement only safe, deterministic repairs. Each repair must be logged and followed by a fresh check.
- Return `Satisfied`, `Reconciled`, or `Unresolved`.
- Add a verifier-model interface for ambiguous visual/semantic premise interpretation, but keep it disabled or use the existing VLM for the first benchmark.
- Ensure verifier model cannot dispatch actions.

**Exit criteria:** Unit/integration tests prove the verifier never claims an unobserved premise, never silently guesses, and only reports `Reconciled` after a confirming re-check.

### Phase 3 — Replace `watch` with unified wait boundaries

**Files likely involved:** `script.rs`, `loop_runner.rs`, `ui_tars.rs`, bridge wait APIs, tests.

Tasks:

- Implement `wait N`, `wait full_screen`, `wait focused_app`, and `wait region ... timeout`.
- Route every wait through one wait coordinator and one verification handoff.
- Reuse existing screen-change primitives where suitable.
- Add stable-frame/debounce logic after event/pixel changes.
- Preserve user interruption, user updates, session resumption, and bounded/infinite wait policy.
- Make timeout a structured result returned to the planner.
- Migrate and then remove `watch`; remove `wait diff` alias after compatibility tests pass.

**Exit criteria:** Every wait variant stops script execution, observes the correct scope, verifies the resulting premises, and resumes the planner exactly once. No action after a wait runs prematurely.

### Phase 4 — Make observation scopes explicit and reusable

**Files likely involved:** `loop_runner.rs`, `ui_tars.rs`, screenshot capture helpers, bridge/snapshot types.

Tasks:

- Remove bare `screenshot` from grammar/parser after migration.
- Implement explicit full-screen, focused-app, region, element, diff, and baseline forms as agreed.
- Add persistent observation scope and crop coordinate transforms.
- Invalidate/recompute scopes when window identity or geometry changes.
- Ensure a wait returns a fresh image/snapshot at the requested scope without requiring a redundant screenshot command.
- Prefer the smallest relevant crop when the scope is known and valid.

**Exit criteria:** The model cannot request an implicit screenshot scope; repeated scoped observations do not accidentally fall back to full-app captures; coordinate mapping survives crop/re-observation tests.

### Phase 5 — Integrate `verify` into planning, streaming, and execution

**Files likely involved:** both execution paths, streaming parser, planner handoff, UI-TARS grammar and hosted tools.

Tasks:

- Make `verify` a real no-argument command in local grammar/parser and hosted tools.
- Stop the stream at `verify` before any subsequent action executes.
- Invoke the shared premise verifier and return structured results plus fresh relevant evidence.
- Define a verification policy: mandatory, optional, and unnecessary cases based on action dependencies/effect classes, not arbitrary application names or keyword matching.
- Make waits automatically invoke the same verification service, so a separate `verify` immediately after a wait is redundant.
- Require premise verification before dependent actions when the previous action may have changed the state those actions rely on.
- Require verification before irreversible/high-impact actions while retaining existing confirmation controls.
- Ensure `done` after UI modifications is gated by the appropriate completion/evidence checks.
- Ensure unresolved premises return to the planner, never to a blind retry loop.

**Exit criteria:** Tests prove verification boundaries prevent dependent actions from running early, and the planner receives enough evidence to replan without duplicating completed actions.

### Phase 6 — Unify paths, remove contradictions, and tune performance

Tasks:

- Route both `run_task_loop()` and `run_ui_tars_task()` through shared verification/wait/observation components or document and test any intentional difference.
- Remove old `check visual`/`check ax` forms if no longer needed; otherwise define their distinct role and avoid overlapping semantics.
- Generate prompt instructions from the canonical command contract.
- Remove stale `watch`, bare screenshot, unsupported `verify` wording, false `done` wording, and contradictory examples.
- Ensure local XGrammar and hosted function tools stay in sync.
- Benchmark the existing VLM verifier path before testing a smaller dedicated verifier model.
- Tune capture resolution, crop sizing, stability thresholds, model calls, and concurrency using measured latency and accuracy.

**Exit criteria:** No known prompt/parser/grammar/tool contradiction; local and hosted paths behave equivalently; performance and accuracy metrics improve against the Phase 0 baseline.

## 11. Test matrix and acceptance metrics

Test generic interfaces and states, not application-specific code paths:

- Delayed visual update after a pointer action.
- Canvas/custom-rendered UI where AX does not change.
- AX controls with reliable selected/checked/focused state.
- A control that toggles on each press, to prove reconciliation does not blindly repeat it.
- A stale target ID or changed element bounds.
- A moved/resized window invalidating a prior crop transform.
- An animation that changes pixels several times before settling.
- A wait whose region never changes and times out.
- A full-screen wait interrupted by a user update.
- A wait that resumes a persistent session.
- A model emitting an action after `verify` in the same streamed response.
- A model emitting redundant screenshot commands after a wait.
- Local XGrammar and hosted-tool equivalent outputs.
- Ambiguous verifier-model output.
- Capture failure and native daemon errors.

Track at least:

- False action-failure rate after successful dispatch.
- Duplicate action rate.
- Premises correctly identified as satisfied/reconciled/unresolved.
- False claims of reconciled/satisfied premises.
- Unnecessary verifier-model calls.
- Screenshot count and proportion of full-screen captures.
- Average wait-to-observation and action-to-premise-verification latency.
- Planner turns per completed task.
- End-to-end task completion rate.

The most important safety/accuracy metric is the rate of false `Satisfied` or `Reconciled` results. A verifier that is fast but confidently wrong makes the system worse.

## 12. Non-goals and design constraints

- Do not hardcode chess, drawing apps, websites, app names, or literal natural-language phrases to trigger behavior.
- Do not ask the verifier model to execute UI actions.
- Do not make every primitive action cause a separate expensive VLM call.
- Do not make every wait depend on a natural-language condition.
- Do not treat any pixel change as proof that an intended operation completed.
- Do not treat no immediate pixel/AX change as proof that an action was not dispatched or did not work.
- Do not silently retry uncertain non-idempotent actions.
- Do not add a second model to memory until benchmark results justify it.
- Do not replace the entire orchestration loop in one untested refactor.
- Do not use XGrammar as a substitute for runtime semantic checks.

## 13. Immediate next steps

Start with **Phase 0 only**:

1. Confirm the current branch is `back-to-working` and the working tree is clean.
2. Run the existing core tests/build and save the output.
3. Add the focused regression tests, without changing runtime behavior yet.
4. Review the test-only diff and commit it.

Then begin Phase 1. Do not implement the verifier, waits, or prompt rewrite before the command/state contracts and regression tests are agreed upon.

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
