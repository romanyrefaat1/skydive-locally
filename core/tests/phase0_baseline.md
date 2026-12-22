# Phase 0 baseline

**Repository:** `romanyrefaat1/skydive-locally`  
**Branch:** `back-to-working`  
**Baseline commit before Phase 0 fixtures:** `77381e1f4b6e45f09b435c381662eddd3e5d2d56`  
**Recorded:** 2026-12-23

## Working tree and build

The local baseline reported:

```text
## back-to-working...origin/back-to-working
77381e1f4b6e45f09b435c381662eddd3e5d2d56
```

`cargo build --manifest-path core/Cargo.toml` succeeded.

## Test baseline

`cargo test --manifest-path core/Cargo.toml` ran 84 unit tests:

- **76 passed**
- **8 failed**

The failures present before adding Phase 0 fixtures were:

1. `loop_runner::completion_validator_tests::done_is_only_a_proposal_until_a_later_observation`
2. `loop_runner::completion_validator_tests::another_action_invalidates_the_previous_visual_checkpoint_and_proposal`
3. `loop_runner::completion_validator_tests::same_observation_cannot_confirm_its_own_done_signal`
4. `loop_runner::completion_validator_tests::visual_modifications_need_content_changes_and_a_checkpoint_after_them`
5. `script::tests::parses_multiline_script_with_comments_fences_and_check`
6. `script::tests::splits_inline_pipe_chained_script_but_not_reply`
7. `script::tests::rejects_one_shot_decisions_inside_scripts`
8. `ui_tars::tests::action_grammar_restricts_ax_ids_and_target_numbers_to_current_observations`

The first four are completion-validation expectation mismatches. The next three are script parsing/compatibility expectation mismatches. The final failure is a grammar-string expectation mismatch.

Non-fatal compiler warnings at baseline included unused voice-history variables/constants/functions and a non-snake-case test name. They are not included in the eight test failures.

## Phase 0 fixture file

`core/tests/phase0_regression_fixtures.rs` adds characterization coverage for:

- Pointer UI changes arriving after the existing 300 ms wait.
- A canvas-like click with no AX tree diff but a generic screen-change signal.
- A no-op shortcut with no observed UI effect.
- Stopping after a failed pointer postcondition instead of executing the next script action.
- `wait diff` returning on the first changed frame instead of waiting for a stable/final frame.
- The current difference between fixed `wait` continuation and `watch` boundary behavior.
- Dynamic target constraint parity between local grammar and hosted tool schemas.

These tests intentionally characterize current behavior. They are not the desired final contracts. Later implementation phases should replace the baseline assertions with tests for the intended behavior.

Screenshot-scope parsing and dynamic target constraints already had existing tests, so the new fixture file avoids duplicating those test cases.
