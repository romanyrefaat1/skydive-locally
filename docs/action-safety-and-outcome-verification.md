# General Action Safety and Outcome Verification

This document describes the general safeguards added to the agent loop. They are independent of any particular website or application.

## Consequential UI actions

The executor performs a second, target-aware check immediately before policy evaluation. It inspects the current accessibility snapshot and looks for consequential action language on the actual target control. The check applies to AX element IDs, coordinate targets, and menu paths. It also covers submit-like Enter shortcuts in single-line form contexts and typed text ending in Return/Enter when the destination is not known to be multiline.

When a target appears consequential, the executor adds the existing `requires_confirmation` flag. The existing policy engine then invokes the native confirmation UI. Sensitive action types such as form submission, sending, deletion, purchasing, and shell commands continue to require confirmation through the policy engine as before.

The detector uses a general control vocabulary (for example send, publish, submit, delete, purchase, transfer, order, share, and invite); it does not depend on application names, website selectors, or a specific workflow.

This is a conservative semantic guard, not a proof that every consequential control can be recognized. Icon-only controls, unusual labels, and controls absent from the accessibility snapshot may not match the vocabulary. New irreversible capabilities should use a sensitive `ActionType` where possible, with the label detector as a second line of defense.

## Visual checkpoint handoff

A visual planner can request `check visual` even though the current screenshot is already included in its input. Capturing another identical screenshot does not add evidence. The loop now treats the supplied image as the visual checkpoint and hands control to the AX/DOM planner to compare current observed state with the requested outcome. The text planner is told not to request the same screenshot again and to re-enter visual mode only for a specific unresolved visual fact.

When a visible-change task first proposes completion without a checkpoint, the next visual turn is explicitly told that a fresh screenshot will already be attached. It must inspect that screenshot immediately, repair only what is missing, and request another checkpoint only after a repair action.

Completion proposals still require a later observation before they are accepted.

## Timing trace identity

Every timing JSONL record now includes a process-scoped `run_id`, alongside `span_id` and `task_id`. Consumers should group spans by `run_id` first, then by `span_id`; this avoids mixing span IDs that restart from `rust-1` when a new process appends to an existing timing file.

## Tests

Unit tests cover consequential AX targets, ordinary controls, Return/Enter in single-line inputs, multiline editor exemptions, and run-ID stability/serialization.