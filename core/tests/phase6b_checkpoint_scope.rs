//! Phase 6B tests: checkpoint ledger formatting and ObservationScopeManager invalidation.

use agent_core::action_verification::WindowIdentity;
use agent_core::loop_runner::format_checkpoint_ledger_summary;
use agent_core::observation_scope::{ObservationScope, ObservationScopeManager};
use agent_core::schema::Rect;

fn win(pid: i32, width: f64, height: f64) -> WindowIdentity {
    WindowIdentity {
        app_name: "Demo".into(),
        bundle_id: "com.example.demo".into(),
        pid,
        window_title: Some("Canvas".into()),
        window_bounds: Some(Rect {
            x: 0.0,
            y: 0.0,
            width,
            height,
        }),
    }
}

#[test]
fn checkpoint_ledger_summary_is_empty_when_all_steps_confirmed() {
    assert_eq!(
        format_checkpoint_ledger_summary(&[], Some("focused_app")),
        None
    );
}

#[test]
fn checkpoint_ledger_summary_is_terse_and_hides_enum_jargon() {
    let unresolved = vec![
        "drag 300 300 500 500 (no change observed)".to_string(),
        "press ax_1 (result unclear)".to_string(),
    ];
    let text = format_checkpoint_ledger_summary(&unresolved, Some("region"))
        .expect("expected summary for unresolved steps");
    assert!(text.contains("drag 300 300 500 500"));
    assert!(text.contains("press ax_1"));
    assert!(text.contains("[scope: region]"));
    assert!(!text.contains("ActionVerificationStatus"));
    assert!(!text.contains("Indeterminate"));
    assert!(!text.contains("Unavailable"));
}

#[test]
fn scope_manager_reuses_valid_scope_and_invalidates_on_resize_or_pid_change() {
    let mut mgr = ObservationScopeManager::new();
    let w1 = win(100, 1000.0, 800.0);
    let scope = ObservationScope::region("r1", Some(w1.clone()), [100.0, 100.0, 500.0, 500.0], 0.0, 10, Some(3))
        .expect("valid region scope");
    mgr.record(scope);

    assert!(mgr.reusable_for(Some(&w1), Some(3)).is_some());
    assert!(!mgr.invalidate_if_stale(Some(&w1), Some(3)));

    // Window resize invalidates cached scope.
    let resized = win(100, 1200.0, 800.0);
    assert!(mgr.invalidate_if_stale(Some(&resized), Some(3)));
    assert!(mgr.active().is_none());

    // PID change invalidates cached scope.
    let scope2 = ObservationScope::focused_app("f2", w1.clone(), 20, Some(4));
    mgr.record(scope2);
    let other_app = win(200, 1000.0, 800.0);
    assert!(mgr.invalidate_if_stale(Some(&other_app), Some(4)));
    assert!(mgr.active().is_none());
}
