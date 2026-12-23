//! Phase 5 tests for explicit reusable `ObservationScope`, bidirectional
//! `CropTransform` mapping, window-geometry invalidation, and smallest-scope selection.

use agent_core::action_verification::WindowIdentity;
use agent_core::observation_scope::{
    CropTransform, ObservationScope, ObservationScopeKind, ObservationScopeManager,
};
use agent_core::schema::{Rect, UiElement, UiSnapshot};

fn window(pid: i32, x: f64, y: f64, w: f64, h: f64) -> WindowIdentity {
    WindowIdentity {
        app_name: "Demo".into(),
        bundle_id: "com.example.Demo".into(),
        pid,
        window_title: Some("Canvas".into()),
        window_bounds: Some(Rect {
            x,
            y,
            width: w,
            height: h,
        }),
    }
}

fn snapshot_with_el(el: UiElement, win: Rect) -> UiSnapshot {
    UiSnapshot {
        timestamp_ms: 1234,
        app_name: "Demo".into(),
        bundle_id: "com.example.Demo".into(),
        pid: 42,
        window_title: Some("Canvas".into()),
        window_bounds: Some(win),
        elements: vec![el],
        from_notification: true,
        visible_windows: vec![],
        page_ready_state: None,
    }
}

#[test]
fn crop_transform_round_trips_and_rejects_invalid_inputs() {
    let tx = CropTransform::new([200.0, 100.0, 700.0, 600.0]).unwrap();

    // Crop origin -> window top-left of crop.
    assert_eq!(tx.crop_to_window(0.0, 0.0), Some([200.0, 100.0]));
    // Crop center -> window center of crop.
    assert_eq!(tx.crop_to_window(500.0, 500.0), Some([450.0, 350.0]));
    // Crop bottom-right -> window bottom-right of crop.
    assert_eq!(tx.crop_to_window(1000.0, 1000.0), Some([700.0, 600.0]));

    // Round-trip back to crop space.
    let [cx, cy] = tx.window_to_crop(450.0, 350.0).unwrap();
    assert!((cx - 500.0).abs() < 1e-9);
    assert!((cy - 500.0).abs() < 1e-9);

    // Outside crop returns None; out-of-range / NaN rejected.
    assert_eq!(tx.window_to_crop(100.0, 350.0), None);
    assert_eq!(tx.crop_to_window(-1.0, 500.0), None);
    assert_eq!(tx.crop_to_window(f64::NAN, 500.0), None);
    assert!(CropTransform::new([100.0, 100.0, 102.0, 200.0]).is_err());

    // Nested rect maps accurately.
    assert_eq!(
        tx.crop_rect_to_window([200.0, 200.0, 600.0, 800.0]),
        Some([300.0, 200.0, 500.0, 500.0])
    );
}

#[test]
fn scope_invalidates_on_window_move_resize_pid_or_generation_change() {
    let win = window(42, 0.0, 0.0, 1000.0, 800.0);
    let scope = ObservationScope::region(
        "s1",
        Some(win.clone()),
        [200.0, 200.0, 600.0, 600.0],
        0.0,
        1000,
        Some(7),
    )
    .unwrap();

    let mut mgr = ObservationScopeManager::new();
    mgr.record(scope);

    // Exact match reuses crop.
    assert!(mgr.reusable_for(Some(&win), Some(7)).is_some());

    // Tiny sub-tolerance jitter (1 pt) still valid.
    let jitter = window(42, 1.0, 0.5, 1000.0, 800.0);
    assert!(mgr.reusable_for(Some(&jitter), Some(7)).is_some());

    // Window moved by 20 pt -> stale.
    let moved = window(42, 20.0, 0.0, 1000.0, 800.0);
    assert!(mgr.reusable_for(Some(&moved), Some(7)).is_none());

    // Window resized -> stale.
    let resized = window(42, 0.0, 0.0, 1200.0, 800.0);
    assert!(mgr.reusable_for(Some(&resized), Some(7)).is_none());

    // Different PID -> stale.
    let other_pid = window(99, 0.0, 0.0, 1000.0, 800.0);
    assert!(mgr.reusable_for(Some(&other_pid), Some(7)).is_none());

    // Bumped screen generation -> stale.
    assert!(mgr.reusable_for(Some(&win), Some(8)).is_none());
    assert!(mgr.invalidate_if_stale(Some(&win), Some(8)));
    assert!(mgr.active().is_none());
}

#[test]
fn smallest_scope_prefers_valid_cached_crop_and_falls_back_when_stale() {
    let win = window(42, 0.0, 0.0, 1000.0, 800.0);
    let mut mgr = ObservationScopeManager::new();

    // No cache yet -> FocusedApp.
    let first = mgr.smallest_scope_for_action(win.clone(), 1000, Some(1), None, 20.0);
    assert!(matches!(first.kind, ObservationScopeKind::FocusedApp));

    // Record a cropped region scope -> reused on matching window & generation.
    let crop = ObservationScope::region(
        "crop_1",
        Some(win.clone()),
        [250.0, 250.0, 750.0, 750.0],
        0.0,
        1000,
        Some(1),
    )
    .unwrap();
    mgr.record(crop);

    let reused = mgr.smallest_scope_for_action(win.clone(), 1010, Some(1), None, 0.0);
    assert!(reused.is_cropped());
    assert_eq!(reused.crop_rect(), Some([250.0, 250.0, 750.0, 750.0]));

    // Stale generation -> falls back to fresh FocusedApp instead of reusing stale crop.
    let fallback = mgr.smallest_scope_for_action(win, 1020, Some(2), None, 0.0);
    assert!(matches!(fallback.kind, ObservationScopeKind::FocusedApp));
}

#[test]
fn element_scope_computes_padded_crop_from_ax_bounds() {
    let el = UiElement {
        id: "ax_btn".into(),
        role: "AXButton".into(),
        subrole: None,
        title: Some("Submit".into()),
        label: Some("Submit".into()),
        value: None,
        identifier: None,
        bounds: Some(Rect {
            x: 200.0,
            y: 100.0,
            width: 100.0,
            height: 50.0,
        }),
        enabled: true,
        focused: false,
        actions: vec!["AXPress".into()],
        parent_context: None,
        is_checked: None,
        is_selected: None,
    };
    let snap = snapshot_with_el(
        el,
        Rect {
            x: 0.0,
            y: 0.0,
            width: 1000.0,
            height: 500.0,
        },
    );
    let scope = ObservationScope::for_element("el_1", &snap, "ax_btn", 20.0, Some(3)).unwrap();
    assert_eq!(scope.capture_mode(), "focused_app");
    // raw norm = [200, 200, 300, 300], padded by 20 -> [180, 180, 320, 320].
    assert_eq!(scope.crop_rect(), Some([180.0, 180.0, 320.0, 320.0]));
    assert!(ObservationScope::for_element("el_missing", &snap, "nope", 20.0, Some(3)).is_none());
}
