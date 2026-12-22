use crate::schema::{ElementChange, UiDiff, UiElement, UiSnapshot};
use std::collections::HashMap;

/// Maintains the cached representation of the currently relevant UI
/// and computes incremental diffs instead of re-serializing unchanged nodes.
#[derive(Debug, Default)]
pub struct StateCache {
    current: Option<UiSnapshot>,
    index_by_id: HashMap<String, usize>,
}

impl StateCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn current(&self) -> Option<&UiSnapshot> {
        self.current.as_ref()
    }

    pub fn find_element(&self, id: &str) -> Option<&UiElement> {
        let snap = self.current.as_ref()?;
        let &idx = self.index_by_id.get(id)?;
        snap.elements.get(idx)
    }

    pub fn find_first_by_role(&self, role: &str) -> Option<&UiElement> {
        let snap = self.current.as_ref()?;
        snap.elements.iter().find(|el| el.role == role)
    }

    /// Updates the cache with a new snapshot and returns the incremental diff.
    pub fn update(&mut self, next: UiSnapshot) -> UiDiff {
        let diff = match &self.current {
            None => UiDiff {
                timestamp_ms: next.timestamp_ms,
                app_changed: true,
                window_changed: true,
                app_name: next.app_name.clone(),
                bundle_id: next.bundle_id.clone(),
                window_title: next.window_title.clone(),
                added: next.elements.clone(),
                removed_ids: Vec::new(),
                updated: Vec::new(),
            },
            Some(prev) => compute_diff(prev, &next),
        };

        self.index_by_id.clear();
        for (idx, el) in next.elements.iter().enumerate() {
            self.index_by_id.insert(el.id.clone(), idx);
        }
        self.current = Some(next);
        diff
    }
}

pub fn compute_diff(prev: &UiSnapshot, next: &UiSnapshot) -> UiDiff {
    let app_changed = prev.bundle_id != next.bundle_id || prev.pid != next.pid;
    let window_changed = app_changed || prev.window_title != next.window_title;

    let prev_map: HashMap<&str, &UiElement> =
        prev.elements.iter().map(|e| (e.id.as_str(), e)).collect();
    let next_map: HashMap<&str, &UiElement> =
        next.elements.iter().map(|e| (e.id.as_str(), e)).collect();

    let mut added = Vec::new();
    let mut updated = Vec::new();

    for next_el in &next.elements {
        match prev_map.get(next_el.id.as_str()) {
            None => added.push(next_el.clone()),
            Some(prev_el) => {
                if let Some(change) = diff_element(prev_el, next_el) {
                    updated.push(change);
                }
            }
        }
    }

    let removed_ids: Vec<String> = prev
        .elements
        .iter()
        .filter(|e| !next_map.contains_key(e.id.as_str()))
        .map(|e| e.id.clone())
        .collect();

    UiDiff {
        timestamp_ms: next.timestamp_ms,
        app_changed,
        window_changed,
        app_name: next.app_name.clone(),
        bundle_id: next.bundle_id.clone(),
        window_title: next.window_title.clone(),
        added,
        removed_ids,
        updated,
    }
}

fn diff_element(prev: &UiElement, next: &UiElement) -> Option<ElementChange> {
    let value = if prev.value != next.value {
        Some(next.value.clone())
    } else {
        None
    };
    let title = if prev.title != next.title {
        Some(next.title.clone())
    } else {
        None
    };
    let enabled = if prev.enabled != next.enabled {
        Some(next.enabled)
    } else {
        None
    };
    let focused = if prev.focused != next.focused {
        Some(next.focused)
    } else {
        None
    };
    let selected = if prev.selected != next.selected { Some(next.selected) } else { None };
    let checked = if prev.checked != next.checked { Some(next.checked) } else { None };
    let expanded = if prev.expanded != next.expanded { Some(next.expanded) } else { None };
    let pressed = if prev.pressed != next.pressed { Some(next.pressed) } else { None };
    let bounds = match (prev.bounds, next.bounds) {
        (Some(a), Some(b)) if a.approx_eq(&b, 1.0) => None,
        (None, None) => None,
        _ => Some(next.bounds),
    };

    if value.is_none()
        && title.is_none()
        && enabled.is_none()
        && focused.is_none()
        && selected.is_none()
        && checked.is_none()
        && expanded.is_none()
        && pressed.is_none()
        && bounds.is_none()
    {
        None
    } else {
        Some(ElementChange {
            id: next.id.clone(),
            value,
            title,
            enabled,
            focused,
            selected,
            checked,
            expanded,
            pressed,
            bounds,
        })
    }
}
