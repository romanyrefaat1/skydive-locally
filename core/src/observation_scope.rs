//! Explicit, reusable observation scopes and crop-to-window coordinate transforms.
//!
//! Phase 5 keeps scopes grounded in owning window identity, geometry, and
//! screen-change generation so repeated scoped observations never silently
//! reuse stale coordinates or fall back to unnecessary full-screen captures.

use crate::action_verification::{
    CoordinateFrame, CoordinateFrameKind, ObservationReference, WindowIdentity,
};
use crate::schema::{Rect, UiSnapshot};
use serde::{Deserialize, Serialize};

/// Tolerance in logical points when comparing owning window bounds for geometry drift.
pub const WINDOW_GEOMETRY_TOLERANCE_PT: f64 = 2.0;
pub const MAX_SCOPE_PADDING_NORM: f64 = 250.0;
pub const MIN_CROP_SPAN_NORM: f64 = 5.0;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ObservationScopeKind {
    FullScreen,
    FocusedApp,
    Region {
        rect_norm_1000: [f64; 4],
        padding: f64,
    },
    Element {
        element_id: String,
        padding: f64,
    },
}

/// Bidirectional transform between a normalized 0..=1000 crop frame and its
/// owning window's normalized 0..=1000 coordinate frame.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CropTransform {
    pub crop_norm_1000: [f64; 4],
}

impl CropTransform {
    pub fn new(crop_norm_1000: [f64; 4]) -> Result<Self, String> {
        if !crop_norm_1000
            .iter()
            .all(|v| v.is_finite() && (0.0..=1000.0).contains(v))
        {
            return Err("crop rect values must be finite numbers in 0..=1000".into());
        }
        if crop_norm_1000[2] - crop_norm_1000[0] < MIN_CROP_SPAN_NORM
            || crop_norm_1000[3] - crop_norm_1000[1] < MIN_CROP_SPAN_NORM
        {
            return Err("crop rect width and height must be at least 5 normalized units".into());
        }
        Ok(Self { crop_norm_1000 })
    }

    /// Maps normalized crop coordinates (0..=1000) into owning window coordinates (0..=1000).
    pub fn crop_to_window(&self, cx: f64, cy: f64) -> Option<[f64; 2]> {
        if !cx.is_finite() || !cy.is_finite() {
            return None;
        }
        if !(0.0..=1000.0).contains(&cx) || !(0.0..=1000.0).contains(&cy) {
            return None;
        }
        let [x1, y1, x2, y2] = self.crop_norm_1000;
        let wx = x1 + (cx / 1000.0) * (x2 - x1);
        let wy = y1 + (cy / 1000.0) * (y2 - y1);
        Some([wx, wy])
    }

    /// Maps normalized window coordinates (0..=1000) into crop coordinates (0..=1000).
    /// Returns `None` if the point lies outside this crop.
    pub fn window_to_crop(&self, wx: f64, wy: f64) -> Option<[f64; 2]> {
        if !wx.is_finite() || !wy.is_finite() {
            return None;
        }
        let [x1, y1, x2, y2] = self.crop_norm_1000;
        if wx < x1 || wx > x2 || wy < y1 || wy > y2 {
            return None;
        }
        let w = x2 - x1;
        let h = y2 - y1;
        if w <= 0.0 || h <= 0.0 {
            return None;
        }
        Some([((wx - x1) / w) * 1000.0, ((wy - y1) / h) * 1000.0])
    }

    /// Maps a normalized crop rectangle into the owning window's 0..=1000 frame.
    pub fn crop_rect_to_window(&self, rect: [f64; 4]) -> Option<[f64; 4]> {
        let p1 = self.crop_to_window(rect[0], rect[1])?;
        let p2 = self.crop_to_window(rect[2], rect[3])?;
        if p2[0] <= p1[0] || p2[1] <= p1[1] {
            return None;
        }
        Some([p1[0], p1[1], p2[0], p2[1]])
    }
}

/// Reusable, identity-bound description of an observation scope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObservationScope {
    pub scope_id: String,
    pub kind: ObservationScopeKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owning_window: Option<WindowIdentity>,
    pub coordinate_frame: CoordinateFrame,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transform: Option<CropTransform>,
    pub captured_at_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generation: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub evidence_refs: Vec<ObservationReference>,
}

impl ObservationScope {
    pub fn full_screen(
        scope_id: impl Into<String>,
        width: f64,
        height: f64,
        captured_at_ms: u64,
        generation: Option<u64>,
    ) -> Self {
        Self {
            scope_id: scope_id.into(),
            kind: ObservationScopeKind::FullScreen,
            owning_window: None,
            coordinate_frame: CoordinateFrame {
                kind: CoordinateFrameKind::LogicalScreenPoints,
                origin_x: 0.0,
                origin_y: 0.0,
                width,
                height,
            },
            transform: None,
            captured_at_ms,
            generation,
            evidence_refs: Vec::new(),
        }
    }

    pub fn focused_app(
        scope_id: impl Into<String>,
        owning_window: WindowIdentity,
        captured_at_ms: u64,
        generation: Option<u64>,
    ) -> Self {
        let (w, h) = owning_window
            .window_bounds
            .map(|r| (r.width, r.height))
            .unwrap_or((1000.0, 1000.0));
        Self {
            scope_id: scope_id.into(),
            kind: ObservationScopeKind::FocusedApp,
            owning_window: Some(owning_window),
            coordinate_frame: CoordinateFrame::normalized_window(w, h),
            transform: None,
            captured_at_ms,
            generation,
            evidence_refs: Vec::new(),
        }
    }

    pub fn region(
        scope_id: impl Into<String>,
        owning_window: Option<WindowIdentity>,
        rect_norm_1000: [f64; 4],
        padding: f64,
        captured_at_ms: u64,
        generation: Option<u64>,
    ) -> Result<Self, String> {
        let padded = pad_normalized_rect(rect_norm_1000, padding)?;
        let transform = CropTransform::new(padded)?;
        let (origin_x, origin_y, width, height) = owning_window
            .as_ref()
            .and_then(|w| w.window_bounds)
            .map(|b| {
                (
                    b.x + (padded[0] / 1000.0) * b.width,
                    b.y + (padded[1] / 1000.0) * b.height,
                    ((padded[2] - padded[0]) / 1000.0) * b.width,
                    ((padded[3] - padded[1]) / 1000.0) * b.height,
                )
            })
            .unwrap_or((0.0, 0.0, padded[2] - padded[0], padded[3] - padded[1]));
        Ok(Self {
            scope_id: scope_id.into(),
            kind: ObservationScopeKind::Region {
                rect_norm_1000: padded,
                padding,
            },
            owning_window,
            coordinate_frame: CoordinateFrame {
                kind: CoordinateFrameKind::CroppedRegionNormalized1000,
                origin_x,
                origin_y,
                width,
                height,
            },
            transform: Some(transform),
            captured_at_ms,
            generation,
            evidence_refs: Vec::new(),
        })
    }

    pub fn for_element(
        scope_id: impl Into<String>,
        snapshot: &UiSnapshot,
        element_id: &str,
        padding: f64,
        generation: Option<u64>,
    ) -> Option<Self> {
        if !padding.is_finite() || !(0.0..=MAX_SCOPE_PADDING_NORM).contains(&padding) {
            return None;
        }
        let window = snapshot.window_bounds?;
        if window.width <= 0.0 || window.height <= 0.0 {
            return None;
        }
        let el = snapshot.elements.iter().find(|e| e.id == element_id)?;
        let bounds = el.bounds?;
        let raw_norm = [
            ((bounds.x - window.x) / window.width) * 1000.0,
            ((bounds.y - window.y) / window.height) * 1000.0,
            ((bounds.x + bounds.width - window.x) / window.width) * 1000.0,
            ((bounds.y + bounds.height - window.y) / window.height) * 1000.0,
        ];
        let padded = pad_normalized_rect(raw_norm, padding).ok()?;
        let transform = CropTransform::new(padded).ok()?;
        let owning = WindowIdentity::from(snapshot);
        Some(Self {
            scope_id: scope_id.into(),
            kind: ObservationScopeKind::Element {
                element_id: element_id.to_string(),
                padding,
            },
            owning_window: Some(owning),
            coordinate_frame: CoordinateFrame {
                kind: CoordinateFrameKind::CroppedRegionNormalized1000,
                origin_x: window.x + (padded[0] / 1000.0) * window.width,
                origin_y: window.y + (padded[1] / 1000.0) * window.height,
                width: ((padded[2] - padded[0]) / 1000.0) * window.width,
                height: ((padded[3] - padded[1]) / 1000.0) * window.height,
            },
            transform: Some(transform),
            captured_at_ms: snapshot.timestamp_ms,
            generation,
            evidence_refs: Vec::new(),
        })
    }

    pub fn capture_mode(&self) -> &'static str {
        match self.kind {
            ObservationScopeKind::FullScreen => "full_screen",
            ObservationScopeKind::FocusedApp
            | ObservationScopeKind::Region { .. }
            | ObservationScopeKind::Element { .. } => "focused_app",
        }
    }

    pub fn crop_rect(&self) -> Option<[f64; 4]> {
        self.transform.map(|t| t.crop_norm_1000)
    }

    pub fn is_cropped(&self) -> bool {
        self.transform.is_some()
    }

    /// Returns `true` only if the owning window identity, geometry (within tolerance),
    /// and screen-change generation (when both are known) still match.
    pub fn is_valid_for(
        &self,
        current_window: Option<&WindowIdentity>,
        current_generation: Option<u64>,
    ) -> bool {
        if let (Some(saved_gen), Some(cur_gen)) = (self.generation, current_generation) {
            if saved_gen != cur_gen {
                return false;
            }
        }
        match (&self.owning_window, current_window) {
            (None, _) => true,
            (Some(_), None) => false,
            (Some(saved), Some(cur)) => {
                if saved.pid != cur.pid || !saved.bundle_id.eq_ignore_ascii_case(&cur.bundle_id) {
                    return false;
                }
                match (saved.window_bounds, cur.window_bounds) {
                    (Some(a), Some(b)) => rects_within_tolerance(a, b, WINDOW_GEOMETRY_TOLERANCE_PT),
                    (None, None) => true,
                    _ => false,
                }
            }
        }
    }
}

/// Tracks and reuses the active `ObservationScope` while guaranteeing stale
/// scopes are invalidated on window move, resize, focus switch, or generation bump.
#[derive(Debug, Default, Clone)]
pub struct ObservationScopeManager {
    active_scope: Option<ObservationScope>,
    next_id: u64,
}

impl ObservationScopeManager {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record(&mut self, scope: ObservationScope) {
        self.active_scope = Some(scope);
    }

    pub fn active(&self) -> Option<&ObservationScope> {
        self.active_scope.as_ref()
    }

    pub fn clear(&mut self) {
        self.active_scope = None;
    }

    pub fn reusable_for(
        &self,
        current_window: Option<&WindowIdentity>,
        current_generation: Option<u64>,
    ) -> Option<&ObservationScope> {
        self.active_scope
            .as_ref()
            .filter(|scope| scope.is_valid_for(current_window, current_generation))
    }

    pub fn invalidate_if_stale(
        &mut self,
        current_window: Option<&WindowIdentity>,
        current_generation: Option<u64>,
    ) -> bool {
        let stale = self
            .active_scope
            .as_ref()
            .is_some_and(|s| !s.is_valid_for(current_window, current_generation));
        if stale {
            self.active_scope = None;
        }
        stale
    }

    /// Selects the smallest valid scope for an action or verification check:
    /// 1. Explicit `preferred_region` (if valid).
    /// 2. Currently cached cropped scope (if window identity, geometry, and generation match).
    /// 3. Fresh `FocusedApp` scope.
    pub fn smallest_scope_for_action(
        &mut self,
        current_window: WindowIdentity,
        captured_at_ms: u64,
        current_generation: Option<u64>,
        preferred_region: Option<[f64; 4]>,
        padding: f64,
    ) -> ObservationScope {
        if let Some(rect) = preferred_region {
            let id = self.alloc_id();
            if let Ok(scope) = ObservationScope::region(
                id,
                Some(current_window.clone()),
                rect,
                padding,
                captured_at_ms,
                current_generation,
            ) {
                return scope;
            }
        }
        if let Some(existing) = self.reusable_for(Some(&current_window), current_generation) {
            if existing.is_cropped() {
                return existing.clone();
            }
        }
        let id = self.alloc_id();
        ObservationScope::focused_app(id, current_window, captured_at_ms, current_generation)
    }

    fn alloc_id(&mut self) -> String {
        self.next_id += 1;
        format!("scope_{}", self.next_id)
    }
}

pub fn pad_normalized_rect(rect: [f64; 4], padding: f64) -> Result<[f64; 4], String> {
    if !padding.is_finite() || !(0.0..=MAX_SCOPE_PADDING_NORM).contains(&padding) {
        return Err(format!(
            "padding must be a finite number between 0 and {MAX_SCOPE_PADDING_NORM}"
        ));
    }
    if !rect.iter().all(|v| v.is_finite()) {
        return Err("region coordinates must be finite".into());
    }
    if rect[2] <= rect[0] || rect[3] <= rect[1] {
        return Err("region must have x2 > x1 and y2 > y1".into());
    }
    let padded = [
        (rect[0] - padding).clamp(0.0, 1000.0),
        (rect[1] - padding).clamp(0.0, 1000.0),
        (rect[2] + padding).clamp(0.0, 1000.0),
        (rect[3] + padding).clamp(0.0, 1000.0),
    ];
    if padded[2] - padded[0] < MIN_CROP_SPAN_NORM || padded[3] - padded[1] < MIN_CROP_SPAN_NORM {
        return Err("padded crop rect is too small".into());
    }
    Ok(padded)
}

fn rects_within_tolerance(a: Rect, b: Rect, tol: f64) -> bool {
    (a.x - b.x).abs() <= tol
        && (a.y - b.y).abs() <= tol
        && (a.width - b.width).abs() <= tol
        && (a.height - b.height).abs() <= tol
}
