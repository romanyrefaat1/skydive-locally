use agent_core::planner::{count_interactive_elements, format_compact_snapshot, Planner, StatePayload};
use agent_core::policy::{PolicyEngine, RiskTier};
use agent_core::schema::{ActionResult, ActionType, OcrElement, UiElement, UiSnapshot, VerificationOutcome, VisionCapture};

fn make_snapshot(elements: Vec<UiElement>) -> UiSnapshot {
    UiSnapshot {
        timestamp_ms: 1000,
        app_name: "Google Chrome".into(),
        bundle_id: "com.google.Chrome".into(),
        pid: 123,
        window_title: Some("Excalidraw".into()),
        window_bounds: None,
        elements,
        from_notification: false,
        visible_windows: vec![],
        page_ready_state: None,
    }
}

fn make_el(role: &str, title: Option<&str>) -> UiElement {
    UiElement {
        id: format!("{role}_1"),
        role: role.into(),
        subrole: None,
        title: title.map(str::to_string),
        label: None,
        value: None,
        identifier: None,
        bounds: None,
        enabled: true,
        focused: false,
        actions: vec![],
        selected: None,
        checked: None,
        expanded: None,
        pressed: None,
        parent_context: None,
    }
}

#[test]
fn action_results_distinguish_failure_indeterminacy_and_verified_success() {
    let make_result = |success, verified| ActionResult {
        action_id: "test".into(),
        success,
        verified,
        execution_ms: 1,
        verification_ms: 1,
        observed_value: None,
        error: None,
    };

    assert_eq!(make_result(false, false).verification_outcome(), VerificationOutcome::Failed);
    assert_eq!(make_result(true, false).verification_outcome(), VerificationOutcome::Indeterminate);
    assert_eq!(make_result(true, true).verification_outcome(), VerificationOutcome::Verified);
}

#[test]
fn compact_planner_snapshot_exposes_known_interaction_state() {
    let mut control = make_el("AXButton", Some("Rectangle"));
    control.actions = vec!["AXPress".into()];
    control.selected = Some(true);
    control.checked = Some(false);
    let snapshot = make_snapshot(vec![control]);

    let prompt = format_compact_snapshot(&snapshot);
    assert!(prompt.contains("selected=true"));
    assert!(prompt.contains("checked=false"));
    assert!(prompt.contains("role=AXButton") || prompt.contains("AXButton"));
}

#[test]
fn mouse_actions_are_reversible() {
    assert_eq!(
        PolicyEngine::classify(ActionType::MouseClick),
        RiskTier::Reversible
    );
    assert_eq!(
        PolicyEngine::classify(ActionType::MouseDrag),
        RiskTier::Reversible
    );
}

#[test]
fn weak_ax_tree_detection_ignores_window_chrome() {
    let snap = make_snapshot(vec![
        make_el("AXWindow", Some("Excalidraw")),
        make_el("AXCloseButton", None),
        make_el("AXMinimizeButton", None),
        make_el("AXFullScreenButton", None),
        make_el("AXButton", Some("Share")),
    ]);
    assert_eq!(count_interactive_elements(&snap), 1);
}

#[test]
fn ocr_prompt_injection_renders_center_coordinates() {
    let snap = make_snapshot(vec![]);
    let cap = VisionCapture {
        ocr_elements: vec![OcrElement {
            text: "Create new post".into(),
            x: 100.0,
            y: 200.0,
            width: 80.0,
            height: 20.0,
        }],
        image_base64: None,
        window_width: 1200.0,
        window_height: 800.0,
        window_x: 0.0,
        window_y: 0.0,
        image_pixel_width: 0.0,
        image_pixel_height: 0.0,
    };

    let prompt = Planner::<agent_core::llm::OpenAiCompatClient>::build_user_prompt_with_ocr(
        "Click create new post",
        StatePayload::Full(&snap),
        Some(&cap),
        None,
    )
    .expect("prompt builds");

    assert!(prompt.contains("<OCR_VISIBLE_TEXT>"));
    assert!(prompt.contains("Create new post"));
    assert!(prompt.contains("\"cx\":140"));
    assert!(prompt.contains("\"cy\":210"));
}

#[test]
fn extract_write_payload_handles_app_prefix_and_asr_right() {
    assert_eq!(
        agent_core::router::extract_write_payload("in Notion, write hello").as_deref(),
        Some("hello")
    );
    assert_eq!(
        agent_core::router::extract_write_payload("And notion right, hello.").as_deref(),
        Some("hello")
    );
    assert_eq!(
        agent_core::router::extract_write_payload("Right hello in notion.").as_deref(),
        Some("hello")
    );
}

#[test]
fn macro_cache_records_and_replays_by_bundle_and_intent() {
    use agent_core::macro_cache::MacroCache;
    use agent_core::schema::{Action, ActionTarget};
    let tmp = std::env::temp_dir().join("mac_agent_macro_test.json");
    let _ = std::fs::remove_file(&tmp);
    let mut cache = MacroCache::load(tmp.clone());
    let act = Action {
        id: "m1".into(),
        action: ActionType::PressShortcut,
        target: ActionTarget::None,
        params: Default::default(),
        preconditions: Default::default(),
        expected_result: Default::default(),
    };
    cache.record("notion.id", "Create a new page", vec![act]);
    let found = cache.lookup("notion.id", "create a new page!");
    assert!(found.is_some());
    assert_eq!(found.unwrap().len(), 1);
    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn shortcut_policy_blocks_unsupported_app_shortcuts() {
    use agent_core::policy::validate_app_shortcut;
    assert!(validate_app_shortcut("command+n", Some("com.apple.Safari")).is_some());
    assert!(validate_app_shortcut("command+s", Some("com.apple.Safari")).is_some());
    assert!(validate_app_shortcut("command+t", Some("com.apple.Safari")).is_none());
    assert!(validate_app_shortcut("command+n", Some("com.apple.TextEdit")).is_none());
    assert!(validate_app_shortcut("command+k", Some("com.apple.Safari")).is_some());
}

#[test]
fn natural_field_write_extracts_subject_and_payload() {
    let (hint, payload) = agent_core::router::extract_write_with_field(
        "I want the subject of the new message to be Hi, I'm Romany",
    )
    .expect("should match");
    assert_eq!(hint.as_deref(), Some("subject"));
    assert_eq!(payload, "Hi, I'm Romany");
}

#[test]
fn visual_vlm_predictor_skips_labeled_ax_and_triggers_on_spatial_or_missing() {
    use agent_core::planner::needs_visual_vlm;
    let snap = make_snapshot(vec![
        make_el("AXButton", Some("Compose")),
        make_el("AXButton", Some("Inbox")),
        make_el("AXButton", Some("Sent")),
        make_el("AXButton", Some("Drafts")),
        make_el("AXTextField", Some("Search")),
    ]);
    assert!(!needs_visual_vlm("Click Compose", &snap, None));
    assert!(needs_visual_vlm(
        "Click the button next to my profile",
        &snap,
        None
    ));
    assert!(needs_visual_vlm("Click the trash icon", &snap, None));

    let vscode = make_snapshot(vec![make_el("AXButton", Some("Split Terminal"))]);
    assert!(needs_visual_vlm(
        "Open a new tab and click Compose after you open it",
        &vscode,
        None
    ));

    let prompt = Planner::<agent_core::llm::OpenAiCompatClient>::build_user_prompt(
        "Click Compose",
        StatePayload::Full(&snap),
        None,
    )
    .expect("prompt builds");
    assert!(prompt.contains("No screenshot, OCR elements, or numbered SOM targets"));
}

#[test]
fn planner_limits_each_turn_to_one_action_before_reobservation() {
    use agent_core::planner::{limit_plan_to_next_action, PlannerPlan};
    use agent_core::schema::{Action, ActionTarget, ActionType, ExpectedResult, Precondition};

    let action = Action {
        id: "open_site".into(),
        action: ActionType::OpenUrl,
        target: ActionTarget::None,
        params: Default::default(),
        preconditions: Precondition::default(),
        expected_result: ExpectedResult::default(),
    };
    let mut plan = PlannerPlan {
        done: false,
        summary: "Open the site, then interact with it".into(),
        actions: vec![action.clone(), action],
        watch_condition: None,
        searches: Vec::new(),
        verify_search: None,
    };

    limit_plan_to_next_action(&mut plan);

    assert_eq!(plan.actions.len(), 1);
}

#[test]
fn line_dsl_opens_only_supported_macos_user_folders() {
    use agent_core::planner::parse_line_dsl_plan;
    use agent_core::schema::{ActionTarget, ActionType};

    let plan = parse_line_dsl_plan("open_folder downloads").expect("folder command parses");
    assert_eq!(plan.actions.len(), 1);
    assert_eq!(plan.actions[0].action, ActionType::OpenFolder);
    assert_eq!(plan.actions[0].target, ActionTarget::None);
    assert_eq!(
        plan.actions[0]
            .params
            .get("folder")
            .and_then(|v| v.as_str()),
        Some("downloads")
    );

    assert!(parse_line_dsl_plan("open_folder /Volumes/Local/Downloads").is_none());
}

#[test]
fn phonetic_lm_disambiguates_right_write_and_screen_names() {
    use agent_core::phonetic_lm::PhoneticLm;
    let lm = PhoneticLm::new();
    assert_eq!(lm.disambiguate("right hello", &[]), "write hello");
    assert_eq!(lm.disambiguate("right high", &[]), "write hi");
    assert_eq!(
        lm.disambiguate("click right arrow", &[]),
        "click right arrow"
    );
    assert_eq!(
        lm.disambiguate("Hi, I'm Romani", &["Romany Refaat".to_string()]),
        "Hi, I'm Romany"
    );
}

#[test]
fn som_target_resolves_to_box_center_and_rejects_unknown_index() {
    use agent_core::planner::resolve_som_targets;
    use agent_core::schema::{Action, ActionTarget, ActionType, ExpectedResult, Precondition};

    let cap = VisionCapture {
        ocr_elements: vec![
            OcrElement {
                text: "Compose".into(),
                x: 10.0,
                y: 20.0,
                width: 100.0,
                height: 40.0,
            },
            OcrElement {
                text: "[box]".into(),
                x: 300.0,
                y: 400.0,
                width: 50.0,
                height: 50.0,
            },
        ],
        image_base64: None,
        window_width: 1200.0,
        window_height: 800.0,
        window_x: 0.0,
        window_y: 0.0,
        image_pixel_width: 0.0,
        image_pixel_height: 0.0,
    };

    let mut actions = vec![Action {
        id: "click_som_2".into(),
        action: ActionType::MouseClick,
        target: ActionTarget::Som { index: 2 },
        params: Default::default(),
        preconditions: Precondition::default(),
        expected_result: ExpectedResult::default(),
    }];
    resolve_som_targets(&mut actions, Some(&cap)).expect("som 2 resolves");
    assert_eq!(
        actions[0].target,
        ActionTarget::Coordinates { x: 325.0, y: 425.0 }
    );
    let mut no_ocr = actions.clone();
    no_ocr[0].target = ActionTarget::Som { index: 1 };
    assert!(resolve_som_targets(&mut no_ocr, None).is_err());

    let mut bad = vec![Action {
        id: "click_som_99".into(),
        action: ActionType::MouseClick,
        target: ActionTarget::Som { index: 99 },
        params: Default::default(),
        preconditions: Precondition::default(),
        expected_result: ExpectedResult::default(),
    }];
    assert!(resolve_som_targets(&mut bad, Some(&cap)).is_err());
}

#[test]
fn prompt_omits_massive_ax_tree_and_keeps_header_and_focused() {
    let mut focused = make_el("AXTextField", Some("Subject"));
    focused.focused = true;
    let snap = make_snapshot(vec![
        make_el("AXButton", Some("UnfocusedButtonOne")),
        make_el("AXButton", Some("UnfocusedButtonTwo")),
        focused,
    ]);
    let prompt = Planner::<agent_core::llm::OpenAiCompatClient>::build_user_prompt_with_ocr(
        "Type hello",
        StatePayload::Full(&snap),
        None,
        None,
    )
    .expect("prompt builds");

    assert!(prompt.contains("focused="));
    assert!(prompt.contains("Subject"));
    assert!(prompt.contains("<ACTIONABLE_AX_ELEMENTS>"));
    assert!(prompt.contains("UnfocusedButtonOne"));
    assert!(prompt.contains("UnfocusedButtonTwo"));
}

#[test]
fn filler_utterances_are_filtered_out() {
    use agent_core::voice::is_filler_utterance;
    assert!(is_filler_utterance("Yeah, maybe."));
    assert!(is_filler_utterance("um okay"));
    assert!(is_filler_utterance("Hold on"));
    assert!(is_filler_utterance("uh"));
    assert!(!is_filler_utterance("Click Compose"));
    assert!(!is_filler_utterance("Open Safari"));
}

#[test]
fn command_splitter_parses_split_and_cant_split_json() {
    use agent_core::llm::{CommandSplitter, CommandStepStrategy};

    let ok = CommandSplitter::parse_split_json(
        r#"{"can_split": true, "steps": ["open Safari", "open github.com"]}"#,
    )
    .expect("should split");
    assert_eq!(ok, vec!["open Safari", "open github.com"]);

    assert!(CommandSplitter::parse_split_json(r#"{"can_split": false, "steps": []}"#).is_none());

    assert!(CommandSplitter::parse_split_json(
        r#"{"can_split": true, "steps": ["only one step"]}"#
    )
    .is_none());

    let plan = CommandSplitter::parse_split_plan_json(
        r#"{"can_split":true,"steps":[{"instruction":"open a browser","strategy":"function"},{"instruction":"click the requested control","strategy":"visual"}]}"#,
    )
    .expect("should parse classified steps");
    assert_eq!(plan.len(), 2);
    assert_eq!(plan[0].strategy, CommandStepStrategy::Function);
    assert_eq!(plan[1].strategy, CommandStepStrategy::Visual);
}

#[test]
fn actionable_ax_prompt_is_small_and_includes_grounding_fields() {
    let mut compose = make_el("AXButton", Some("Compose"));
    compose.id = "gmail_compose".into();
    compose.label = Some("Compose".into());
    compose.actions = vec!["AXPress".into()];
    compose.bounds = Some(agent_core::schema::Rect {
        x: 24.0,
        y: 30.0,
        width: 110.0,
        height: 40.0,
    });
    let mut unrelated = make_el("AXButton", Some("Archive"));
    unrelated.id = "gmail_archive".into();
    let snap = make_snapshot(vec![compose, unrelated]);

    let prompt = Planner::<agent_core::llm::OpenAiCompatClient>::build_user_prompt(
        "Click Compose",
        StatePayload::Full(&snap),
        None,
    )
    .expect("prompt builds");

    assert!(prompt.contains("<ACTIONABLE_AX_ELEMENTS>"));
    assert!(prompt.contains("gmail_compose"));
    assert!(prompt.contains("AXButton"));
    assert!(prompt.contains("Compose"));
    assert!(prompt.contains("press"));
    let compose_pos = prompt.find("gmail_compose").expect("compose present");
    let archive_pos = prompt
        .find("gmail_archive")
        .expect("archive kept in shortlist");
    assert!(
        compose_pos < archive_pos,
        "matching element should rank first"
    );
}

#[test]
fn image_planner_prompt_declares_the_attached_screenshot_geometry() {
    let snap = make_snapshot(vec![]);
    let capture = VisionCapture {
        ocr_elements: vec![],
        image_base64: Some("encoded-image".into()),
        window_width: 676.0,
        window_height: 848.0,
        window_x: 100.0,
        window_y: 200.0,
        image_pixel_width: 1352.0,
        image_pixel_height: 1696.0,
    };

    let prompt = Planner::<agent_core::llm::OpenAiCompatClient>::build_user_prompt_with_image(
        "Click the Compose button",
        StatePayload::Full(&snap),
        &capture,
        None,
    )
    .expect("prompt builds");

    assert!(prompt.contains("<SCREENSHOT_GEOMETRY>"));
    assert!(prompt.contains("coordinate_space=image_pixels_top_left"));
    assert!(prompt.contains("image=1352x1696"));
    assert!(prompt.contains("window_origin=(100,200)"));
    assert!(prompt.contains("screenshot is attached"));
}

#[test]
fn compose_click_requires_matching_ax_or_grounded_screenshot_coordinates() {
    use agent_core::planner::{resolve_visual_coordinates, validate_grounded_actions};
    use agent_core::schema::{Action, ActionTarget, ActionType, ExpectedResult, Precondition};

    let mut compose = make_el("AXButton", Some("Compose"));
    compose.id = "gmail_compose".into();
    compose.actions = vec!["AXPress".into()];
    let snap = make_snapshot(vec![compose]);
    let mut press = Action {
        id: "press_compose".into(),
        action: ActionType::PressElement,
        target: ActionTarget::ElementId {
            id: "gmail_compose".into(),
        },
        params: Default::default(),
        preconditions: Precondition::default(),
        expected_result: ExpectedResult::default(),
    };
    assert!(validate_grounded_actions(
        std::slice::from_mut(&mut press),
        "Click the Compose button in Gmail",
        &snap,
        None
    )
    .is_ok());

    let mut guessed = Action {
        id: "guessed_compose".into(),
        action: ActionType::MouseClick,
        target: ActionTarget::Coordinates { x: 100.0, y: 50.0 },
        params: Default::default(),
        preconditions: Precondition::default(),
        expected_result: ExpectedResult::default(),
    };
    assert!(validate_grounded_actions(
        std::slice::from_mut(&mut guessed),
        "Click the Compose button in Gmail",
        &snap,
        None
    )
    .is_err());

    let mut screenshot_target = make_el("AXButton", Some("Archive"));
    screenshot_target.id = "archive".into();
    let screenshot_snap = make_snapshot(vec![screenshot_target]);
    let screenshot = VisionCapture {
        ocr_elements: vec![OcrElement {
            text: "[box]".into(),
            x: 190.0,
            y: 240.0,
            width: 20.0,
            height: 20.0,
        }],
        image_base64: Some("encoded-image".into()),
        window_width: 676.0,
        window_height: 848.0,
        window_x: 100.0,
        window_y: 200.0,
        image_pixel_width: 1352.0,
        image_pixel_height: 1696.0,
    };
    let mut screenshot_click = Action {
        id: "screenshot_compose".into(),
        action: ActionType::MouseClick,
        target: ActionTarget::Coordinates { x: 200.0, y: 100.0 },
        params: Default::default(),
        preconditions: Precondition::default(),
        expected_result: ExpectedResult::default(),
    };
    resolve_visual_coordinates(std::slice::from_mut(&mut screenshot_click), &screenshot)
        .expect("pixel coordinates map to screen points");
    assert_eq!(
        screenshot_click.target,
        ActionTarget::Coordinates { x: 200.0, y: 250.0 }
    );
    assert_eq!(
        screenshot_click.params["grounding_source"],
        serde_json::json!("screenshot_pixels")
    );
    assert!(validate_grounded_actions(
        std::slice::from_mut(&mut screenshot_click),
        "Click the Compose button in Gmail",
        &screenshot_snap,
        Some(&screenshot)
    )
    .is_ok());
}

#[test]
fn weak_ax_login_triggers_visual_and_dsl_preserves_done_and_bare_domains() {
    use agent_core::llm::VlmClient;
    use agent_core::planner::{needs_visual_vlm, parse_line_dsl_plan};
    use agent_core::policy::validate_app_shortcut;

    let mut antigravity_snap = make_snapshot(vec![make_el("AXWebArea", None)]);
    antigravity_snap.bundle_id = "com.google.antigravity".into();
    assert!(needs_visual_vlm(
        "log me into antigravity with this account refaatromany641@gmail.com",
        &antigravity_snap,
        None
    ));

    let typed = parse_line_dsl_plan("type focused I am done").expect("parses type");
    assert!(!typed.done);
    assert_eq!(
        typed.actions[0].params.get("text").and_then(|v| v.as_str()),
        Some("I am done")
    );

    let url_plan = parse_line_dsl_plan("open youtube.com").expect("parses bare domain");
    assert_eq!(url_plan.actions[0].action, ActionType::OpenUrl);
    assert_eq!(
        url_plan.actions[0]
            .params
            .get("url")
            .and_then(|v| v.as_str()),
        Some("https://youtube.com")
    );

    assert!(validate_app_shortcut("down", Some("com.apple.Safari")).is_none());
    assert!(validate_app_shortcut("backspace", Some("com.apple.Safari")).is_none());
    assert!(validate_app_shortcut("command+k", Some("notion.id")).is_none());

    if std::env::var("VLM_MODEL")
        .map(|v| v.trim().is_empty())
        .unwrap_or(true)
    {
        assert!(VlmClient::from_env().is_none());
    }
}

#[test]
fn line_dsl_watch_is_a_non_terminal_monitor_request() {
    let plan = agent_core::planner::parse_line_dsl_plan("watch until the page shows a new message")
        .expect("watch directive should parse");
    assert!(!plan.done);
    assert!(plan.actions.is_empty());
    assert_eq!(
        plan.watch_condition.as_deref(),
        Some("until the page shows a new message")
    );
}

#[test]
fn ui_tars_can_watch_and_click_unlabelled_coordinates() {
    let capture = VisionCapture {
        ocr_elements: vec![],
        image_base64: None,
        window_x: 100.0,
        window_y: 50.0,
        window_width: 800.0,
        window_height: 600.0,
        image_pixel_width: 800.0,
        image_pixel_height: 600.0,
    };

    let watch = agent_core::ui_tars::parse_ui_tars_response(
        "watch until the other participant changes the screen",
        &capture,
        &[],
    )
    .expect("watch directive should parse");
    assert!(matches!(
        watch,
        agent_core::ui_tars::UiTarsDecision::Watch(condition)
            if condition == "until the other participant changes the screen"
    ));

    let click = agent_core::ui_tars::parse_ui_tars_response("click 500 500", &capture, &[])
        .expect("normalized coordinates should parse");
    match click {
        agent_core::ui_tars::UiTarsDecision::Execute(action) => match action.target {
            agent_core::schema::ActionTarget::Coordinates { x, y } => {
                assert!((x - 500.0).abs() < 0.001);
                assert!((y - 350.0).abs() < 0.001);
            }
            other => panic!("expected coordinate target, got {other:?}"),
        },
        other => panic!("expected an executable click, got {other:?}"),
    }
}

#[test]
fn deterministic_splitter_classifies_spatial_steps_by_the_whole_instruction() {
    use agent_core::llm::{CommandSplitter, CommandStepStrategy};

    let plan = CommandSplitter::deterministic_split_clauses(
        "open Excalidraw and create a diagram on the canvas",
    )
    .expect("explicit conjunctions should split");
    assert_eq!(plan.len(), 2);
    assert_eq!(plan[0].strategy, CommandStepStrategy::Function);
    assert_eq!(plan[1].strategy, CommandStepStrategy::Visual);

    let mixed = CommandSplitter::deterministic_split_clauses("open Safari and click Compose")
        .expect("explicit conjunctions should split");
    assert_eq!(mixed[0].strategy, CommandStepStrategy::Function);
    assert_eq!(mixed[1].strategy, CommandStepStrategy::Planner);

    let parsed = CommandSplitter::parse_split_plan_lines(
        "open Excalidraw\ncreate a diagram on the canvas\nwrite a short title",
    )
    .expect("line plan should parse");
    assert_eq!(parsed[0].strategy, CommandStepStrategy::Function);
    assert_eq!(parsed[1].strategy, CommandStepStrategy::Visual);
    assert_eq!(parsed[2].strategy, CommandStepStrategy::Planner);
}

#[test]
fn untagged_json_split_steps_use_the_same_semantic_default_classifier() {
    use agent_core::llm::{CommandSplitter, CommandStepStrategy};

    let plan = CommandSplitter::parse_split_plan_json(
        r#"{"can_split":true,"steps":["open Excalidraw","create a diagram on the canvas"]}"#,
    )
    .expect("multi-step JSON should parse");
    assert_eq!(plan[0].strategy, CommandStepStrategy::Function);
    assert_eq!(plan[1].strategy, CommandStepStrategy::Visual);

    let object_steps = CommandSplitter::parse_split_plan_json(
        r#"{"can_split":true,"steps":[{"instruction":"open Excalidraw"},{"instruction":"create a diagram in the canvas"}]}"#,
    )
    .expect("object-form steps without an explicit strategy should be classified");
    assert_eq!(object_steps[0].strategy, CommandStepStrategy::Function);
    assert_eq!(object_steps[1].strategy, CommandStepStrategy::Visual);
}
