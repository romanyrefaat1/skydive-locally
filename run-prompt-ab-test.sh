#!/bin/bash
set -euo pipefail

# Run from the repository root.
REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null)" || {
  echo "Error: run this inside your skydive-locally Git repository."
  exit 1
}
cd "$REPO_ROOT"

BRANCH="action-programming-language"
BASELINE_COMMIT="809da6e9a1"

# Configuration: override these when running the script.
BASE_URL="${PLANNER_URL:-http://127.0.0.1:8000}"
MODEL="${VLM_MODEL:-qwen4}"
IMAGE="${1:-}"
TASK="${2:-Open Excalidraw and draw a simple diagram explaining APIs for a beginner. Show how a client communicates with a server through an API.}"
OUT="ab-test-$(date +%Y%m%d-%H%M%S).md"

if [[ -z "$IMAGE" || ! -f "$IMAGE" ]]; then
  echo "Usage: $0 /path/to/screenshot.png [task]"
  echo ""
  echo "Example:"
  echo "$0 ~/Desktop/excalidraw.png"
  exit 1
fi

CURRENT_BRANCH="$(git branch --show-current)"
if [[ "$CURRENT_BRANCH" != "$BRANCH" ]]; then
  echo "Warning: current branch is '$CURRENT_BRANCH', not '$BRANCH'."
  echo "The current prompt will be extracted from your checked-out files."
fi

export BASE_URL MODEL IMAGE TASK OUT
export AX_IDS="${AX_IDS:-}"
export TARGET_NUMBERS="${TARGET_NUMBERS:-}"
export TARGETS="${TARGETS:-}"
export AX_CONTROLS="${AX_CONTROLS:-}"
export OMLX_API_KEY="${OMLX_API_KEY:-}"

python3 <<'PY'
import os, re, json, base64, time, urllib.request, urllib.error
from pathlib import Path
from datetime import datetime

root = Path.cwd()
ui_path = root / "core/src/ui_tars.rs"
llm_path = root / "core/src/llm.rs"

if not ui_path.exists() or not llm_path.exists():
    raise SystemExit("Could not find core/src/ui_tars.rs and core/src/llm.rs")

ui = ui_path.read_text()
image_path = Path(os.environ["IMAGE"]).expanduser()
base_url = os.environ["BASE_URL"].rstrip("/")
model = os.environ["MODEL"]
task = os.environ["TASK"]
out_path = Path(os.environ["OUT"])

def extract(pattern, source, name):
    m = re.search(pattern, source, re.S)
    if not m:
        raise SystemExit(f"Could not extract {name} from current source.")
    return m.group(1)

# 1. Exact original system prompt from the pre-grammar baseline commit.
import subprocess
old_source = subprocess.check_output(
    ["git", "show", "809da6e9a1:core/src/ui_tars.rs"],
    text=True
)
old_prompt = extract(
    r'pub const SYSTEM_PROMPT:\s*&str\s*=\s*r#"(.*?)"#;',
    old_source,
    "baseline SYSTEM_PROMPT"
)

# 2. Exact current prompt, built the same way as build_system_prompt(false).
prefix_raw = extract(
    r'const SYSTEM_PROMPT_PREFIX:\s*&str\s*=\s*"((?:\\.|[^"\\])*)";',
    ui,
    "SYSTEM_PROMPT_PREFIX"
)
prefix = json.loads('"' + prefix_raw + '"')

local_prompt = extract(
    r'const LOCAL_SYSTEM_PROMPT:\s*&str\s*=\s*r#"(.*?)"#;',
    ui,
    "LOCAL_SYSTEM_PROMPT"
)

commands_block = extract(
    r'const SCRIPT_COMMANDS:\s*&\[ScriptCommandSpec\]\s*=\s*&\[(.*?)\];',
    ui,
    "SCRIPT_COMMANDS"
)
commands = re.findall(r'syntax:\s*"((?:\\.|[^"\\])*)"', commands_block)
if not commands:
    raise SystemExit("Could not extract the current script command reference.")
command_reference = "; ".join(json.loads('"' + x + '"') for x in commands)

current_prompt = (
    prefix + "\n\n" +
    local_prompt.replace("{SCRIPT_COMMANDS}", command_reference)
)

# Qwen3's /no_think prefix is added by the application only for this model.
if "qwen3-1.7b-mlx-4bit" in model.lower().replace("_", "-"):
    old_prompt = "/no_think\n" + old_prompt
    current_prompt = "/no_think\n" + current_prompt

# Build the same user prompt structure as build_action_prompt().
normalized_task = " ".join(task.split())
user_prompt = f"Task: {normalized_task}\nTargets: {os.environ.get('TARGETS', '')}"
ax_controls = os.environ.get("AX_CONTROLS", "").strip()
if ax_controls:
    user_prompt += f"\nAXControls: {ax_controls}"

# Dynamic grammar: same grammar structure as build_action_grammar(),
# with optional current AX IDs and OCR target numbers supplied by environment.
ax_ids = [x.strip() for x in os.environ.get("AX_IDS", "").split(",") if x.strip()]
target_numbers = [
    x.strip() for x in os.environ.get("TARGET_NUMBERS", "").split(",") if x.strip()
]

def quoted(s):
    return json.dumps(s)

rules = []
commands = []

if ax_ids:
    rules.append("ax_id ::= " + " | ".join(quoted(x) for x in ax_ids))
    rules.append('press_command ::= "press " ax_id')
    commands.append("press_command")

if target_numbers:
    targets = " | ".join(quoted(x) for x in target_numbers)
    rules.append("target_number ::= " + targets)
    rules.append(
        'click_target_command ::= ("click " | "double " | "right ") target_number'
    )
    rules.append(
        'drag_targets_command ::= "drag " target_number " " target_number'
    )
    commands += ["click_target_command", "drag_targets_command"]

rules += [
    'click_coordinates_command ::= ("click " | "double " | "right ") coordinate " " coordinate',
    'drag_coordinates_command ::= "drag " coordinate " " coordinate " " coordinate " " coordinate',
    'circle_command ::= "circle " coordinate " " coordinate " " coordinate " " coordinate',
    'scroll_command ::= "scroll " ("up" | "down")',
    'key_command ::= "key " line_text',
    'type_command ::= "type " line_text',
    'wait_command ::= "wait" (" " unsigned_number)?',
    'check_command ::= ("check visual " | "check ax ") quoted_text',
    'done_command ::= "done" (" " line_text)?',
]
commands += [
    "click_coordinates_command",
    "drag_coordinates_command",
    "circle_command",
    "scroll_command",
    "key_command",
    "type_command",
    "wait_command",
    "done_command",
    "check_command",
]
rules.append("script_command ::= " + " | ".join(commands))

grammar = r'''root ::= script | one_shot
script ::= script_line ("\n" script_line)*
script_line ::= script_command | comment
comment ::= "#" [^\n\r]*
one_shot ::= "reply " reply_text | "ask " line_text | "watch " line_text | "tier1" (" " line_text)?
reply_text ::= [^]+
coordinate ::= "0" | [1-9] [0-9]{0,2} | "1000"
unsigned_number ::= [0-9]+ ("." [0-9]+)?
line_text ::= [^\n\r]+
quoted_text ::= ["] [^"\n\r]* ["]
''' + "\n".join(rules)

image_b64 = base64.b64encode(image_path.read_bytes()).decode()
image_url = "data:image/jpeg;base64," + image_b64

# Save the exact prompts used so the experiment is reproducible.
prompt_dir = out_path.with_suffix("")
prompt_dir.mkdir(exist_ok=True)
(prompt_dir / "baseline-system-prompt.txt").write_text(old_prompt)
(prompt_dir / "current-system-prompt.txt").write_text(current_prompt)
(prompt_dir / "user-prompt.txt").write_text(user_prompt)
(prompt_dir / "grammar.gbnf").write_text(grammar)

tests = [
    ("1. Baseline prompt / no grammar", old_prompt, False),
    ("2. Baseline prompt / grammar", old_prompt, True),
    ("3. Current prompt / no grammar", current_prompt, False),
    ("4. Current prompt / grammar", current_prompt, True),
]

def request_test(name, system_prompt, use_grammar):
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": [
                {"type": "text", "text": user_prompt},
                {"type": "image_url", "image_url": {"url": image_url}}
            ]}
        ],
        "temperature": 0.0,
        "max_tokens": 512,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False}
    }

    if use_grammar:
        body["structured_outputs"] = {"grammar": grammar}

    data = json.dumps(body).encode()
    req = urllib.request.Request(
        base_url + "/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    api_key = os.environ.get("OMLX_API_KEY", "").strip()
    if api_key:
        req.add_header("Authorization", "Bearer " + api_key)

    start = time.time()
    try:
        with urllib.request.urlopen(req, timeout=300) as response:
            raw = response.read().decode()
            status = response.status
        elapsed = time.time() - start
        result = json.loads(raw)

        choice = (result.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        content = message.get("content", "")
        finish_reason = choice.get("finish_reason")
        usage = result.get("usage", {})

        return {
            "name": name,
            "grammar": use_grammar,
            "http_status": status,
            "elapsed_seconds": round(elapsed, 3),
            "output": content,
            "finish_reason": finish_reason,
            "usage": usage,
            "error": None,
        }
    except urllib.error.HTTPError as e:
        return {
            "name": name,
            "grammar": use_grammar,
            "http_status": e.code,
            "elapsed_seconds": round(time.time() - start, 3),
            "output": "",
            "error": e.read().decode(errors="replace"),
        }
    except Exception as e:
        return {
            "name": name,
            "grammar": use_grammar,
            "http_status": None,
            "elapsed_seconds": round(time.time() - start, 3),
            "output": "",
            "error": repr(e),
        }

with out_path.open("w") as f:
    f.write("# Skydive prompt / grammar A/B test\n\n")
    f.write(f"- Date: {datetime.now().isoformat()}\n")
    f.write(f"- Model: `{model}`\n")
    f.write(f"- Endpoint: `{base_url}`\n")
    f.write(f"- Image: `{image_path}`\n")
    f.write(f"- Task: {task}\n")
    f.write(f"- Baseline commit: `{os.environ.get('BASELINE_COMMIT', '809da6e9a1')}`\n")
    f.write(f"- Current Git HEAD: `{subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip()}`\n")
    f.write(f"- Dynamic AX IDs: {len(ax_ids)}\n")
    f.write(f"- Dynamic target numbers: {len(target_numbers)}\n")
    f.write("\n> All four tests use the same screenshot, task, model, temperature, and token limit.\n")
    f.write("> The grammar tests use the current grammar implementation. AX IDs and OCR target numbers are only constrained if supplied through AX_IDS and TARGET_NUMBERS.\n")

    for name, prompt, use_grammar in tests:
        print(f"\nRunning {name} ...", flush=True)
        result = request_test(name, prompt, use_grammar)
        f.write(f"\n---\n\n## {name}\n\n")
        f.write(f"- Grammar: `{use_grammar}`\n")
        f.write(f"- HTTP status: `{result.get('http_status')}`\n")
        f.write(f"- Time: `{result.get('elapsed_seconds')}s`\n")
        f.write(f"- Finish reason: `{result.get('finish_reason', 'unknown')}`\n")
        if result.get("usage"):
            f.write(f"- Usage: `{json.dumps(result['usage'])}`\n")
        if result.get("error"):
            f.write("\n### Error\n\n```text\n" + result["error"] + "\n```\n")
        else:
            f.write("\n### Model output\n\n```text\n" + result.get("output", "") + "\n```\n")
        f.flush()
        print(f"  HTTP={result.get('http_status')} "
              f"time={result.get('elapsed_seconds')}s "
              f"output={result.get('output', '')[:100]!r}", flush=True)

print(f"\nFinished. Results saved to: {out_path}")
print(f"Exact prompts and grammar saved under: {prompt_dir}/")
PY
