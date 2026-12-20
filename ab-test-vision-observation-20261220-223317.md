# Vision observation A/B test — 20261220-223317

- Branch: action-programming-language
- Commit: 6dcfc202ebef4b932f36a286ef63d16d3e71d5f3
- Provider: omlx
- Planner model: qwen4
- Vision model: qwen4
- Command splitting: disabled for both trials
- Task: Using the vision model, extend the existing API diagram into a comprehensive beginner-friendly explanation of how to write Python API requests. Include GET and POST, endpoint URLs, headers, JSON request bodies, response JSON, HTTP status codes, and a short Python requests.get example.

## Trial A — screenshot only

- Mode: VLM_OBSERVATION_MODE=screenshot_only
- AX tree sent to vision model: no
- OCR targets sent to vision model: no
- Process exit code: 0
- Last outcome line: [Voice] Outcome: completed=false steps=1 replans=0 summary=The Visual planner repeatedly reported completion without the required verified UI progress for: Using the vision model, extend the existing API diagram into a comprehensive beginner-friendly explanation of how to write Python API requests. Include GET and POST, endpoint URLs, headers, JSON request bodies, response JSON, HTTP status codes, and a short Python requests.get example.
- Full log: ab-test-vision-observation-20261220-223317/A-screenshot-only.log
- Native output: ab-test-vision-observation-20261220-223317/A-screenshot-only-native-output.log
- Trace: ab-test-vision-observation-20261220-223317/A-screenshot-only-trace.jsonl
- Timings: ab-test-vision-observation-20261220-223317/A-screenshot-only-timings.jsonl

## Trial B — screenshot + OCR + AX

- Mode: VLM_OBSERVATION_MODE=full
- AX tree sent to vision model: yes
- OCR targets sent to vision model: yes
- Process exit code: 0
- Last outcome line: [Voice] Outcome: completed=true steps=33 replans=1 summary=UI-TARS reported the task complete
- Full log: ab-test-vision-observation-20261220-223317/B-screenshot-ocr-ax.log
- Native output: ab-test-vision-observation-20261220-223317/B-screenshot-ocr-ax-native-output.log
- Trace: ab-test-vision-observation-20261220-223317/B-screenshot-ocr-ax-trace.jsonl
- Timings: ab-test-vision-observation-20261220-223317/B-screenshot-ocr-ax-timings.jsonl

## Interpretation

Compare visible deliverables, verified content-changing actions, visual checkpoints, action count, planner/VLM latency, retries, and false completion. Inspect the actual UI result; do not rely only on the model's completion summary.

**Baseline control:** Trial B is comparable only if the application is restored to the exact same starting state after Trial A (same scene, app/window, zoom, and visible panels).
