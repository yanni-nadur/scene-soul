# Character Chat Suite

Local character chat app powered by Ollama (chat) + Automatic1111 Stable Diffusion API (images).

## How To Run (Windows)

### 1) Prerequisites

Install these first:

- Python 3.10+ (with `py` launcher available in terminal)
- [Ollama](https://ollama.com/)
- GPU-ready Automatic1111 WebUI (NVIDIA setup recommended for good performance)

### 2) Required services and models

Before launching the suite, ensure:

- Ollama is running on `http://127.0.0.1:11434`
- The chat model configured in `app/config.yaml` exists in Ollama
- Stable Diffusion WebUI can run with API enabled on `http://127.0.0.1:7860`
- At least one SD checkpoint (`.safetensors` or compatible) exists in A1111 `models/Stable-diffusion`

Helpful commands:

```powershell
ollama pull richardyoung/qwen3-14b-abliterated:Q4_K_M
```

If you change model names, update `app/config.yaml` (`ollama.model`, optional `ollama.fallback_model`).

### 3) One-click start (recommended)

From the repo root:

```powershell
.\start.bat
```

What `start.bat` does:

- Creates `app/.venv` if missing
- Installs `app/requirements.txt`
- Checks Ollama connectivity
- Starts A1111 if needed and waits for API readiness
- Opens only the Character Chat app URL: `http://127.0.0.1:9999`

Note: Stable Diffusion UI is not auto-opened in browser; it still runs in the background API window.

### 4) Manual run (optional)

If you prefer running components yourself:

1. Start Ollama.
2. Start A1111 (API enabled, port `7860`).
3. Run backend:

```powershell
cd app
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 9999
```

4. Open `http://127.0.0.1:9999`.

### 5) Verify everything is healthy

From repo root:

```powershell
app\.venv\Scripts\python.exe app\scripts\verify_setup.py
```

Expected checks:

- Ollama: OK
- A1111 API: OK
- Character Chat: OK

### 6) First-run notes for new machines

- First A1111 startup can take several minutes.
- Model files are large and typically not committed to Git; copy/download them on each machine.
- If your local setup has a separate existing A1111 install, `start.bat` may reuse its venv via junction.
- Keep the launcher terminal open while using the app; `Ctrl+C` stops the backend.

### 7) Common issues

- **`A1111 did not become ready`**  
  Open the A1111 terminal window and resolve extension/model/venv errors, then rerun `.\start.bat`.

- **`WARNING: Ollama not reachable`**  
  Start Ollama desktop/service and rerun launcher.

- **Port conflict on `9999`**  
  Another backend is already running; close old process or open `http://127.0.0.1:9999`.

- **Images fail but chat works**  
  Usually missing/invalid SD checkpoint or broken A1111 startup. Confirm A1111 API health at `http://127.0.0.1:7860/sdapi/v1/samplers`.

## Chat quality tooling

### Config (`app/config.yaml`)

- `debug.chat_trace_enabled` — structured chat pipeline logs (default `false`)
- `chat.quality_mode` — `fast` (default) or `heavy`
- `chat.deterministic_repair_enabled` — strip rigid templates without extra LLM calls
- `chat.style_filter_history` — drop old contaminated assistant lines from prompt only
- `ollama.unload_before_image` — stays `true` by default (16GB VRAM safety)

### Probe harness (non-destructive default)

```powershell
cd D:\Personal\Programas\character-chat-suite
app\.venv\Scripts\python.exe tools\chat_quality_probe.py --character makima --output reports\baseline-fast.json
```

- Uses isolated sessions under `reports/probe_sessions/` only.
- Real sessions: `--use-real-session --backup reports\backups\manual`

### Session audit / reset

```powershell
app\.venv\Scripts\python.exe tools\session_style_audit.py
app\.venv\Scripts\python.exe tools\reset_contaminated_sessions.py --threshold 30
app\.venv\Scripts\python.exe tools\reset_contaminated_sessions.py --apply --threshold 30
```

### Unit tests

```powershell
app\.venv\Scripts\python.exe tests\test_chat_burst_validation.py
```

### Model A/B

```powershell
app\.venv\Scripts\python.exe tools\model_ab_probe.py
```

Set `ollama.model` in config per model, then run `chat_quality_probe.py` for each.

## Pipeline changes (summary)

- **Fail-closed replies**: invalid model output → retry → deterministic repair → emergency fallback (logged as `final_source`).
- **Makima `first_message`**: short `||` burst style (manual rewrite).
- **Tracing**: `app/backend/chat_trace.py` — observe-only; does not change SSE order or locks.

## Health

`GET /api/health` includes `debug`, `chat_quality`, and `ollama_model_loaded`.

## Sidebar scene tags

The sidebar shows tag groups for **Character appearance**, **Character expression** (ADetailer face-refinement tags + enable toggle), **Character costume**, **Character position**, **Viewer position**, **Scene & camera**, and **Negative image tags** (below **Current Scenario**). Tags are edited inline (add via the field, remove via × with confirmation). Each chip is always **one tag** — sync never stores comma-joined strings. Global quality tags from `stable_diffusion.quality_prefix` in config are applied automatically and are not shown in the UI. **Character expression** tags are sent to ADetailer only (not the base image prompt) and are auto-updated from chat when context sync runs.

Context sync uses deterministic role routing: third-person user narration (`she/he is sitting…`) updates **Character position**; first-person viewer actions (`I kneel…`) update **Viewer position**. LLM output is flattened, rerouted, and merged with rule-based extraction so poses land in the correct bucket.

## Image generation

Image size presets (chat input dropdown) show resolutions only (e.g. `640×480`, `800×1200`). Duplicate dimensions collapse to one entry (fast / non-Hires preferred). Configure defaults in `app/config.yaml` under `stable_diffusion.presets`.

**Character appearance** sidebar tags are saved on the character and injected into the SD prompt as a weighted `((appearance))` block (separate from costume/position/scene tags). **Character position** and **Viewer position** tags are stored plain in the sidebar but sent to Stable Diffusion with `character:` and `viewer:` prefixes (e.g. `character: leaning back`, `viewer: laying down on the floor`). Generated images show no tags by default — click an image to open a full-size modal, then use **Show image tags** to inspect appearance/scene tags used for that generation.

**ADetailer** (requires the ADetailer extension in A1111) is toggled inside **Character expression**:

- Uses `face_yolov8s.pt` with **Character expression** tags + config `face_prompt` (default `detailed eyes`).
- Expression tags are extracted from chat during sync (alongside costume/position updates).

ADetailer models and defaults are configured under `stable_diffusion.adetailer` in `app/config.yaml`.

## Chat and example dialogues

- Character create/edit supports **Example Dialogues** as the **primary writing style source**.
- Add examples with two buttons:
  - **+ Add solo dialogue** — character-only sample lines.
  - **+ Add character x user dialogue** — paired user + character samples.
- You can mix both types in the same character.
- Up to 6 examples are injected as few-shot chat turns before each reply (config: `chat.example_few_shot_max`). Generic style examples are skipped when a character has custom examples.
- Replies always use immersive roleplay-block formatting (`chat.response_mode: roleplay_block` in config). Example dialogues override generic style rules and personality text when present.
