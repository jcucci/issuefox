# issuefox

> AI-driven codebase issue scout — inspects scoped commits and existing GitHub issues to score, triage, and create high-signal follow-up issues.

`issuefox` bridges the gap between PR code review and backlog gardening. Instead of dumping dozens of generic AI nitpicks into your tracker, it inspects a **git commit range** (or working diff / high-churn files) alongside your **open and recently closed GitHub issues**, runs a **two-stage Scout → Skeptic scoring pipeline**, and lets you either **triage interactively in the terminal** or **auto-create high-scoring issues in CI** with strict caps and idempotency markers.

---

## Workspace Architecture

`issuefox` is structured as a Cargo workspace separating the reusable core library from the CLI frontend (so a future `issuefox-tui`, MCP server, or custom automation can embed the engine directly):

- **`crates/issuefox-core`** — Pure library crate (zero terminal/CLI deps): git scoping, secret hygiene, GitHub tracker, cloud/local LLM adapters, dynamic model catalog (`models.dev` + live `/models`), two-stage Scout/Skeptic pipeline with typed `ProgressEvent` callbacks, dual-axis scoring, dismissal store, and CI threshold/Markdown/JSON rendering.
- **`crates/issuefox-cli`** — Thin CLI binary (`issuefox`): `clap` commands, inline colored triage cards (`inquire` + `owo-colors`), and `$EDITOR` integration.

---

## Features

- **Flexible Code Scoping**: Analyze a commit range (`--range main..HEAD`), working tree (`--diff`), staged changes (`--staged`), targeted paths (`--paths src/auth`), or a churn-weighted repo sweep (`--repo`).
- **Issue-Aware Deduplication**: Reads open issues, recently closed issues (including `not_planned` rejections), and local dismissal fingerprints (`.issuefox/dismissed.json`) to avoid duplicates.
- **Two-Stage Calibrated Scoring**:
  - **Stage 1 (Scout)**: Explores code with bounded read-only repo tools (`read_file`, `search_code`, `list_files`, `get_issue`) and drafts evidence-backed candidates.
  - **Stage 2 (Skeptic)**: Independently critiques and scores each candidate on two playful 1–10 axes:
    - **Human Value** (*"Future-You Gratitude"*)
    - **AI Readiness** (*"Bot-Bite Size"*)
- **Cloud, Antigravity & Local LLM Support**: First-class presets for Google **`antigravity`** (`gemini-4-neon` / `gemini-4-carbon` / `gemini-4-hydrogen`), **`gemini`** (`gemini-4-hydrogen` / `gemini-3.8-flash`), **`anthropic`** (`claude-sonnet-5-6` / `claude-opus-5-6` / `claude-haiku-5-5`), **`openai`** (`gpt-6.2-sol` / `gpt-6.3-astra`), **`openrouter`**, **`ollama`**, **`lmstudio`**, and **`openai-compat`** (llama.cpp, vLLM, Groq, etc.), plus `--no-tools` fallback for local models.
- **Dynamic Runtime Model Catalog**: `issuefox models` queries the free, keyless [`models.dev/api.json`](https://models.dev/api.json) registry (cached locally for 24h) or hits your provider's live `/models` endpoint (`--live`), with graceful offline fallback. Pass `--latest` (or set `model = "latest"`) to dynamically select the newest model.
- **Inline Interactive Triage & Headless CI Mode**: Approve, edit in `$EDITOR`, skip, or dismiss forever locally — or run `--ci` with score thresholds, `--max-create` budgets, `--no-create` comment-only mode, `--dry-run`, and Markdown/JSON summaries.
- **Secret Hygiene**: Skips `.env*`, private keys, and credential files automatically and redacts common secret token patterns before sending snippets to any LLM API.

---

## Dual-Axis Quadrants

| Human Value | AI Readiness | Quadrant |
| :---: | :---: | :--- |
| `>= 7` | `>= 7` | **Prime Bot Snack** — high-impact & tightly scoped for humans or coding agents |
| `>= 7` | `< 7` | **Architect Quest** — high-impact, needs human design judgment |
| `< 7` | `>= 7` | **Background Polish** — clean low-urgency chore |
| `< 7` | `< 7` | **Certified Yak Shave** — hidden by default (`--include-low` to reveal) |

---

## Quick Start

### 1. Build
```bash
cargo build --release -p issuefox-cli
```

### 2. Initialize Repo Config
```bash
issuefox init
```
This creates `.issuefox.toml` in your repository root (defaulting to Google Antigravity `gemini-4-neon` for Scout and `gemini-4-hydrogen` for Skeptic).

### 3. Inspect Providers & Live Models
```bash
issuefox providers
issuefox models --provider antigravity
issuefox models --provider anthropic --refresh
issuefox models --provider ollama --live
```

### 4. Run Interactive Triage Locally
```bash
# Google Antigravity (Gemini 4 Neon + Hydrogen)
export GEMINI_API_KEY="..."
issuefox scan --range main..HEAD

# Anthropic (Claude Sonnet 5.6 + Haiku 5.5)
export ANTHROPIC_API_KEY="sk-ant-..."
issuefox scan --provider anthropic --range main..HEAD

# OpenAI (GPT-6.2 Sol or GPT-6.3 Astra)
export OPENAI_API_KEY="sk-..."
issuefox scan --provider openai --model gpt-6.3-astra --range main..HEAD

# Dynamic latest model resolution from models.dev
issuefox scan --provider anthropic --latest --diff --dry-run

# Local LLM via Ollama (no API key needed)
issuefox scan --provider ollama --model qwen2.5-coder:14b --diff --dry-run

# Local model without reliable tool calling
issuefox scan --provider lmstudio --latest --no-tools --dry-run
```

### 5. Run in CI (Headless)
```bash
# Auto-create high-scoring issues AND post/update a sticky PR summary comment
issuefox scan \
  --ci \
  --range "$BASE_SHA..$HEAD_SHA" \
  --min-human-score 8 \
  --max-create 3 \
  --pr-comment "$PR_NUMBER" \
  --format md >> "$GITHUB_STEP_SUMMARY"

# Comment-only mode on open PRs (posts/updates the sticky PR comment without creating tracker issues)
issuefox scan \
  --ci \
  --no-create \
  --range "$BASE_SHA..$HEAD_SHA" \
  --pr-comment "$PR_NUMBER" \
  --format md >> "$GITHUB_STEP_SUMMARY"
```

Pass `--pr-comment <NUMBER>` (or set `ISSUEFOX_PR_NUMBER`) to post—and update in place via a hidden `<!-- issuefox:pr-comment -->` marker—a collapsible summary comment directly on the pull request so reviewers can inspect mid-tier suggestions without auto-creating issues for every finding.

- Use `--no-create` to disable issue creation (`ci.auto_create = false`) while still posting/updating `--pr-comment` (ideal for open-PR preview workflows).
- Use `--dry-run` for a strictly side-effect-free preview: it skips **both** issue creation and PR comments (combining `--dry-run` with `--pr-comment` emits a warning and skips posting).

See [`.github/workflows/issuefox.yml`](.github/workflows/issuefox.yml) for a ready-to-use GitHub Actions workflow, and [`docs/PRD.md`](docs/PRD.md) for the full v1 specification.

---

## Configuration Precedence

`CLI flags > Environment variables > .issuefox.toml > ~/.config/issuefox/config.toml > Defaults`

GitHub authentication resolves automatically from `GITHUB_TOKEN`, `GH_TOKEN`, or a local `gh auth token` fallback.

---

## Development & Tests

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```
