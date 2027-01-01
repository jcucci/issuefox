# issuefox

[![CI](https://github.com/jcucci/issuefox/actions/workflows/ci.yml/badge.svg)](https://github.com/jcucci/issuefox/actions/workflows/ci.yml)
[![Security Audit](https://github.com/jcucci/issuefox/actions/workflows/security.yml/badge.svg)](https://github.com/jcucci/issuefox/actions/workflows/security.yml)
[![Crates.io](https://img.shields.io/crates/v/issuefox.svg)](https://crates.io/crates/issuefox)
[![docs.rs](https://docs.rs/issuefox-core/badge.svg)](https://docs.rs/issuefox-core)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

> **Turn merged diffs into high-signal, deduplicated follow-up issues — without flooding your backlog with AI noise.**

`issuefox` is a Rust CLI and library that bridges the gap between PR code review and backlog gardening. Instead of dumping generic AI nitpicks into your tracker, it inspects a **git commit range** (or working diff / targeted paths / high-churn files) alongside your **open, recently closed, and rejected issues**, runs an adversarial **Scout → Skeptic scoring pipeline**, and lets you either **triage interactively in the terminal** or **auto-create top-scoring issues in CI** under strict score, budget, and rate caps.

---

## Why `issuefox`?

- **Signal over noise**: A two-stage pipeline separates *discovery* (Scout) from *ruthless critique* (Skeptic), scoring every candidate on **Human Value** and **AI Readiness** and hiding low-value yak shaves by default.
- **Tracker-aware deduplication**: Reads open issues, recently closed issues (including `not_planned` rejections), and local dismissal fingerprints across **GitHub**, **GitLab**, and **Linear** — and lets you `[m]erge` findings as comments on an existing issue instead of filing duplicates.
- **Built for real teams & CI budgets**: Bounded tool turns, configurable thinking/effort levels, per-scan token and USD cost guardrails (`--max-total-tokens`, `--max-cost-usd`), sticky PR summary comments (`--pr-comment`), and comment-only mode (`--no-create`).
- **Safe with your codebase**: Automatically skips `.env*`, private key, and credential files, blocks symlink escapes outside the repo, and redacts single-line and multi-line secrets before anything leaves your machine.
- **Bring your own model**: Works out of the box with Google Antigravity, Gemini, Anthropic, OpenAI, OpenRouter, Ollama, LM Studio, or any OpenAI-compatible server — backed by a dynamic `models.dev` catalog.

### What Output Looks Like

```text
╭─ [1/2] Prime Bot Snack ──────────────────────────────────────────────────────
│ Retry GitHub 403 secondary rate-limit responses with Retry-After
│ Human Value: 9/10  ·  AI Readiness: 8/10  ·  Focus: bugs
│ Evidence: crates/issuefox-core/src/tracker/github.rs:412-448
│
│ Why it matters: Secondary rate limits return 403 with Retry-After rather
│ than 429, causing CI scans to fail immediately instead of backing off.
╰──────────────────────────────────────────────────────────────────────────────
? Action:
  > Approve & create issue
    [m] Merge as comment on #41
    Edit in $EDITOR, then create
    Skip for now
    Dismiss forever (remember fingerprint)
```

In `--ci` mode, `issuefox` emits clean Markdown summaries for `$GITHUB_STEP_SUMMARY` and updates a single collapsible sticky comment on pull requests (`--pr-comment <NUMBER>`) alongside token usage and estimated USD cost.

---

## Installation

### Via Cargo (`crates.io`)
Requires Rust 1.88+:
```bash
cargo install issuefox
```

### Via `cargo-binstall` (Prebuilt Binary)
Downloads the verified prebuilt binary from GitHub Releases without compiling:
```bash
cargo binstall issuefox
```

### Prebuilt Binaries (GitHub Releases)
Download the archive for your platform from the [Releases page](https://github.com/jcucci/issuefox/releases):

- Linux x86_64: `issuefox-x86_64-unknown-linux-gnu.tar.gz`
- Linux ARM64: `issuefox-aarch64-unknown-linux-gnu.tar.gz`
- macOS Apple Silicon: `issuefox-aarch64-apple-darwin.tar.gz`
- Windows x86_64: `issuefox-x86_64-pc-windows-msvc.zip`

Every release includes `SHA256SUMS.txt` and GitHub SLSA build provenance attestations:
```bash
# Example (Linux x86_64)
curl -fsSLO https://github.com/jcucci/issuefox/releases/latest/download/issuefox-x86_64-unknown-linux-gnu.tar.gz
curl -fsSLO https://github.com/jcucci/issuefox/releases/latest/download/SHA256SUMS.txt
grep "issuefox-x86_64-unknown-linux-gnu.tar.gz" SHA256SUMS.txt | sha256sum -c -
tar -xzf issuefox-x86_64-unknown-linux-gnu.tar.gz
mv issuefox ~/.local/bin/

# Optional: verify GitHub build provenance attestation
gh attestation verify issuefox-x86_64-unknown-linux-gnu.tar.gz -R jcucci/issuefox
```

### Build from Source
```bash
git clone https://github.com/jcucci/issuefox.git
cd issuefox
cargo build --release -p issuefox
```

---

## Quick Start

### 1. Initialize Repo Config
```bash
issuefox init
```
Creates `.issuefox.toml` in your repository root with sensible defaults.

### 2. Inspect Providers & Live Models
```bash
issuefox providers
issuefox models --provider antigravity
issuefox models --provider anthropic --refresh
issuefox models --provider ollama --live
```

### 3. Run Interactive Triage Locally
```bash
# Google Antigravity (default preset)
export GEMINI_API_KEY="..."
issuefox scan --range main..HEAD

# Anthropic (Claude)
export ANTHROPIC_API_KEY="sk-ant-..."
issuefox scan --provider anthropic --range main..HEAD

# OpenAI
export OPENAI_API_KEY="sk-..."
issuefox scan --provider openai --model gpt-6.3-astra --range main..HEAD

# Dynamic latest model resolution from models.dev
issuefox scan --provider anthropic --latest --diff --dry-run

# Local LLM via Ollama (no API key needed)
issuefox scan --provider ollama --model qwen2.5-coder:14b --diff --dry-run

# Local model without reliable tool calling
issuefox scan --provider lmstudio --latest --no-tools --dry-run

# Target GitLab or Linear instead of GitHub
issuefox scan --tracker gitlab --gitlab-project acme/api --range main..HEAD
issuefox scan --tracker linear --linear-team ENG --range main..HEAD
```

### 4. Run in GitHub Actions (Headless CI)
```bash
# Auto-create high-scoring issues AND post/update a sticky PR summary comment
issuefox scan \
  --ci \
  --range "$BASE_SHA..$HEAD_SHA" \
  --min-human-score 8 \
  --max-create 3 \
  --pr-comment "$PR_NUMBER" \
  --format md >> "$GITHUB_STEP_SUMMARY"

# Comment-only mode on open PRs (posts/updates the sticky PR comment without creating issues)
issuefox scan \
  --ci \
  --no-create \
  --range "$BASE_SHA..$HEAD_SHA" \
  --pr-comment "$PR_NUMBER" \
  --format md >> "$GITHUB_STEP_SUMMARY"
```

- **`--pr-comment <NUMBER>`** (or `ISSUEFOX_PR_NUMBER`): Posts and updates in place via a hidden `<!-- issuefox:pr-comment -->` marker so PR threads never accumulate duplicate bot comments.
- **`--no-create`**: Disables issue creation (`ci.auto_create = false`) while still posting/updating `--pr-comment` (ideal for open-PR preview workflows).
- **`--dry-run`**: Strictly side-effect-free preview — skips **both** issue creation and PR comments.

See [`.github/workflows/issuefox.yml`](.github/workflows/issuefox.yml) for a production GitHub Actions workflow that downloads and SHA256-verifies the prebuilt release binary, computes the PR merge-base range, and runs on merged PRs or `workflow_dispatch`.

---

## Dual-Axis Quadrants

| Human Value | AI Readiness | Quadrant |
| :---: | :---: | :--- |
| `>= 7` | `>= 7` | **Prime Bot Snack** — high-impact & tightly scoped for humans or coding agents |
| `>= 7` | `< 7` | **Architect Quest** — high-impact, needs human design judgment |
| `< 7` | `>= 7` | **Background Polish** — clean low-urgency chore |
| `< 7` | `< 7` | **Certified Yak Shave** — hidden by default (`--include-low` to reveal) |

---

## Configuration

**Precedence:** `CLI flags > Environment variables > .issuefox.toml > ~/.config/issuefox/config.toml > Defaults`

Example `.issuefox.toml`:
```toml
[provider]
kind = "antigravity"             # antigravity | gemini | anthropic | openai | openrouter | ollama | lmstudio | openai-compat
model = "gemini-4-hydrogen"      # Stage 1 Scout model (or "latest")
scorer_model = "gemini-4-hydrogen" # Stage 2 Skeptic model
thinking_level = "medium"        # off | low | medium | high
scorer_thinking_level = "low"
max_tool_turns = 3
max_context_chars = 60000
timeout_secs = 180
# max_total_tokens = 150000      # Optional per-scan token cap
# max_cost_usd = 0.50            # Optional per-scan estimated USD cap

[tracker]
kind = "github"                  # github | gitlab | linear
# repo = "owner/name"            # GitHub (auto-detected from git remote)
# project = "group/project"      # GitLab project ID or namespace/path
# team = "ENG"                   # Linear team key or UUID
labels = ["issuefox"]
include_closed_days = 90
max_open_issues = 200

[scan]
default_focus = ["bugs", "security", "tests", "tech-debt"]
context_files = ["README.md", "AGENTS.md", "CLAUDE.md"]
ignore_paths = ["Cargo.lock", "target/**"]
max_suggestions = 5

[scoring]
min_human_score = 7
include_low = false

[ci]
auto_create = true
auto_create_min_human_score = 8
auto_create_min_ai_score = 7
max_create = 3
```

### Tracker Authentication
- **GitHub**: `GITHUB_TOKEN`, `GH_TOKEN`, or local `gh auth token` fallback.
- **GitLab**: `GITLAB_TOKEN` (or custom `tracker.token_env`).
- **Linear**: `LINEAR_API_KEY` (or custom `tracker.token_env`).

See [`docs/PRD.md`](docs/PRD.md) for the full design specification.

---

## Workspace Architecture

`issuefox` separates its reusable core engine from the CLI binary so other tools (TUIs, MCP servers, or custom CI runners) can embed the library directly via `issuefox-core`:

- **`crates/issuefox-core`** (`issuefox-core` on crates.io) — Pure library crate with zero terminal dependencies: git scoping, secret hygiene, GitHub/GitLab/Linear trackers, cloud/local LLM adapters with retry & token/cost accounting, dynamic `models.dev` catalog, two-stage Scout/Skeptic pipeline with typed `ProgressEvent` callbacks, dismissal store, and CI Markdown/JSON rendering.
- **`crates/issuefox-cli`** (`issuefox` on crates.io) — Thin CLI binary (`issuefox`): `clap` commands, inline colored triage cards (`inquire` + `owo-colors`), and `$EDITOR` integration.

---

## Development & Verification

```bash
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
```

---

## License

Licensed under the [MIT License](LICENSE).
