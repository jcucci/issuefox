# PRD: `issuefox` — AI-Driven Codebase Issue Scout (v1 MVP)

> **Project Name:** `issuefox`
> **Repository:** `~/projects/issuefox`
> **Language / Runtime:** Rust (single static binary)
> **Status:** Approved v1 PRD

---

## 1. Problem Statement & Vision

### The Problem
During active development and code review, engineers constantly spot worthwhile follow-up improvements—missing edge-case tests, emerging tech debt, subtle race conditions, brittle abstractions, or stale documentation—that aren't blockers for the current PR. In practice, most of those observations evaporate once the PR merges.

Existing "AI repo scanner" tools fail to fill this gap because they:
1. Ignore the existing issue tracker, creating duplicates or contradicting prior decisions.
2. Dump dozens of low-value nitpicks ("backlog slop") with inflated self-assigned priority scores.
3. Force either full manual prompting or noisy, untrusted auto-creation.

### The Vision
Build a fast, configurable **Rust CLI & CI tool** that inspects a scoped slice of code (such as a PR commit range or active churn hotspots) **alongside existing open and recently closed issues**, then:
- Proposes concrete, evidence-backed follow-up issues.
- Scores each suggestion on two calibrated, playful axes (**Human Value** vs. **AI Readiness**).
- Runs **interactively in the terminal** for human triage or **headlessly in CI** with strict thresholds, budgets, and deduplication guards.

---

## 2. Target Users & Core Workflows

### Workflow A: Interactive Local CLI (Developer / Maintainer)
1. Developer finishes a feature branch or wants to audit recent commits:
   ```bash
   issuefox scan --range main..HEAD
   ```
2. Tool gathers the git diff, surrounding context, repo guidelines, and existing GitHub issues.
3. The AI pipeline generates candidate follow-up issues, runs an independent critic/scoring pass, and filters out duplicates/dismissed items.
4. Developer triages each ranked suggestion interactively: **Approve** (creates GitHub issue), **Edit** (opens `$EDITOR` before creating), **Skip**, or **Dismiss** (remembers not to suggest again).

### Workflow B: Automated CI / PR Pipeline (Team)
1. GitHub Action runs on `pull_request` or merge to `main`, scoped to the PR's commit range:
   ```bash
   issuefox scan --ci --range "$BASE_SHA..$HEAD_SHA" --min-human-score 8 --max-create 3
   ```
2. Suggestions exceeding the configured threshold (up to `max-create`) are automatically created as GitHub issues with deterministic fingerprint markers to guarantee idempotency across re-runs.
3. Lower-scoring suggestions (above a display floor) are emitted as Markdown (for `$GITHUB_STEP_SUMMARY` or a PR comment) or JSON for downstream automation.

---

## 3. Scope: v1 MVP vs. Future Versions

### In Scope for v1 (MVP)
- **Code Scoping:**
  - Commit range (`--range <base>..<head>`, default `main..HEAD` when on a branch).
  - Uncommitted working tree / staged changes (`--diff`, `--staged`).
  - Targeted paths (`--paths src/auth,src/db`).
  - Bounded full-repo sweep (`--repo`), prioritizing recently churned files via `git log`.
- **Issue & Context Awareness:**
  - Fetch open GitHub issues + recently closed issues (including `not_planned` close reason) to avoid duplicates and respect prior rejections.
  - Auto-load repo context files (`README.md`, `AGENTS.md`, `CLAUDE.md`, `CONTRIBUTING.md`) within a configurable token budget.
  - Flag when a suggestion relates to an existing open issue (`related_issue: #123`).
- **Configurable Direct LLM API Pipeline (Cloud, Antigravity & Local):**
  - Native Rust HTTP clients across **Google Gemini / Antigravity**, **Anthropic**, and **OpenAI-compatible** endpoints, with first-class provider presets for **Google Antigravity** (`gemini-4-neon`, `gemini-4-carbon`, `gemini-4-hydrogen`, `gemini-pro-orchestrator`), **Gemini** (`gemini-4-hydrogen`, `gemini-3.8-flash`), **Anthropic** (`claude-sonnet-5-6`, `claude-opus-5-6`, `claude-fable-5-2`, `claude-haiku-5-5`), **OpenAI** (`gpt-6.2-sol`, `gpt-6.3-astra`), **OpenRouter**, **Ollama**, **LM Studio**, and generic **OpenAI-compatible** servers (with optional API keys for local servers).
  - **Dynamic Runtime Model Catalog:** Queries the free, keyless `models.dev/api.json` registry (24h local cache) or live provider `/models` endpoints (`issuefox models [--live]`, `--latest` / `model = "latest"`), with instant fallback to curated 2026 defaults offline.
  - Independent model configuration for Stage 1 (Scout) and Stage 2 (Skeptic)—e.g., `gemini-4-neon` + `gemini-4-hydrogen`, `claude-sonnet-5-6` + `claude-haiku-5-5`, or 100% local via Ollama.
  - Bounded **read-only exploration tools** (`read_file`, `search_code`, `list_files`, `get_issue`) so the agent can verify assumptions in the repo before proposing an issue (capped by `max_tool_turns`, default `6`), plus an automatic/configurable **no-tools single-shot fallback** (`supports_tools = false`) for local models that lack reliable function calling.
  - **Two-pass architecture:** Stage 1 (Scout/Generator) → Stage 2 (Skeptic/Scorer) to keep scores calibrated and prune weak suggestions.
- **Playful Dual-Axis Scoring System:**
  - `human_value` (1–10) + `ai_readiness` (1–10) + quadrant rank badge + concise rationale.
- **Triage & Creation Modes:**
  - Interactive CLI triage (`approve`, `edit`, `skip`, `dismiss`, `quit`).
  - Headless CI mode (`--ci`) with score thresholds, hard `max_create` cap, `--no-create` (comment-only PR preview mode), `--pr-comment`, `--dry-run` (side-effect-free preview), and `markdown` / `json` output formats.
  - Idempotent issue creation via hidden HTML fingerprint comment (`<!-- issuefox:fp=<sha256> -->`).
- **Rejection Memory:**
  - Persistent dismissed-suggestion fingerprints in `.issuefox/dismissed.json` (can be git-tracked or gitignored per team preference).
- **Focus Lenses:**
  - Optional `--focus` filter (`bugs`, `tests`, `tech-debt`, `security`, `perf`, `docs`, `dx`).

### Out of Scope for v1 (Planned v1.1 / v2)
- Posting comments/updates directly onto *existing* GitHub issues (v1 flags related issues; v1.1 adds `[m]erge` to comment).
- Interactive PR-comment promotion bot (reacting with an emoji or checking a box on a PR comment to spawn an issue).
- Additional issue trackers (Linear, Jira, GitLab) — v1 abstracts behind an `IssueTracker` trait so these slot in cleanly later.
- Wrapping third-party CLI agents (`claude -p`, `codex`, etc.) — deferred pending ToS review (see Section 8).

---

## 4. Playful Dual-Axis Scoring System

To avoid meaningless single-number scores—and to make triage genuinely fun and actionable—every suggestion is scored across two distinct 1–10 axes by the Stage 2 Skeptic pass:

| Axis | Playful Label | What It Measures |
| :--- | :--- | :--- |
| **Human Value** (`1–10`) | *"Future-You Gratitude"* | Real-world impact: bug/outage prevention, maintainability pain removed, security hardening, or clarity gained. |
| **AI Readiness** (`1–10`) | *"Bot-Bite Size"* | How self-contained, unambiguous, and verifiable (clear tests/acceptance criteria) the task is for a coding agent to execute cleanly. |

### The Quadrant Matrix

| Human Value | AI Readiness | Badge / Quadrant | Meaning |
| :--- | :--- | :--- | :--- |
| `>= 7` | `>= 7` | **Prime Bot Snack** | High-value and cleanly scoped — ideal candidate for CI auto-creation and handing straight to an agent. |
| `>= 7` | `< 7` | **Architect Quest** | High-value, but requires human design taste, cross-system context, or product judgment. |
| `< 7` | `>= 7` | **Background Polish** | Low-urgency chore, easy to knock out when clearing tech debt. |
| `< 7` | `< 7` | **Certified Yak Shave** | Low impact and messy scope — hidden by default unless `--include-low` is passed. |

### Scoring Rubric Guardrails
Stage 2 receives the candidate list *without* Stage 1's self-ratings and evaluates each candidate against:
1. **Concrete Evidence:** Are exact file paths, symbols, and observed behavior cited? (Missing evidence caps `human_value` at 4.)
2. **Duplicate / Rejection Check:** Does it overlap an open issue, a `not_planned` closed issue, or a dismissed fingerprint?
3. **Proportionality:** Does it match the project's scale and conventions (no enterprise over-engineering on a tiny CLI)?

---

## 5. User Experience & CLI Specification

### Commands & Flags
```text
issuefox init
  Creates a starter .issuefox.toml in the repo root.

issuefox scan [OPTIONS]
  Scope (mutually exclusive; defaults to smart branch range or --diff if dirty):
    --range <BASE..HEAD>       Git commit range to analyze
    --diff                     Analyze unstaged + staged working tree diff
    --staged                   Analyze staged changes only
    --paths <PATH,...>         Limit analysis to specific files/directories
    --repo                     Full-repo sweep (prioritized by git churn)

  Behavior & Filtering:
    --focus <LENS,...>         Focus lenses: bugs,tests,tech-debt,security,perf,docs,dx
    --max-suggestions <N>      Max ranked suggestions to surface (default: 5)
    --min-human-score <1-10>   Minimum Human Value score to show/create (default: 6)
    --min-ai-score <1-10>      Minimum AI Readiness score filter (optional)
    --include-low              Include "Certified Yak Shave" suggestions

  Execution Mode:
    --ci                       Non-interactive mode (auto-creates above threshold)
    --max-create <N>           Hard cap on auto-created issues in CI mode (default: 3)
    --no-create                Disable issue creation in CI mode (sets ci.auto_create = false; still allows --pr-comment)
    --pr-comment <NUMBER>      Post or update a sticky summary comment on the given PR number
    --dry-run                  Never create issues or post PR comments; side-effect-free preview
    --format <tty|md|json>     Output format (default: tty locally, md in --ci)

  Provider Overrides:
    --provider <openai|anthropic|gemini|openrouter|ollama|lmstudio|openai-compat>
    --base-url <URL>           Override provider base URL (e.g., local llama.cpp/vLLM)
    --model <MODEL_ID>
    --scorer-model <MODEL_ID>  Optional separate model for Stage 2 scoring
    --max-turns <N>            Max read-only tool turns in Stage 1 (default: 6)
    --no-tools                 Disable tool calling (single-shot mode for local models)

issuefox dismissals list | clear | remove <ID>
  Inspect or manage locally dismissed suggestion fingerprints.
```

### Interactive CLI Triage Preview
```text
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 [1/3] Add timeout & retry backoff to GitHub issue pagination
       Category: bugs | Related: none
       Human Value: 9/10  |  AI Readiness: 8/10  →  Prime Bot Snack
       Why: "Unbounded HTTP requests in CI will hang your runner at 2am."
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 Evidence:
   • src/github/client.rs:42-68 (fetch_issues_page)
 Summary:
   The paginated issue fetch loop uses the default reqwest client without
   a per-request timeout or 429/5xx backoff...
 Acceptance Criteria:
   - [ ] Configure connect/request timeouts on GitHubClient
   - [ ] Respect Retry-After header on 429 responses (max 3 retries)
   - [ ] Add unit test with mocked 429 + Retry-After response

 Action: [a]pprove & create  [e]dit  [s]kip  [d]ismiss forever  [q]uit ›
```

### Generated GitHub Issue Format
Created issues include:
- Clear summary and **Why It Matters** section
- **Code References** (exact file paths, symbols, commit SHA)
- **Acceptance Criteria** checklist (directly usable by humans or coding agents)
- Compact metadata badge footer (`Human Value: 9/10 · AI Readiness: 8/10 · Prime Bot Snack`)
- Configurable labels (e.g., `issuefox`, category label, optional quadrant label)
- Hidden deduplication marker: `<!-- issuefox:fp=a1b2c3d4... -->`

---

## 6. Configuration Schema (`.issuefox.toml`)

Layered precedence: **CLI flags > Env vars > `.issuefox.toml` (repo) > `~/.config/issuefox/config.toml` (user) > Defaults**.

```toml
[provider]
kind = "anthropic"                     # openai | anthropic | gemini | openrouter | ollama | lmstudio | openai-compat
model = "claude-sonnet-4-6"            # Stage 1 (Scout) model
scorer_model = "claude-sonnet-4-6"     # Optional Stage 2 (Skeptic) model
# base_url = "http://localhost:11434/v1"  # Auto-filled for presets; override for custom/local endpoints
# api_key_env = "ANTHROPIC_API_KEY"    # Optional for local presets (ollama, lmstudio)
max_tool_turns = 6
supports_tools = true                  # Set false for local models without reliable tool calling
timeout_secs = 120                     # Generous default for slower local inference
max_context_chars = 120000             # Prompt size budget (lower for smaller local context windows)

[github]
# repo = "owner/name"                  # Auto-detected from git remote 'origin' if omitted
token_env = "GITHUB_TOKEN"
labels = ["issuefox"]
include_closed_days = 90               # Fetch closed issues from last N days for dedupe/rejections
max_open_issues = 200

[scan]
default_focus = ["bugs", "tests", "tech-debt"]
ignore_paths = ["target/**", "*.lock", "dist/**"]
context_files = ["README.md", "AGENTS.md", "CLAUDE.md"]
max_suggestions = 5

[scoring]
min_human_score = 6
# min_ai_score = 1

[ci]
auto_create = true
auto_create_min_human_score = 8
auto_create_min_ai_score = 6
max_create = 3
```

---

## 7. Technical Architecture (Rust)

### Pipeline Overview

```mermaid
flowchart TD
    A["CLI / CI Entrypoint (clap)"] --> B["Scope Collector (git diff / range / churn)"]
    A --> C["Tracker Collector (GitHub open + closed issues)"]
    A --> D["Context & State (repo docs + dismissed.json)"]
    B --> E["Stage 1: Scout Agent (LLM + bounded read-only repo tools)"]
    C --> E
    D --> E
    E --> F["Candidate Issues (structured JSON)"]
    F --> G["Stage 2: Skeptic & Scorer (calibrated dual-axis rubric)"]
    C --> G
    D --> G
    G --> H["Dedupe & Budget Filter (fingerprint + max_suggestions)"]
    H --> I{"Execution Mode"}
    I -->|Interactive CLI| J["Terminal Triage (approve / edit / skip / dismiss)"]
    I -->|CI Mode| K["Threshold Gate (auto-create <= max_create + md/json report)"]
    J --> L["GitHub Issue Creator (idempotent marker)"]
    K --> L
```

### Workspace Structure
```text
Cargo.toml                            # Cargo workspace root
crates/
├── issuefox-core/                    # Pure library crate (zero CLI/UI deps — TUI/MCP ready)
│   └── src/
│       ├── lib.rs
│       ├── config.rs                 # Layered TOML + env config & ScanOverrides
│       ├── catalog.rs                # models.dev (cached 24h) + live /models + curated 2026 defaults
│       ├── pipeline.rs               # Reusable run_scan_pipeline() + typed ProgressEvent callbacks
│       ├── git/mod.rs                # git subprocess wrapper (diff, range, churn, secret hygiene)
│       ├── tracker/
│       │   ├── mod.rs                # IssueTracker trait
│       │   └── github.rs             # GitHub REST API implementation + fingerprint dedupe
│       ├── llm/
│       │   ├── mod.rs                # LlmProvider trait, messages, tools, JSON extraction
│       │   ├── openai.rs             # OpenAI, OpenRouter, Ollama, LM Studio, llama.cpp, vLLM
│       │   ├── anthropic.rs          # Anthropic Messages API
│       │   └── gemini.rs             # Google Gemini & Antigravity Gemini 4 API
│       ├── agent/
│       │   ├── tools.rs              # Bounded read-only tools (read_file, search_code, list_files, get_issue)
│       │   ├── scout.rs              # Stage 1 prompt + tool loop
│       │   └── skeptic.rs            # Stage 2 scoring & critique pass
│       ├── scoring.rs                # Dual-axis rubric, quadrants, fingerprints, issue markdown
│       ├── state.rs                  # .issuefox/dismissed.json persistence
│       └── ci.rs                     # Headless CI threshold gating + Markdown/JSON reports
└── issuefox-cli/                     # Thin CLI binary (`issuefox`)
    └── src/
        ├── main.rs                   # Subcommand handlers + progress display
        ├── cli.rs                    # clap definitions (`init`, `scan`, `providers`, `models`, `dismissals`)
        └── triage.rs                 # Inline colored triage cards + $EDITOR integration
```

### Key Technical Choices
- **Git via `git` CLI subprocess** (rather than `libgit2`/`git2`): avoids C build dependencies, keeps binary fast to compile and cross-compile, and automatically respects user git configs, `.gitignore`, worktrees, and submodules.
- **GitHub via `reqwest` (REST API)** with automatic token resolution (`GITHUB_TOKEN` → `GH_TOKEN` → optional fallback to `gh auth token` locally): lightweight, predictable, and zero external CLI requirement in CI.
- **Interactive Inline CLI UX (v1 Decision):** Uses colored terminal cards + lightweight prompts (`inquire` + `owo-colors`) rather than a full-screen TUI so terminal scrollback, copy/paste, clickable paths, and `$EDITOR` integration stay effortless.
- **Pluggable `LlmProvider` & `IssueTracker` traits**: v1 implements 3 wire protocols (**OpenAI-compatible**, **Anthropic**, **Gemini**) plus named presets (**OpenAI**, **OpenRouter**, **Ollama**, **LM Studio**, **vLLM / llama.cpp**) covering both cloud and local LLMs cleanly—and leaves a clean seam for Linear/GitLab or future agent backends.
- **Key Crates:** `clap`, `tokio`, `reqwest`, `serde` / `serde_json` / `toml`, `anyhow` / `thiserror`, `tracing`, `ignore` (ripgrep-style `.gitignore`-aware file walking), `inquire` (interactive prompts), `owo-colors`, `sha2`.

---

## 8. Security, Privacy & ToS Notes

1. **Direct API First (ToS Compliance):**
   - v1 uses official developer LLM APIs authenticated via user-supplied API keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`). This keeps CI/CD usage fully compliant with provider Developer Terms and preserves API-tier zero-training data privacy guarantees.
   - *Future CLI Agent Wrapping Note:* Research indicates that extracting consumer subscription OAuth tokens from tools like Claude Code or Codex to power third-party wrappers/proxies violates provider terms, whereas invoking an unmodified official CLI binary locally on the user's own machine sits in a narrower scripting lane. Keeping v1 strictly on API keys avoids all ToS ambiguity; any future CLI-backend adapter should only invoke unmodified user-installed binaries via official headless flags and never touch credential files.
2. **Read-Only Agent Sandbox:**
   - Stage 1 tools are strictly read-only, rooted to the repository directory (canonicalized path check preventing `..` traversal), and respect `.gitignore`.
3. **Secret Hygiene:**
   - Skip common secret files (`.env*`, `*.pem`, `*.key`, credentials files) and run a lightweight regex pre-filter to redact obvious token patterns before sending snippets to an LLM API.
4. **Minimal CI Permissions:**
   - GitHub Actions only needs `contents: read` and `issues: write`.

---

## 9. Example GitHub Actions Integration

```yaml
name: Issue Scout
on:
  pull_request:
    types: [closed]

jobs:
  scout:
    if: github.event.pull_request.merged == true
    runs-on: ubuntu-latest
    permissions:
      contents: read
      issues: write
    steps:
      - uses: actions/checkout@v4
        with:
          fetch-depth: 0
      - name: Run issuefox
        shell: bash
        env:
          GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }}
          ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
          PR_NUMBER: ${{ github.event.pull_request.number }}
          PR_BASE_SHA: ${{ github.event.pull_request.base.sha }}
          PR_HEAD_SHA: ${{ github.event.pull_request.head.sha }}
        run: |
          set -euo pipefail
          if ! git cat-file -e "${PR_HEAD_SHA}^{commit}" 2>/dev/null; then
            git fetch --no-tags origin "refs/pull/${PR_NUMBER}/head"
          fi
          merge_base="$(git merge-base "${PR_BASE_SHA}" "${PR_HEAD_SHA}")"
          issuefox scan \
            --ci \
            --range "${merge_base}..${PR_HEAD_SHA}" \
            --format md >> "$GITHUB_STEP_SUMMARY"
```

---

## 10. v1 Implementation Milestones

| Milestone | Deliverable | Verification |
| :--- | :--- | :--- |
| **M1: Foundation** | Cargo project, `clap` CLI, layered `.issuefox.toml` config, `git` range/diff/churn collector, GitHub issue fetcher. | Unit tests on git range parsing & mocked GitHub API pagination. |
| **M2: LLM & Agent Loop** | `LlmProvider` trait + OpenAI-compatible, Anthropic, and Gemini clients; bounded read-only repo tools; Stage 1 Scout + Stage 2 Skeptic structured JSON outputs. | Integration tests with mocked HTTP provider responses; live smoke test on a sample commit range. |
| **M3: Scoring & Interactive CLI** | Dual-axis scoring, playful quadrant badges, fingerprint dedupe, `.issuefox/dismissed.json`, interactive triage loop (`a`/`e`/`s`/`d`/`q`) + `$EDITOR`. | End-to-end `--dry-run` and live test repo issue creation. |
| **M4: CI Mode & Polish** | `--ci` threshold gate, `max_create` cap, idempotency verification, Markdown/JSON formatters, secret-file filtering, starter GitHub Action + `README.md`. | Simulated CI double-run test proving zero duplicate issues created. |

---

## 11. Confirmed Decisions

- **Project Name & Repo:** `issuefox` at `~/projects/issuefox`.
- **LLM Providers:** Direct LLM APIs covering cloud + local LLMs (OpenAI, Anthropic, Gemini, OpenRouter, Ollama, LM Studio, generic OpenAI-compatible, with `--no-tools` fallback for local models).
- **Interactive UX:** Inline CLI style (`inquire` + `owo-colors` + `$EDITOR`) rather than a full-screen TUI.
