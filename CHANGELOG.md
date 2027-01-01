# Changelog

All notable changes to `issuefox` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.0.0] - 2026-12-31

Initial stable release of `issuefox` (`issuefox` CLI binary and `issuefox-core` library crate).

### Added

- **Two-Stage Scout → Skeptic Pipeline**:
  - Stage 1 (Scout) explores scoped code changes using bounded read-only repository tools (`read_file`, `search_code`, `list_files`, `get_issue`) to draft evidence-backed follow-up issue candidates.
  - Stage 2 (Skeptic) independently critiques and scores each candidate on two 1–10 axes — **Human Value** (*"Future-You Gratitude"*) and **AI Readiness** (*"Bot-Bite Size"*) — grouping results into four quadrants (`Prime Bot Snack`, `Architect Quest`, `Background Polish`, `Certified Yak Shave`).
- **Flexible Git & File Scoping**:
  - Commit ranges (`--range`, including merge-base auto-scoping and `A...B` triple-dot ranges), working tree (`--diff`), staged changes (`--staged`), targeted paths (`--paths`), and churn-weighted repository sweeps (`--repo`).
- **Multi-Tracker Support & Deduplication**:
  - Native adapters for **GitHub Issues**, **GitLab Issues**, and **Linear** behind the `IssueTracker` trait.
  - Fetches open issues and recently closed/rejected issues (with pagination caps and secondary rate-limit / `Retry-After` handling) plus local dismissal fingerprints (`.issuefox/dismissed.json`) to suppress duplicates.
  - Interactive `[m]erge` action to append findings as comments on an existing issue instead of creating duplicates.
- **Interactive Terminal Triage & Headless CI Mode**:
  - Rich inline triage cards with approve, edit in `$EDITOR`, merge into an existing issue, skip, and dismiss-forever actions, plus graceful recovery on issue-creation errors.
  - Headless `--ci` mode with score thresholds (`--min-human-score`, `--min-ai-score`), creation caps (`--max-create`), comment-only mode (`--no-create`), side-effect-free previews (`--dry-run`), sticky PR summary comments (`--pr-comment` / `ISSUEFOX_PR_NUMBER`), and Markdown/JSON output (`--format md|json`) even on empty scopes.
- **Cloud, Antigravity & Local LLM Providers**:
  - Presets for Google `antigravity`, `gemini`, `anthropic`, `openai`, `openrouter`, `ollama`, `lmstudio`, and generic `openai-compat` servers, plus `--no-tools` single-shot fallback for local models.
  - Dynamic runtime model catalog via `models.dev/api.json` (24h cache) and live provider `/models` queries (`issuefox models --live`, `--latest`), automatically adjusting tool support and context budgets from model metadata.
  - Reasoning/thinking effort controls (`--thinking`, `--scorer-thinking`) across Gemini, Anthropic, and OpenAI, with retry/backoff, token usage tracking, models.dev USD cost estimates, and per-scan budget guardrails (`--max-total-tokens`, `--max-cost-usd`).
- **Secret Hygiene & Repository Containment**:
  - Automatically skips `.env*`, private key, and credential files, enforces canonical repository containment on symlinks, and redacts single-line and multi-line PEM/secret patterns before sending snippets to LLM APIs.
- **Release & CI Infrastructure**:
  - Multi-platform prebuilt binaries (Linux x86_64/ARM64, macOS Apple Silicon, Windows x86_64) with `SHA256SUMS.txt` and SLSA build provenance attestations, `cargo-binstall` metadata, crates.io publishing (`issuefox-core` and `issuefox`), cross-platform CI tests, MSRV 1.88 verification, `cargo-deny` security/license auditing, and Dependabot.

[Unreleased]: https://github.com/jcucci/issuefox/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/jcucci/issuefox/releases/tag/v1.0.0
