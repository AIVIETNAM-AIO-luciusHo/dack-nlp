# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## State of this repo

`dack-nlp/` is a **fresh scaffold**: one commit, `README.md` is just the title, `docs/` is empty, and there is **no code, build, lint or test setup yet**. The only content is a dataset under `my-docs/` (untracked). Don't invent commands; check what exists before assuming. It is a sibling of the projects in `~/Project/Learning-AI-engineer/` (parent CLAUDE.md files apply: Vietnamese UI/prose, WSL2, local-first stack, per-project `.venv/`).

**Nested git repo:** `my-docs/` contains its own `.git` (same `48ce81d` initial commit and `origin` as the outer repo). The outer repo therefore sees `my-docs/` as untracked, and `git` commands behave differently depending on whether you run them in `dack-nlp/` or `my-docs/`. Check which repo you're in before committing, and don't commit `data.zip` or `images/` to either.

## Dataset (`my-docs/data/data/`)

A Vietnamese **OCR / text-recognition + language-model** dataset (looks like line-level text images, not full pages):

| File | Content |
|---|---|
| `images/` | 70,355 `NNNNNN.jpg` line crops (6-digit IDs, ~20–60 KB), **all labeled** |
| `labels.txt` | `images/<id>.jpg<TAB><transcription>` — 70,355 lines, one per image. Unordered. |
| `vi_corpus.txt` | ~884k lines of raw Vietnamese text (for LM / decoder / synthetic data) |
| `vi_syllables.txt` | `<syllable><TAB><count>`, ~8.5k entries, frequency-sorted |
| `vi_dict.txt` | ~246 characters, one per line (charset for the recognizer; includes punctuation) |

Notes:
- `data.zip` (1.4 GB, in `my-docs/`) is the original archive; `data/` is its extraction. Both are untracked — keep them out of commits (check `.gitignore` before `git add`; `my-docs/` is not ignored).
- `*:Zone.Identifier` files are 0-content WSL download metadata. Exclude them from globs/`find` (`! -name '*Zone.Identifier'`) or you will count/iterate bogus entries (e.g. `ls images | wc -l` over-counts).
- Text is Vietnamese with diacritics; keep files UTF-8 and don't normalize NFC/NFD casually — verify what form the corpus and labels use before building a charset or tokenizer.
- Not yet verified: train/val/test partition (to be created by `PLAN.md` T-03) and Unicode normalization form.

## The assignment (`my-docs/Detai.docx`)

Final project "Đọc sách tiếng Việt: từ ảnh ra văn bản đúng": book-page image → OCR (PaddleOCRv6 original vs fine-tuned, VietOCR, DeepSeek-OCR) → diacritic/spelling correction (rule+frequency from `vi_syllables.txt`/`vi_corpus.txt`, and DeepSeek LLM) → CER table on a self-made test split. Deliverables: code + README with rerun commands, 5–6 page PDF report, 10-minute live demo. Weights: OCR 35%, correction 35%, report+demo 30%. The detailed plan is in `PLAN.md`; the older `docs/WORKFLOW.md` was written before the real assignment was known (see its banner).
- Hardware: one RTX 3050 6 GB laptop GPU, shared by the sessions.

## Process framework (leader-owned)

- **Spec Kit** is installed (`.specify/`, skills `/speckit-*` in `.claude/skills/`). Constitution: `.specify/memory/constitution.md`. MVP spec: `specs/001-mvp-ocr-correction/`; select it with `SPECIFY_FEATURE=001-mvp-ocr-correction`. Task IDs `T-xx` are shared by `PLAN.md` and `tasks.md`.
- **GitHub guardrails** in `.github/`: `CODEOWNERS`, `dependabot.yml`, `workflows/ci.yml` (jobs `lint`/`test`/`repo-guard`/`pr-hygiene` — names are referenced by the ruleset), PR/issue templates, and `rulesets/main-protection.json` (currently `enforcement: disabled`, not yet applied to GitHub). Issues carry `Blocked by` relationships; design rationale is in `docs/WORKFLOW.md` §3, §6, §7 (its task lists are obsolete).
- Only the leader edits `.github/`, `.specify/`, `scripts/`, `PLAN.md`, `CLAUDE.md`.

## Multi-session protocol (3 independent Claude sessions — NOT subagents)

The user runs three separate Claude Code sessions on this folder at once. Identify your role from the **session name** (`nlp-leader`, `nlp-coder`, `nlp-tester`); if unnamed, ask the user. Never spawn subagents to stand in for another role. The sessions share one working tree and cannot see each other's conversation — files are the only channel.

- **nlp-leader**: the only session that discusses planning with the user. Writes `PLAN.md`, does not write product code, reads `handoff/` and summarizes results to the user. Only the leader edits `PLAN.md`.
- **nlp-coder / nlp-tester**: read `PLAN.md` and work on tasks assigned to their role **without waiting for the user**. Skip tasks whose `Blocked by` is not yet `done`. Do nothing outside `PLAN.md`.
- **Handoff**: write output to `handoff/<role>/<task-id>.md` (what was done, commands run, result, file paths, `status: done|blocked`). Questions or blockers go in `handoff/<role>/QUESTIONS.md`, then move to the next ready task instead of stopping. Never edit `PLAN.md` or the other role's `handoff/` folder.
- **Shared tree safety**: each role edits only the paths `PLAN.md` assigns to it; no `git commit`/`push`/branch switching unless `PLAN.md` says so.
