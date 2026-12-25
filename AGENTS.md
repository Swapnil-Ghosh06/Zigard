# Zigard: agent rules (Claude Code + Antigravity)

Zigard detects **cloned voices in Indian phone-call audio** (Hindi + Indian English in v1).
Design: `docs/superpowers/specs/2026-11-30-zigard-voice-clone-detector-design.md`
Current plan: `docs/superpowers/plans/2026-12-25-zigard-f49-second-exam.md` (before it: `2026-12-25-zigard-f48-mistakes.md`)
**Start here (2026-12-18 handoff): `docs/superpowers/2026-12-18-handoff.md`**: status, results, rules and ranked next steps.
Task board: `docs/TASKS.md`

## Hard rules
- Python 3.12 via `uv`. Run everything as `uv run ...`. Add packages with `uv add`, never `pip install`.
- Model input: **mono, 16 kHz, float32 in [-1, 1]**, max **10 s**; clips shorter than **1 s** are rejected.
- Labels: **1 = fake/cloned, 0 = real**. Scores: **higher = more likely fake**.
- Manifest columns (exact): `path,label,speaker,language,system,split,source`. `system = "bonafide"` for real clips.
- Phone presets (exact names): `clean`, `g711_mulaw`, `g711_alaw`, `opus_nb`, `g722`, `g711_mulaw_noisy`.
- **Train, encode and score on Kaggle only**, never on the author's Mac (light CSV work there is fine).
- **Never commit audio.** `data/` and `runs/` are gitignored.
- **Public datasets only**, no self-recorded audio. Record each source + licence in `data/SOURCES.md`
  (template: `docs/data-sources-template.md`).
- No speaker may appear in two splits. The held-out cloning system appears only in `test_unseen`.

## Who edits what
| Folder | Owner |
|---|---|
| `src/`, `tests/`, `configs/`, `scripts/`, `web/`, `docs/superpowers/` | Claude Code |
| `notebooks/`, `docs/` (everything else) | Antigravity |
| `AGENTS.md`, `docs/TASKS.md`, `README.md`, `pyproject.toml`, `uv.lock` | shared: small edits, commit right away |

Only edit files in your own folders. If you need a change in the other side's folder, add a row to `docs/TASKS.md`.

## Workflow
- Run `uv run pytest -q` before every commit; don't commit red.
- Small commits, one task per commit, with a clear message (`feat(data): ...`, `docs: ...`).
- Notebooks import from `zigard` (the package). They don't copy code out of `src/`.
