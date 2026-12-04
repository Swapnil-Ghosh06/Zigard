# Handover to Antigravity: web v2 done on `feat/web-v2` (TASKS A28)

Paste everything below the line into Antigravity. Part 1 can start now. Part 2 waits until the user says the new
site is approved.

---

You own `notebooks/`, `demo/` and `docs/` (except `docs/superpowers/`) under `AGENTS.md`. Claude Code finished the
website v2 in `web/` on branch `feat/web-v2` (spec: `docs/superpowers/specs/2026-12-04-zigard-web-v2-design.md`).
`feat/web-v2` is merged into `main`: work on a new branch from `main` (e.g. `chore/a28`), run `uv run pytest -q` before every commit, and keep commits small (`docs: ...`, `chore(demo): ...`).
Don't edit `web/`, `src/`, `tests/`, `scripts/` or `docs/superpowers/`; add a row to `docs/TASKS.md` if you need
something there.

## Part 1, now: tidy up and check licences

Your A27 changes (`demo/models.py`, `docs/model-card.md`, the A27/F24 rows in `docs/TASKS.md`) were reviewed and
committed on `feat/web-v2` at the user's request, so there is nothing to redo there. The author is now credited:
**Swapnil Ghosh** ([@Swapnil-Ghosh06](https://github.com/Swapnil-Ghosh06)) in the README, the site footer,
`pyproject.toml` and the model card's "Developed by" line. Keep that wording consistent in anything you write.

1. `docs/results/assets/`: 15 untracked files (6.1 MB for the folder): ten `web_*.png` screenshots, `zigard_web_tour.gif`
   (1.8 MB), `zigard_hero_animated.svg`, `zigard_pipeline_animated.svg`, `zigard_wave_divider.svg` and
   `zigard_v2_results.png`. Nothing in the repo links to them. The `web_*` screenshots and the tour GIF show the **v1**
   web app, which v2 replaces; the README now uses `.github/readme/` for website images. Delete the `web_*` screenshots
   and `zigard_web_tour.gif`; keep the other four only if a doc you own will link to them, otherwise delete them too.
   Never commit audio.
2. `docs/licences.md`: settle the open **CHECK** entries (IndicF5's licence; Lahaja "being confirmed" as CC BY 4.0 or
   MIT) from the dataset/model pages, and add the exact attribution text each CC BY source asks for. If Lahaja is
   settled, tell Claude Code (TASKS row) so the README's ⏳ can change.
3. `docs/pitch/one-pager.md`: use the product names (Zigard 2 / Zigard 2 Open instead of `v2` / `v2c` in prose),
   and put the author line first in the contact block: "Swapnil Ghosh, creator of Zigard". Leave the email line
   exactly as it is: the user decides whether it stays public.
4. `notebooks/`: where a notebook prints model names for people (titles, plot legends), use the product names; keep
   run folders and ids as they are. Re-run only notebooks that take under a few minutes; list any you skipped.

## Part 2, after the user approves the new site: retire `demo/`

The Gradio prototype in `demo/` is replaced by the website in `web/` plus the API (`zigard.service`).

1. Delete `demo/` (`app.py`, `models.py`, `__pycache__/`).
2. `uv remove gradio` (updates `pyproject.toml` and `uv.lock`), then `uv run pytest -q` must still pass. Nothing in
   `src/` or `tests/` imports `demo` or `gradio` today.
3. Shared files (small edits, commit right away):
   - `README.md`: remove the line `├── demo/              Gradio prototype` from the repository tree.
   - `AGENTS.md`: in "Who edits what", change `` `notebooks/`, `demo/`, `docs/` (everything else) `` to
     `` `notebooks/`, `docs/` (everything else) ``.
   - `docs/TASKS.md`: mark A28 done.
4. Search for leftovers: `git grep -n -I -E "demo/|gradio"` should only find history notes in `docs/TASKS.md`.

Report back: the commits you made, the folder size before and after (`du -sh .`), and anything you were unsure of.
