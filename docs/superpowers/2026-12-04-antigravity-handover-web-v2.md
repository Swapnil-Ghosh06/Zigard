# Handover to Antigravity after website v2 (TASKS A28)

Paste everything below the line into Antigravity as one message. The user has approved the new site, so every part
can start now.

---

You are Antigravity, working in the Zigard repository (`/Users/swapnil/Code With Swap/Zigard`, GitHub
`Swapnil-Ghosh06/Zigard`). Zigard detects cloned voices in Hindi phone-call audio. Read `AGENTS.md` first and follow it.

## What changed since you last worked here

- The new website (v2) in `web/` is finished and merged into `main` (spec:
  `docs/superpowers/specs/2026-12-04-zigard-web-v2-design.md`). It replaces the old v1 web app **and** the Gradio
  prototype in `demo/`.
- Your A27 work (model display names in `demo/models.py` and the naming note in `docs/model-card.md`) was reviewed
  and committed by Claude Code at the user's request. Claude Code also did F24: the API (`GET /models`) and the
  website now show **Zigard 2** (`v2`), **Zigard 1** (`v1`) and **Zigard 2 Open** (`v2c`). Internal ids and run
  folders stay `v1` / `v2` / `v2c`.
- **The author is credited everywhere:** **Swapnil Ghosh** ([@Swapnil-Ghosh06](https://github.com/Swapnil-Ghosh06)),
  in the README "Author" section, the website footer ("© 2026 Swapnil Ghosh"), `pyproject.toml` and the model card's
  "Developed by" line. Use the same name and link in anything you write. Third-party models and datasets are credited
  only as their licences require (one short line or a licence table), never as co-authors.
- The old v1 website screenshots (`docs/results/assets/web_*.png`, `zigard_web_tour.gif`) were removed from the
  working tree. Website images for the README now live only in `.github/readme/` (Claude Code owns those).

## Rules for this job

- Start from the latest `main`: `git switch main && git pull`, then make a branch: `git switch -c chore/a28-cleanup`.
- Edit only your folders (`notebooks/`, `demo/`, `docs/` except `docs/superpowers/`), plus small edits to the shared
  files `README.md`, `AGENTS.md`, `docs/TASKS.md`, `pyproject.toml` and `uv.lock` where a step below says so.
  Do not touch `web/`, `src/`, `tests/`, `scripts/`, `configs/`, `.github/` or `docs/superpowers/`. If something there
  needs changing, add a row to `docs/TASKS.md` for Claude Code instead.
- Run `uv run pytest -q` before **every** commit; never commit red. Use `uv` for everything; never `pip install`.
- One task per commit, with clear messages (`chore(demo): ...`, `docs: ...`). **Never commit audio.**
- Report the folder size with `du -sh .` before you start and when you finish.
- Do not push or merge. The user or Claude Code will do that after reviewing your branch.

## Task 1: retire the Gradio demo (`demo/`)

The website (`web/`) plus the API (`uv run uvicorn zigard.service:app`) replace it.

1. Delete the folder: `git rm -r demo/` (also remove any leftover `demo/__pycache__/` on disk).
2. Remove the dependency: `uv remove gradio`. This updates `pyproject.toml` and `uv.lock`. Then run
   `uv run pytest -q` (234 tests must pass) and `uv run python -c "import zigard.service"`. Nothing in `src/` or
   `tests/` imports `demo` or `gradio`; if something does, stop and add a TASKS row for Claude Code.
3. Delete the tracked screenshots of the Gradio demo: `docs/results/assets/demo_screenshot_cloned.png`,
   `demo_screenshot_empty.png`, `demo_screenshot_real.png`, `demo_screenshot_timeline.png` and `zigard_demo.gif`.
   Before deleting, run `git grep -n "demo_screenshot\|zigard_demo.gif"`. Only the history note in `docs/TASKS.md`
   (row A11) should mention them; leave that row as it is.
4. Shared files:
   - `README.md`: in "Project layout", delete the line `├── demo/              Gradio prototype`. In the paragraph
     under it, change "**Antigravity** owns `notebooks/`, `demo/` and the rest of `docs/`" to
     "**Antigravity** owns `notebooks/` and the rest of `docs/`".
   - `AGENTS.md`: in "Who edits what", change `` `notebooks/`, `demo/`, `docs/` (everything else) `` to
     `` `notebooks/`, `docs/` (everything else) ``.
5. In docs you own, replace instructions that tell people to run the demo (`uv run python demo/app.py`) with the
   website + API: "Run the API with `uv run uvicorn zigard.service:app --port 8000` and the website with
   `cd web && npm install && npm run dev`, then open http://localhost:5173." Check `docs/results/f13-results.md`,
   `docs/results/f21-results.md` and `docs/results/first-results.md` (`git grep -n -i "demo/\|gradio" docs`).
   Old results that describe what happened at the time keep their wording: add "(the Gradio demo was retired on
   2026-12-04; use the website)" rather than rewriting history.
6. Final check: `git grep -n -I -i -E "demo/|gradio"` should now only find history in `docs/TASKS.md`, files in
   `docs/superpowers/` (Claude Code's; leave them), `research_notes/`, and the separate `uv.lock` files in
   `scripts/gen/`. List anything else you find in your report.

Commits: `chore(demo): retire the Gradio demo (website replaces it)` and `docs: point demo instructions to the website`.

## Task 2: remaining untracked files in `docs/results/assets/`

Four untracked files are left: `zigard_hero_animated.svg`, `zigard_pipeline_animated.svg`, `zigard_wave_divider.svg`
and `zigard_v2_results.png`. Nothing links to them.
- If `zigard_v2_results.png` is a correct chart of the current Zigard 2 results (check every number against
  `docs/results/f21-results.md`), link it from `docs/results/f21-results.md` and commit it. Otherwise delete it.
- Delete the three SVGs unless a doc you own links to them in this job. The README already has its own banner and
  pipeline images in `.github/readme/`.
- Afterwards, `git status --short docs/` must be empty.

## Task 3: model card (`docs/model-card.md`)

The top "Status" line still describes **Zigard 1** (`runs/2026-12-02-xlsr-head-v1`), but the default model is now
**Zigard 2** (`v2`, F21): `DEFAULT_RUN` in `src/zigard/predict.py` (currently `runs/2026-12-03-xlsr-head-v2-v4`;
read it, don't guess). Zigard 2 Open is `runs/2026-12-03-xlsr-head-v2c`.
1. Rewrite the Status line for Zigard 2, and add a short section for **Zigard 2 Open** (`v2c`, trained only on data
   that allows commercial use). Take every number from `docs/results/f21-results.md` and the README "Results"
   section; don't invent numbers or round them differently.
2. Keep the existing "Product naming" note and the "Developed by: Swapnil Ghosh" line exactly as they are.
3. Keep the v1 tables as history under a heading such as "Earlier model: Zigard 1".
4. Licences: Zigard 2 is research-only (IndicSynth and MLAAD are CC BY-NC 4.0); Zigard 2 Open is the commercial path.

Commit: `docs: model card describes Zigard 2 and Zigard 2 Open`.

## Task 4: licences (`docs/licences.md`)

1. Settle the open **CHECK** entries, starting with **IndicF5** (AI4Bharat): read its Hugging Face model card and
   repository licence file, and record the licence with the URL you read it from and today's date.
2. **Lahaja** (AI4Bharat): the README says "being confirmed (CC BY 4.0 / MIT)". Find the licence on the dataset page
   and record it the same way.
3. For every CC BY 4.0 source, add the attribution text the source asks for (title, creator, licence, link).
4. If Lahaja's licence is settled, add a TASKS row for Claude Code: "README: Lahaja licence is X; update the ⏳ in
   the Data and licences table". Don't edit that README table yourself.

Commit: `docs: settle IndicF5 and Lahaja licences, add attribution text`.

## Task 5: pilot one-pager (`docs/pitch/one-pager.md`)

The website's "Pilot summary" link opens this file.
1. Use the product names in prose: Zigard 2 instead of `v2`, Zigard 2 Open instead of `v2c`, Zigard 1 instead of
   `v1`. Ids may stay in code-style text where they are technical (for example `model=v2` in an API example).
2. Contact block: the user decided **not** to publish a personal email address here. Replace the current contact
   line with:
   `**Contact:** Swapnil Ghosh, creator of Zigard · [GitHub](https://github.com/Swapnil-Ghosh06) · [Pilot enquiries (GitHub Issues)](https://github.com/Swapnil-Ghosh06/Zigard/issues/new?title=Pilot%20enquiry)`
   (this matches the website's "Ask about a pilot on GitHub" button).
3. Check every number against `docs/results/f21-results.md`.

Commit: `docs: one-pager uses product names and GitHub contact`.

## Task 6: product names in results docs and notebooks

1. In `docs/results/*.md` and `docs/*.md` (not `docs/superpowers/`): where prose speaks to people, add the product
   name the first time a model appears, e.g. "Zigard 2 (`v2`)". Don't rename run folders, ids, file names or table
   columns that refer to code.
2. In `notebooks/`: where a notebook shows model names to people (titles, plot legends, printed summaries), use the
   product names. Keep ids in code. Re-run only notebooks that finish in a few minutes; list the ones you skipped and
   why. Never save audio in notebook outputs.

Commit: `docs: product model names in results and notebooks`.

## Task 7: task board

In `docs/TASKS.md`, mark **A28** done with a one-line summary of what you did (demo retired, assets tidied, model
card, licences, one-pager, names). Commit: `docs: A28 done`.

## Report back to the user

1. Your commits on `chore/a28-cleanup` (`git log --oneline main..HEAD`).
2. `du -sh .` before and after.
3. The `git grep` results from Task 1 step 6.
4. The IndicF5 and Lahaja licences, with the URLs you read them from.
5. Anything you were unsure about or skipped, and why.
