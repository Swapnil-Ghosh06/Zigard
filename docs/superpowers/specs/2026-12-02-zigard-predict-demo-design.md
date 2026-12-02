# Zigard predict + calibrated verdict (F17, F18, F19): short design

**Why:** a demo the user can show (banks, Truecaller) now; a better model (F13) later drops in unchanged.
Antigravity builds the Gradio page (A9) on top of this.

**Goals:** `zigard.predict(path)` on any audio file >= 1 s, any length; a 3-band verdict; per-window scores.
**Non-goals:** the page itself (A9), any model improvement, real-decision use (demo only).

**Approaches considered:** (a) score only the first 10 s, as evaluate.py does: misses fakes later in a call;
(b) sliding 4 s windows, max over windows (chosen): matches training's 4 s crops, gives the timeline;
(c) mean over windows: a short cloned stretch would be averaged away.

**Design (approved 2026-12-02):**
- Load the whole file with `load_clip` (no 10 s cap), cut into non-overlapping 4 s windows. A leftover tail
  becomes the final 4 s of the recording (overlapping the previous window). Only recordings under 4 s are tiled,
  as `ClipDataset` does. Each window is peak-normalised. (Changed during build: tiling a 1 s tail made real
  Kathbath clips score +6.6, i.e. "likely cloned".)
- Overall score = max window score (a logit, higher = fake). `percent` = share of val real clips scoring
  below it ("scores higher than X% of real calls"). Changed from sigmoid(score) during build: the "likely
  cloned" cut-off sits at logit -3, so sigmoid would show "likely cloned (5%)".
- Verdict from `calibration.json` next to the head: `likely cloned` if score >= q99 of val real scores (1% of
  seen reals), `unsure` if >= q90, else `likely real`. Thresholds use val reals only.
- Known limit: val has only seen cloning tools; on unseen tools more real callers are flagged (v1: 10-13% at
  95% catch). The page must say "demo, not for real decisions".

**Review fixes (Opus review, 2026-12-02):**
- C1: the verdict uses percent = 100 * F(max score) ** k, where F is the val real per-window distribution and k
  is the number of speech windows scored. Bands: >= 99 likely cloned, >= 90 unsure. On 60 test_unseen real
  pseudo-calls (~16 windows) "likely cloned" fell from 52% (1-window threshold) to 12%. The remaining excess over
  1% is model shift (unseen speakers score higher than val reals), for F13. All 20 unseen-tool fake calls are
  still "likely cloned".
- I2: windows with < 50% of frames within 40 dB of the loudest frame (and above -60 dBFS) are not scored;
  a file with none raises NoSpeechError.
- I3: calibration uses only the phone-codec presets (g711_mulaw, opus_nb) by default.
- I4: calibration.json stores head.pt's sha256 and PREPROCESS_VERSION; `from_run` refuses a mismatch.
