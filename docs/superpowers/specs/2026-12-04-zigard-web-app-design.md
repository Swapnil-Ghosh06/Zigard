# Zigard web app: design spec (landing page + result page)

**Status:** spec for Antigravity to build (F22 step 4). Author: Claude Code, 2026-12-04.
**Replaces:** the Gradio demo (`demo/app.py`), which stays until this app is ready.
**Talks to:** the Zigard service, `src/zigard/service.py` (`uv run uvicorn zigard.service:app --port 8000`).

## 1. What the product is, for whom

Zigard checks whether a voice on a phone call was cloned by AI. Two kinds of people use the site:

- **Someone who just got a strange call.** A voice that sounded like a son, a manager or a bank officer asked for
  money or an OTP. They have the call recording on their phone. They want one answer, in plain words, fast, and they
  may be shaken. Many will read Hindi more comfortably than English.
- **A fraud or risk team at a bank or call centre** deciding whether to pilot Zigard. They want honest numbers, the
  limits, and to know there is an API.

The site's main job: **drop in a recording, get a plain answer, see where in the call it sounded wrong, and know how
far to trust it.** Everything else supports that.

Feedback that set the direction (user, 2026-12-03, on the Gradio demo): the dark "futuristic" look, the font, the
monospace numbers and the jargon ("percentile", "peak -1.01", "speech windows") read as AI-made and untrustworthy;
there is no landing page. No gradients. It should look real, calm and well made.

## 2. Design principles

1. **The call is the hero.** The one memorable element is the recording itself, drawn as its real waveform, with the
   parts that sounded wrong marked on it. Everything around it is quiet.
2. **Answer first, in words.** The verdict is a sentence a person would say ("Sounds like a real person"), set large.
   No percentages, no scores, no model jargon anywhere on the page.
3. **Colour means something or it isn't there.** Three verdict colours only (real, unsure, cloned). Everything else is
   ink on paper. No brand accent colour, no gradients, no glow, no shadows used as decoration.
4. **Two languages, one voice.** Key lines are in English and Hindi (Devanagari), set in one family designed for both
   scripts so they look like one product, not a translation pasted underneath.
5. **Honest by default.** Limits are said where they matter (next to the result), not hidden in a footer.

## 3. Tokens

### Colour (light theme first)

| Token | Hex | Use |
|---|---|---|
| `paper` | `#FFFFFF` | page background |
| `paper-2` | `#F3F4F1` | the call strip's ground, the drop zone, quiet panels (no shadows, no outlines unless focus) |
| `ink` | `#1E2227` | text, wordmark, primary button fill |
| `ink-2` | `#565C66` | secondary text, captions |
| `rule` | `#D8DBD5` | the few dividers that separate different kinds of content |
| `real` | `#2E7A4D` (tint `#E3F1E8`) | "sounds real": verdict, waveform marks, legend |
| `unsure` | fill `#D39B2F`, text `#8A5A12` (tint `#F8EDD7`) | "slightly unusual": turmeric. Use the dark text value for words; the fill fails contrast as text |
| `cloned` | `#B42A1F` (tint `#F8E0DC`) | "sounds machine-made": sindoor red |

Check every text/background pair for WCAG AA (4.5:1 body, 3:1 large text) before shipping; the dark `unsure` text
value exists for that reason. Verdicts are never colour alone: they always carry the words.

A dark theme can come later: same tokens, inverted ground, same three verdict hues adjusted for contrast.

### Type

**One family: Anek (Ek Type, OFL, Google Fonts).** `Anek Latin` + `Anek Devanagari`. Made in India, designed for
Latin and Devanagari together, and variable in **width** and weight. The width axis is the one typographic risk:
the verdict headline is set wide and heavy, so it reads like a stamped answer; body text stays at normal width.

| Role | Setting |
|---|---|
| Verdict headline | Anek, weight 700, width 125 (wide), 56/60 px desktop, 36/40 px mobile, sentence case |
| Page headline (landing) | Anek, weight 650, width 112, 48/54 px desktop, 32/38 px mobile |
| Section heading | Anek, weight 600, width 100, 24/30 px |
| Body | Anek, weight 400, width 100, 18/28 px, max 68 characters per line |
| Hindi lines | Anek Devanagari, same size as their English partner, line-height +10 % (matras need room) |
| Small text, captions | Anek, weight 400, 15/22 px, `ink-2` |
| Times (0:12-0:16), numbers | Anek with `font-variant-numeric: tabular-nums`. **No monospace anywhere.** |

Not allowed: all-caps labels, letter-spaced eyebrows above headings, one word picked out in italic or colour inside a
headline, middle-dot meta strings ("25.9 s · 7/7 windows"), arrows appended to buttons.

### Space and shape

- 8 px base grid. Content column 720 px for reading; the call strip and the landing hero may run to 1040 px.
- Left-aligned text everywhere (no centred paragraphs). The verdict headline is left-aligned too.
- Radius: 10 px on the drop zone and buttons only. The call strip is square-edged (it is a measurement).
- Borders only where they carry meaning: the drop zone's dashed outline (it is a target), focus rings, and `rule`
  dividers between different kinds of content. No cards-with-shadows anywhere.

### Motion

One orchestrated moment only: when a result arrives, the waveform draws left to right (~600 ms) and the marked ranges
fade in after it. Nothing animates on page load or on scroll. `prefers-reduced-motion`: no animation at all.
Button presses and the drop zone respond instantly (state change, no bounce).

## 4. Landing page (`/`)

```
+----------------------------------------------------------------------------------+
| Zigard                                                   How it works   For teams |
|                                                                                  |
| Was that voice on the call real?                                                 |
| कॉल पर वह आवाज़ असली थी?                                                            |
|                                                                                  |
| Upload a call recording. Zigard listens for the marks AI voice cloning leaves    |
| and tells you, in plain words, what it heard.                                    |
|                                                                                  |
| +------------------------------------------------------------------------------+ |
| |  Drop a recording here, or choose a file                                     | |
| |  रिकॉर्डिंग यहाँ डालें                                                           | |
| |  MP3, M4A, WAV or OGG, up to 10 minutes                                      | |
| +------------------------------------------------------------------------------+ |
| No recording? Try a real Hindi call  ·  Try a cloned Hindi call   (two text links)|
|                                                                                  |
| [ example call strip: a real analysed sample, drawn exactly like a result ]      |
|----------------------------------------------------------------------------------|
| How it works                                                                     |
| 1  You upload a recording. It is checked and then deleted; nothing is kept.      |
| 2  Zigard listens to it in 4-second pieces, the way a fraud analyst would        |
|    replay a call.                                                                |
| 3  You get one answer: sounds real, can't tell, or sounds cloned, and where.     |
|----------------------------------------------------------------------------------|
| What it can and can't do (plain, honest numbers from docs/results/)              |
|----------------------------------------------------------------------------------|
| For banks and call centres: API, pilot contact                                   |
|----------------------------------------------------------------------------------|
| footer: research prototype, data licences, GitHub                                |
+----------------------------------------------------------------------------------+
```

(The "·" above is wireframe shorthand for two separate links, not a design element.)

- **Hero = the tool.** The upload is in the first screen, not behind a "Get started" button. The headline is the
  question the visitor is actually asking.
- **Example call strip** under the drop zone: one of the two sample calls, already analysed, drawn with the real
  result component. It shows what you will get before you upload anything. Clicking it opens that result.
- **How it works** is a genuine sequence, so it is numbered 1-3. Nothing else on the site is numbered.
- **What it can and can't do**: three or four short statements with numbers taken from `docs/results/` (Antigravity
  owns those docs; use the latest F21/F22 numbers), for example:
  - "On Hindi phone calls, it caught 70 out of 70 cloned calls in our tests and wrongly flagged 0 out of 20 real ones."
  - "It has only learned Hindi so far. Real English recordings get 'can't tell' about 1 time in 5."
  - "A brand-new cloning tool it has never heard can slip past it."
  Each statement links to the full results page. No big-number-with-small-label stat tiles.
- **For teams**: one paragraph and two links (API docs, contact). The service's OpenAPI page is at `/docs` on the
  API host.
- Nav: wordmark "Zigard" (Anek, weight 700, width 125; no icon, no emoji) left; two text links right. No hamburger
  on desktop.

## 5. Result page (`/result`, also reachable as the state after upload)

```
+----------------------------------------------------------------------------------+
| Zigard                                                   Check another recording |
|                                                                                  |
| [ verdict mark: a 12 px square in the verdict colour ]                           |
| Can't tell for sure                                     (verdict headline, wide) |
| पक्का नहीं कह सकते                                                                   |
|                                                                                  |
| Most of it sounds real, but 2 parts sounded slightly unusual, most of all        |
| 0:00-0:08. Real recordings can do this too, especially in English, in noisy      |
| places, or when recorded in a web browser.                         (API reason)  |
|                                                                                  |
| +-------------------------- the call strip -----------------------------------+ |
| | ▁▃▅▇▅▃▁▂▄▆▇▆▄▂▁▃▅▆▅▃▁▂▃▅▇▅▃▂▁  (real waveform of the uploaded file)            | |
| | [=====cloned=====][==unsure==]          [=====unsure=====]                    | |
| | 0:00                                                                  0:26   | |
| +------------------------------------------------------------------------------+ |
|  ▶ Play   (playhead moves across the strip; clicking the strip seeks)            |
|                                                                                  |
| Where it sounded wrong                                                           |
|  0:00-0:08   sounds machine-made      ▶ play this part                           |
|  0:12-0:20   slightly unusual         ▶ play this part                           |
|                                                                                  |
| How far to trust this                                                            |
|  - Built for Hindi phone calls. English and other languages give more "can't     |
|    tell" results.                                                    (API notes) |
|  - A research prototype: don't use it as the only basis for a decision.          |
|                                                                                  |
| If you think this was a scam call: call 1930 (national cyber-crime helpline) or  |
| report at cybercrime.gov.in. Don't share OTPs.                                   |
|----------------------------------------------------------------------------------|
| Model: v2 (current)   change   (small, ink-2; a plain select, not a big dropdown) |
+----------------------------------------------------------------------------------+
```

- **Verdict headline** in the wide setting, ink colour, with a small square mark in the verdict colour before it. The
  whole headline is never coloured (colour is for the marks, ink is for words). Hindi line under it.
  English/Hindi headline pairs: "Sounds like a real person" / "असली आवाज़ लगती है"; "Can't tell for sure" /
  "पक्का नहीं कह सकते"; "Sounds like a cloned voice" / "नकली (AI) आवाज़ लगती है". **Have a native Hindi speaker check
  every Hindi line before release.**
- **Reason** is the API's `reason` text, unchanged.
- **The call strip** (the signature element): the uploaded file's waveform, drawn in `ink-2` on `paper-2`, computed
  in the browser with the Web Audio API (`decodeAudioData`, then min/max peaks per pixel column). Under the
  waveform, a 10 px band shows each timeline range in its level colour; `real` ranges are drawn in the `real` tint
  only (quiet), `unsure` and `cloned` in full colour (loud), `silence` left empty. Time labels at the two ends only.
  Height 120 px desktop, 88 px mobile. Clicking seeks the audio; a 2 px ink playhead moves while playing.
- **Where it sounded wrong**: the API's `suspicious` list (strongest first, max 3), each with its time range, the
  level in words, and "Play this part" (plays that range only). If the list is empty, the section is replaced by one
  line: "Nothing in this recording sounded machine-made."
- **Level words** used everywhere (legend, list, screen-reader text): real = "sounds real", unsure = "slightly
  unusual", cloned = "sounds machine-made". A window can be "sounds machine-made" inside a "Can't tell" verdict;
  that is expected (the overall verdict weighs the whole call), and the reason text already says it gently.
- **How far to trust this**: the API's `notes`, as a plain list.
- **Scam help line** only on `unsure` and `likely_cloned` results.
- **Model picker**: small, at the bottom, defaults to the API's default model; changing it re-analyses the same file.

## 6. States and copy

| State | What the person sees |
|---|---|
| Drag over | Drop zone ground turns `paper` and its dashed outline turns `ink`; text "Drop to check it" |
| Uploading / analysing | The file name, then "Listening to the recording..." with a thin determinate bar for upload and an indeterminate one for analysis. Typical time: a few seconds per minute of audio |
| `too_short` | "That recording is too short. Please use at least 1 second of speech." + "Choose another file" |
| `no_speech` | "We couldn't hear any speech in that recording." + "Choose another file" |
| `unreadable` | "We couldn't read that file as audio. Try MP3, M4A, WAV or OGG." |
| `too_large` / `too_long` | The API message, unchanged |
| `empty` | "That file is empty." |
| Service down, or `model_unavailable` | "Zigard isn't reachable right now. Try again in a minute." + "Try again" |

Errors appear in place of the result, in ink with a `cloned`-coloured square mark, never as a toast. Use the API's
`detail.message` text as-is; it is already written for people.

Buttons say what they do: "Choose a file", "Check another recording", "Play", "Play this part", "Try again". No
"Submit", no "Get started", no arrows.

## 7. Behaviour and quality floor

- Responsive down to 360 px wide: the strip keeps full width, the time list stacks.
- Keyboard: drop zone is a button (Enter/Space opens the file picker); the strip is focusable and arrow keys seek by
  4 s; visible focus ring (2 px `ink`, 2 px offset) everywhere.
- Screen readers: the strip has a text equivalent (the suspicious list plus "rest of the recording sounds real").
- Privacy line by the drop zone: "Your recording is checked and then deleted. Nothing is stored." (true for the
  service: uploads go to a temp folder that is removed after each request; keep it true).
- Load fonts with `font-display: swap`; subset Devanagari + Latin.
- No analytics or third-party scripts in v1.

## 8. API contract (what the front end reads)

`POST {API}/analyze`, multipart: `file` (required), `model` (optional id from `GET /models`). Response 200:

```json
{
  "verdict": "unsure",
  "headline": "Can't tell for sure",
  "reason": "Most of it sounds real, but 2 parts sounded slightly unusual, most of all 0:00-0:08. ...",
  "notes": ["Built for Hindi phone calls. ...", "A research prototype: ..."],
  "seconds": 25.93,
  "timeline": [{"start_s": 0.0, "end_s": 4.0, "level": "cloned"}, {"start_s": 4.0, "end_s": 8.0, "level": "unsure"}],
  "suspicious": [{"start_s": 0.0, "end_s": 8.0, "level": "cloned", "label": "0:00-0:08"}],
  "model": {"id": "v2", "label": "v2 (current)"}
}
```

`verdict` is one of `likely_real`, `unsure`, `likely_cloned`; `level` is one of `real`, `unsure`, `cloned`,
`silence`. Errors: `{"detail": {"code": "...", "message": "..."}}` with codes `too_short`, `no_speech`,
`unreadable`, `empty` (422), `too_large`, `too_long` (413), `unknown_model` (404), `model_unavailable` (503: show
it like "Service down"; also sent when the server is missing a tool such as ffprobe).
Since F23 all times are **original-file seconds** (leading silence trimmed for scoring is added back), so they line
up with the browser's own waveform and `<audio>` time, and timeline segments **no longer overlap** (the final window is
clipped to start where the previous one ends). The timeline can start after 0:00 when the recording opens with silence.

`GET /models` -> `{"models": [{"id": "v2", "label": "v2 (current)", "default": true}, ...]}`. `GET /health`.
`GET /samples` -> `{"samples": [{"id": "real", "label": ..., "credit": ..., "media_type": "audio/flac",
"url": "/samples/real", "available": true}, {"id": "cloned", ...}]}`; `GET /samples/{id}` returns the audio
(404 `unknown_sample` / `sample_unavailable`). Use these for the two sample buttons and show each `credit`
in small text under the result (F23).
CORS allows `localhost:3000` and `localhost:5173` by default (`ZIGARD_CORS_ORIGINS` to change).

## 9. Build notes for Antigravity

- New folder `web/` (Antigravity's, per AGENTS.md): Vite + React + TypeScript, plain CSS with the tokens above as
  custom properties. No UI kit, no Tailwind component library, no icon set (the only "icons" are the play triangle
  and the verdict square, drawn in CSS/SVG).
- Dev: `uv run uvicorn zigard.service:app --port 8000` and `npm run dev` in `web/` (port 5173), API base URL from an
  env var. The two sample calls are the demo's existing samples.
- Keep `demo/` (Gradio) working until the new app is reviewed; then retire it in a separate task.
- Before calling it done: screenshots of landing + the three verdict states + two error states, desktop and 375 px
  mobile, checked against this spec; a native Hindi speaker has checked the Hindi lines.
