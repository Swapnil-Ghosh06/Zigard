# Zigard web v2: design spec

Status: **for the user's OK**, 2026-12-04, branch `feat/web-v2`. Nothing in `web/` is built until this is approved.
Replaces the visual and motion direction of `2026-12-04-zigard-web-app-design.md`.

**Kept from that spec unchanged:** the API contract (`/health`, `/models`, `/samples`, `/samples/{id}`,
`POST /analyze`), the service's headline, reason, notes and error text used word for word, no raw scores or
percentages, verdict colours meaning only real / can't tell / cloned, English + Hindi side by side, the honest-limits
content, and the regression list (section 9).

The approved look is the scratchpad prototype `proto4/` (round 4 plus the fixes after it). This spec describes it so
it can be rebuilt properly in React; where the prototype and this spec differ, this spec wins.

## 1. How we got here

| Round | What was shown | Verdict |
|---|---|---|
| 1 | Static mockups A (live wire), B (inland letter), C (Hindi poster) | "I want something better" |
| 2 | Eczar headings, cream/dual-tone colours | Wrong font and colours; not lively; but looked professional |
| 3 | Cobalt blue, full-bleed ASCII on one long page | Blue rejected; laggy (30 fps canvas); wanted multiple pages and real buttons |
| 4 | Neutral paper + one accent, WebGL ASCII orb, 6 pages | Approved ("very nice"); marigold, then **rani pink** chosen |
| 4.1 | Orb on a dark card with green glyphs | Rejected: orb goes back on the page |
| 4.2 | Floating call cards around the orb, corner dot grid | Rejected as clutter: removed |
| 4.3 | Live words on the voice page, phone layout | Kept: on-device browser recognition only (no in-browser Whisper download) |

Saved as a memory (`web-v2-visual-direction`) so later sessions don't drift back to rejected looks.

## 2. Reference teardown: wisprflow.ai (principles, not assets)

Captured 2026-12-04 at 1440 px and 375 px. Their stack: Webflow + GSAP 3.15 (ScrollTrigger, SplitText, DrawSVG,
MotionPath), native scroll.

| What they do | What Zigard took |
|---|---|
| The product's core act is the hero (live transcript on a path through a waveform) | Our core act is *listening*: the hero orb breathes with a real recording; real vs cloned on either side of a seam you can drag |
| Pop-ins: `cubic-bezier(0.34, 1.56, 0.64, 1)`, 0.28–0.45 s | One `--pop` token for things that arrive (verdict square, chips, flagged parts), never for controls |
| Utility motion short and flat (0.15–0.32 s) | `--quick` token for hover, press, focus |
| Header 156 → 84 px as you scroll | Header 76 → 62 px, gains a blurred surface once content passes under it |
| Scroll-linked scale of a media card | The example result card tilts flat and grows into place as it scrolls in |
| Pinned story with a step list | "How it works" pins: call comes in → 4-second pieces → answer |
| Lagged scrubbing for softness | `scrub: 1` plus Lenis smoothing (section 3) |
| Empty corners filled with product fragments | Tried and rejected by the user as clutter; corners stay calm, visuals sit beside page headlines instead |
| Testimonials, client-logo ticker | Not used: we have neither and won't fake them. The ticker shows the public datasets instead |

## 3. Motion stack

**GSAP 3.15 + ScrollTrigger + Lenis**, plus cross-document View Transitions. No Motion (Framer).

- **Lenis** (MIT) for smooth wheel scrolling, driven by GSAP's ticker (`lenis.on("scroll", ScrollTrigger.update)`,
  `gsap.ticker.add(t => lenis.raf(t * 1000))`, `lagSmoothing(0)`). The draft said "no Lenis"; the user preferred the
  smoother feel in round 4, and these rules keep it native-feeling:
  - Lenis only smooths the wheel; touch scrolling stays native (`syncTouch: false`).
  - Keyboard scrolling, find-in-page and focus still work; anchor links go through `lenis.scrollTo`.
  - `prefers-reduced-motion`: Lenis is not started at all.
- **GSAP licence:** "Standard No-Charge" (free for commercial use, not OSI open source; it only forbids building a
  competitor to Webflow's visual builder). Record it in the build PR.
- **Rules:** animate transform, opacity, canvas and WebGL only; every animated element has a reduced-motion end
  state; one orchestrated moment per page (headline lines rise on load), not a fade-in on every paragraph.
- **Budget:** 60 fps. Measured on the prototype with a frame-time probe: median and p95 16.7 ms, 0 frames over 33 ms,
  on desktop, on a phone profile at 4× CPU slowdown, and on the voice page while recording.

## 4. The look

### Colour
| Token | Light | Dark | Use |
|---|---|---|---|
| `--paper` | `#F5F5F3` | `#0E0E0E` | Page |
| `--surface` | `#FFFFFF` | `#181818` | Cards, chips |
| `--ink` / `--ink-2` / `--ink-3` | `#121212` / `#4A4A48` / `#8C8C88` | `#EDEDEA` / `#B5B5B0` / `#77776F` | Text |
| `--rule` | `#E3E3DF` | `#2A2A28` | Borders |
| `--accent` | `#D4157C` rani pink | same | Brand: primary buttons, nav underline, highlights. **Never** a verdict |
| `--real` | `#12804B` | lifted for AA | Verdict only |
| `--unsure` | `#8A8F98` | lifted for AA | Verdict only |
| `--cloned` | `#E0402E` | lifted for AA | Verdict only |

The prototype's accent switcher (marigold, violet, mono) is a review tool only and is **not** shipped.
Verdict colours are re-checked for WCAG AA (4.5:1 text, 3:1 bands) in both themes at build time.

### Type
- **Geist** (OFL) for everything Latin; **Mukta** (OFL) for Devanagari, set next to English at real size, not as a
  caption. **Geist Mono** only inside ASCII art.
- Self-hosted through Fontsource packages (no Google Fonts request in production).
- Scale: display `clamp(42px, 5.5vw, 80px)` / −0.045em; h2 `clamp(32px, 3.8vw, 54px)`; body 17 px; on phones
  display 32–40 px, h2 24–30 px, body 15 px.

### Buttons
One `.btn` system: 50 px (44 px on phones), 14 px radius, fill sweeps up from the bottom on hover, presses scale to
0.975. Variants: ink (default), accent (one per view, the main action), ghost. The main call to action is
magnetic on desktop only.

### The orb (home hero, For banks hero)
- WebGL2, two passes: a raymarched sphere shaded into a cell-sized texture, then glyphs left of the seam (ink, accent
  highlights) and Bayer-dithered square pixels right of it (cloned red).
- Breathes with the real sample's loudness envelope; pointer tilts it; the seam drifts on its own and can be dragged.
- **Drawn straight on the page** (no card). Only the "Real voice" / "Cloned voice" chips and "Drag to compare" sit
  with it.
- **Arrives:** cells resolve from the centre outwards with an accent glint at the edge (2.2 s). **Leaves:** dissolves
  as the hero scrolls away, chips fade with it.
- Pauses when off screen. Reduced motion: drawn once, fully formed, no breathing.
- Fallback when WebGL2 is unavailable: a static image of the orb.

## 5. Pages

Multi-page site, one HTML entry per page (section 8). All pages share the header (Home, How it works, Results,
For banks, Try your voice; theme toggle; "Check a recording") and the footer (1930 helpline, cybercrime.gov.in,
links).

| Page | Path | What's on it |
|---|---|---|
| Home | `/` | Hero (headline + Hindi line + orb), dataset ticker, "One plain answer" with the live example result (API's cloned sample, captioned as Indic Parler-TTS), three steps with dithered scans, three numbers, For-banks ink panel with a curl snippet |
| Check a recording | `/check` | Drop zone, public samples from `GET /samples` with credits, listening animation ("Listening to 0:04 to 0:08"), result: verdict lockup, call strip, "Where it sounded wrong" with *Play this part*, "How far to trust this", model picker, helpline line. `?sample=` deep link |
| How it works | `/how` | Split hero with a dithered scan, pinned story (call → 4-second pieces → answer), "What it listens for, and what it can't do" |
| Results | `/results` | Counters (70 of 70, 0 of 20, 3 to 5 per 100), real-world conditions table with bars, data and licence table |
| For banks | `/teams` | Orb hero, API, privacy, pilot features |
| Try your voice | `/voice` | Recorder (section 6) and tips |

Content rules: every number comes from `docs/results/`; no testimonials or client logos; "research prototype" is
said plainly.

## 6. Try your voice

- **Recorder:** dark card. A mound of characters driven by the live microphone (`AnalyserNode`); grains fly from the
  mound into a recording strip that writes one column per 50 ms; timer; one round mic button (stop square while
  recording).
- **Recording:** `getUserMedia` with echo cancellation, noise suppression and auto-gain **off** (noise suppression
  doubles false "cloned" answers, F22). `MediaRecorder` → decode → 16 kHz mono → WAV in the browser.
- **After:** Play, Download (WAV), Check this recording (`POST /analyze`), Record again. The strip recolours by the
  result's timeline; the result card and notes appear below. Browser-recording caveat shown under the notes.
- **Live words:** the browser's own on-device speech recognition only (`SpeechRecognition` with
  `processLocally = true`, checked with `SpeechRecognition.available()`; Chrome and Edge). Words rise into the card as
  you speak (new words pop in pink, words still being worked out are dimmer; latest 18 on desktop, 7 on phones).
  A हिंदी / English switch picks `hi-IN` or `en-IN`. If the browser needs its speech pack, it's fetched by the
  browser and words start when ready. **Browsers without on-device recognition (Brave, Safari, Firefox) show one
  short note and just the mound; cloud recognition is never used**, so nothing leaves the device until *Check*.
- **Honesty:** the page says it checks real vs cloned; it does not claim to measure how clonable a voice is.

## 7. Phones

Same pages, a layout made for phones (not a separate site, not a shrunken desktop):
- Compact type and 44 px buttons; paired buttons sit side by side; a lone button keeps its natural width.
- Steps and tips become swipeable card rows (scroll-snap); the three numbers sit in one row.
- Smaller orb (≤ 300 px) so headline, buttons and orb fit the first screen; header 56 px; compact footer.
- Results tables stack each bar under its number.
- Measured result in the prototype: pages 35–45 % shorter (home 6.9 → 4.0 screens).

## 8. Build plan

**Stack:** React 19 + TypeScript + Vite (already in `web/`). Vite multi-page build (one HTML entry per page) so
cross-document View Transitions work and no router is needed; the check page keeps `pushState`/`popstate` for its
landing ↔ result states.

**New dependencies (asking for OK here):** `gsap` (Standard No-Charge licence), `lenis` (MIT),
`@fontsource-variable/geist`, `@fontsource-variable/geist-mono`, `@fontsource/mukta` (all OFL). Nothing else.

**Structure:**
```
web/
  index.html  check.html  how.html  results.html  teams.html  voice.html
  src/
    pages/        Home.tsx  Check.tsx  How.tsx  Results.tsx  Teams.tsx  Voice.tsx
    components/   Header  Footer  Button  ResultCard  CallStrip  Orb  Scan  Listening  Recorder  LiveWords
    lib/          api.ts (VITE_API_BASE)  motion.ts (GSAP + Lenis setup, reduced motion)  theme.ts  wav.ts  speech.ts
    gl/           orb shaders
    styles/       tokens.css  base.css  pages.css
```

**Steps** (each one a small commit with `npm run build` and `uv run pytest -q` green):
1. Tokens, fonts, theme (no-flash inline script), header, footer, buttons, page shells.
2. Motion setup: GSAP + Lenis, reduced motion, View Transitions.
3. Orb component (WebGL2 + static fallback).
4. Home.
5. Check a recording: port v1's API flow (samples, cancel, errors, history) into the new result card.
6. How it works, Results, For banks.
7. Try your voice (recorder, WAV, live words).
8. Phone layout pass.
9. Quality pass (section 10), screenshots and recordings in light and dark, review.

## 9. Regression list (must still hold)
- Sample buttons use `GET /samples`, show each sample's credit, fetch audio from the API (no dev-only middleware, no
  training clips).
- The landing example is the API's cloned sample with a correct caption; never a real person labelled "machine-made".
- Window times are original-file seconds; call strip, flagged ranges and *Play this part* line up with the audio.
- Back/URL behaviour, cancelling an in-flight sample, honest errors (only a missing response says "unreachable"),
  first Tab stop is a visible control, `role="alert"` on the error message only, favicon.
- Deploy-agnostic: static front end + separate API, API URL from `VITE_API_BASE`, samples served by the API, no
  hosting-specific code.
- `demo/` keeps working until the new site is approved. After approval: a `docs/TASKS.md` row and a paste-ready
  prompt for Antigravity to retire `demo/`.

## 10. Quality bar
- Lighthouse performance ≥ 90 and accessibility ≥ 95 on every page (desktop and mobile).
- No console errors; 60 fps (section 3).
- Full keyboard path: skip link, visible focus, the orb seam adjustable with arrow keys, recorder operable by keyboard.
- Screenshots and recordings in light and dark, desktop and phone.
- `npm run build` and `uv run pytest -q` pass.

## 11. Open items
- **Hindi lines need a native-speaker check**, including the voice page's suggested sentence.
- **"Talk to us about a pilot"** needs a destination (email or form). No contact address is published yet.
- **"API documentation"** links to the service's `/docs`; "Pilot summary" to `docs/pitch/one-pager.md`. Confirm.
