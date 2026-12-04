/* Live words while recording. Only the browser's own on-device speech recognition is used
   (SpeechRecognition with processLocally = true, checked with SpeechRecognition.available()), so neither the audio nor
   the words leave the device. Chrome and Edge offer it. Browsers without it (Brave, Safari, Firefox), or that would
   send audio to a cloud service, get a short note instead. Words are drawn into `el` and animated in. */
import { REDUCED, gsap } from "./motion";

export type WordsLang = "hindi" | "english";
const CODES: Record<WordsLang, string> = { hindi: "hi-IN", english: "en-IN" };
export const CANT_WORDS = "No live words here: this browser can't recognise speech on your device (Chrome and Edge can). Nothing is sent.";

interface Result { isFinal: boolean; 0: { transcript: string } }
interface SR {
  lang: string; continuous: boolean; interimResults: boolean; maxAlternatives: number; processLocally?: boolean;
  onresult: ((e: { results: ArrayLike<Result> }) => void) | null;
  onend: (() => void) | null;
  onerror: ((e: { error: string }) => void) | null;
  start(): void; stop(): void;
}
interface SRClass {
  new (): SR;
  available?: (o: { langs: string[]; processLocally: boolean }) => Promise<string>;
  install?: (o: { langs: string[]; processLocally: boolean }) => Promise<boolean>;
}
// looked up lazily: this module is also imported when pages are pre-rendered at build time (no window there)
const getSR = (): SRClass | undefined => { const w = window as unknown as { SpeechRecognition?: SRClass; webkitSpeechRecognition?: SRClass }; return w.SpeechRecognition || w.webkitSpeechRecognition; };

type Word = { w: string; final: boolean };

export function createLiveWords(el: HTMLElement, isRecording: () => boolean) {
  let rec: SR | null = null, on = false, base: Word[] = [], cur: Word[] = [], shown: Array<HTMLElement | null> = [];
  const keep = () => (innerWidth < 640 ? 7 : 18);

  function note(text: string) {
    let n = el.querySelector<HTMLElement>(".note");
    if (!n) {
      el.replaceChildren();
      n = document.createElement("span");
      n.className = "note";
      el.appendChild(n);
      if (!REDUCED) gsap.from(n, { opacity: 0, y: 8, duration: 0.6, ease: "power3.out" });
    }
    n.textContent = text;
  }
  function render(all: Word[]) {
    if (el.querySelector(".note")) { el.replaceChildren(); shown = []; }
    const first = Math.max(0, all.length - keep());
    all.forEach((it, i) => {
      if (i < first) { shown[i]?.remove(); shown[i] = null; return; }
      let s = shown[i];
      if (!s) {
        s = document.createElement("span");
        s.className = "w fresh";
        s.textContent = it.w;
        el.appendChild(s);
        shown[i] = s;
        if (!REDUCED) gsap.fromTo(s, { opacity: 0, y: 18, scale: 0.8, filter: "blur(8px)" }, { opacity: 1, y: 0, scale: 1, filter: "blur(0px)", duration: 0.55, ease: "back.out(2)" });
        const node = s;
        setTimeout(() => node.classList.remove("fresh"), 350);
      } else if (s.textContent !== it.w) s.textContent = it.w;
      s.classList.toggle("interim", !it.final);
    });
    for (let i = all.length; i < shown.length; i++) shown[i]?.remove();
    shown.length = all.length;
  }
  async function status(code: string): Promise<string> {
    const SRC = getSR();
    if (!SRC || typeof SRC.available !== "function") return "unavailable";
    try { const a = await SRC.available({ langs: [code], processLocally: true }); return a === "downloading" ? "downloadable" : a; } catch { return "unavailable"; }
  }

  return {
    clear() { el.replaceChildren(); shown = []; },
    async start(lang: WordsLang) {
      el.replaceChildren(); shown = []; base = []; cur = []; on = false;
      if (lang === "hindi") el.setAttribute("lang", "hi"); else el.removeAttribute("lang");
      const code = CODES[lang];
      const SRC = getSR();
      let s = await status(code);
      if (s === "downloadable" && SRC?.install) {
        note("Getting your browser's on-device speech pack. Keep talking: words start when it's ready.");
        const ok = await Promise.race([SRC.install({ langs: [code], processLocally: true }).catch(() => false), new Promise<string>((r) => setTimeout(() => r("slow"), 30000))]);
        if (!isRecording()) return;
        if (ok === "slow") { note("The speech pack is still downloading. Words will show on your next recording."); return; }
        s = ok ? await status(code) : "unavailable";
      }
      if (!isRecording()) return;
      if (s !== "available" || !SRC) { note(CANT_WORDS); return; }
      el.replaceChildren();
      const r = new SRC();
      r.lang = code; r.continuous = true; r.interimResults = true; r.maxAlternatives = 1; r.processLocally = true;
      r.onresult = (e) => {
        const all: Word[] = [];
        for (let i = 0; i < e.results.length; i++) { const res = e.results[i]; res[0].transcript.trim().split(/\s+/).filter(Boolean).forEach((x) => all.push({ w: x, final: res.isFinal })); }
        cur = all;
        render(base.concat(all));
      };
      r.onend = () => { base = base.concat(cur.filter((x) => x.final)); cur = []; if (on) try { r.start(); } catch { /* already running */ } };
      r.onerror = (e) => { if (["language-not-supported", "service-not-allowed", "not-allowed"].includes(e.error)) { on = false; note(CANT_WORDS); } };
      rec = r; on = true;
      try { r.start(); } catch { note(CANT_WORDS); }
    },
    stop() {
      on = false;
      try { rec?.stop(); } catch { /* not running */ }
      rec = null;
      el.querySelectorAll(".interim").forEach((n) => n.classList.remove("interim"));
    },
  };
}
