/* Shared page chrome: skip link, header (nav, theme toggle, main action, phone menu), footer with the dot field.
   Also starts the motion system and runs the page's reveals once fonts are ready. */
import { useEffect, useRef, useState, type ReactNode } from "react";
import { API_BASE } from "../lib/api";
import { createBrandMark, createDots } from "../lib/canvases";
import { COLOURS_EVENT, REDUCED, ScrollTrigger, gsap, lenis, magnetic, reveal, signalReady, startScroll } from "../lib/motion";
import { Icon } from "./Icon";

export type PageKey = "home" | "check" | "how" | "results" | "teams" | "voice";

const NAV: Array<[string, string, PageKey]> = [
  ["/", "Home", "home"],
  ["/how/", "How it works", "how"],
  ["/results/", "Results", "results"],
  ["/teams/", "For banks", "teams"],
  ["/voice/", "Try your voice", "voice"],
];
export const GITHUB = "https://github.com/Swapnil-Ghosh06/Zigard";
export const AUTHOR_URL = "https://github.com/Swapnil-Ghosh06";
export const PILOT_SUMMARY = `${GITHUB}/blob/main/docs/pitch/one-pager.md`;
export const API_DOCS = `${API_BASE}/docs`;
// pilot enquiries go to a public GitHub issue for now (no contact address is published on the site yet)
export const PILOT_CONTACT = `${GITHUB}/issues/new?title=${encodeURIComponent("Pilot enquiry")}`;

function BrandMark() {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => (ref.current ? createBrandMark(ref.current) : undefined), []);
  return <span className="brand-mark"><canvas ref={ref} width={8} height={8} aria-hidden="true" /></span>;
}

function ThemeToggle() {
  const [dark, setDark] = useState(false);
  useEffect(() => setDark(document.documentElement.dataset.theme === "dark"), []);
  const toggle = () => {
    const next = dark ? "light" : "dark";
    const apply = () => {
      document.documentElement.dataset.theme = next;
      try { localStorage.setItem("zigard-theme", next); } catch { /* private mode */ }
      setDark(!dark);
      dispatchEvent(new Event(COLOURS_EVENT));
    };
    const doc = document as Document & { startViewTransition?: (cb: () => void) => unknown };
    if (doc.startViewTransition && !REDUCED) doc.startViewTransition(apply); else apply();
  };
  return (
    <button className="icon-btn" type="button" onClick={toggle} aria-label={dark ? "Switch to light theme" : "Switch to dark theme"}>
      <span className="if-dark"><Icon name="sun" /></span><span className="if-light"><Icon name="moon" /></span>
    </button>
  );
}

function Header({ page }: { page: PageKey }) {
  const [open, setOpen] = useState(false);
  const [scrolled, setScrolled] = useState(false);
  const sheetRef = useRef<HTMLDivElement>(null);
  const menuRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    const on = () => setScrolled(scrollY > 24);
    on();
    addEventListener("scroll", on, { passive: true });
    return () => removeEventListener("scroll", on);
  }, []);

  useEffect(() => {
    const sheet = sheetRef.current;
    if (!sheet) return;
    if (open) {
      gsap.set(sheet, { visibility: "visible" });
      if (!REDUCED) {
        gsap.fromTo(sheet, { clipPath: "inset(0 0 100% 0)" }, { clipPath: "inset(0 0 0% 0)", duration: 0.6, ease: "expo.out" });
        gsap.from(sheet.children, { y: 30, opacity: 0, stagger: 0.05, duration: 0.6, ease: "expo.out", delay: 0.1 });
      }
      lenis?.stop();
      sheet.querySelector<HTMLElement>("a")?.focus();
      const esc = (e: KeyboardEvent) => { if (e.key === "Escape") { setOpen(false); menuRef.current?.focus(); } };
      addEventListener("keydown", esc);
      return () => removeEventListener("keydown", esc);
    }
    lenis?.start();
    if (REDUCED) gsap.set(sheet, { visibility: "hidden" });
    else gsap.to(sheet, { clipPath: "inset(0 0 100% 0)", duration: 0.45, ease: "expo.in", onComplete: () => { gsap.set(sheet, { visibility: "hidden" }); } });
  }, [open]);

  return (
    <>
      <header className={`hdr${scrolled ? " scrolled" : ""}`}>
        <div className="wrap hdr-in">
          <a className="brand" href="/" aria-label="Zigard home"><BrandMark />Zigard</a>
          <nav className="nav" aria-label="Main">
            {NAV.map(([href, label, key]) => <a key={key} href={href} aria-current={key === page ? "page" : undefined}>{label}</a>)}
          </nav>
          <div className="hdr-actions">
            <ThemeToggle />
            <a className="btn btn-sm" href="/check/" data-magnetic aria-current={page === "check" ? "page" : undefined}>Check a recording</a>
            <button ref={menuRef} className="icon-btn menu-btn" type="button" aria-expanded={open} aria-controls="sheet" aria-label={open ? "Close menu" : "Open menu"} onClick={() => setOpen(!open)}>
              <Icon name={open ? "close" : "menu"} />
            </button>
          </div>
        </div>
      </header>
      <div className="sheet" id="sheet" ref={sheetRef} aria-hidden={!open} inert={!open}>
        {NAV.map(([href, label, key]) => <a key={key} href={href} aria-current={key === page ? "page" : undefined}>{label}</a>)}
        <a className="btn btn-lg btn-accent" href="/check/">Check a recording</a>
      </div>
    </>
  );
}

function Footer() {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => (ref.current ? createDots(ref.current) : undefined), []);
  return (
    <>
      <div className="dots-band" aria-hidden="true"><canvas ref={ref} /></div>
      <footer className="foot">
        <div className="wrap">
          <div className="foot-grid">
            <div>
              <a className="brand" href="/"><BrandMark />Zigard</a>
              <p className="foot-help">Did a call ask you for money? Hang up and call back on a number you know. To report fraud in India, call <a href="tel:1930">1930</a> or visit <a href="https://cybercrime.gov.in" target="_blank" rel="noreferrer">cybercrime.gov.in</a>.</p>
            </div>
            <div><h2 className="foot-h">Product</h2><ul><li><a href="/check/">Check a recording</a></li><li><a href="/how/">How it works</a></li><li><a href="/results/">Results and limits</a></li><li><a href="/voice/">Try your voice</a></li></ul></div>
            <div><h2 className="foot-h">For teams</h2><ul><li><a href="/teams/">For banks and call centres</a></li><li><a href={API_DOCS}>API documentation</a></li><li><a href={PILOT_SUMMARY}>Pilot summary</a></li></ul></div>
            <div><h2 className="foot-h">Project</h2><ul><li><a href="/results/#data">Data licences</a></li><li><a href={GITHUB}>GitHub</a></li></ul></div>
          </div>
          <div className="foot-base"><span>© 2026 <a href={AUTHOR_URL}>Swapnil Ghosh</a>. Research prototype for Hindi phone-call audio</span><span>Built on public data only</span></div>
        </div>
      </footer>
    </>
  );
}

export function Layout({ page, children }: { page: PageKey; children: ReactNode }) {
  useEffect(() => {
    document.documentElement.classList.add("booted");
    startScroll();
    let off = () => {};
    void document.fonts.ready.then(() => {
      reveal();
      off = magnetic();
      signalReady();
      ScrollTrigger.refresh();
    });
    return () => off();
  }, []);
  return (
    <>
      <a className="skip" href="#main">Skip to content</a>
      <Header page={page} />
      <main id="main" tabIndex={-1}>{children}</main>
      <Footer />
    </>
  );
}
