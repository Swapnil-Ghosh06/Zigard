/* Motion system: GSAP + ScrollTrigger, Lenis smooth wheel scrolling on the GSAP ticker, page reveals, headline lines.
   Reduced motion: Lenis never starts and every reveal jumps to its end state. */
import { gsap } from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";
import Lenis from "lenis";

gsap.registerPlugin(ScrollTrigger);
export { gsap, ScrollTrigger };

export const REDUCED = typeof window !== "undefined" && matchMedia("(prefers-reduced-motion: reduce)").matches;
export const FINE_POINTER = typeof window !== "undefined" && matchMedia("(pointer: fine)").matches;

export let lenis: Lenis | null = null;

/** Start smooth scrolling once per page. Touch scrolling stays native. */
export function startScroll(): void {
  if (REDUCED || lenis) return;
  lenis = new Lenis({ lerp: 0.1, smoothWheel: true, anchors: true });
  lenis.on("scroll", ScrollTrigger.update);
  gsap.ticker.add((t) => lenis?.raf(t * 1000));
  gsap.ticker.lagSmoothing(0);
}

export function scrollToTarget(target: number | string | HTMLElement, opts: { offset?: number; immediate?: boolean } = {}): void {
  if (lenis) {
    lenis.scrollTo(target, { offset: opts.offset ?? 0, immediate: opts.immediate, duration: opts.immediate ? undefined : 1.2 });
    return;
  }
  const el = typeof target === "string" ? document.querySelector<HTMLElement>(target) : target;
  const y = typeof el === "number" ? el : el ? el.getBoundingClientRect().top + scrollY + (opts.offset ?? 0) : 0;
  scrollTo({ top: y, behavior: opts.immediate || REDUCED ? "auto" : "smooth" });
}

/** Resolves once fonts are ready and the page's reveals have been set up. Pages start their own motion after this. */
let markReady: () => void = () => {};
export const ready: Promise<void> = new Promise((r) => (markReady = r));
export function signalReady(): void {
  markReady();
}

/** Run a page's motion once the page is ready, inside a GSAP context. The returned cleanup reverts every tween
    and cancels a run that hasn't started yet (React may mount a page twice in development). */
export function onReady(setup: (ctx: gsap.Context, alive: () => boolean) => void): () => void {
  let cancelled = false;
  const ctx = gsap.context(() => {});
  void ready.then(() => { if (!cancelled) ctx.add(() => setup(ctx, () => !cancelled)); });
  return () => { cancelled = true; ctx.revert(); };
}

/** Things marked data-reveal rise, pop or zoom in once as they scroll into view. */
/** True when the page script arrived late and the page is already showing (see the inline script in each HTML page). */
const late = () => !document.documentElement.classList.contains("js");

export function reveal(scope: ParentNode = document): void {
  let els = [...scope.querySelectorAll<HTMLElement>("[data-reveal]")].filter((el) => !el.dataset.revealed);
  els.forEach((el) => (el.dataset.revealed = "1"));
  if (late()) els = els.filter((el) => el.getBoundingClientRect().top > innerHeight); // already on screen: leave it be
  if (REDUCED) {
    gsap.set(els, { opacity: 1 });
    return;
  }
  els.forEach((el) => {
    const kind = el.dataset.reveal;
    const from = kind === "pop" ? { opacity: 0, y: 24, scale: 0.94 } : kind === "zoom" ? { opacity: 0, scale: 0.88 } : { opacity: 0, y: 36 };
    gsap.fromTo(el, from, {
      opacity: 1, y: 0, scale: 1,
      duration: kind === "pop" ? 0.8 : 1.1,
      ease: kind === "pop" ? "back.out(1.5)" : "expo.out",
      delay: Number(el.dataset.delay || 0),
      scrollTrigger: { trigger: el, start: "top 88%", once: true },
    });
  });
}

/** Display headlines: each line rises out of a mask. The one orchestrated moment per page. */
export function headline(el: HTMLElement | null, delay = 0.1): gsap.core.Timeline {
  const lines = el ? el.querySelectorAll(".ln > span") : [];
  if (REDUCED || !lines.length || late()) return gsap.timeline();
  return gsap.timeline({ delay }).from(lines, { yPercent: 110, rotate: 2, duration: 1.15, stagger: 0.09, ease: "expo.out" });
}

/** Count a number up when it scrolls into view. */
export function countUp(el: HTMLElement, to: number): void {
  if (REDUCED) {
    el.textContent = String(to);
    return;
  }
  const o = { v: 0 };
  el.textContent = "0";
  gsap.to(o, { v: to, duration: 1.6, ease: "power3.out", onUpdate: () => (el.textContent = String(Math.round(o.v))), scrollTrigger: { trigger: el, start: "top 90%", once: true } });
}

/** Buttons that lean towards the pointer (desktop only). */
export function magnetic(scope: ParentNode = document): () => void {
  if (!FINE_POINTER || REDUCED) return () => {};
  const offs: Array<() => void> = [];
  scope.querySelectorAll<HTMLElement>("[data-magnetic]").forEach((el) => {
    const xTo = gsap.quickTo(el, "x", { duration: 0.5, ease: "power3" });
    const yTo = gsap.quickTo(el, "y", { duration: 0.5, ease: "power3" });
    const move = (e: PointerEvent) => {
      const r = el.getBoundingClientRect();
      xTo((e.clientX - r.left - r.width / 2) * 0.22);
      yTo((e.clientY - r.top - r.height / 2) * 0.3);
    };
    const leave = () => { xTo(0); yTo(0); };
    el.addEventListener("pointermove", move);
    el.addEventListener("pointerleave", leave);
    offs.push(() => { el.removeEventListener("pointermove", move); el.removeEventListener("pointerleave", leave); });
  });
  return () => offs.forEach((f) => f());
}

export const cssVar = (name: string): string => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

/** Fired when the theme changes, so canvases can re-read their colours. */
export const COLOURS_EVENT = "zigard:colours";
