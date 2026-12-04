/* Build-time pre-render: each page's HTML is written into dist/ so text paints before the JavaScript arrives.
   Used by scripts/prerender.mjs after `vite build --ssr`. */
import { StrictMode, type ReactNode } from "react";
import { renderToString } from "react-dom/server";
import { Layout, type PageKey } from "./components/Layout";
import { Check } from "./pages/Check";
import { Home } from "./pages/Home";
import { How } from "./pages/How";
import { Results } from "./pages/Results";
import { Teams } from "./pages/Teams";
import { Voice } from "./pages/Voice";

const PAGES: Record<PageKey, { file: string; content: ReactNode }> = {
  home: { file: "index.html", content: <Home /> },
  check: { file: "check/index.html", content: <Check /> },
  how: { file: "how/index.html", content: <How /> },
  results: { file: "results/index.html", content: <Results /> },
  teams: { file: "teams/index.html", content: <Teams /> },
  voice: { file: "voice/index.html", content: <Voice /> },
};

export function renderPages(): Array<{ file: string; html: string }> {
  return (Object.keys(PAGES) as PageKey[]).map((page) => ({
    file: PAGES[page].file,
    html: renderToString(
      <StrictMode>
        <Layout page={page}>{PAGES[page].content}</Layout>
      </StrictMode>,
    ),
  }));
}
