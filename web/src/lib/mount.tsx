/* Mount one page of the multi-page site inside the shared layout. */
import "@fontsource-variable/geist";
import "@fontsource-variable/geist-mono";
import "../styles/base.css";
import "../styles/pages.css";
import { StrictMode, type ReactNode } from "react";
import { createRoot, hydrateRoot } from "react-dom/client";
import { Layout, type PageKey } from "../components/Layout";

/** Pages are pre-rendered to HTML at build time (src/prerender.tsx); in the browser React attaches to that HTML.
    In the dev server the root is empty, so it renders from scratch. */
export function mount(page: PageKey, content: ReactNode): void {
  const root = document.getElementById("root")!;
  const app = (
    <StrictMode>
      <Layout page={page}>{content}</Layout>
    </StrictMode>
  );
  if (root.hasChildNodes()) hydrateRoot(root, app);
  else createRoot(root).render(app);
}
