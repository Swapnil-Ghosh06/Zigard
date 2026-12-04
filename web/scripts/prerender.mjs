// Inject the pre-rendered HTML of every page into dist/ (run after `vite build` and `vite build --ssr src/prerender.tsx`).
import { readFileSync, rmSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const { renderPages } = await import(pathToFileURL(resolve(root, "dist-ssr/prerender.js")).href);
for (const { file, html } of renderPages()) {
  const path = resolve(root, "dist", file);
  const page = readFileSync(path, "utf8");
  if (!page.includes('<div id="root"></div>')) throw new Error(`no empty #root in ${file}`);
  writeFileSync(path, page.replace('<div id="root"></div>', `<div id="root">${html}</div>`));
  console.log(`pre-rendered ${file} (${Math.round(html.length / 1024)} kB)`);
}
rmSync(resolve(root, "dist-ssr"), { recursive: true, force: true });
