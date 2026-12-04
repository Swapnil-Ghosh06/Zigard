import { resolve } from "node:path";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// One HTML entry per page (multi-page site): /, /check/, /how/, /results/, /teams/, /voice/.
const pages = ["index", "check", "how", "results", "teams", "voice"];

export default defineConfig({
  plugins: [react()],
  appType: "mpa",
  server: { port: 5173, strictPort: true },
  build: {
    rollupOptions: {
      input: Object.fromEntries(pages.map((p) => [p, resolve(__dirname, p === "index" ? "index.html" : `${p}/index.html`)])),
    },
  },
});
