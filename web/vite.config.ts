import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import type { Plugin } from "vite";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(HERE, "..");

// Temporary dev-only sample middleware until F23 adds GET {API}/samples/{real,cloned}.
const DEV_SAMPLES: Record<string, { file: string; mime: string }> = {
  "/samples/real-hindi.m4a": {
    file: path.join(REPO_ROOT, "data/raw/kathbath/hi/844424930324980-261-f.m4a"),
    mime: "audio/mp4",
  },
  "/samples/cloned-hindi.wav": {
    file: path.join(REPO_ROOT, "data/raw/indicsynth/hi/train-00001-of-00107_00678.wav"),
    mime: "audio/wav",
  },
  "/samples/example-hindi.wav": {
    file: path.join(REPO_ROOT, "data/raw/fleurs/hi/test_00085.wav"),
    mime: "audio/wav",
  },
};

function serveDevSamples(): Plugin {
  return {
    name: "zigard-dev-samples",
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        const url = (req.url || "").split("?")[0];
        const sample = DEV_SAMPLES[url];
        if (!sample) return next();
        if (!fs.existsSync(sample.file)) {
          res.statusCode = 404;
          res.end("Sample file not present on disk");
          return;
        }
        const stat = fs.statSync(sample.file);
        res.statusCode = 200;
        res.setHeader("Content-Type", sample.mime);
        res.setHeader("Content-Length", String(stat.size));
        if (req.method === "HEAD") {
          res.end();
          return;
        }
        fs.createReadStream(sample.file).pipe(res);
      });
    },
  };
}

export default defineConfig({
  plugins: [react(), serveDevSamples()],
  server: {
    port: 5173,
    strictPort: true,
  },
});
