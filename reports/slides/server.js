// Serve the rendered deck (_site/, written by `quarto render`).
//
//   npm start                  serve what was last rendered, on http://127.0.0.1:3000/
//   npm run serve              render, then serve
//   PORT=8080 HOST=0.0.0.0 npm start      another port; reachable from other machines
//
// /data/ is served from the source folder, not from the rendered copy, so a rebuilt
// data/slides_data.js (`npm run data`) shows on the next reload without rendering again.
import { existsSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import express from "express";

const here = path.dirname(fileURLToPath(import.meta.url));
const site = path.join(here, "_site");
const port = Number(process.env.PORT ?? 3000);
const host = process.env.HOST ?? "127.0.0.1";

if (!existsSync(path.join(site, "index.html"))) {
  console.error("No rendered deck in _site/. Run `npm run render` first (it needs Quarto).");
  process.exit(1);
}

const app = express();
app.disable("x-powered-by");
app.use("/data", express.static(path.join(here, "data"), { maxAge: 0 }));
app.use(express.static(site, { extensions: ["html"] }));
// reveal.js lays the deck out for printing (one slide per page) with ?print-pdf
app.get("/pdf", (_req, res) => res.redirect("/?print-pdf"));

app.listen(port, host, () => {
  const shown = host === "0.0.0.0" ? "localhost" : host;
  console.log(`Slides:   http://${shown}:${port}/`);
  console.log(`To PDF:   http://${shown}:${port}/pdf  (then print from the browser)`);
});
