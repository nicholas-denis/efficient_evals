// Write the deck as two files to send to someone, into export/. They stop before the appendix:
// the served deck (npm run serve) keeps it.
//
//   efficient-evals-slides.html  one self-contained file: every script, style and number is inside.
//                                Opens from disk in any browser, no server, no network; the charts
//                                keep their tooltips and Table buttons.
//   efficient-evals-slides.pdf   one page per slide, printed by headless Chrome from that file.
//
//   npm run export
//
// Needs Quarto and Chrome, Chromium or Edge. CHROME=/path/to/browser picks the browser.
import { spawn, spawnSync } from "node:child_process";
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const name = "efficient-evals-slides";
const outDir = path.join(here, "export");
const html = path.join(outDir, `${name}.html`);
const pdf = path.join(outDir, `${name}.pdf`);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const mb = (file) => `${(statSync(file).size / 1e6).toFixed(1)} MB`;

function fail(message) {
  console.error(`export: ${message}`);
  process.exit(1);
}

// ---------------------------------------------------------------- 1. one self-contained HTML file
// Rendered into a scratch folder, so the served deck in _site/ is left alone.
const build = mkdtempSync(path.join(tmpdir(), "slides-export-"));
const quarto = spawnSync(
  "quarto",
  [
    "render", "index.qmd", "--output-dir", build, "-o", `${name}.html`,
    "-M", "embed-resources:true",
    "-M", "without-appendix:true", // the shared version stops before the appendix (see index.qmd)
  ],
  { cwd: here, stdio: ["ignore", "pipe", "pipe"], encoding: "utf8" },
);
if (quarto.error) fail(`could not run quarto (${quarto.error.message})`);
if (quarto.status !== 0) fail(`quarto render failed:\n${quarto.stderr}`);
mkdirSync(outDir, { recursive: true });
copyFileSync(path.join(build, `${name}.html`), html);
rmSync(build, { recursive: true, force: true });
console.log(`${path.relative(here, html)}  ${mb(html)}`);

// ---------------------------------------------------------------- 2. the PDF, printed by Chrome
const browsers = [
  process.env.CHROME,
  "C:/Program Files/Google/Chrome/Application/chrome.exe",
  "C:/Program Files (x86)/Google/Chrome/Application/chrome.exe",
  "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
  "C:/Program Files/Microsoft/Edge/Application/msedge.exe",
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
  "/usr/bin/google-chrome",
  "/usr/bin/chromium",
  "/usr/bin/chromium-browser",
].filter(Boolean);
const browser = browsers.find((b) => existsSync(b));
if (!browser) fail("no Chrome, Chromium or Edge found: set CHROME=/path/to/browser");

const profile = mkdtempSync(path.join(tmpdir(), "slides-chrome-"));
const proc = spawn(
  browser,
  ["--headless=new", "--disable-gpu", "--no-first-run", "--remote-debugging-port=0", `--user-data-dir=${profile}`, "about:blank"],
  { stdio: "ignore" },
);

try {
  // with port 0 the browser picks a free port and writes it to DevToolsActivePort
  let port;
  for (let i = 0; i < 100 && !port; i++) {
    await sleep(100);
    try { port = readFileSync(path.join(profile, "DevToolsActivePort"), "utf8").split("\n")[0]; } catch {}
  }
  if (!port) fail("the browser did not start");
  const page = (await (await fetch(`http://127.0.0.1:${port}/json/list`)).json()).find((t) => t.type === "page");

  const ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => { ws.onopen = resolve; ws.onerror = reject; });
  let id = 0;
  const pending = new Map();
  ws.onmessage = (event) => {
    const msg = JSON.parse(event.data);
    if (msg.id && pending.has(msg.id)) { pending.get(msg.id)(msg); pending.delete(msg.id); }
  };
  const send = (method, params = {}) => new Promise((resolve, reject) => {
    const n = ++id;
    pending.set(n, (msg) => (msg.error ? reject(new Error(`${method}: ${msg.error.message}`)) : resolve(msg.result)));
    ws.send(JSON.stringify({ id: n, method, params }));
  });
  const evaluate = async (expression) => (await send("Runtime.evaluate", { expression, returnByValue: true })).result.value;

  // reveal.js lays every slide out as a page when the address has ?print-pdf
  await send("Page.navigate", { url: `${pathToFileURL(html).href}?print-pdf` });
  let state;
  for (let i = 0; i < 300; i++) {
    await sleep(100);
    state = await evaluate(`(() => {
      const ready = document.readyState === "complete" && window.Reveal && Reveal.isReady()
        && document.querySelectorAll(".pdf-page").length > 0;
      return ready ? {
        pages: document.querySelectorAll(".pdf-page").length,
        charts: document.querySelectorAll(".chart[data-chart]").length,
        drawn: document.querySelectorAll(".chart[data-chart] .chart-figure").length,
        missing: [...document.querySelectorAll(".chart-missing")].map((e) => e.textContent),
      } : null;
    })()`).catch(() => null);
    if (state) break;
  }
  if (!state) fail("the deck did not finish loading in print layout");
  if (state.missing.length) fail(`charts failed to draw:\n  ${state.missing.join("\n  ")}`);
  if (state.drawn !== state.charts) fail(`only ${state.drawn} of ${state.charts} charts drew`);
  await sleep(500); // let the browser settle fonts and layout

  const { data } = await send("Page.printToPDF", { printBackground: true, preferCSSPageSize: true });
  writeFileSync(pdf, Buffer.from(data, "base64"));
  console.log(`${path.relative(here, pdf)}  ${mb(pdf)}  (${state.pages} pages, ${state.charts} charts)`);
  await send("Browser.close").catch(() => {});
} finally {
  proc.kill();
  await sleep(300);
  try { rmSync(profile, { recursive: true, force: true }); } catch {} // Windows may still hold a lock
}
