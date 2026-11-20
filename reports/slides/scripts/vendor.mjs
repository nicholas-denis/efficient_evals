// Copy the browser builds of d3 and Observable Plot next to the slides (assets/vendor/), so the
// deck draws its charts with no network: from Express, from `quarto preview`, or from disk.
// Runs after `npm install`.
import { copyFileSync, existsSync, mkdirSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), "..");
const modules = path.join(root, "node_modules");
const out = path.join(root, "assets", "vendor");

const files = {
  "d3.min.js": path.join(modules, "d3", "dist", "d3.min.js"),
  "plot.umd.min.js": path.join(modules, "@observablehq", "plot", "dist", "plot.umd.min.js"),
};

mkdirSync(out, { recursive: true });
for (const [name, source] of Object.entries(files)) {
  if (!existsSync(source)) {
    console.error(`vendor: ${source} not found; is the package installed?`);
    process.exit(1);
  }
  copyFileSync(source, path.join(out, name));
  console.log(`vendor: ${name}`);
}
