#!/usr/bin/env node
/**
 * Download brand mark SVGs from `@lobehub/icons-static-svg` into
 * `public/lobe-icons/` so the UI serves them from its own origin.
 *
 * Standalone: `node scripts/fetch-lobe-icons-local.mjs` refreshes the SVGs for
 * the version already recorded in `src/utils/lobeBrands.generated.ts`.
 * `scripts/sync-lobe-icons.mjs` also calls `downloadLobeIcons` after bumping
 * the catalog.
 */
import { mkdir, readFile, readdir, rm, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const PKG = "@lobehub/icons-static-svg";
const DEFAULT_OUT_DIR = fileURLToPath(new URL("../public/lobe-icons", import.meta.url));
const GENERATED_CATALOG = new URL("../src/utils/lobeBrands.generated.ts", import.meta.url);
const CONCURRENCY = 12;
const MAX_RETRIES = 3;
const MAX_SVG_BYTES = 200 * 1024;

function sources(version, path) {
  return [
    `https://unpkg.com/${PKG}@${version}${path}`,
    `https://cdn.jsdelivr.net/npm/${PKG}@${version}${path}`,
  ];
}

async function fetchWithRetry(urls, { allow404 = false } = {}) {
  let lastError;
  let saw404 = false;
  for (let attempt = 1; attempt <= MAX_RETRIES; attempt += 1) {
    saw404 = false;
    for (const url of urls) {
      try {
        const response = await fetch(url);
        if (response.status === 404) {
          saw404 = true;
          lastError = new Error(`${url} -> HTTP 404`);
          continue;
        }
        if (!response.ok) {
          throw new Error(`${url} -> HTTP ${response.status}`);
        }
        return response;
      } catch (error) {
        lastError = error;
      }
    }
    if (saw404 && allow404) return null;
    if (attempt < MAX_RETRIES) {
      await new Promise((resolve) => setTimeout(resolve, 300 * 2 ** (attempt - 1)));
    }
  }
  throw lastError;
}

async function mapLimit(items, limit, fn) {
  let next = 0;
  async function worker() {
    while (next < items.length) {
      const index = next;
      next += 1;
      await fn(items[index]);
    }
  }
  await Promise.all(Array.from({ length: Math.min(limit, items.length) }, worker));
}

async function downloadSvg(version, filename, outDir, optional) {
  const response = await fetchWithRetry(sources(version, `/icons/${filename}`), {
    allow404: optional,
  });
  if (response === null) return false;
  const body = await response.text();
  const byteLength = Buffer.byteLength(body, "utf8");
  if (!body.includes("<svg") || byteLength === 0 || byteLength > MAX_SVG_BYTES) {
    throw new Error(`invalid SVG body for ${filename} (${byteLength} bytes)`);
  }
  await writeFile(join(outDir, filename), body, "utf8");
  return true;
}

async function downloadLicense(version, outDir) {
  const urls = [
    ...sources(version, "/LICENSE"),
    "https://raw.githubusercontent.com/lobehub/lobe-icons/master/LICENSE",
  ];
  const response = await fetchWithRetry(urls);
  await writeFile(join(outDir, "LICENSE.txt"), await response.text(), "utf8");
}

function renderReadme(version, count) {
  return `# Bundled brand icons

Local copies of the brand marks from [\`${PKG}\`](https://github.com/lobehub/lobe-icons)
(\`MIT\`, see \`LICENSE.txt\`), pinned to release \`${version}\` (${count} SVG files).

Serving these files from \`public/lobe-icons/\` (copied verbatim into \`dist/lobe-icons/\`)
keeps model and provider logos working offline with zero third-party CDN requests.

Regenerate with the catalog in \`src/utils/lobeBrands.generated.ts\`:

\`\`\`bash
bun run icons:sync
\`\`\`
`;
}

/**
 * Populate `outDir` with every SVG `src/utils/icons.ts` can request for the
 * given catalog: `<brand>.svg` for mono brands and `<brand>-color.svg` for
 * colour brands.
 */
export async function downloadLobeIcons({
  version,
  monoBrands,
  colorBrands,
  outDir = DEFAULT_OUT_DIR,
}) {
  const monoSet = new Set(monoBrands);
  const colorSet = new Set(colorBrands);
  const required = new Set();
  for (const brand of monoSet) required.add(`${brand}.svg`);
  for (const brand of colorSet) required.add(`${brand}-color.svg`);

  await mkdir(outDir, { recursive: true });
  // Drop stale SVGs from an earlier release before fetching the new set.
  for (const entry of await readdir(outDir)) {
    if (entry.endsWith(".svg")) {
      await rm(join(outDir, entry), { force: true });
    }
  }

  let written = 0;
  await mapLimit([...required], CONCURRENCY, async (filename) => {
    await downloadSvg(version, filename, outDir, false);
    written += 1;
  });

  await downloadLicense(version, outDir);
  await writeFile(join(outDir, "README.md"), renderReadme(version, written), "utf8");
  return { count: written, outDir };
}

async function main() {
  const source = await readFile(GENERATED_CATALOG, "utf8");
  const version = source.match(/LOBE_ICONS_VERSION = "([^"]+)"/)?.[1];
  const readList = (name) => {
    const block = source.match(new RegExp(`export const ${name}[^=]*= \\[([\\s\\S]*?)\\];`))?.[1];
    if (!block || !version) throw new Error(`could not parse ${name} from lobeBrands.generated.ts`);
    return [...block.matchAll(/"([^"]+)"/g)].map((match) => match[1]);
  };
  const result = await downloadLobeIcons({
    version,
    monoBrands: readList("LOBE_MONO_BRANDS"),
    colorBrands: readList("LOBE_COLOR_BRANDS"),
  });
  console.log(`lobe icons ${version}: downloaded ${result.count} SVGs -> ${result.outDir}`);
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch((error) => {
    console.error(error);
    process.exitCode = 1;
  });
}
