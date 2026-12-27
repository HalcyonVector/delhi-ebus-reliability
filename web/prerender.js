// Writes the page's text and charts into dist/index.html, so they show before any script has loaded.
import { readFileSync, writeFileSync } from 'node:fs';
import { render } from './node_modules/.prerender/prerender.js';

const file = new URL('./dist/index.html', import.meta.url);
const html = readFileSync(file, 'utf8');
const analysis = html.match(/<script type="application\/json" id="analysis">(.*?)<\/script>/s);
const empty = '<div id="root"></div>';
if (!analysis || !html.includes(empty))
  throw new Error('dist/index.html has no analysis or no empty root to fill');
const page = await render(JSON.parse(analysis[1]));
for (const part of ['<h1', 'id="telemetry"', 'id="model"', 'id="gates"']) {
  if (!page.includes(part)) throw new Error(`The rendered page is missing ${part}`);
}
// The text needs the stylesheet but no script, so ask for the stylesheet before the scripts.
const stylesheet = /\s*<link rel="stylesheet"[^>]*>/;
const [styles] = html.match(stylesheet) ?? [];
if (!styles) throw new Error('dist/index.html has no stylesheet');
const ordered = html
  .replace(stylesheet, '')
  .replace(/\s*<script type="module"/, (script) => styles + script);
writeFileSync(
  file,
  ordered.replace(empty, () => `<div id="root">${page}</div>`),
);
console.log(`Wrote ${page.length} characters of page into dist/index.html`);
