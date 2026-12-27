import { existsSync, readFileSync } from 'node:fs';
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

/** Puts the analysis at the end of the page, after its text. The hero map's hourly grid is most of the file, so it loads later. */
const analysis = {
  name: 'analysis',
  transformIndexHtml() {
    const file = new URL('./public/data/analysis.json', import.meta.url);
    if (!existsSync(file))
      throw new Error('web/public/data/analysis.json is missing. Run ebus web-export first.');
    const data = JSON.parse(readFileSync(file, 'utf8'));
    data.hero.hours = data.hero.hours.map(({ cells: _cells, ...hour }) => hour);
    return [
      {
        tag: 'script',
        attrs: { type: 'application/json', id: 'analysis' },
        children: JSON.stringify(data).replaceAll('<', '\\u003c'),
        injectTo: 'body',
      },
    ];
  },
};

// Vendors get their own long-lived chunks; sections below the hero are lazy-loaded in App.tsx.
const vendor = (pattern) => new RegExp(`[\\\\/]node_modules[\\\\/](${pattern})[\\\\/]`);

export default defineConfig({
  base: './',
  plugins: [react(), analysis],
  ssr: { noExternal: [/^@astryxdesign/, /^@stylexjs/] },
  build: {
    rolldownOptions: {
      output: {
        codeSplitting: {
          groups: [
            { name: 'react', test: vendor('react|react-dom|scheduler') },
            {
              name: 'astryx-theme',
              test: vendor('@astryxdesign[\\\\/](core[\\\\/]dist[\\\\/]theme|theme-neutral)'),
            },
          ],
        },
      },
    },
  },
});
