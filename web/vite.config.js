import {defineConfig} from 'vite';
import react from '@vitejs/plugin-react';

// Vendors get their own long-lived chunks; sections below the hero are lazy-loaded in App.tsx.
const vendor = (pattern) => new RegExp(`[\\\\/]node_modules[\\\\/](${pattern})[\\\\/]`);

export default defineConfig({
  base: './',
  plugins: [react()],
  build: {
    rolldownOptions: {
      output: {
        codeSplitting: {
          groups: [
            {name: 'react', test: vendor('react|react-dom|scheduler')},
            {name: 'astryx-theme', test: vendor('@astryxdesign[\\\\/](core[\\\\/]dist[\\\\/]theme|theme-neutral)')},
          ],
        },
      },
    },
  },
});
