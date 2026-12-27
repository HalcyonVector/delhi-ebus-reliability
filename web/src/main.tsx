import '@astryxdesign/core/reset.css';
import '@astryxdesign/core/astryx.css';
import '@fontsource-variable/doto/index.css';
import '@fontsource-variable/golos-text/index.css';
import './styles.css';

import { createRoot, hydrateRoot } from 'react-dom/client';
import { Page } from './Page';

const root = document.getElementById('root')!;
const page = <Page data={JSON.parse(document.getElementById('analysis')!.textContent!)} />;
// The published page already holds its text. The development server sends an empty one.
if (root.hasChildNodes()) hydrateRoot(root, page);
else createRoot(root).render(page);
