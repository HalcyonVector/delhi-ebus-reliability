import '@astryxdesign/core/reset.css';
import '@astryxdesign/core/astryx.css';
import '@fontsource-variable/doto/index.css';
import '@fontsource-variable/golos-text/index.css';
import './styles.css';

import {StrictMode} from 'react';
import {createRoot} from 'react-dom/client';
import {Theme} from '@astryxdesign/core/theme';
import {themes, themeModes} from './astryx-themes';
import App from './App';

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <Theme theme={themes.sodium} mode={themeModes.sodium ?? 'dark'}>
      <App />
    </Theme>
  </StrictMode>,
);
