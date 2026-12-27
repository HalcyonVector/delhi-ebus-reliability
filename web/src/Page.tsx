import { StrictMode } from 'react';
import { Theme } from '@astryxdesign/core/theme';
import { themes, themeModes } from './astryx-themes';
import App from './App';
import type { Analysis } from './data';

/** The whole page. The build renders it to HTML and the browser takes over from there, so both must use this. */
export const Page = ({ data }: { data: Analysis }) => (
  <StrictMode>
    <Theme theme={themes.sodium} mode={themeModes.sodium ?? 'dark'}>
      <App data={data} />
    </Theme>
  </StrictMode>
);
