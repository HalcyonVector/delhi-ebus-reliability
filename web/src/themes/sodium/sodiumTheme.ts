import { defineTheme } from '@astryxdesign/core/theme';
import { neutralTheme } from '@astryxdesign/theme-neutral';

// Delhi at night: asphalt ground, sodium-vapour street light, brake-light red.
const asphalt = 'oklch(16% 0.012 60)';
const kerb = 'oklch(19.5% 0.013 60)';
const well = 'oklch(23% 0.014 60)';
const rule = 'oklch(33% 0.014 62)';
const ink = 'oklch(93% 0.012 80)';
const inkSoft = 'oklch(76% 0.016 75)';
const sodium = 'oklch(79% 0.155 70)';
const brake = 'oklch(66% 0.19 28)';

const both = (value: string): [string, string] => [value, value];

export const sodiumTheme = defineTheme({
  name: 'sodium',
  extends: neutralTheme,
  typography: {
    body: { family: 'Golos Text Variable', fallbacks: 'ui-sans-serif, system-ui, sans-serif' },
    heading: { family: 'Doto Variable', fallbacks: 'ui-monospace, monospace' },
  },
  radius: { base: 2, multiplier: 1 },
  tokens: {
    '--color-background-body': both(asphalt),
    '--color-background-surface': both(asphalt),
    '--color-background-card': both(kerb),
    '--color-background-muted': both(well),
    '--color-background-popover': both(kerb),
    '--color-text-primary': both(ink),
    '--color-text-secondary': both(inkSoft),
    '--color-text-accent': both(sodium),
    '--color-accent': both(sodium),
    '--color-accent-muted': both('oklch(79% 0.155 70 / 0.16)'),
    '--color-on-accent': both('oklch(18% 0.02 60)'),
    '--color-border': both(rule),
    '--color-border-control': both('oklch(45% 0.016 62)'),
    '--color-border-emphasized': both('oklch(55% 0.02 65)'),
    '--color-error': both(brake),
    '--text-heading-1-weight': both('800'),
    '--text-heading-2-weight': both('800'),
    '--text-heading-3-weight': both('600'),
  },
});

export const colorModes = ['dark'];
