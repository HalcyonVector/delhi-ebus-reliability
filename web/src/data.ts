export type Analysis = any;

let request: Promise<Analysis> | null = null;

export function loadAnalysis(): Promise<Analysis> {
  request ??= fetch(`${import.meta.env.BASE_URL}data/analysis.json`).then((response) => {
    if (!response.ok) throw new Error(`analysis.json returned ${response.status}`);
    return response.json();
  });
  return request;
}

export const fmt = new Intl.NumberFormat('en-US');
export const pct = (value: number, digits = 1) => `${(value * 100).toFixed(digits)}%`;
export const dec = (value: number, digits = 3) => value.toFixed(digits);

/** Read a CSS custom property as [r, g, b] by painting it once. */
export function cssRgb(name: string, element: Element = document.documentElement): [number, number, number] {
  const value = getComputedStyle(element).getPropertyValue(name).trim();
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 1;
  const context = canvas.getContext('2d')!;
  context.fillStyle = value || 'currentColor';
  context.fillRect(0, 0, 1, 1);
  const [r, g, b] = context.getImageData(0, 0, 1, 1).data;
  return [r, g, b];
}

export function confusionAt(windows: [number, number, string][], threshold: number) {
  let tp = 0;
  let fp = 0;
  let fn = 0;
  let tn = 0;
  for (const [score, target] of windows) {
    const flag = score >= threshold;
    if (flag && target) tp++;
    else if (flag) fp++;
    else if (target) fn++;
    else tn++;
  }
  return {
    tp,
    fp,
    fn,
    tn,
    flagged: tp + fp,
    precision: tp + fp ? tp / (tp + fp) : 0,
    recall: tp + fn ? tp / (tp + fn) : 0,
  };
}

export function usePrefersReducedMotion() {
  return typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}
