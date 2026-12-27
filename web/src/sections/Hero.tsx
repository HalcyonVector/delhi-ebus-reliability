import { useEffect, useMemo, useRef, useState } from 'react';
import { Button } from '@astryxdesign/core/Button';
import { Heading } from '@astryxdesign/core/Heading';
import { Slider } from '@astryxdesign/core/Slider';
import { Stack } from '@astryxdesign/core/Stack';
import { Text } from '@astryxdesign/core/Text';
import { cssRgb, fmt, loadCells } from '../data';

// The service day runs 03:00 to 03:00 IST; index 0 is 03:00.
const ORDER = Array.from({ length: 24 }, (_, i) => (i + 3) % 24);
const FULL_DAY = 24;
const HOUR_MS = 520;

const PLACES = [
  { name: 'Connaught Place', lat: 28.6315, lon: 77.2167 },
  { name: 'Kashmere Gate ISBT', lat: 28.6675, lon: 77.2282 },
  { name: 'Anand Vihar', lat: 28.6469, lon: 77.3159 },
  { name: 'Dwarka', lat: 28.5921, lon: 77.046 },
];

/** The density of each hour and of the day, or null until the cells arrive. */
function useGrids(hero: any, cellsByHour: number[][] | null) {
  return useMemo(() => {
    if (!cellsByHour) return null;
    const size = hero.width * hero.height;
    const hours = ORDER.map((h) => {
      const grid = new Float32Array(size);
      const cells = cellsByHour[h];
      for (let i = 0; i < cells.length; i += 3)
        grid[cells[i + 1] * hero.width + cells[i]] = cells[i + 2];
      return grid;
    });
    const day = new Float32Array(size);
    for (const grid of hours) for (let i = 0; i < size; i++) day[i] += grid[i] / 6;
    // Scale to the 97th percentile so depots, where parked buses pile up fixes, do not flatten the routes.
    const sample: number[] = [];
    for (const grid of hours)
      for (let i = 0; i < size; i += 7) if (grid[i] > 0) sample.push(grid[i]);
    sample.sort((a, b) => a - b);
    const peak = sample[Math.floor(sample.length * 0.97)] || 1;
    return { hours, day, peak };
  }, [hero, cellsByHour]);
}

/** Route labels: one chip per route number, UP and DOWN merged. */
function routeChips(routes: any[]) {
  const seen = new Map<string, any>();
  for (const r of routes) {
    const base = r.name.replace(/\(?[+-]?\)?(UP|DOWN)$/i, '').replace(/STL$/, ' STL');
    if (!seen.has(base)) seen.set(base, { ...r, label: base === 'TMS' ? 'Mudrika' : base });
  }
  return [...seen.values()].slice(0, 3);
}

export function Hero({ data }: { data: any }) {
  const hero = data.hero;
  const [cells, setCells] = useState<number[][] | null>(null);
  const [hasFailed, setHasFailed] = useState(false);
  const grids = useGrids(hero, cells);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [position, setPosition] = useState<number>(FULL_DAY);
  const [isPlaying, setPlaying] = useState(false);
  const frame = useRef(0);

  useEffect(() => {
    loadCells().then(setCells, () => setHasFailed(true));
  }, []);

  // Play the day once on first view, unless the reader asked for less motion.
  useEffect(() => {
    if (!cells) return;
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    let timer = 0;
    const observer = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting) {
        observer.disconnect();
        // Hold on the whole day first, then replay it from the 06:00 rise.
        timer = window.setTimeout(() => {
          setPosition(3);
          setPlaying(true);
        }, 1800);
      }
    });
    observer.observe(canvas);
    return () => {
      observer.disconnect();
      window.clearTimeout(timer);
    };
  }, [cells]);

  useEffect(() => {
    if (!isPlaying) return;
    let start: number | null = null;
    const from = position >= FULL_DAY ? 0 : position;
    const tick = (now: number) => {
      start ??= now;
      const next = from + (now - start) / HOUR_MS;
      if (next >= FULL_DAY - 1) {
        setPosition(FULL_DAY);
        setPlaying(false);
        return;
      }
      setPosition(next);
      frame.current = requestAnimationFrame(tick);
    };
    frame.current = requestAnimationFrame(tick);
    const stopOffscreen = new IntersectionObserver(([entry]) => {
      if (!entry.isIntersecting) setPlaying(false);
    });
    if (canvasRef.current) stopOffscreen.observe(canvasRef.current);
    return () => {
      cancelAnimationFrame(frame.current);
      stopOffscreen.disconnect();
    };
    // position is read once, when play starts
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isPlaying]);

  const palette = useRef<{ low: number[]; mid: number[]; high: number[] } | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !grids) return;
    const { hours, day, peak } = grids;
    palette.current ??= {
      low: cssRgb('--color-accent-dim', canvas),
      mid: cssRgb('--color-accent', canvas),
      high: cssRgb('--color-headlamp', canvas),
    };
    const { low, mid, high } = palette.current;
    const { width, height } = hero;
    let grid: Float32Array;
    if (position >= FULL_DAY) grid = day;
    else {
      const i = Math.floor(position);
      const f = position - i;
      const a = hours[i];
      const b = hours[Math.min(i + 1, 23)];
      grid = new Float32Array(a.length);
      for (let k = 0; k < a.length; k++) grid[k] = a[k] * (1 - f) + b[k] * f;
    }
    const image = new ImageData(width, height);
    const scale = Math.log1p(peak);
    for (let k = 0; k < grid.length; k++) {
      const n = grid[k];
      if (n <= 0) continue;
      const v = Math.min(Math.log1p(n) / scale, 1);
      const o = k * 4;
      const lower = v < 0.6;
      const c = lower ? low : mid;
      const d = lower ? mid : high;
      const u = lower ? v / 0.6 : (v - 0.6) / 0.4;
      image.data[o] = c[0] + (d[0] - c[0]) * u;
      image.data[o + 1] = c[1] + (d[1] - c[1]) * u;
      image.data[o + 2] = c[2] + (d[2] - c[2]) * u;
      image.data[o + 3] = 200 + 55 * v;
    }
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(canvas.clientWidth * ratio);
    canvas.height = Math.round(canvas.clientHeight * ratio);
    const context = canvas.getContext('2d')!;
    const source = document.createElement('canvas');
    source.width = width;
    source.height = height;
    source.getContext('2d')!.putImageData(image, 0, 0);
    context.clearRect(0, 0, canvas.width, canvas.height);
    context.globalCompositeOperation = 'lighter';
    context.imageSmoothingEnabled = true;
    context.filter = `blur(${7 * ratio}px)`;
    context.globalAlpha = 0.8;
    context.drawImage(source, 0, 0, canvas.width, canvas.height);
    context.filter = `blur(${1.2 * ratio}px)`;
    context.globalAlpha = 1;
    context.drawImage(source, 0, 0, canvas.width, canvas.height);
    context.filter = 'none';
    context.imageSmoothingEnabled = false;
    context.drawImage(source, 0, 0, canvas.width, canvas.height);
  }, [position, grids, hero]);

  const current = position >= FULL_DAY ? null : ORDER[Math.round(position) % 24];
  const stats = current === null ? null : hero.hours[current];
  const [lat0, lat1, lon0, lon1] = hero.bounds;
  const place = (lat: number, lon: number) => ({
    left: `${((lon - lon0) / (lon1 - lon0)) * 100}%`,
    top: `${((lat1 - lat) / (lat1 - lat0)) * 100}%`,
  });
  const s = data.summary;
  const ledger = data.ledger;

  return (
    <section className="hero" aria-labelledby="hero-title">
      <Stack className="container" gap={6}>
        <header className="board" aria-label="Destination board">
          <span className="board-route" aria-label="Route 764">
            764
          </span>
          <Heading level={1} id="hero-title">
            Did this bus break down?
          </Heading>
        </header>

        <Stack className="hero-grid" direction="horizontal" gap={0}>
          <Stack className="hero-copy" gap={5}>
            <Text type="large" as="p">
              Delhi’s DTC buses report their position every few seconds. This project asks how far
              that public GPS alone can go in telling a breakdown from a traffic jam, a layover or a
              dead tracker.
            </Text>
            <dl className="verdict">
              <dt>GPS can see</dt>
              <dd>
                When a bus stops, vanishes or turns back early, across{' '}
                {fmt.format(s.eligible_vehicle_days)} bus-days and{' '}
                {fmt.format(Math.round(s.matched_service_km))} km.
              </dd>
              <dt>Not yet</dt>
              <dd>
                Why it stopped. {ledger.mechanical_positives} of {ledger.reports} public incident
                reports carry a verified cause.
              </dd>
            </dl>
            <Stack direction="horizontal" gap={3} wrap="wrap" align="center">
              <Button
                label="See the model test"
                variant="primary"
                onClick={() => document.getElementById('model')?.scrollIntoView()}
              />
              <a className="quiet-link" href="#incident">
                Route 764’s breakdown, traced
              </a>
            </Stack>
          </Stack>

          <figure className="hero-map" aria-labelledby="hero-caption">
            <canvas
              ref={canvasRef}
              className="hero-canvas"
              role="img"
              aria-label={`Density of ${fmt.format(hero.fixes)} GPS fixes from ${hero.vehicles} sampled DTC buses across Delhi on 28 October 2026`}
            />
            {PLACES.map((p) => (
              <span key={p.name} className="hero-place" style={place(p.lat, p.lon)}>
                {p.name}
              </span>
            ))}
            {routeChips(hero.routes ?? []).map((r) => (
              <span
                key={r.route_id}
                className="route-chip"
                style={place(r.lat, r.lon)}
                title={r.description}
              >
                {r.label}
              </span>
            ))}
            <figcaption id="hero-caption" className="hero-readout">
              <span className="hero-clock">
                {current === null ? '24 h' : `${String(current).padStart(2, '0')}:00`}
              </span>
              <Text color="secondary" hasTabularNumbers>
                {hasFailed
                  ? 'The map did not load. Reload the page to try again.'
                  : stats
                    ? `${stats.vehicles} buses reporting, ${fmt.format(stats.fixes)} fixes`
                    : `${fmt.format(hero.fixes)} fixes from ${hero.vehicles} buses, 28 October`}
              </Text>
            </figcaption>
            <Stack className="hero-controls" direction="horizontal" gap={3} align="center">
              <Button
                label={isPlaying ? 'Pause' : 'Play the day'}
                variant="secondary"
                size="sm"
                onClick={() => setPlaying((p) => !p)}
              />
              <Slider
                label="Hour of the service day"
                isLabelHidden
                min={0}
                max={FULL_DAY}
                step={1}
                value={Math.min(Math.round(position), FULL_DAY)}
                valueDisplay="none"
                formatValue={(v) =>
                  v >= FULL_DAY ? 'Whole day' : `${String(ORDER[v]).padStart(2, '0')}:00 IST`
                }
                onChange={(v: number) => {
                  setPlaying(false);
                  setPosition(v);
                }}
                width="100%"
              />
            </Stack>
          </figure>
        </Stack>
      </Stack>
    </section>
  );
}
