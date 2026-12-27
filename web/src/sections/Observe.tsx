import { Heading } from '@astryxdesign/core/Heading';
import { Stack } from '@astryxdesign/core/Stack';
import { Text } from '@astryxdesign/core/Text';
import { fmt, pct } from '../data';

const W = 1200;
const H = 300;
const PAD = { l: 44, r: 16, t: 18, b: 30 };

export function Telemetry({ data }: { data: any }) {
  const t = data.telemetry;
  const max = 350;
  const span = 24 * 3600;
  const x = (offset: number) => PAD.l + (offset / span) * (W - PAD.l - PAD.r);
  const y = (n: number) => H - PAD.b - (n / max) * (H - PAD.t - PAD.b);
  let path = '';
  t.offsets.forEach((o: number, i: number) => {
    path += `${i ? 'L' : 'M'}${x(o).toFixed(1)},${y(t.vehicles[i]).toFixed(1)}`;
  });
  const hourTicks = [3, 6, 9, 12, 15, 18, 21, 24];
  const censored = data.summary.candidate_status.censored;

  return (
    <section id="telemetry" className="band" aria-labelledby="telemetry-title">
      <Stack className="container split" direction="horizontal" gap={0}>
        <Stack className="split-text" gap={3}>
          <Heading level={2} id="telemetry-title">
            The feed went dark twice in one evening
          </Heading>
          <Text as="p" color="secondary">
            On 15 October the sampled fleet fell from {t.drops[0].from} buses to {t.drops[0].to} at{' '}
            {t.drops[0].ist.slice(0, 5)}, then from {t.drops[1].from} to {t.drops[1].to} at{' '}
            {t.drops[1].ist.slice(0, 5)}. A bus that vanishes in a citywide gap is not a breakdown,
            so {fmt.format(censored)} candidates are censored.
          </Text>
        </Stack>
        <figure className="chart chart-wide" aria-labelledby="telemetry-cap">
          <svg
            viewBox={`0 0 ${W} ${H}`}
            role="img"
            aria-label="Buses reporting per 30-second bin on 15 October 2026, with two drops to almost zero"
          >
            {[0, 100, 200, 300].map((n) => (
              <g key={n}>
                <line className="grid" x1={PAD.l} x2={W - PAD.r} y1={y(n)} y2={y(n)} />
                <text className="tick" x={PAD.l - 8} y={y(n) + 4} textAnchor="end">
                  {n}
                </text>
              </g>
            ))}
            {hourTicks.map((h) => (
              <text key={h} className="tick" x={x((h - 3) * 3600)} y={H - 8} textAnchor="middle">
                {String(h % 24).padStart(2, '0')}:00
              </text>
            ))}
            <path className="line-accent" d={path} />
            {t.drops.map((d: any, i: number) => {
              const cx = x(d.ts - t.start_ts);
              const right = i > 0;
              return (
                <g key={d.ts}>
                  <line className="mark-brake" x1={cx} x2={cx} y1={y(d.from)} y2={y(d.to)} />
                  <circle className="dot-brake" cx={cx} cy={y(d.to)} r={5} />
                  <text
                    className="annot"
                    x={right ? cx + 10 : cx - 10}
                    y={y(d.to) - 14}
                    textAnchor={right ? 'start' : 'end'}
                  >
                    {d.ist.slice(0, 5)}, {d.from} to {d.to}
                  </text>
                </g>
              );
            })}
          </svg>
          <figcaption id="telemetry-cap">
            <Text type="supporting" color="secondary">
              Buses reporting per 30-second bin, 1-in-16 cohort of the Transport Stack archive,
              service day from 03:00 IST.
            </Text>
          </figcaption>
        </figure>
      </Stack>
    </section>
  );
}

const REVIEW = [
  { key: 'normal_service', label: 'Continued service', tone: 'dim' },
  { key: 'gps_dropout', label: 'GPS gap, then recovery', tone: 'rule' },
  { key: 'layover', label: 'Terminal layover', tone: 'muted' },
  { key: 'uncertain', label: 'Cause uncertain', tone: 'paper3' },
];

const STATUS = [
  { key: 'candidate', label: 'Candidate', tone: 'dim' },
  { key: 'tracked_hold_review', label: 'Tracked hold, for review', tone: 'accent' },
  { key: 'censored', label: 'Censored by a feed gap', tone: 'paper3' },
];

function StackedBar({
  parts,
  total,
  label,
}: {
  parts: { label: string; value: number; tone: string }[];
  total: number;
  label: string;
}) {
  let at = 0;
  return (
    <figure className="stacked" aria-label={label}>
      <svg viewBox="0 0 1000 28" preserveAspectRatio="none" aria-hidden="true">
        {parts.map((p) => {
          const w = (p.value / total) * 1000;
          const r = (
            <rect
              key={p.label}
              className={`fill-${p.tone}`}
              x={at}
              y={0}
              width={Math.max(w - 3, 0)}
              height={28}
            />
          );
          at += w;
          return r;
        })}
      </svg>
      <ul className="legend">
        {parts.map((p) => (
          <li key={p.label}>
            <svg className="swatch" viewBox="0 0 10 10" aria-hidden="true">
              <rect className={`fill-${p.tone}`} width={10} height={10} />
            </svg>
            <Text hasTabularNumbers>{fmt.format(p.value)}</Text>
            <Text color="secondary">{p.label}</Text>
          </li>
        ))}
      </ul>
    </figure>
  );
}

export function Review({ data }: { data: any }) {
  const r = data.pilot_review;
  const s = data.summary;
  return (
    <section id="review" className="band" aria-labelledby="review-title">
      <Stack className="container review-grid" direction="horizontal" gap={0}>
        <Stack className="review-zero" gap={2}>
          <span className="figure-huge" aria-hidden="true">
            0
          </span>
          <Heading level={2} id="review-title">
            400 suspected stops, no breakdown
          </Heading>
          <Text as="p" color="secondary">
            Every candidate from 15 October was read against its trace. {r.route_code_changes} were
            instant route-code changes, and {r.continued_after_route_change} of those buses kept
            moving.
          </Text>
        </Stack>
        <Stack className="review-bars" gap={6}>
          <Stack gap={2}>
            <Heading level={3}>Pilot review, {r.candidates} candidates</Heading>
            <StackedBar
              label="Pilot review labels"
              total={r.candidates}
              parts={REVIEW.map((p) => ({ ...p, value: r.labels[p.key] ?? 0 }))}
            />
          </Stack>
          <Stack gap={2}>
            <Heading level={3}>All eight days, {fmt.format(s.candidate_events)} candidates</Heading>
            <StackedBar
              label="Candidate status across the release"
              total={s.candidate_events}
              parts={STATUS.map((p) => ({ ...p, value: s.candidate_status[p.key] ?? 0 }))}
            />
          </Stack>
        </Stack>
      </Stack>
    </section>
  );
}

const OUTCOMES = [
  { key: 'movement_observed', label: 'Moved within 15 minutes', tone: 'dim' },
  { key: 'tracked_hold', label: 'Recorded position hold', tone: 'brake' },
  { key: 'ambiguous', label: 'Ambiguous', tone: 'paper3' },
  { key: 'no_fixes_15m', label: 'No further fixes', tone: 'ink' },
];

const BANDS: Record<string, string> = {
  '06-10': '06 to 10',
  '10-14': '10 to 14',
  '14-18': '14 to 18',
  '18-23': '18 to 23',
};

export function Audit({ data }: { data: any }) {
  const a = data.audit;
  return (
    <section id="audit" className="band band-well" aria-labelledby="audit-title">
      <Stack className="container" gap={6}>
        <Stack className="section-head" gap={3}>
          <Heading level={2} id="audit-title">
            1,200 windows drawn at random
          </Heading>
          <Text as="p" color="secondary">
            Candidates only show what the rules look for. So a seeded sample drew{' '}
            {fmt.format(a.sampled)} windows from {fmt.format(a.population)} live GPS anchors and
            followed each for 15 minutes. Weighted to the population,{' '}
            {pct(a.weighted_shares.movement_observed)} moved and{' '}
            {pct(a.weighted_shares.tracked_hold)} held still.
          </Text>
        </Stack>
        <figure className="bands" aria-labelledby="audit-cap">
          {Object.entries(a.bands).map(([band, row]: [string, any]) => {
            const total = OUTCOMES.reduce((sum, o) => sum + (row[o.key] ?? 0), 0);
            let at = 0;
            return (
              <Stack key={band} className="band-row" direction="horizontal" gap={4} align="center">
                <Text className="band-label" hasTabularNumbers>
                  {BANDS[band] ?? band} IST
                </Text>
                <svg
                  className="band-bar"
                  viewBox="0 0 1000 24"
                  preserveAspectRatio="none"
                  role="img"
                  aria-label={`${band}: ${row.tracked_hold} holds of ${total}`}
                >
                  {OUTCOMES.map((o) => {
                    const w = ((row[o.key] ?? 0) / total) * 1000;
                    const el = (
                      <rect
                        key={o.key}
                        className={`fill-${o.tone}`}
                        x={at}
                        y={0}
                        width={Math.max(w - 2, 0)}
                        height={24}
                      />
                    );
                    at += w;
                    return el;
                  })}
                </svg>
                <Text className="band-count" hasTabularNumbers>
                  {row.tracked_hold} holds of {total}
                </Text>
              </Stack>
            );
          })}
          <ul className="legend">
            {OUTCOMES.map((o) => (
              <li key={o.key}>
                <svg className="swatch" viewBox="0 0 10 10" aria-hidden="true">
                  <rect className={`fill-${o.tone}`} width={10} height={10} />
                </svg>
                <Text hasTabularNumbers>{fmt.format(a.outcomes[o.key])}</Text>
                <Text color="secondary">{o.label}</Text>
              </li>
            ))}
          </ul>
          <figcaption id="audit-cap">
            <Text type="supporting" color="secondary">
              {fmt.format(a.service_supported)} windows with GPS support for service at the anchor,
              17 to 30 October. Of the {a.outcomes.tracked_hold} holds, {a.holds_near_terminus} were
              near a terminus and {a.holds_off_stop_and_terminus} away from both stop and terminus.
              None was a substantiated mechanical failure.
            </Text>
          </figcaption>
        </figure>
      </Stack>
    </section>
  );
}

export function ObserveSections({ data }: { data: any }) {
  return (
    <>
      <Telemetry data={data} />
      <Review data={data} />
      <Audit data={data} />
    </>
  );
}
