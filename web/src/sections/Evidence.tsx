import { useEffect, useRef, useState } from 'react';
import { Heading } from '@astryxdesign/core/Heading';
import { Link } from '@astryxdesign/core/Link';
import { Stack } from '@astryxdesign/core/Stack';
import { Table } from '@astryxdesign/core/Table';
import { Text } from '@astryxdesign/core/Text';
import { dec, fmt, pct } from '../data';

const R = 6371000;
const metres = (lat: number, lon: number, lat0: number, lon0: number) => {
  const dx = ((lon - lon0) * Math.PI * R * Math.cos((lat0 * Math.PI) / 180)) / 180;
  const dy = ((lat - lat0) * Math.PI * R) / 180;
  return [dx, dy];
};

function useInView<T extends Element>() {
  const ref = useRef<T>(null);
  const [seen, setSeen] = useState(false);
  useEffect(() => {
    if (!ref.current) return;
    const observer = new IntersectionObserver(
      ([e]) => e.isIntersecting && (setSeen(true), observer.disconnect()),
      { threshold: 0.35 },
    );
    observer.observe(ref.current);
    return () => observer.disconnect();
  }, []);
  return [ref, seen] as const;
}

const LABEL_STOPS = new Set(['IIT Gate', 'Jia Sarai', 'Hauz Khass Terminal', 'NCERT']);

const STATUS: Record<string, string> = {
  gps_at_site_no_candidate_match: 'GPS at the site',
  missing_vehicle_id: 'No bus identified',
  no_archive_for_search_window: 'No GPS archive for the day',
  no_gps_in_search_window: 'No fixes in the window',
};
const SOURCE: Record<string, string> = {
  traffic_police_alert: 'Traffic Police alert',
  operator_public_statement: 'DTC public statement',
  fire_service_via_news: 'Fire service, via news',
  fire_service_report: 'Fire service report',
};

export function Incident({ data }: { data: any }) {
  const inc = data.incident;
  const [ref, seen] = useInView<HTMLElement>();
  const points = inc.trace.map(([dt, lat, lon, speed]: number[]) => {
    const [mx, my] = metres(lat, lon, inc.signal_lat, inc.signal_lon);
    return { dt, mx, my, speed, d: Math.hypot(mx, my) };
  });
  // Map: 2.6 km square around the hold.
  const M = 520;
  const half = 1300;
  const px = (mx: number) => M / 2 + (mx / half) * (M / 2);
  const py = (my: number) => M / 2 - (my / half) * (M / 2);
  const visible = points.filter((p: any) => Math.abs(p.mx) < half && Math.abs(p.my) < half);
  const path = visible
    .map((p: any, i: number) => `${i ? 'L' : 'M'}${px(p.mx).toFixed(1)},${py(p.my).toFixed(1)}`)
    .join('');
  const holdPoints = points.filter((p: any) => p.d < 60);
  const fired = inc.signal_fired_ts - inc.reported_ts;
  const ctx = inc.context;
  const route = ctx?.routes.find((r: any) => r.route_id === inc.signal_route);

  // Timeline: distance from the hold point against minutes from the report.
  const TW = 680;
  const TH = 240;
  const t0 = -46 * 60;
  const t1 = 16 * 60;
  const tx = (dt: number) => 40 + ((dt - t0) / (t1 - t0)) * (TW - 56);
  const dmax = 3000;
  const ty = (d: number) => TH - 34 - (Math.min(d, dmax) / dmax) * (TH - 52);
  const tl = points
    .filter((p: any) => p.dt >= t0 && p.dt <= t1)
    .map((p: any, i: number) => `${i ? 'L' : 'M'}${tx(p.dt).toFixed(1)},${ty(p.d).toFixed(1)}`)
    .join('');

  return (
    <section id="incident" className="band" aria-labelledby="incident-title" ref={ref}>
      <Stack className="container" gap={6}>
        <Stack className="section-head" gap={3}>
          <Heading level={2} id="incident-title">
            Route 764, held at IIT Gate
          </Heading>
          <Text as="p" color="secondary">
            On 30 October at {inc.reported_ist.slice(0, 5)} IST, Delhi Traffic Police reported bus{' '}
            {inc.vehicle} broken down {inc.place}. Its GPS shows a hold of about{' '}
            {Math.round(inc.hold_seconds / 60)} minutes{' '}
            {ctx ? `${ctx.nearest_stop_m} m from the ${ctx.nearest_stop} stop` : 'at the site'}
            {route ? `, on ${route.name}, ${route.description}` : ''}. The old rules raised{' '}
            {inc.legacy_candidates} candidates; the tracked-hold signal fired at{' '}
            {inc.signal_fired_ist}.
          </Text>
        </Stack>
        <Stack className={`incident-grid ${seen ? 'is-drawn' : ''}`} direction="horizontal" gap={0}>
          <figure className="chart incident-map" aria-labelledby="map-cap">
            <svg
              viewBox={`0 0 ${M} ${M}`}
              role="img"
              aria-label="GPS trace of bus DL1PD5595 approaching, holding near SDA Market and leaving"
            >
              <line className="grid" x1={0} x2={M} y1={M / 2} y2={M / 2} />
              <line className="grid" x1={M / 2} x2={M / 2} y1={0} y2={M} />
              {ctx?.lines.map((l: any) => (
                <path
                  key={l.route_id}
                  className="route-geom"
                  d={l.points
                    .map(
                      ([a, b]: number[], i: number) =>
                        `${i ? 'L' : 'M'}${px(a).toFixed(1)},${py(b).toFixed(1)}`,
                    )
                    .join('')}
                />
              ))}
              {ctx?.stops.map((s: any) => (
                <g key={s.name}>
                  <rect
                    className="stop-mark"
                    x={px(s.x) - 4}
                    y={py(s.y) - 4}
                    width={8}
                    height={8}
                  />
                  {LABEL_STOPS.has(s.name) && (
                    <text
                      className="tick"
                      x={px(s.x) + 8}
                      y={
                        py(s.y) +
                        (s.name === 'IIT Gate' ? 18 : s.name === 'Hauz Khass Terminal' ? 22 : -8)
                      }
                    >
                      {s.name}
                    </text>
                  )}
                </g>
              ))}
              <path className="trace" d={path} pathLength={1} />
              {holdPoints.map((p: any, i: number) => (
                <circle key={i} className="dot-brake hold-dot" cx={px(p.mx)} cy={py(p.my)} r={3} />
              ))}
              <circle className="ring" cx={M / 2} cy={M / 2} r={(350 / half) * (M / 2)} />
              <text
                className="annot"
                x={M / 2}
                y={M / 2 + (350 / half) * (M / 2) + 18}
                textAnchor="middle"
              >
                350 m around the hold
              </text>
              <line
                className="grid"
                x1={M - 120}
                x2={M - 120 + (500 / half) * (M / 2)}
                y1={M - 20}
                y2={M - 20}
              />
              <text className="tick" x={M - 120} y={M - 28}>
                500 m
              </text>
            </svg>
            <figcaption id="map-cap">
              <Text type="supporting" color="secondary">
                The bus’s trace in amber over route 764 in grey, GTFS stops as squares, red dots
                within 60 m of where the signal fired. North is up.
              </Text>
            </figcaption>
          </figure>
          <figure className="chart incident-time" aria-labelledby="time-cap">
            <svg
              viewBox={`0 0 ${TW} ${TH}`}
              role="img"
              aria-label="Distance from the hold point over time: the bus approaches, stays still for about 20 minutes, then leaves"
            >
              {[0, 1000, 2000, 3000].map((d) => (
                <g key={d}>
                  <line className="grid" x1={40} x2={TW - 16} y1={ty(d)} y2={ty(d)} />
                  <text className="tick" x={34} y={ty(d) + 4} textAnchor="end">
                    {d === 0 ? '0' : `${d / 1000} km`}
                  </text>
                </g>
              ))}
              {[-45, -30, -15, 0, 15].map((m) => (
                <text key={m} className="tick" x={tx(m * 60)} y={TH - 8} textAnchor="middle">
                  {m === 0 ? 'Report' : `${m > 0 ? '+' : ''}${m} min`}
                </text>
              ))}
              <line className="mark-ink" x1={tx(0)} x2={tx(0)} y1={12} y2={TH - 28} />
              <line className="mark-accent" x1={tx(fired)} x2={tx(fired)} y1={12} y2={TH - 28} />
              <text className="annot" x={tx(fired) + 8} y={22}>
                Signal fires, {inc.signal_fired_ist}
              </text>
              <path className="trace" d={tl} pathLength={1} />
            </svg>
            <figcaption id="time-cap">
              <Text type="supporting" color="secondary">
                Distance from the hold point, minutes from the police report. Cause still unknown:
                no operator record names it.
              </Text>
            </figcaption>
          </figure>
        </Stack>
      </Stack>
    </section>
  );
}

export function Ledger({ data }: { data: any }) {
  const l = data.ledger;
  const rows = l.rows.map((r: any, i: number) => ({ ...r, id: i }));
  return (
    <section id="ledger" className="band band-well" aria-labelledby="ledger-title">
      <Stack className="container ledger-grid" direction="horizontal" gap={0}>
        <Stack className="split-text" gap={3}>
          <span className="figure-huge" aria-hidden="true">
            {l.mechanical_positives}
          </span>
          <Heading level={2} id="ledger-title">
            Eight public reports, no verified label
          </Heading>
          <Text as="p" color="secondary">
            Training a breakdown classifier needs incidents with a bus, a time and a confirmed
            cause. Public sources give one or two of the three. The RTI for depot records is drafted
            and on hold.
          </Text>
        </Stack>
        <Table
          data={rows}
          idKey="id"
          density="compact"
          columns={[
            {
              key: 'source',
              header: 'Source',
              renderCell: (r: any) => (
                <Link href={r.url} isExternalLink>
                  {SOURCE[r.source] ?? r.source}
                </Link>
              ),
            },
            { key: 'vehicle', header: 'Bus', renderCell: (r: any) => r.vehicle ?? 'Not named' },
            {
              key: 'reported',
              header: 'Reported',
              renderCell: (r: any) => (r.reported ? r.reported.replace('T', ' ') : 'No time'),
            },
            {
              key: 'status',
              header: 'GPS linkage',
              renderCell: (r: any) => STATUS[r.status] ?? r.status,
            },
          ]}
        />
      </Stack>
    </section>
  );
}

const LABELLED = new Set(['2026-10-30', '2026-10-18', '2026-10-15']);

export function Heat({ data }: { data: any }) {
  const h = data.heat;
  const W = 760;
  const H = 360;
  const x = (c: number) => 56 + ((c - 24) / (42 - 24)) * (W - 80);
  const y = (km: number) => H - 40 - ((km - 100) / (250 - 100)) * (H - 70);
  return (
    <section id="heat" className="band" aria-labelledby="heat-title">
      <Stack className="container split" direction="horizontal" gap={0}>
        <Stack className="split-text" gap={3}>
          <Heading level={2} id="heat-title">
            October never reached 40 °C
          </Heading>
          <Text as="p" color="secondary">
            The heat test compares distance on three-day spells at or above 40 °C. The hottest day
            here peaked near {Math.max(...h.days.map((d: any) => d.max_c))} °C, and temperature
            moves with the calendar, so these eight days show the range of daily distance, not a
            heat effect.
          </Text>
        </Stack>
        <figure className="chart" aria-labelledby="heat-cap">
          <svg
            viewBox={`0 0 ${W} ${H}`}
            role="img"
            aria-label="Median daily kilometres per bus against daily maximum temperature for eight October days"
          >
            <rect className="fill-heat" x={x(40)} y={20} width={x(42) - x(40)} height={H - 60} />
            <text className="annot" x={x(40) - 8} y={36} textAnchor="end">
              Heat-spell threshold
            </text>
            {[100, 150, 200, 250].map((km) => (
              <g key={km}>
                <line className="grid" x1={56} x2={W - 24} y1={y(km)} y2={y(km)} />
                <text className="tick" x={48} y={y(km) + 4} textAnchor="end">
                  {km} km
                </text>
              </g>
            ))}
            {[24, 28, 32, 36, 40].map((c) => (
              <text key={c} className="tick" x={x(c)} y={H - 16} textAnchor="middle">
                {c} °C
              </text>
            ))}
            {h.days.map((d: any) => (
              <g key={d.day}>
                <line
                  className="whisker"
                  x1={x(d.max_c)}
                  x2={x(d.max_c)}
                  y1={y(d.q1_km)}
                  y2={y(d.q3_km)}
                />
                <circle className="dot-accent" cx={x(d.max_c)} cy={y(d.median_km)} r={6} />
                {LABELLED.has(d.day) && (
                  <text
                    className="tick"
                    x={x(d.max_c) - 10}
                    y={y(d.median_km) + 4}
                    textAnchor="end"
                  >
                    {Number(d.day.slice(8))} Oct
                  </text>
                )}
              </g>
            ))}
          </svg>
          <figcaption id="heat-cap">
            <Text type="supporting" color="secondary">
              Median GPS kilometres per eligible bus-day with the middle half as a line; axis starts
              at 100 km. Daily maximum from Open-Meteo ERA5-Land.
            </Text>
          </figcaption>
        </figure>
      </Stack>
    </section>
  );
}

export function Gates({ data }: { data: any }) {
  const g = data.gates;
  const rows = [
    {
      id: 'fuel',
      gate: 'Electric or CNG known with high confidence',
      need: '40% of bus-days, 10 buses per fuel',
      have: pct(g.fuel.fraction, 0),
    },
    {
      id: 'labels',
      gate: 'Breakdowns verified by an operator record',
      need: 'At least 5 per class',
      have: String(g.verified_positives),
    },
    {
      id: 'heat',
      gate: 'Three-day spell at or above 40 °C',
      need: 'One spell plus cooler days',
      have: `${data.heat.days_at_threshold} days`,
    },
    {
      id: 'toronto',
      gate: 'Toronto faults overlapping archived GPS',
      need: '25 buses in development',
      have: `0 of ${fmt.format(g.toronto.fault_records)}`,
    },
  ];
  const bench = [
    {
      label: 'Delhi follow-up model',
      prevalence: data.models.random.metrics.prevalence,
      ap: data.models.random.metrics.average_precision,
      own: true,
    },
    ...data.benchmarks.map((b: any) => ({
      label: b.label,
      prevalence: b.prevalence,
      ap: b.average_precision,
    })),
  ];
  const W = 640;
  const x = (v: number) => 220 + v * (W - 250);
  return (
    <section id="gates" className="band" aria-labelledby="gates-title">
      <Stack className="container" gap={6}>
        <Stack className="section-head" gap={3}>
          <Heading level={2} id="gates-title">
            Four doors still shut
          </Heading>
          <Text as="p" color="secondary">
            Failure rates and the electric against CNG comparison stay unpublished until each
            evidence gate below opens.
          </Text>
        </Stack>
        <Stack className="gates-grid" direction="horizontal" gap={0}>
          <Table
            data={rows}
            idKey="id"
            columns={[
              { key: 'gate', header: 'Evidence gate' },
              { key: 'need', header: 'Needed' },
              { key: 'have', header: 'Now', align: 'end' },
            ]}
          />
          <figure className="chart" aria-labelledby="bench-cap">
            <svg
              viewBox={`0 0 ${W} ${bench.length * 46 + 40}`}
              role="img"
              aria-label="Average precision against the chance baseline for the Delhi model and three public failure benchmarks"
            >
              {[0, 0.5, 1].map((v) => (
                <g key={v}>
                  <line className="grid" x1={x(v)} x2={x(v)} y1={6} y2={bench.length * 46 + 6} />
                  <text className="tick" x={x(v)} y={bench.length * 46 + 28} textAnchor="middle">
                    {v}
                  </text>
                </g>
              ))}
              {bench.map((b: any, i: number) => {
                const yy = i * 46 + 28;
                return (
                  <g key={b.label}>
                    <text className="tick" x={208} y={yy + 4} textAnchor="end">
                      {b.label}
                    </text>
                    <line className="mark-soft" x1={x(b.prevalence)} x2={x(b.ap)} y1={yy} y2={yy} />
                    <circle className="dot-soft" cx={x(b.prevalence)} cy={yy} r={4} />
                    <circle
                      className={b.own ? 'dot-accent' : 'dot-ink'}
                      cx={x(b.ap)}
                      cy={yy}
                      r={6}
                    />
                    <text className="tick num" x={x(b.ap) + 10} y={yy - 8}>
                      {dec(b.ap, 2)}
                    </text>
                  </g>
                );
              })}
            </svg>
            <figcaption id="bench-cap">
              <Text type="supporting" color="secondary">
                Average precision on held-out data (large dot) against the chance rate (small dot).
                The public sets have confirmed faults; the Delhi target is a GPS follow-up.
              </Text>
            </figcaption>
          </figure>
        </Stack>
      </Stack>
    </section>
  );
}

export function EvidenceSections({ data }: { data: any }) {
  return (
    <>
      <Incident data={data} />
      <Ledger data={data} />
      <Heat data={data} />
      <Gates data={data} />
    </>
  );
}
