import { startTransition, useMemo, useState, ViewTransition } from 'react';
import { Button } from '@astryxdesign/core/Button';
import { Heading } from '@astryxdesign/core/Heading';
import { SegmentedControl, SegmentedControlItem } from '@astryxdesign/core/SegmentedControl';
import { Slider } from '@astryxdesign/core/Slider';
import { Stack } from '@astryxdesign/core/Stack';
import { proportional, Table } from '@astryxdesign/core/Table';
import { Text } from '@astryxdesign/core/Text';
import { confusionAt, dec, pct } from '../data';

const S = 440;
const P = { l: 48, r: 16, t: 16, b: 40 };

function PrChart({ models, active, point, dwell, prevalence }: any) {
  const x = (r: number) => P.l + r * (S - P.l - P.r);
  const y = (p: number) => S - P.b - p * (S - P.t - P.b);
  const line = (curve: number[][]) =>
    curve.map(([r, p], i) => `${i ? 'L' : 'M'}${x(r).toFixed(1)},${y(p).toFixed(1)}`).join('');
  return (
    <svg
      viewBox={`0 0 ${S} ${S}`}
      className="pr"
      role="img"
      aria-label="Precision against recall on 474 later-day windows for the dwell rule, the frozen pilot model and the random-window model"
    >
      {[0, 0.25, 0.5, 0.75, 1].map((v) => (
        <g key={v}>
          <line className="grid" x1={P.l} x2={S - P.r} y1={y(v)} y2={y(v)} />
          <text className="tick" x={P.l - 8} y={y(v) + 4} textAnchor="end">
            {v * 100}%
          </text>
          <text className="tick" x={x(v)} y={S - P.b + 18} textAnchor="middle">
            {v * 100}%
          </text>
        </g>
      ))}
      <text className="axis" x={x(0.5)} y={S - 4} textAnchor="middle">
        Recall: share of follow-up cases flagged
      </text>
      <text className="axis" transform={`translate(12 ${y(0.5)}) rotate(-90)`} textAnchor="middle">
        Precision: flags that were real
      </text>
      <line className="base" x1={x(0)} x2={x(1)} y1={y(prevalence)} y2={y(prevalence)} />
      <text className="annot-soft" x={x(0.02)} y={y(prevalence) - 6}>
        Chance, {pct(prevalence)}
      </text>
      {Object.entries(models).map(([key, m]: [string, any]) => (
        <path
          key={key}
          className={key === active ? 'line-accent' : 'line-soft'}
          d={line(m.curve)}
        />
      ))}
      <rect
        className="fill-brake"
        x={x(dwell.recall) - 5}
        y={y(dwell.precision) - 5}
        width={10}
        height={10}
      />
      <text className="annot" x={x(dwell.recall) + 10} y={y(dwell.precision) + 18}>
        Five-minute dwell rule
      </text>
      <circle className="dot-head" cx={x(point.recall)} cy={y(point.precision)} r={7} />
    </svg>
  );
}

function Strip({ windows, threshold }: { windows: [number, number, string][]; threshold: number }) {
  const W = 1200;
  const H = 150;
  const x = (s: number) => 20 + Math.sqrt(s) * (W - 40);
  const rows = [
    { target: 1, y: 40, label: 'Needed follow-up' },
    { target: 0, y: 108, label: 'Moved on' },
  ];
  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      className="strip"
      role="img"
      aria-label="Each of 474 windows placed by model score, split by outcome, with the current threshold"
    >
      {rows.map((r) => (
        <text key={r.label} className="tick" x={20} y={r.y - 22}>
          {r.label}
        </text>
      ))}
      {windows.map(([score, target], i) => {
        const row = rows[target ? 0 : 1];
        const jitter = ((i * 2654435761) % 1000) / 1000 - 0.5;
        const flagged = score >= threshold;
        return (
          <circle
            key={i}
            cx={x(score)}
            cy={row.y + jitter * 28}
            r={target ? 4 : 3}
            className={
              flagged ? (target ? 'dot-accent' : 'dot-fp') : target ? 'dot-miss' : 'dot-soft'
            }
          />
        );
      })}
      <line className="threshold" x1={x(threshold)} x2={x(threshold)} y1={8} y2={H - 4} />
    </svg>
  );
}

export function Model({ data }: { data: any }) {
  const m = data.models;
  const [active, setActive] = useState<'random' | 'pilot'>('random');
  const model = m[active];
  const [threshold, setThreshold] = useState<number>(m.random.threshold);
  const point = useMemo(() => confusionAt(model.windows, threshold), [model, threshold]);
  const frozen = model.threshold;

  const choose = (value: string) =>
    startTransition(() => {
      setActive(value as 'random' | 'pilot');
      setThreshold(m[value].threshold);
    });

  const top = m.coefficients.slice(0, 10);
  const maxWeight = Math.max(...top.map((c: any) => Math.abs(c.weight)));

  const history = [
    ...m.pilot_history.map((h: any) => ({ ...h, id: h.label })),
    {
      id: 'later',
      label: 'Oct 20, 28, 30 random windows, pilot model',
      cases: m.windows,
      positive: m.positives,
      ap: m.pilot.metrics.average_precision,
      precision: m.pilot.metrics.precision,
      recall: m.pilot.metrics.recall,
    },
    {
      id: 'later-random',
      label: 'Oct 20, 28, 30 random windows, random-window model',
      cases: m.windows,
      positive: m.positives,
      ap: m.random.metrics.average_precision,
      precision: m.random.metrics.precision,
      recall: m.random.metrics.recall,
    },
  ];

  return (
    <section id="model" className="band band-model" aria-labelledby="model-title">
      <Stack className="container" gap={8}>
        <Stack className="section-head" gap={3}>
          <Heading level={2} id="model-title">
            A model tested on days it never saw
          </Heading>
          <Text as="p" color="secondary">
            The question is narrow: from GPS up to this moment, will this bus need a second look in
            the next 15 minutes? Both models were frozen before scoring {m.windows} random windows
            from 20, 28 and 30 October, of which {m.positives} needed follow-up.
          </Text>
        </Stack>

        <Stack className="model-grid" direction="horizontal" gap={0}>
          <figure className="chart pr-wrap">
            <PrChart
              models={{ pilot: m.pilot, random: m.random }}
              active={active}
              point={point}
              dwell={m.dwell_rule}
              prevalence={model.metrics.prevalence}
            />
          </figure>
          <Stack className="model-panel" gap={5}>
            <SegmentedControl
              label="Model to inspect"
              value={active}
              onChange={choose}
              layout="fill"
            >
              <SegmentedControlItem value="random" label="Random-window" />
              <SegmentedControlItem value="pilot" label="Frozen pilot" />
            </SegmentedControl>
            <Slider
              label="Flag threshold"
              description={`Frozen in development at ${dec(frozen)}`}
              min={0.02}
              max={0.9}
              step={0.005}
              value={threshold}
              formatValue={(v) => v.toFixed(3)}
              valueDisplay="text"
              onChange={(v: number) => setThreshold(v)}
              width="100%"
            />
            <ViewTransition>
              <Stack className="readout" gap={3}>
                <dl className="readout-figures">
                  <dt>Precision</dt>
                  <dd>{pct(point.precision)}</dd>
                  <dt>Recall</dt>
                  <dd>{pct(point.recall)}</dd>
                  <dt>Average precision</dt>
                  <dd>{dec(model.metrics.average_precision)}</dd>
                </dl>
                <table className="confusion">
                  <caption className="visually-hidden">
                    Confusion counts at the current threshold
                  </caption>
                  <thead>
                    <tr>
                      <td />
                      <th scope="col">Needed follow-up</th>
                      <th scope="col">Moved on</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <th scope="row">Flagged</th>
                      <td className="hit">{point.tp}</td>
                      <td>{point.fp}</td>
                    </tr>
                    <tr>
                      <th scope="row">Not flagged</th>
                      <td className="miss">{point.fn}</td>
                      <td>{point.tn}</td>
                    </tr>
                  </tbody>
                </table>
              </Stack>
            </ViewTransition>
            <Stack direction="horizontal" gap={2}>
              <Button
                label="Back to the frozen threshold"
                size="sm"
                isDisabled={Math.abs(threshold - frozen) < 1e-6}
                onClick={() => setThreshold(frozen)}
              />
            </Stack>
          </Stack>
        </Stack>

        <figure className="chart" aria-labelledby="strip-cap">
          <Strip windows={model.windows} threshold={threshold} />
          <figcaption id="strip-cap">
            <Text type="supporting" color="secondary">
              Each dot is one window, placed by score on a square-root scale. Amber dots are found
              cases, red dots missed ones, light dots false flags. Moving the threshold trades one
              for the other.
            </Text>
          </figcaption>
        </figure>

        <Stack className="model-lower" direction="horizontal" gap={0}>
          <Stack className="coef" gap={3}>
            <Heading level={3}>What the random-window model reads</Heading>
            <Text as="p" color="secondary">
              Standardised logistic weights. A bus already sitting still at its anchor scores high;
              one far from its terminus scores low.
            </Text>
            <ol className="coef-list">
              {top.map((c: any) => (
                <li key={c.feature}>
                  <Text>{c.feature}</Text>
                  <svg viewBox="-100 0 200 14" preserveAspectRatio="none" aria-hidden="true">
                    <line className="base" x1={0} x2={0} y1={0} y2={14} />
                    <rect
                      className={c.weight > 0 ? 'fill-accent' : 'fill-rule'}
                      x={c.weight > 0 ? 1 : -1 - (Math.abs(c.weight) / maxWeight) * 98}
                      y={1}
                      width={(Math.abs(c.weight) / maxWeight) * 98}
                      height={12}
                    />
                  </svg>
                  <Text hasTabularNumbers color="secondary">
                    {c.weight > 0 ? '+' : '\u2212'}
                    {Math.abs(c.weight).toFixed(2)}
                  </Text>
                </li>
              ))}
            </ol>
          </Stack>
          <Stack className="history" gap={3}>
            <Heading level={3}>Every frozen test so far</Heading>
            <Table
              data={history}
              idKey="id"
              density="compact"
              columns={[
                { key: 'label', header: 'Test set', width: proportional(3, { minWidth: 180 }) },
                { key: 'cases', header: 'Cases', align: 'end' },
                { key: 'positive', header: 'Positive', align: 'end' },
                { key: 'ap', header: 'AP', align: 'end', renderCell: (r: any) => dec(r.ap) },
                {
                  key: 'precision',
                  header: 'Precision',
                  align: 'end',
                  renderCell: (r: any) => pct(r.precision, 0),
                },
                {
                  key: 'recall',
                  header: 'Recall',
                  align: 'end',
                  renderCell: (r: any) => pct(r.recall, 0),
                },
              ]}
            />
            <Text as="p" type="supporting" color="secondary">
              The paired vehicle bootstrap ({m.bootstrap_resamples} resamples) puts the weighted
              gain in average precision over the pilot model between {m.gain_interval[0]} and{' '}
              {m.gain_interval[1]}: likely better, not yet proven. The target is a GPS follow-up,
              not a confirmed breakdown.
            </Text>
          </Stack>
        </Stack>
      </Stack>
    </section>
  );
}
