import { useEffect, useState } from 'react';
import { Link } from '@astryxdesign/core/Link';
import { Stack } from '@astryxdesign/core/Stack';
import { Text } from '@astryxdesign/core/Text';

const REPO = 'https://github.com/HalcyonVector/delhi-ebus-reliability';

const NAV = [
  ['telemetry', 'Feed'],
  ['review', 'Review'],
  ['audit', 'Audit'],
  ['model', 'Model'],
  ['incident', 'Incident'],
  ['heat', 'Heat'],
  ['gates', 'Gates'],
];

/** The page is a route: each section is a stop, and the stop you are at lights up. */
export function Nav() {
  const [at, setAt] = useState<string | null>(null);
  useEffect(() => {
    const seen = new Map<string, boolean>();
    const observer = new IntersectionObserver(
      (entries) => {
        for (const e of entries) seen.set(e.target.id, e.isIntersecting);
        const first = NAV.find(([id]) => seen.get(id));
        setAt(first ? first[0] : null);
      },
      { rootMargin: '-45% 0px -50% 0px' },
    );
    // Sections load as separate chunks, so watch for them to appear.
    const watch = () =>
      NAV.forEach(
        ([id]) => document.getElementById(id) && observer.observe(document.getElementById(id)!),
      );
    watch();
    const arrivals = new MutationObserver(watch);
    arrivals.observe(document.body, { childList: true, subtree: true });
    return () => {
      observer.disconnect();
      arrivals.disconnect();
    };
  }, []);
  const index = NAV.findIndex(([id]) => id === at);
  return (
    <header className="nav">
      <a className="skip-link" href="#top">
        Skip to the analysis
      </a>
      <Stack
        className="container nav-row"
        direction="horizontal"
        justify="between"
        align="center"
        gap={6}
      >
        <a className="wordmark" href="#top">
          Delhi E-Bus Reliability
        </a>
        <nav aria-label="Sections" className="route-nav">
          <ol className="route-line">
            {NAV.map(([id, label], i) => (
              <li key={id} className={i < index ? 'passed' : i === index ? 'here' : undefined}>
                <a href={`#${id}`} aria-current={i === index ? 'location' : undefined}>
                  <svg className="stop" viewBox="0 0 12 12" aria-hidden="true">
                    <circle cx={6} cy={6} r={4.5} />
                  </svg>
                  <span>{label}</span>
                </a>
              </li>
            ))}
          </ol>
        </nav>
      </Stack>
    </header>
  );
}

const DATA = [
  [
    'Transport Stack October 2026 DTC GPS archive',
    'https://delhi.transportstack.in/hackathon/',
    'Daily bus positions, sampled 1 in 16',
  ],
  [
    'Delhi static GTFS, Mobility Database',
    'https://mobilitydatabase.org/feeds/gtfs/mdb-3666',
    'Routes, shapes and stops for map matching',
  ],
  [
    'Open-Meteo historical weather',
    'https://open-meteo.com/en/docs/historical-weather-api',
    'Hourly ERA5-Land temperature',
  ],
  ['Delhi Traffic Police', 'https://x.com/dtptraffic', 'Public breakdown alerts'],
  [
    'Community Delhi GTFS-RT archive',
    'https://huggingface.co/datasets/Vishall211/Delhi_Bus_GTFS-RT_Position',
    'GPS checks for December reports',
  ],
];

const REFERENCES = [
  [
    'GTFS Realtime best practices',
    'https://gtfs.org/documentation/realtime/realtime-best-practices/',
  ],
  [
    'ICCT: electric buses in Indore',
    'https://theicct.org/publication/evidence-from-real-world-operation-of-electric-buses-and-waste-collection-trucks-in-indore-india-oct26/',
  ],
  [
    'Saito and Rehmsmeier, precision-recall plots (2015)',
    'https://doi.org/10.1371/journal.pone.0118432',
  ],
  [
    'Zhang et al., EV battery fault data (2023)',
    'https://www.nature.com/articles/s41467-023-41226-5',
  ],
];

export function Footer({ data }: { data: any }) {
  return (
    <footer className="footer">
      <Stack className="container" gap={8}>
        <Stack className="footer-grid" direction="horizontal" gap={0}>
          <Stack className="footer-col" gap={2}>
            <Text weight="semibold" as="h2">
              About
            </Text>
            <Text as="p" color="secondary">
              Measures how much of Delhi bus reliability public GPS can show, and where it stops.
              Built from release {data.release.slice(0, 8)}. An independent analysis: not affiliated
              with DTC, and no figure here is a verified breakdown rate.
            </Text>
            <Link href={REPO} isExternalLink>
              Source code on GitHub
            </Link>
          </Stack>
          <Stack className="footer-col" gap={2}>
            <Text weight="semibold" as="h2">
              Data
            </Text>
            <ul className="footer-list">
              {DATA.map(([name, url, what]) => (
                <li key={url}>
                  <Link href={url} isExternalLink>
                    {name}
                  </Link>
                  <Text color="secondary" display="block">
                    {what}
                  </Text>
                </li>
              ))}
            </ul>
          </Stack>
          <Stack className="footer-col" gap={2}>
            <Text weight="semibold" as="h2">
              References
            </Text>
            <ul className="footer-list">
              {REFERENCES.map(([name, url]) => (
                <li key={url}>
                  <Link href={url} isExternalLink>
                    {name}
                  </Link>
                </li>
              ))}
            </ul>
          </Stack>
        </Stack>
        <Stack className="footer-bar" direction="horizontal" justify="between" wrap="wrap" gap={3}>
          <Text color="secondary">
            Built by <strong>Sagnik</strong>
          </Text>
          <Stack direction="horizontal" gap={4} wrap="wrap">
            <Link href="https://github.com/HalcyonVector" isExternalLink>
              GitHub @HalcyonVector
            </Link>
            <Link href={REPO} isExternalLink>
              Repository
            </Link>
            <Link href={`${REPO}/blob/main/LICENSE`} isExternalLink>
              MIT License
            </Link>
          </Stack>
        </Stack>
      </Stack>
    </footer>
  );
}
