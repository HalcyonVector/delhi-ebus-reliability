import { lazy, Suspense } from 'react';
import type { Analysis } from './data';
import { Nav, Footer } from './sections/Chrome';
import { Hero } from './sections/Hero';

// The built page already holds these sections. Their scripts load as chunks of their own, after the hero's.
const Observe = lazy(() =>
  import('./sections/Observe').then((m) => ({ default: m.ObserveSections })),
);
const Model = lazy(() => import('./sections/Model').then((m) => ({ default: m.Model })));
const Evidence = lazy(() =>
  import('./sections/Evidence').then((m) => ({ default: m.EvidenceSections })),
);

export default function App({ data }: { data: Analysis }) {
  return (
    <>
      <Nav />
      <main id="top">
        <Hero data={data} />
        <Suspense>
          <Observe data={data} />
          <Model data={data} />
          <Evidence data={data} />
        </Suspense>
      </main>
      <Footer data={data} />
    </>
  );
}
