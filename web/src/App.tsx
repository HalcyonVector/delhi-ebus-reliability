import {Component, lazy, Suspense, use, useEffect, ViewTransition, type ReactNode} from 'react';
import {Heading} from '@astryxdesign/core/Heading';
import {Stack} from '@astryxdesign/core/Stack';
import {Text} from '@astryxdesign/core/Text';
import {loadAnalysis} from './data';
import {Nav, Footer} from './sections/Chrome';
import {Hero} from './sections/Hero';

// Everything below the hero loads as its own chunks, fetched as soon as the page starts.
const Observe = lazy(() => import('./sections/Observe').then((m) => ({default: m.ObserveSections})));
const Model = lazy(() => import('./sections/Model').then((m) => ({default: m.Model})));
const Evidence = lazy(() => import('./sections/Evidence').then((m) => ({default: m.EvidenceSections})));

/** Sections arrive after first paint, so honour a #section link once they exist. */
function HashScroll() {
  useEffect(() => {
    const id = decodeURIComponent(location.hash.slice(1));
    if (id) document.getElementById(id)?.scrollIntoView();
  }, []);
  return null;
}

function Page() {
  const data = use(loadAnalysis());
  return (
    <>
      <main id="top">
        <Hero data={data} />
        <Suspense fallback={<section className="sections-pending" aria-busy="true" />}>
          <Observe data={data} />
          <Model data={data} />
          <Evidence data={data} />
          <HashScroll />
        </Suspense>
      </main>
      <Footer data={data} />
    </>
  );
}

function Loading() {
  return (
    <main className="loading" aria-busy="true">
      <Stack className="container" gap={3}>
        <header className="board">
          <span className="board-route">764</span>
          <Heading level={1}>Did this bus break down?</Heading>
        </header>
        <Text color="secondary">Loading the October analysis…</Text>
      </Stack>
    </main>
  );
}

class Failure extends Component<{children: ReactNode}, {error: Error | null}> {
  state = {error: null as Error | null};
  static getDerivedStateFromError(error: Error) {
    return {error};
  }
  render() {
    if (!this.state.error) return this.props.children;
    return (
      <main className="loading" role="alert">
        <Stack className="container" gap={3}>
          <Heading level={1}>The analysis did not load</Heading>
          <Text color="secondary">
            {this.state.error.message}. Run <code>ebus web-export</code> to write web/public/data/analysis.json, then reload.
          </Text>
        </Stack>
      </main>
    );
  }
}

export default function App() {
  return (
    <>
      <Nav />
      <Failure>
        <Suspense
          fallback={
            <ViewTransition exit="none" default="none">
              <Loading />
            </ViewTransition>
          }
        >
          <ViewTransition enter="fade-in" default="none">
            <Page />
          </ViewTransition>
        </Suspense>
      </Failure>
    </>
  );
}
