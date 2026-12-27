import { text } from 'node:stream/consumers';
import { prerenderToNodeStream } from 'react-dom/static';
import { Page } from './Page';
import type { Analysis } from './data';

/** The page as HTML. It waits for every section, and keeps each in its place however long it is. */
export async function render(data: Analysis) {
  const { prelude } = await prerenderToNodeStream(<Page data={data} />, {
    progressiveChunkSize: Infinity,
    onError(error) {
      throw error;
    },
  });
  return text(prelude);
}
