import '@testing-library/jest-dom';
import 'fake-indexeddb/auto';

// jsdom has no layout engine; the reader scrolls to the top when a lesson opens.
if (typeof window !== 'undefined') {
  window.scrollTo = (() => undefined) as typeof window.scrollTo;
}
