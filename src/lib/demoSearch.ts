/* The query string demo mode reads its scenario from. Normally the page's
 * own; the artifact build (VITE_ARTIFACT) can't carry a query string, so
 * src/prototypeBoot.ts sets one from the #hash before anything reads it. */
export const demoSearch = (): string =>
  (window as unknown as { __demoSearch?: string }).__demoSearch ?? window.location.search
