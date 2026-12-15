/* Imported first by main.tsx, so it runs before any module reads storage or
 * the demo params. Only does anything in the artifact build. */
import { artifactRoute, IS_ARTIFACT } from '@/lib/demoScenarios'

if (IS_ARTIFACT) {
  // The artifact's frame may refuse storage: fall back to memory.
  for (const name of ['localStorage', 'sessionStorage'] as const) {
    try {
      window[name].setItem('__probe', '1')
      window[name].removeItem('__probe')
    } catch {
      const data = new Map<string, string>()
      const mem: Storage = {
        get length() { return data.size },
        clear: () => data.clear(),
        getItem: (k) => data.get(k) ?? null,
        key: (i) => [...data.keys()][i] ?? null,
        removeItem: (k) => void data.delete(k),
        setItem: (k, v) => void data.set(k, String(v)),
      }
      Object.defineProperty(window, name, { value: mem, configurable: true })
    }
  }
  ;(window as unknown as { __demoSearch: string }).__demoSearch = `?demo=true&${artifactRoute().scenario.params}`
  // A changed #hash (a shared link, or the state switcher) is a new scenario.
  window.addEventListener('hashchange', () => window.location.reload())
}
