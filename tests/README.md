# Integration Tests

Playwright tests for the Nodea desktop app's UI, run against the Vite dev
server in a real browser.

## Prerequisites

None. There is no database to seed, no Supabase project to reach and no test
user to create — `npm test` works on a fresh clone.

The suite gets there two ways:

- **Demo mode** (`?demo=true`). `AuthContext` authenticates a demo user
  locally, `src/lib/api.ts` swaps in `src/lib/mockApi.ts` instead of the real
  REST client, and `src/lib/mockTauri.ts` answers the `invoke` calls the Tauri
  host would normally serve. `?phase=<name>` pins the node lifecycle to one
  state instead of waiting through the timed simulation.
- **Route stubs**, for the handful of cases demo mode cannot express — notably
  a *failed* login, since demo mode's `login()` always succeeds.

## Running Tests

```bash
npm ci
npx playwright install --with-deps chromium

npm test                      # all specs
npm test tests/login.spec.ts  # one spec
npm run test:headed           # watch the browser
npm run test:ui               # Playwright's UI mode
npm run test:report           # open the last HTML report
```

Playwright starts the dev server itself (`webServer` in
`playwright.config.ts`), loading `.env.test`.

## Test Coverage

| Spec | Covers |
|---|---|
| `status.spec.ts` | Status page and the titlebar's status label across every lifecycle phase, the Share compute switch, Vitals, the Connection path and its fix callouts, the `/node` → `/status` redirect and the titlebar tabs |
| `node-pool.spec.ts` | A pool member's Status page (part download, load, waiting for members, serving a part, degraded pool) and the pause confirmation dialog (`?phase=part-*\|pool-*`) |
| `tray-settings-pause.spec.ts` | Pausing a pool member from the tray menu, the tray popover and the Settings switch (US-066) |
| `tray.spec.ts` | The menu-bar popover (`/tray`): status, tokens served, Share compute, Open Nodea, Settings, Restart to Update and Quit |
| `activity.spec.ts` | Activity page: served total and throughput chart ranges, GPU, Local API, reconnects and the event log |
| `local-api.spec.ts` | Settings › Local API: the switch, URL, token (show, copy, regenerate) and the Connect an app snippets |
| `login.spec.ts` | Login form rendering, the failure path, a successful sign-in redirect, the signup link and the Google button |
| `settings.spec.ts` | Settings groups, Only while plugged in (`?battery=none`), Open at login, node rename, model cache, the Account group and sign out |
| `account.spec.ts` | The titlebar's account menu and membership changes made in the web console |
| `updates.spec.ts` | The titlebar's "Update ready · Restart" chip (pinned with `?update=`), dismissing it, the restart message, the account menu's "Check for updates" and the once-only "Updated to" toast |

## What this does not cover

Nothing here exercises `src/lib/api.ts` against a live backend — the Playwright
suite deliberately has no backend dependency, and the vitest-style mocks it
uses cannot catch request/response drift. If you change `src/lib/api.ts`, check
it against the backend's `/site` API by hand (the backend is closed source).

## Troubleshooting

**A spec hangs on a selector.** Tests wait for `domcontentloaded` plus specific
elements, never `networkidle`: the sidebar keeps a persistent device-status
`EventSource` open on every authenticated page, so the network never truly goes
idle while signed in.

**Demo mode leaking between tests.** `isDemoMode()` caches its answer in
`localStorage`, so a spec that visits `?demo=true` would affect later
navigations in the *same* browser context. Playwright gives each test a fresh
context, so this only matters if you add `page.goto` calls across a shared
context yourself — pass `?demo=false` to clear it explicitly.
