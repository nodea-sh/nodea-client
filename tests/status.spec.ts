import { test, expect, type Page } from '@playwright/test'

/**
 * Status page and the titlebar's status label, driven entirely through demo
 * mode (`?demo=true&phase=<name>`, see src/lib/mockTauri.ts and
 * src/lib/demoScenarios.ts). No backend or login required: each phase is
 * pinned instantly instead of waiting through the timed simulation, and demo
 * mode auto-authenticates (AuthContext). Copy comes from src/lib/nodeHealth.ts.
 */
const MODEL = 'Llama 3.1 8B Instruct' // FORCED_MODEL_NAME in src/lib/mockTauri.ts

async function gotoStatus(page: Page, query: string) {
  await page.goto(`/status?demo=true&${query}`)
  await page.waitForLoadState('domcontentloaded')
}

const headline = (page: Page) => page.getByRole('main').locator('h1')
const titlebar = (page: Page) => page.getByRole('banner')
const shareCompute = (page: Page) => page.getByRole('main').getByRole('switch', { name: 'Share compute' })
const vital = (page: Page, kicker: string | RegExp) =>
  page.getByRole('main').locator('[title]').filter({ hasText: kicker })
const hop = (page: Page, label: string) => page.getByRole('main').getByRole('button', { name: new RegExp(`^${label}`) })

test.describe('Status phases (demo mode)', () => {
  test('serving: the titlebar and the hero agree, with the share switch on', async ({ page }) => {
    await gotoStatus(page, 'phase=serving')

    await expect(titlebar(page)).toContainText('Sharing')
    await expect(headline(page)).toHaveText(`Serving ${MODEL}`)
    // How long the load took comes from the node (FORCED_LOAD_MS).
    await expect(page.getByText(/Healthy · on Metal · loaded in 12\.4s/)).toBeVisible()
    await expect(shareCompute(page)).toHaveAttribute('aria-checked', 'true')
  })

  test('paused: the titlebar and the hero agree', async ({ page }) => {
    await gotoStatus(page, 'phase=paused')

    await expect(titlebar(page)).toContainText('Paused')
    await expect(headline(page)).toHaveText('Paused')
    await expect(page.getByText(`${MODEL} stays in memory, so resuming is instant.`)).toBeVisible()
    await expect(shareCompute(page)).toHaveAttribute('aria-checked', 'false')
  })

  test('the share switch flips the hero and the titlebar together', async ({ page }) => {
    await gotoStatus(page, 'phase=serving')
    await expect(headline(page)).toHaveText(`Serving ${MODEL}`)

    await shareCompute(page).click()
    await expect(headline(page)).toHaveText('Paused')
    await expect(titlebar(page)).toContainText('Paused')
    await expect(shareCompute(page)).toHaveAttribute('aria-checked', 'false')

    await shareCompute(page).click()
    await expect(headline(page)).toHaveText(`Serving ${MODEL}`)
    await expect(titlebar(page)).toContainText('Sharing')
  })

  test('connecting with no model assigned names no model', async ({ page }) => {
    await gotoStatus(page, 'phase=connecting')

    await expect(titlebar(page)).toContainText('Connecting')
    await expect(headline(page)).toHaveText('Connecting to Nodea')
    await expect(page.getByText(MODEL)).toHaveCount(0)
    await expect(page.getByText(/cached/i)).toHaveCount(0)
    await expect(shareCompute(page)).toHaveCount(0)
  })

  test('downloading names the model and shows the real size and speed', async ({ page }) => {
    await gotoStatus(page, 'phase=downloading')

    await expect(titlebar(page)).toContainText('Getting ready')
    await expect(headline(page)).toHaveText(`Downloading ${MODEL}`)
    await expect(page.getByText('Step 1 of 2 · Download')).toBeVisible()
    // A 4.0 GB download 62% through at 32 MB/s (src/lib/mockTauri.ts).
    await expect(page.getByText('2.5 GB of 4.0 GB · 32 MB/s')).toBeVisible()
    await expect(hop(page, 'This')).toContainText('62%')
  })

  test('loading counts elapsed time and names the backend', async ({ page }) => {
    await gotoStatus(page, 'phase=loading')

    await expect(headline(page)).toHaveText(`Loading ${MODEL}`)
    await expect(page.getByText('Into memory · on Metal. Once per launch.')).toBeVisible()
    await expect(page.getByText('Step 2 of 2 · Load')).toBeVisible()
    await expect(page.getByText(/^(7|8)s$/).first()).toBeVisible()
    // It keeps counting.
    await expect(page.getByText(/^(9|10)s$/).first()).toBeVisible({ timeout: 4000 })
  })

  test('stalled: a model failure needs the user and offers retry', async ({ page }) => {
    await gotoStatus(page, 'phase=stalled')

    await expect(titlebar(page)).toContainText('Needs you')
    await expect(headline(page)).toHaveText('The model stopped')
    await expect(page.getByRole('button', { name: 'Retry now' })).toBeVisible()
    await expect(hop(page, 'This')).toContainText('Model failed')
  })

  test('offline: a connection error is not a download problem (#241)', async ({ page }) => {
    // The model is ready; only the coordinator is out of reach.
    await gotoStatus(page, 'phase=offline')

    await expect(titlebar(page)).toContainText('Offline')
    await expect(headline(page)).toHaveText("Can't reach Nodea")
    await expect(page.getByText(/download/i)).toHaveCount(0)
    await expect(page.getByRole('button', { name: 'Retry now' })).toBeVisible()
    await expect(hop(page, 'Nodea network')).toContainText('Unreachable')
  })

  test('refused: the server refusing the account is explained, with no retry', async ({ page }) => {
    await gotoStatus(page, 'phase=refused')

    await expect(titlebar(page)).toContainText('Blocked')
    await expect(headline(page)).toHaveText('Nodea refused this account')
    await expect(page.getByText('Account is inactive', { exact: true })).toBeVisible()
    await expect(page.getByRole('button', { name: 'Retry now' })).toHaveCount(0)
    await expect(page.getByRole('main').getByRole('button', { name: /Open web console/ })).toBeVisible()
  })

  test('a deactivated account says what to do', async ({ page }) => {
    await gotoStatus(page, 'phase=serving&account=inactive')

    await expect(headline(page)).toHaveText('Your account was deactivated')
    await expect(page.getByText('Ask an admin of your organization to reactivate you.')).toBeVisible()
  })

  test('an organization with no models waits, pointing to the web console', async ({ page }) => {
    await gotoStatus(page, 'phase=connecting&models=none')

    await expect(headline(page)).toHaveText('Nothing to serve yet')
    await expect(page.getByRole('main').getByRole('button', { name: /Open web console/ })).toBeVisible()
  })
})

test.describe('Status vitals come from the node (demo mode, #317)', () => {
  for (const pct of [0, 50, 100]) {
    test(`serving: Nodea's own GPU usage (${pct}%)`, async ({ page }) => {
      await gotoStatus(page, `phase=serving&usage=${pct}`)

      const gpu = vital(page, 'Nodea GPU')
      await expect(gpu).toContainText(`${pct}%`)
      await expect(gpu).toHaveAttribute('title', /GPU Nodea is using.*Other apps don't count/)
    })
  }

  test('a platform without a reading shows a dash, never a number', async ({ page }) => {
    await gotoStatus(page, 'phase=serving&usage=none')

    const gpu = vital(page, 'Nodea GPU')
    await expect(gpu).toContainText('—')
    await expect(gpu).not.toContainText('%')
  })

  test('a CPU-only device shows Nodea CPU usage', async ({ page }) => {
    await gotoStatus(page, 'phase=serving&usage=33&usageSource=cpu')

    await expect(vital(page, 'Nodea CPU')).toContainText('33%')
  })

  test('paused still shows Nodea usage, e.g. a request finishing', async ({ page }) => {
    await gotoStatus(page, 'phase=paused&usage=20')

    await expect(vital(page, 'Nodea GPU')).toContainText('20%')
  })

  test("served tokens are this device's last 24 hours", async ({ page }) => {
    await gotoStatus(page, 'phase=serving')

    const served = vital(page, 'Served · 24h')
    await expect(served).toHaveAttribute('title', /generated for the network in the last 24 hours/)
    await expect(served).toContainText('tokens')
  })

  test("memory for models is the device's budget", async ({ page }) => {
    await gotoStatus(page, 'phase=serving')

    // A 16 GB Mac with a ~10.7 GB Metal working set (get_system_memory).
    const memory = vital(page, 'Memory for models')
    await expect(memory).toContainText('10.7')
    await expect(memory).toContainText('of 16.0 GB')
    await expect(memory).toContainText('Runs on Metal')
  })
})

test.describe('Status connection path (demo mode)', () => {
  test('shows the four hops', async ({ page }) => {
    await gotoStatus(page, 'phase=serving&p2p=on&peers=2&localApi=on')

    await expect(hop(page, 'This')).toContainText('Ready')
    await expect(hop(page, 'Nodea network')).toContainText('Connected')
    await expect(hop(page, 'Direct links')).toContainText('2 peers')
    await expect(hop(page, 'Local API')).toContainText(':47615')
    await expect(hop(page, 'Local API')).toContainText('12 requests · last hour')
    await expect(page.getByRole('main').getByRole('status')).toHaveCount(0)
  })

  test('shows how to allow local network access when macOS blocks it', async ({ page }) => {
    await gotoStatus(page, 'phase=serving&p2p=os_denied')

    await expect(hop(page, 'Direct links')).toContainText('Blocked')
    await expect(page.getByRole('main').getByRole('status')).toContainText('Privacy & Security › Local Network')
    await expect(page.getByText('One thing to check below', { exact: false })).toBeVisible()
  })

  test('says why local requests failed in Direct only (P2P project 2 §10.5)', async ({ page }) => {
    await gotoStatus(page, 'phase=serving&p2p=on&localApi=private')

    await expect(hop(page, 'Local API')).toContainText('3 refused · last hour')
    await expect(page.getByRole('main').getByRole('status')).toContainText('Direct only')
  })

  test('the Local API hop says it is off, and leads to its settings', async ({ page }) => {
    await gotoStatus(page, 'phase=serving')

    await expect(hop(page, 'Local API')).toContainText('Off')
    await hop(page, 'Local API').click()
    await expect(page).toHaveURL(/\/settings\?demo=true.*#local-api$/)
    await expect(page.getByRole('switch', { name: 'Local API' })).toBeVisible()
  })
})

test.describe('Titlebar (demo mode)', () => {
  test('/node and unknown paths redirect to /status, keeping the query', async ({ page }) => {
    await page.goto('/node?demo=true&phase=paused')
    await expect(page).toHaveURL(/\/status\?demo=true&phase=paused$/)
    await expect(headline(page)).toHaveText('Paused')

    await page.goto('/fleet?demo=true&phase=paused')
    await expect(page).toHaveURL(/\/status\?demo=true&phase=paused$/)
  })

  test('the tabs switch pages and keep the demo scenario', async ({ page }) => {
    await gotoStatus(page, 'phase=paused')

    const nav = titlebar(page).getByRole('navigation')
    await expect(nav.getByRole('link')).toHaveText(['Status', 'Activity', 'Settings'])

    await nav.getByRole('link', { name: 'Activity' }).click()
    await expect(page).toHaveURL(/\/activity\?demo=true&phase=paused$/)
    await expect(page.getByText('Event log')).toBeVisible()

    await nav.getByRole('link', { name: 'Settings' }).click()
    await expect(page).toHaveURL(/\/settings\?demo=true&phase=paused$/)
    await expect(page.getByRole('switch', { name: 'Share compute' })).toHaveAttribute('aria-checked', 'false')

    await nav.getByRole('link', { name: 'Status' }).click()
    await expect(page).toHaveURL(/\/status\?demo=true&phase=paused$/)
  })
})
