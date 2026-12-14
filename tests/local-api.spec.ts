import { test, expect } from '@playwright/test'

/**
 * Settings › Local API and the Node page's status line (P2P project 2 §4.7,
 * US-071), in demo mode: get_local_api, set_local_api_enabled and
 * regenerate_local_token are served by src/lib/mockTauri.ts, which mirrors
 * ai4all_tauri::local_api (its own tests cover the port and the token).
 */
test.describe('Local API', () => {
  test.beforeEach(async ({ page }) => {
    page.on('pageerror', (err) => console.log('[PAGE ERROR]', err.message))
  })

  test('is off by default and shows nothing to copy', async ({ page }) => {
    await page.goto('/settings?demo=true')
    const toggle = page.getByRole('switch', { name: 'Local API' })
    await expect(toggle).toHaveAttribute('aria-checked', 'false')
    await expect(
      page.getByText('Only apps you run on this computer can use this. For other computers, use a gateway.'),
    ).toBeVisible()
    await expect(page.getByTestId('local-api-url')).toHaveCount(0)
    await expect(page.getByTestId('local-api-token')).toHaveCount(0)
  })

  test('turning it on shows the URL, the masked token and filled-in snippets', async ({ page }) => {
    await page.goto('/settings?demo=true')
    await page.getByRole('switch', { name: 'Local API' }).click()
    await expect(page.getByRole('switch', { name: 'Local API' })).toHaveAttribute('aria-checked', 'true')
    await expect(page.getByTestId('local-api-url')).toHaveText('http://127.0.0.1:47615/v1')
    const token = page.getByTestId('local-api-token')
    await expect(token).toHaveText('nodea_local_…1f9a')

    const snippet = page.getByTestId('local-api-snippet')
    await expect(snippet).toContainText('base_url="http://127.0.0.1:47615/v1"')
    // Masked in the snippet too until Show.
    await expect(snippet).toContainText('api_key="nodea_local_…1f9a"')

    await page.getByRole('button', { name: 'Show' }).click()
    await expect(token).toHaveText('nodea_local_demo0001token1f9a')
    await expect(snippet).toContainText('api_key="nodea_local_demo0001token1f9a"')

    for (const [tab, text] of [
      ['JavaScript', 'baseURL: "http://127.0.0.1:47615/v1"'],
      ['Environment', 'export OPENAI_API_KEY="nodea_local_demo0001token1f9a"'],
      ['curl', 'Authorization: Bearer nodea_local_demo0001token1f9a'],
    ]) {
      await page.getByRole('tab', { name: tab }).click()
      await expect(snippet).toContainText(text)
    }
  })

  test('the snippets name the model by its registry ref, which the API accepts', async ({ page }) => {
    await page.goto('/settings?demo=true&phase=serving&localApi=on')
    const snippet = page.getByTestId('local-api-snippet')
    // A model some device serves now, as /v1/available-models reports it;
    // not the loaded file's name, which the API answers with model_not_found.
    await expect(snippet).toContainText('model="bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M"')
    await expect(snippet).not.toContainText('llama-3.2-1b')
  })

  test('with no model in the organization the snippets show a placeholder', async ({ page }) => {
    await page.goto('/settings?demo=true&phase=serving&localApi=on&models=none')
    await expect(page.getByTestId('local-api-snippet')).toContainText('model="your-model"')
  })

  test('Regenerate asks first, then replaces the token', async ({ page }) => {
    await page.goto('/settings?demo=true&localApi=on')
    const token = page.getByTestId('local-api-token')
    await expect(token).toHaveText('nodea_local_…1f9a')

    await page.getByRole('button', { name: 'Regenerate' }).click()
    await expect(page.getByText('Apps using the old token will stop working')).toBeVisible()
    await page.getByRole('button', { name: 'Cancel' }).click()
    await expect(token).toHaveText('nodea_local_…1f9a')

    await page.getByRole('button', { name: 'Regenerate' }).click()
    await page.getByRole('button', { name: 'Regenerate token' }).click()
    await expect(token).toHaveText('nodea_local_…2f9a')
  })

  test('turning it off hides the URL and the token', async ({ page }) => {
    await page.goto('/settings?demo=true&localApi=on')
    await expect(page.getByTestId('local-api-url')).toBeVisible()
    await page.getByRole('switch', { name: 'Local API' }).click()
    await expect(page.getByTestId('local-api-url')).toHaveCount(0)
    await expect(page.getByTestId('local-api-token')).toHaveCount(0)
  })

  test('the Node page shows the port and the requests of the last hour when it is on', async ({ page }) => {
    await page.goto('/node?demo=true&phase=serving&localApi=on')
    await expect(page.getByTestId('local-api-status')).toHaveText(
      'Local API on port 47615 · 12 requests in the last hour',
    )
  })

  test('the Node page says why requests failed in Direct only (P2P project 2 §10.5)', async ({ page }) => {
    await page.goto('/node?demo=true&phase=serving&localApi=private')
    const notice = page.getByTestId('private-route-unavailable')
    await expect(notice).toContainText('3 requests from apps on this computer failed in the last hour')
    await expect(notice).toContainText('Your organization uses Direct only')
  })

  test('the Node page shows no failure notice outside Direct only', async ({ page }) => {
    await page.goto('/node?demo=true&phase=serving&localApi=on')
    await expect(page.getByTestId('local-api-status')).toBeVisible()
    await expect(page.getByTestId('private-route-unavailable')).toHaveCount(0)
  })

  test('the Node page says nothing about it when it is off', async ({ page }) => {
    await page.goto('/node?demo=true&phase=serving')
    await expect(page.getByRole('heading', { level: 1 })).toBeVisible()
    await expect(page.getByTestId('local-api-status')).toHaveCount(0)
  })
})
