import { test, expect, type Page } from '@playwright/test'

/**
 * Settings › Local API (P2P project 2 §4.7, US-071), in demo mode:
 * get_local_api, set_local_api_enabled and regenerate_local_token are served
 * by src/lib/mockTauri.ts, which mirrors ai4all_tauri::local_api (its own
 * tests cover the port and the token). Its hop on the Status page's
 * connection path is covered in tests/status.spec.ts.
 */
const section = (page: Page) => page.getByRole('region', { name: 'Local API' })

async function openSnippets(page: Page) {
  await section(page).getByRole('button', { name: /Connect an app/ }).click()
  const dialog = page.getByRole('dialog')
  await expect(dialog.getByRole('heading', { name: 'Connect an app' })).toBeVisible()
  return dialog
}

test.describe('Local API', () => {
  test.beforeEach(async ({ page }) => {
    page.on('pageerror', (err) => console.log('[PAGE ERROR]', err.message))
  })

  test('is off by default and shows nothing to copy', async ({ page }) => {
    await page.goto('/settings?demo=true')
    const toggle = page.getByRole('switch', { name: 'Local API' })
    await expect(toggle).toHaveAttribute('aria-checked', 'false')
    await expect(section(page).getByText('For apps on this computer only.')).toBeVisible()
    await expect(page.getByTestId('local-api-url')).toHaveCount(0)
    await expect(page.getByTestId('local-api-token')).toHaveCount(0)
    await expect(section(page).getByRole('button', { name: /Connect an app/ })).toHaveCount(0)
  })

  test('turning it on shows the URL, the masked token and filled-in snippets', async ({ page }) => {
    await page.goto('/settings?demo=true')
    await page.getByRole('switch', { name: 'Local API' }).click()
    await expect(page.getByRole('switch', { name: 'Local API' })).toHaveAttribute('aria-checked', 'true')
    await expect(page.getByTestId('local-api-url')).toHaveText('http://127.0.0.1:47615/openai/v1')
    const token = page.getByTestId('local-api-token')
    await expect(token).toHaveText('nodea_local_…1f9a')

    let dialog = await openSnippets(page)
    const snippet = page.getByTestId('local-api-snippet')
    await expect(snippet).toContainText('base_url="http://127.0.0.1:47615/openai/v1"')
    // Masked in the snippet too until Show.
    await expect(snippet).toContainText('api_key="nodea_local_…1f9a"')
    await page.keyboard.press('Escape')
    await expect(dialog).toHaveCount(0)

    await section(page).getByRole('button', { name: 'Show token' }).click()
    await expect(token).toHaveText('nodea_local_demo0001token1f9a')
    await expect(section(page).getByRole('button', { name: 'Hide token' })).toBeVisible()

    dialog = await openSnippets(page)
    await expect(snippet).toContainText('api_key="nodea_local_demo0001token1f9a"')
    await expect(dialog.getByRole('tab', { name: 'Python' })).toHaveAttribute('aria-selected', 'true')
    for (const [tab, text] of [
      ['JavaScript', 'baseURL: "http://127.0.0.1:47615/openai/v1"'],
      ['Environment', 'export OPENAI_API_KEY="nodea_local_demo0001token1f9a"'],
      ['curl', 'Authorization: Bearer nodea_local_demo0001token1f9a'],
    ]) {
      await dialog.getByRole('tab', { name: tab }).click()
      await expect(dialog.getByRole('tab', { name: tab })).toHaveAttribute('aria-selected', 'true')
      await expect(snippet).toContainText(text)
    }
  })

  test('Hide masks the token again', async ({ page }) => {
    await page.goto('/settings?demo=true&localApi=on')
    const token = page.getByTestId('local-api-token')
    await section(page).getByRole('button', { name: 'Show token' }).click()
    await expect(token).toHaveText('nodea_local_demo0001token1f9a')
    await section(page).getByRole('button', { name: 'Hide token' }).click()
    await expect(token).toHaveText('nodea_local_…1f9a')
  })

  test('copies the URL, the token and a snippet, the real token unmasked', async ({ page, context }) => {
    await context.grantPermissions(['clipboard-read', 'clipboard-write'])
    await page.goto('/settings?demo=true&localApi=on')
    const clipboard = () => page.evaluate(() => navigator.clipboard.readText())

    await section(page).getByRole('button', { name: 'Copy URL' }).click()
    await expect(section(page).getByRole('button', { name: 'Copied' })).toBeVisible()
    expect(await clipboard()).toBe('http://127.0.0.1:47615/openai/v1')

    await section(page).getByRole('button', { name: 'Copy token' }).click()
    await expect(section(page).getByRole('button', { name: 'Copy URL' })).toBeVisible()
    expect(await clipboard()).toBe('nodea_local_demo0001token1f9a')

    const dialog = await openSnippets(page)
    await dialog.getByRole('button', { name: 'Copy snippet' }).click()
    await expect(dialog.getByRole('button', { name: 'Copied' })).toBeVisible()
    // Copied with the token even while it is masked on screen.
    expect(await clipboard()).toContain('api_key="nodea_local_demo0001token1f9a"')
  })

  test('the snippets name the model by its registry ref, which the API accepts', async ({ page }) => {
    await page.goto('/settings?demo=true&phase=serving&localApi=on')
    await openSnippets(page)
    const snippet = page.getByTestId('local-api-snippet')
    // A model some device serves now, as /v1/available-models reports it;
    // not the loaded file's name, which the API answers with model_not_found.
    await expect(snippet).toContainText('model="bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M"')
    await expect(snippet).not.toContainText('llama-3.2-1b')
  })

  test('with no model in the organization the snippets show a placeholder', async ({ page }) => {
    await page.goto('/settings?demo=true&phase=serving&localApi=on&models=none')
    await openSnippets(page)
    await expect(page.getByTestId('local-api-snippet')).toContainText('model="your-model"')
  })

  test('Regenerate asks first, then replaces the token', async ({ page }) => {
    await page.goto('/settings?demo=true&localApi=on')
    const token = page.getByTestId('local-api-token')
    await expect(token).toHaveText('nodea_local_…1f9a')

    await section(page).getByRole('button', { name: 'Regenerate token' }).click()
    let dialog = page.getByRole('dialog')
    await expect(dialog).toContainText('Apps using the old token will stop working')
    await dialog.getByRole('button', { name: 'Cancel' }).click()
    await expect(dialog).toHaveCount(0)
    await expect(token).toHaveText('nodea_local_…1f9a')

    await section(page).getByRole('button', { name: 'Regenerate token' }).click()
    dialog = page.getByRole('dialog')
    await dialog.getByRole('button', { name: 'Regenerate token' }).click()
    await expect(dialog).toHaveCount(0)
    await expect(token).toHaveText('nodea_local_…2f9a')
  })

  test('turning it off hides the URL and the token', async ({ page }) => {
    await page.goto('/settings?demo=true&localApi=on')
    await expect(page.getByTestId('local-api-url')).toBeVisible()
    await page.getByRole('switch', { name: 'Local API' }).click()
    await expect(page.getByTestId('local-api-url')).toHaveCount(0)
    await expect(page.getByTestId('local-api-token')).toHaveCount(0)
  })
})
