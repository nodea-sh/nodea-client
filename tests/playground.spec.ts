import { test, expect } from '@playwright/test'

/**
 * Playground model picker, in demo mode. The mock models stream resends the
 * available models every second, as /v1/available-models-stream does.
 */
test.describe('Playground (demo mode)', () => {
  test('keeps the chosen model when the models list is resent', async ({ page }) => {
    await page.goto('/playground?demo=true&phase=serving')
    await page.waitForLoadState('domcontentloaded')

    const picker = page.getByRole('combobox')
    await expect(picker).toHaveText('llama-3-8b')

    await picker.click()
    await page.getByRole('option', { name: 'mistral-7b' }).click()
    await expect(picker).toHaveText('mistral-7b')

    // Let the stream resend the list a couple of times.
    await page.waitForTimeout(2500)
    await expect(picker).toHaveText('mistral-7b')
  })
})
