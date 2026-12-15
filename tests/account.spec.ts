import { test, expect, type Page } from '@playwright/test'

/**
 * The titlebar's account menu and the app's reactions to membership changes
 * (#212, #241), driven through demo mode: `?demo=true&account=<state>` pins
 * the account (see src/lib/mockApi.ts), with no backend or login. Leaving the
 * organization and deleting the account happen in the web console now; the
 * Settings › Account group is covered in tests/settings.spec.ts.
 */

/* Records the URLs the page asks the browser to open (openInBrowser). */
async function captureOpenedUrls(page: Page) {
  await page.addInitScript(() => {
    ;(window as unknown as { __openedUrls: string[] }).__openedUrls = []
    window.open = ((url?: string | URL) => {
      ;(window as unknown as { __openedUrls: string[] }).__openedUrls.push(String(url))
      return null
    }) as typeof window.open
  })
  return () => page.evaluate(() => (window as unknown as { __openedUrls: string[] }).__openedUrls)
}

const accountButton = (page: Page) => page.getByRole('button', { name: 'Account' })

test.describe('Account menu (demo mode)', () => {
  test('shows who is signed in and lists the web console, docs, updates and sign out', async ({ page }) => {
    await page.goto('/status?demo=true&phase=serving')

    await expect(accountButton(page)).toHaveAttribute('aria-expanded', 'false')
    await accountButton(page).click()
    await expect(accountButton(page)).toHaveAttribute('aria-expanded', 'true')

    await expect(page.getByText('demo@getnodea.com')).toBeVisible()
    for (const item of ['Open web console', 'Docs', 'Check for updates', 'Sign out']) {
      await expect(page.getByRole('button', { name: item })).toBeVisible()
    }
  })

  test('closes on a click outside', async ({ page }) => {
    await page.goto('/status?demo=true&phase=serving')
    await accountButton(page).click()
    await expect(page.getByRole('button', { name: 'Docs' })).toBeVisible()

    await page.getByRole('main').click({ position: { x: 5, y: 5 } })
    await expect(page.getByRole('button', { name: 'Docs' })).toHaveCount(0)
  })

  for (const [item, url] of [
    ['Open web console', 'https://app.getnodea.com/console/'],
    ['Docs', 'https://getnodea.com/docs/'],
  ]) {
    test(`${item} opens the browser, not the app`, async ({ page }) => {
      const opened = await captureOpenedUrls(page)
      await page.goto('/status?demo=true&phase=serving')

      await accountButton(page).click()
      await page.getByRole('button', { name: item }).click()

      await expect(page).toHaveURL(/\/status/)
      expect(await opened()).toEqual([url])
      await expect(page.getByRole('button', { name: item })).toHaveCount(0)
    })
  }

  test('Sign out ends the session', async ({ page }) => {
    await page.goto('/status?demo=true&phase=serving')

    await accountButton(page).click()
    await page.getByRole('button', { name: 'Sign out' }).click()
    await expect(page).toHaveURL(/\/login/)
  })
})

test.describe('Membership changes made elsewhere (demo mode)', () => {
  test('leaving in the web console sends the app to onboarding', async ({ page }) => {
    await page.goto('/status?demo=true&phase=serving&account=orgless')

    await expect(page).toHaveURL(/\/onboarding/)
    await expect(page.getByText("You're no longer in Demo Organization")).toBeVisible()
  })

  test('a deleted account is signed out with a notice', async ({ page }) => {
    await page.goto('/status?demo=true&phase=serving&account=deleted')

    await expect(page).toHaveURL(/\/login\?account=deleted/)
    await expect(page.getByText('This account was deleted.')).toBeVisible()
  })

  test('joining an organization elsewhere takes onboarding back to the status page', async ({ page }) => {
    // Demo mode has an organization, which is the state the membership check
    // reaches after an invitation is accepted in the browser.
    await page.goto('/onboarding?demo=true')

    await expect(page).toHaveURL(/\/status/)
  })
})
