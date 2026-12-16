import { disable, enable, isEnabled } from '@tauri-apps/plugin-autostart'
import { isDemoMode } from '@/lib/mockTauri'

/* Settings › Open at login, through tauri-plugin-autostart. A login launch
 * starts in the menu bar (src-tauri/src/main.rs, AUTOSTART_ARG). Demo mode
 * keeps the value in memory. */
let demoEnabled = true

export async function isOpenAtLogin(): Promise<boolean> {
  return isDemoMode() ? demoEnabled : isEnabled()
}

export async function setOpenAtLogin(on: boolean): Promise<void> {
  if (isDemoMode()) {
    demoEnabled = on
    return
  }
  await (on ? enable() : disable())
}
