/* The signed-out screens (sign in, forgot and reset password): one column in
 * the middle of the window, with the app mark, a title and a line under it.
 * A status or error message takes that line's place, so the column keeps its
 * height in the 480 px window. */

export const authPrimaryButton =
  'rounded-[8px] bg-[var(--n-accent)] px-3 py-[9px] text-[14px] font-semibold leading-[1.2] text-[var(--n-bg)] transition-colors hover:bg-[var(--n-accent-300)] disabled:opacity-45'

export const authSecondaryButton =
  'flex items-center justify-center gap-2.5 rounded-[8px] border border-[var(--n-border)] bg-[var(--n-sidebar)] px-3 py-[9px] text-[14px] font-semibold leading-[1.2] text-[var(--n-text)] transition-colors hover:bg-[var(--n-tint-hover)] disabled:opacity-45'

export const authInput =
  'w-full rounded-[8px] border border-[var(--n-border)] bg-[var(--n-sidebar)] px-3 py-[9px] text-[14px] leading-[1.2] text-[var(--n-text)] outline-none placeholder:text-[var(--n-text-4)] focus:border-[var(--n-accent-600)] focus:shadow-[0_0_0_3px_rgba(145,132,217,.22)] read-only:opacity-70'

export const authLink = 'font-medium text-[var(--n-accent-400)] hover:text-[var(--n-accent-300)]'

export function AuthLayout({ title, subtitle, children }: {
  title: string
  /** The line under the title: a status or error message replaces it. */
  subtitle: React.ReactNode
  children: React.ReactNode
}) {
  return (
    <div className="flex min-h-screen flex-col items-center justify-center overflow-y-auto bg-[var(--n-bg)] px-6 py-8">
      <div className="n-drag absolute left-0 right-0 top-0 h-[46px]" data-tauri-drag-region />
      <div className="flex w-full max-w-[320px] flex-col">
        <span className="flex h-[34px] w-[34px] items-center justify-center self-center rounded-[10px] bg-[var(--n-accent)] text-[16px] font-semibold leading-none text-[var(--n-bg)]">
          N
        </span>
        <h2 className="mb-1 mt-4 text-center text-[22px] font-semibold leading-[1.25] tracking-[-0.02em] text-[var(--n-text)]">
          {title}
        </h2>
        <div className="mb-5 text-center text-[13.5px] leading-[1.5] text-[var(--n-text-3)]">{subtitle}</div>
        {children}
      </div>
    </div>
  )
}

/** A label above its input; `aside` sits at the label's right (Forgot password?). */
export function AuthField({ id, label, aside, ...input }: {
  id: string
  label: string
  aside?: React.ReactNode
} & React.InputHTMLAttributes<HTMLInputElement>) {
  return (
    <div>
      <div className="mb-1.5 flex items-baseline justify-between text-[12.5px] font-medium text-[var(--n-text-2)]">
        <label htmlFor={id}>{label}</label>
        {aside}
      </div>
      <input id={id} className={authInput} {...input} />
    </div>
  )
}

/** An error in place of the subtitle. */
export function AuthAlert({ children }: { children: React.ReactNode }) {
  return <span role="alert" className="text-[var(--n-bad)]">{children}</span>
}

export function GoogleMark() {
  return (
    <svg width="16" height="16" viewBox="0 0 48 48" aria-hidden="true">
      <path fill="#FFC107" d="M43.6 20.5H42V20H24v8h11.3C33.7 32.7 29.2 36 24 36c-6.6 0-12-5.4-12-12s5.4-12 12-12c3.1 0 5.8 1.2 7.9 3.1l5.7-5.7C34 6.1 29.3 4 24 4 12.9 4 4 12.9 4 24s8.9 20 20 20 20-8.9 20-20c0-1.2-.1-2.3-.4-3.5z" />
      <path fill="#FF3D00" d="M6.3 14.7l6.6 4.8C14.7 15.1 19 12 24 12c3.1 0 5.8 1.2 7.9 3.1l5.7-5.7C34 6.1 29.3 4 24 4 16.3 4 9.7 8.3 6.3 14.7z" />
      <path fill="#4CAF50" d="M24 44c5.2 0 9.9-2 13.4-5.2l-6.2-5.2C29.2 35.1 26.7 36 24 36c-5.2 0-9.6-3.3-11.3-7.9l-6.5 5C9.5 39.6 16.2 44 24 44z" />
      <path fill="#1976D2" d="M43.6 20.5H42V20H24v8h11.3c-.8 2.2-2.2 4.2-4.1 5.6l6.2 5.2C37 39.2 44 34 44 24c0-1.2-.1-2.3-.4-3.5z" />
    </svg>
  )
}
