import { useEffect, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { apiClient } from '@/lib/api'
import { useAuth } from '@/contexts/AuthContext'
import { validatePassword } from '@/lib/validation'
import { AuthAlert, AuthField, AuthLayout, authLink, authPrimaryButton } from '@/components/AuthLayout'

type LinkState = 'checking' | 'valid' | 'invalid'

// Read by LoginPage to say the password changed and prefill the email.
export interface PasswordResetLoginState {
  passwordReset: true
  email: string
}

/* Opened from the emailed nodea:///reset-password/<token> link (see
 * DeepLinkListener). */
export function ResetPasswordPage() {
  const { token } = useParams<{ token: string }>()
  const navigate = useNavigate()
  const { isAuthenticated, logout } = useAuth()

  const [linkState, setLinkState] = useState<LinkState>('checking')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [confirm, setConfirm] = useState('')
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')

  // Checking does not use the link up, so a second call (StrictMode) is harmless.
  useEffect(() => {
    if (!token) {
      setLinkState('invalid')
      return
    }

    let cancelled = false
    apiClient
      .checkPasswordReset(token)
      .then(({ email }) => {
        if (cancelled) return
        setEmail(email)
        setLinkState('valid')
      })
      .catch(() => {
        if (!cancelled) setLinkState('invalid')
      })
    return () => {
      cancelled = true
    }
  }, [token])

  const submit = async (e: React.FormEvent) => {
    e.preventDefault()
    setError('')

    const passwordError = validatePassword(password)
    if (passwordError) {
      setError(passwordError)
      return
    }
    if (password !== confirm) {
      setError('Passwords do not match')
      return
    }

    setSaving(true)
    try {
      const result = await apiClient.resetPassword(token!, password)
      // The reset signed the account out everywhere, this app included.
      if (isAuthenticated) await logout().catch(() => {})
      const state: PasswordResetLoginState = { passwordReset: true, email: result.email }
      navigate('/login', { replace: true, state })
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not reset your password')
      setSaving(false)
    }
  }

  const title = linkState === 'invalid' ? 'Link expired or invalid' : 'Choose a new password'

  if (linkState !== 'valid') {
    return (
      <AuthLayout title={title}
                  subtitle={linkState === 'checking' ? 'Checking your link…' : 'This reset link has expired, was already used, or a newer one was sent.'}>
        {linkState === 'invalid' && (
          <p className="text-center text-[13px]"><Link to="/forgot-password" className={authLink}>Send a new link</Link></p>
        )}
      </AuthLayout>
    )
  }

  return (
    <AuthLayout title={title}
                subtitle={error ? <AuthAlert>{error}</AuthAlert> : <>
                  For <strong className="text-[var(--n-text-2)]">{email}</strong>. You'll be signed out everywhere
                  and can sign in with it straight away.
                </>}>
      <form onSubmit={submit} className="flex flex-col gap-3">
        <AuthField id="new-password" label="New password" type="password" value={password}
                   onChange={(e) => setPassword(e.target.value)}
                   required autoFocus autoComplete="new-password" />
        <div>
          <AuthField id="confirm-password" label="Confirm new password" type="password" value={confirm}
                     onChange={(e) => setConfirm(e.target.value)}
                     required autoComplete="new-password" />
          <p className="mt-1.5 text-[12px] leading-[1.4] text-[var(--n-text-4)]">At least 8 characters, with a letter and a digit.</p>
        </div>
        <button type="submit" disabled={saving} className={`mt-1 ${authPrimaryButton}`}>
          {saving ? 'Saving…' : 'Set new password'}
        </button>
      </form>
    </AuthLayout>
  )
}
