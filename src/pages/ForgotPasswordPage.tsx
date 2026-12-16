import { useState } from 'react'
import { Link, useLocation } from 'react-router-dom'
import { apiClient } from '@/lib/api'
import { AuthAlert, AuthField, AuthLayout, authLink, authPrimaryButton } from '@/components/AuthLayout'

/* LoginPage links here with the email typed there. */
export function ForgotPasswordPage() {
  const location = useLocation()
  const [email, setEmail] = useState<string>((location.state as { email?: string } | null)?.email ?? '')
  const [sending, setSending] = useState(false)
  const [sent, setSent] = useState(false)
  const [error, setError] = useState('')

  const submit = async (e: React.FormEvent) => {
    e.preventDefault()
    setError('')
    setSending(true)
    try {
      await apiClient.requestPasswordReset(email)
      setSent(true)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not send a reset link')
    } finally {
      setSending(false)
    }
  }

  if (sent) {
    return (
      <AuthLayout title="Check your email"
                  subtitle={<span role="status">
                    {/* The backend answers the same for any address, so neither can we. */}
                    If an account exists for <strong className="text-[var(--n-text-2)]">{email}</strong>, a link to
                    reset its password is on its way. Open it on this computer to come back to the app. It works for
                    one hour.
                  </span>}>
        <p className="text-center text-[13px]"><Link to="/login" className={authLink}>Back to sign in</Link></p>
      </AuthLayout>
    )
  }

  return (
    <AuthLayout title="Reset your password"
                subtitle={error ? <AuthAlert>{error}</AuthAlert> : "Enter your account's email and we'll send you a link to choose a new password."}>
      <form onSubmit={submit} className="flex flex-col gap-3">
        <AuthField id="email" label="Email" type="email" value={email}
                   onChange={(e) => setEmail(e.target.value)}
                   required autoFocus autoComplete="email" placeholder="you@company.com" />
        <button type="submit" disabled={sending || !email} className={`mt-1 ${authPrimaryButton}`}>
          {sending ? 'Sending…' : 'Send reset link'}
        </button>
      </form>
      <p className="mt-4 text-center text-[13px]"><Link to="/login" className={authLink}>Back to sign in</Link></p>
    </AuthLayout>
  )
}
