import { useState, useEffect } from 'react'
import { Link, useLocation, useNavigate, useSearchParams } from 'react-router-dom'
import { useAuth } from '@/contexts/AuthContext'
import { apiClient } from '@/lib/api'
import { isTauriApp } from '@/lib/platform'
import { isDemoMode } from '@/lib/demoMode'
import type { PasswordResetLoginState } from './ResetPasswordPage'
import { AuthAlert, AuthField, AuthLayout, GoogleMark, authLink, authPrimaryButton, authSecondaryButton } from '@/components/AuthLayout'

// Only accounts created before signups could log in unconfirmed still get
// this from Supabase; confirming (or resending) the link unblocks them.
function isEmailNotConfirmedError(message: string): boolean {
  return message.toLowerCase().includes('email not confirmed')
}

/* Keeps the existing auth calls (invitation sign-up, unconfirmed-email
 * resend, post-login redirect) — only the presentation changes. */
export function LoginPage() {
  // Set when arriving from a finished password reset.
  const resetState = useLocation().state as PasswordResetLoginState | null
  const [email, setEmail] = useState(resetState?.email ?? '')
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const [unconfirmed, setUnconfirmed] = useState(false)
  const [resending, setResending] = useState(false)
  const [resent, setResent] = useState(false)
  const [invitationDetails, setInvitationDetails] = useState<{
    email: string
    organizationName: string
    role: string
  } | null>(null)
  const [invitationToken, setInvitationToken] = useState<string | null>(null)
  const { login, signupWithInvitation, loginWithGoogle, loginWithSso } = useAuth()
  // SSO needs the app's browser hand-off; the web build has no way to finish it.
  const ssoAvailable = isTauriApp() || (import.meta.env.DEV && isDemoMode())
  const [ssoStep, setSsoStep] = useState(false)
  const navigate = useNavigate()
  const [searchParams] = useSearchParams()
  const redirectTo = searchParams.get('redirect') || '/status'

  const isInvitedSignup = !!(invitationDetails && invitationToken)

  useEffect(() => {
    const checkPendingInvitation = async () => {
      const token = sessionStorage.getItem('pending_invitation_token')
      if (!token) return

      try {
        const response = await apiClient.checkInvitation(token)
        if (response.valid) {
          setInvitationDetails({
            email: response.email || '',
            organizationName: response.organization_name || '',
            role: response.role || 'standard',
          })
          setInvitationToken(token)
          setEmail(response.email || '')
        }
      } catch (err) {
        console.error('Failed to check invitation:', err)
      }
    }

    checkPendingInvitation()
  }, [])

  const submit = async (e: React.FormEvent) => {
    e.preventDefault()
    setError('')
    setUnconfirmed(false)
    setResent(false)
    setLoading(true)

    try {
      if (isInvitedSignup && invitationToken) {
        // Backend creates the account and links the organization in one
        // step, so there's nothing left to "accept" - go straight in.
        await signupWithInvitation(invitationToken, email, password)
        sessionStorage.removeItem('pending_invitation_token')
        sessionStorage.removeItem('just_signed_up')
        navigate('/status')
        return
      }

      await login(email, password)
      navigate(redirectTo)
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Authentication failed'
      if (isEmailNotConfirmedError(message)) {
        setUnconfirmed(true)
      } else {
        setError(message)
      }
    } finally {
      setLoading(false)
    }
  }

  const handleResendConfirmation = async () => {
    setResending(true)
    try {
      await apiClient.resendConfirmation(email)
      setResent(true)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to resend confirmation email')
    } finally {
      setResending(false)
    }
  }

  const handleGoogleLogin = async () => {
    setError('')
    setLoading(true)
    try {
      await loginWithGoogle()
      navigate(redirectTo)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Google login failed')
    } finally {
      setLoading(false)
    }
  }

  const handleSsoLogin = async (e: React.FormEvent) => {
    e.preventDefault()
    setError('')
    setLoading(true)
    try {
      await loginWithSso(email)
      navigate(redirectTo)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'SSO sign-in failed')
    } finally {
      setLoading(false)
    }
  }

  if (ssoStep) {
    return (
      <AuthLayout title="Sign in with SSO"
                  subtitle={error ? <AuthAlert>{error}</AuthAlert> : 'Use your work email. Your company sign-in opens in the browser.'}>
        <form onSubmit={handleSsoLogin} className="flex flex-col gap-3">
          <AuthField id="sso-email" label="Work email" type="email" value={email}
                     onChange={(e) => setEmail(e.target.value)}
                     required autoFocus autoComplete="email" placeholder="you@company.com" />
          <button type="submit" disabled={loading} className={`mt-1 ${authPrimaryButton}`}>
            {loading ? 'Waiting for your browser…' : 'Continue'}
          </button>
        </form>
        <p className="mt-4 text-center text-[13px] text-[var(--n-text-3)]">
          <button type="button" onClick={() => { setSsoStep(false); setError('') }} className={authLink}>
            Back to other sign-in options
          </button>
        </p>
      </AuthLayout>
    )
  }

  const subtitle = error ? <AuthAlert>{error}</AuthAlert>
    : searchParams.get('account') === 'deleted' ? <span role="status" className="text-[var(--n-text-2)]">This account was deleted. This device stopped sharing compute.</span>
    : resetState?.passwordReset ? <span role="status" className="text-[var(--n-text-2)]">Your password was changed. Sign in with your new password.</span>
    : isInvitedSignup ? <>Joining <strong className="text-[var(--n-text-2)]">{invitationDetails?.organizationName}</strong> as {invitationDetails?.role}.</>
    : "This device joins your organization's network."

  return (
    <AuthLayout title={isInvitedSignup ? `Join ${invitationDetails?.organizationName} on Nodea` : 'Sign in to Nodea'}
                subtitle={subtitle}>
      {!isInvitedSignup && (
        <>
          <button type="button" onClick={handleGoogleLogin} disabled={loading} className={authSecondaryButton}>
            <GoogleMark /> Continue with Google
          </button>
          {ssoAvailable && (
            <button type="button" onClick={() => { setSsoStep(true); setError('') }} disabled={loading}
                    className={`mt-2 ${authSecondaryButton}`}>
              Continue with SSO
            </button>
          )}
          <div className="my-3.5 flex items-center gap-2.5 text-[12px] text-[var(--n-text-4)] before:h-px before:flex-1 before:bg-[var(--n-line-strong)] after:h-px after:flex-1 after:bg-[var(--n-line-strong)]">
            or
          </div>
        </>
      )}

      <form onSubmit={submit} className="flex flex-col gap-3">
        {unconfirmed && (
          <div className="rounded-[8px] border border-[var(--n-border)] bg-[var(--n-sidebar)] p-3 text-[13px] leading-[1.5]">
            <p className="font-semibold text-[var(--n-text)]">Please confirm your email</p>
            <p className="mt-0.5 text-[var(--n-text-3)]">Check your inbox for a confirmation link before signing in.</p>
            {resent ? (
              <p className="mt-1 text-[var(--n-text-3)]">Confirmation email resent.</p>
            ) : (
              <button type="button" onClick={handleResendConfirmation} disabled={resending} className={`mt-1 ${authLink}`}>
                {resending ? 'Resending…' : 'Resend confirmation email'}
              </button>
            )}
          </div>
        )}

        <AuthField id="email" label="Email" type="email" value={email}
                   onChange={(e) => !invitationDetails && setEmail(e.target.value)}
                   readOnly={!!invitationDetails} required autoFocus autoComplete="email"
                   placeholder="you@company.com" />
        <AuthField id="password" label="Password" type="password" value={password}
                   onChange={(e) => setPassword(e.target.value)}
                   required autoComplete={isInvitedSignup ? 'new-password' : 'current-password'}
                   aside={!isInvitedSignup && (
                     <Link to="/forgot-password" state={{ email }} className={authLink}>Forgot password?</Link>
                   )} />

        <button type="submit" disabled={loading} className={`mt-1 ${authPrimaryButton}`}>
          {loading ? (isInvitedSignup ? 'Creating account…' : 'Signing in…') : isInvitedSignup ? 'Create account' : 'Sign in'}
        </button>
      </form>

      {!isInvitedSignup && (
        <p className="mt-4 text-center text-[13px] text-[var(--n-text-3)]">
          New to Nodea? <Link to="/signup" className={authLink}>Create an account</Link>
        </p>
      )}
    </AuthLayout>
  )
}
