import { BrowserRouter, MemoryRouter, Routes, Route, Navigate, useLocation } from 'react-router-dom'
import { artifactRoute, IS_ARTIFACT } from './lib/demoScenarios'
import { Toaster } from './components/ui/sonner'
import { AuthProvider } from './contexts/AuthContext'
import { ProtectedRoute, UserOnly } from './components/ProtectedRoute'
import { DeepLinkListener } from './components/DeepLinkListener'
import { AppLayout } from './components/layout/AppLayout'
import { LoginPage } from './pages/LoginPage'
import { ForgotPasswordPage } from './pages/ForgotPasswordPage'
import { ResetPasswordPage } from './pages/ResetPasswordPage'
import { SignupPage } from './pages/SignupPage'
import { ConfirmEmailPage } from './pages/ConfirmEmailPage'
import { AcceptInvitationPage } from './pages/AcceptInvitationPage'
import { OnboardingPage } from './pages/OnboardingPage'
import { OnboardingModelPage } from './pages/OnboardingModelPage'
import { SettingsPage } from './pages/SettingsPage'
import { StatusPage } from './pages/StatusPage'
import { ActivityPage } from './pages/ActivityPage'
import { TrayPage } from './pages/TrayPage'
import { DevLogsPage } from './pages/DevLogsPage'
import { PlaygroundPage } from './pages/PlaygroundPage'

/** Redirect keeping the query string (demo mode reads its scenario from it). */
function KeepQuery({ to }: { to: string }) {
  const { search } = useLocation()
  return <Navigate to={{ pathname: to, search }} replace />
}

/* Removed routes: /rewards, /usage, /devices/:deviceId.
 * Those live in the web console now. Playground and Dev Logs survive as
 * DEV-only debug tools (see Sidebar.tsx) - not part of the shipped app. */

/* The artifact build can't use real paths: it keeps the route in memory and
 * starts on the screen its #hash names. */
function Router({ children }: { children: React.ReactNode }) {
  if (!IS_ARTIFACT) return <BrowserRouter>{children}</BrowserRouter>
  return <MemoryRouter initialEntries={[artifactRoute().tray ? '/tray' : '/status']}>{children}</MemoryRouter>
}

function App() {
  return (
    <AuthProvider>
      <Router>
        <DeepLinkListener />
        <Routes>
          <Route path="/login" element={<UserOnly><LoginPage /></UserOnly>} />
          <Route path="/forgot-password" element={<UserOnly><ForgotPasswordPage /></UserOnly>} />
          <Route path="/reset-password/:token" element={<UserOnly><ResetPasswordPage /></UserOnly>} />
          <Route path="/signup" element={<UserOnly><SignupPage /></UserOnly>} />
          <Route path="/confirm-email/:token" element={<UserOnly><ConfirmEmailPage /></UserOnly>} />
          <Route path="/invitation/:token" element={<UserOnly><AcceptInvitationPage /></UserOnly>} />
          <Route
            path="/onboarding"
            element={
              <UserOnly>
                <ProtectedRoute>
                  <OnboardingPage />
                </ProtectedRoute>
              </UserOnly>
            }
          />
          <Route
            path="/onboarding/model"
            element={
              <UserOnly>
                <ProtectedRoute>
                  <OnboardingModelPage />
                </ProtectedRoute>
              </UserOnly>
            }
          />
          <Route
            path="/"
            element={
              <ProtectedRoute>
                <AppLayout />
              </ProtectedRoute>
            }
          >
            <Route index element={<KeepQuery to="/status" />} />
            <Route path="status" element={<StatusPage />} />
            <Route path="activity" element={<ActivityPage />} />
            <Route path="settings" element={<SettingsPage />} />
            {import.meta.env.DEV && <Route path="playground" element={<PlaygroundPage />} />}
            {import.meta.env.DEV && <Route path="dev-logs" element={<DevLogsPage />} />}
          </Route>

          {/* The menu-bar popover (a tray window in the app) */}
          <Route path="/tray" element={<ProtectedRoute managedScreen={false}><TrayPage /></ProtectedRoute>} />

          {/* Fleet, Models, API keys and Team moved to the web console; /node is now /status. */}
          <Route path="*" element={<KeepQuery to="/status" />} />
        </Routes>
        <Toaster />
      </Router>
    </AuthProvider>
  )
}

export default App
