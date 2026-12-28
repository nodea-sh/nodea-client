// API client for backend REST API
import { mockApiClient, mockDeviceApiClient } from './mockApi'
import { isDemoMode } from './demoMode'
import { invoke } from '@tauri-apps/api/core'
import { deviceAccessToken } from './managed'

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8080/site'

// The OpenAI-compatible API, a sibling of /site (same as the web console).
export const OPENAI_API_BASE_URL = `${API_BASE_URL.replace(/\/site\/?$/, '')}/openai/v1`

// The device API a managed device reads with its device access token, also a
// sibling of /site.
export const DEVICE_API_BASE_URL = `${API_BASE_URL.replace(/\/site\/?$/, '')}/device/v1`

// GET /v1/api-keys masks `value` (abc...wxyz); POST returns it in full, once.
interface ApiKeyResponse {
  id: number
  name: string
  value: string
  created_by: string | null
  // The creator left the organization, so the key no longer authenticates.
  created_by_former_member: boolean
  disabled: boolean
  created_at: string
}

// A model the organization has added (GET /v1/models).
interface OrgModel {
  ref: string
  required_memory_mb: number
  enabled: boolean
  device_count: number
  tokens_total: number
  pending_device_count: number
  /** Model pools (spec §15.2); null or absent while the feature is off. Only the
   * fields the desktop reads are typed. */
  pooling?: {
    state: string
    min_devices?: number | null
    max_pool_size?: number
    missing_memory_mb?: number | null
    pools: PoolView[]
  } | null
}

// One device's part of a pool; `layers` is inclusive.
interface PoolMemberView {
  device_id: string
  owner_id: string
  name: string | null
  position: number
  role: string
  layers: { first: number; last: number }
  /** assigned | downloading | loading | ready | failed | draining */
  status: string
}

interface PoolView {
  id: string
  /** forming | ready | degraded | draining | dissolved */
  status: string
  tokens_per_second: number | null
  members: PoolMemberView[]
  /** Direct links between members (P2P project 1, US-069); absent from a
   * backend without them. */
  link_mode?: 'direct' | 'relay'
  link_pinned?: boolean
  hops?: PoolHop[]
}

// One hop of stage traffic, member `from_position` to `to_position`.
interface PoolHop {
  from_position: number
  to_position: number
  /** up | down | unknown | none (the pool uses no direct links) */
  link: string
  /** ethernet | wifi | thunderbolt | other, when up */
  medium: string | null
  rtt_us: number | null
  /** Why it is not direct, when it is not */
  reason: string | null
}

// A model the organization can add (GET /v1/model-catalog).
interface CatalogModel {
  ref: string
  hf_repo: string
  gguf_filename: string
  publisher: string
  downloads: number
  likes: number
  pipeline_tag: string | null
  last_modified: string | null
  in_organization: boolean
  quantization: string
}

interface ModelCatalog {
  items: CatalogModel[]
  fetched_at: string | null
  // Served from cache because Hugging Face could not be reached.
  stale: boolean
}

// The signed-in user's setup steps (GET /v1/onboarding/status).
interface OnboardingStatus {
  app_installed: boolean
  api_key_created: boolean
  first_request_made: boolean
  // Only admins create keys; standard members skip that step.
  api_key_step_applicable: boolean
  dismissed: boolean
  completed: boolean
}

interface DeviceResponse {
  id: string
  user_id: string
  name: string
  type: string
  model: string
  connected: boolean
  /** The pool this device is a member of (/v1/fleet/stream); null or absent otherwise. */
  pool?: FleetPool | null
}

// A fleet row's pool membership; `part` is 1-based, `layers` inclusive.
interface FleetPool {
  id: string
  model_ref: string
  part: number
  of: number
  layers: { first: number; last: number }
  status: string
}

interface DeviceDetailResponse extends DeviceResponse {
  tokens_last_day: number
  tokens_last_week: number
}

interface TokenStatsResponse {
  // ISO timestamp of the bucket start.
  date: string
  value: number
}

// Window of a token time series: 1h in 2-minute buckets, 1d hourly, 1w in
// 6-hour buckets (the backend's TOKENS_TS_RANGES).
type TokenStatsRange = '1h' | '1d' | '1w'

interface CompletionRequest {
  text: string
  model: string
}

interface CompletionResponse {
  id: string
}

interface Organization {
  id: number
  uuid?: string
  name: string
  slug: string
  member_count?: number
  created_at: string
  // The caller's role, read fresh with the organization (GET /v1/organization).
  current_user_role?: 'admin' | 'standard'
  plan?: { key: string; name: string; max_devices: number }
  connected_device_count?: number
  // False until the caller confirms the email of a password signup. Inviting
  // people and changing members wait for it (403 email_not_confirmed).
  email_confirmed?: boolean
}

interface OrganizationMember {
  id: string
  uuid: string
  email: string
  name: string | null
  // What GET /v1/users actually sends for the person's name.
  full_name?: string | null
  role: 'admin' | 'standard'
  is_active: boolean
  created_at: string
  connected: boolean
  models: string[]
}

interface UserInvitation {
  id: number
  uuid: string
  organization_id: number
  email: string
  role: 'admin' | 'standard'
  token: string
  status: 'pending' | 'accepted' | 'revoked'
  expires_at: string
  created_at: string
  created_by: string
  accepted_at: string | null
  accepted_by: string | null
}

interface InvitationCheckResponse {
  valid: boolean
  organization_name?: string
  role?: 'admin' | 'standard'
  email?: string
  error?: string
}

interface SignupResponse {
  message: string
  email: string
}

interface ConfirmEmailResponse {
  message: string
}

// The signed-in user's own account (GET /v1/me).
interface Me {
  uuid: string
  email: string | null
  full_name: string | null
  role: 'admin' | 'standard'
  is_active: boolean
  organization: { uuid: string; name: string; member_count: number } | null
  can_leave: boolean
  leave_blocked_reason: 'last_admin' | null
  leave_deletes_organization: boolean
  leave_disables_api_keys: number
}

class ApiError extends Error {
  status: number
  // Machine-readable reason the backend attaches when the client must act
  // on it, e.g. "last_admin" or "account_deleted".
  code: string | null

  constructor(message: string, status: number, code: string | null = null) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.code = code
  }
}

class ApiClient {
  private token: string | null = null
  private accountDeletedHandler: (() => void) | null = null
  private tokenRefresher: (() => Promise<string | null>) | null = null
  private refreshing: Promise<string | null> | null = null
  private tokenListeners = new Set<() => void>()

  setToken(token: string) {
    if (token === this.token) return
    this.token = token
    this.tokenListeners.forEach((listener) => listener())
  }

  getToken(): string | null {
    return this.token
  }

  // Streams put the token in their URL, so they reopen when it changes.
  onTokenChange = (listener: () => void): (() => void) => {
    this.tokenListeners.add(listener)
    return () => this.tokenListeners.delete(listener)
  }

  // How to get a new access token when the backend refuses the current one
  // (it expires after an hour). Resolves to null when that is not possible.
  setTokenRefresher(refresher: (() => Promise<string | null>) | null) {
    this.tokenRefresher = refresher
  }

  // Requests refused together share one refresh.
  private refreshToken(): Promise<string | null> {
    if (!this.tokenRefresher) return Promise.resolve(null)
    if (!this.refreshing) {
      this.refreshing = this.tokenRefresher()
        .then((token) => {
          if (token) this.setToken(token)
          return token
        })
        .catch((e) => {
          console.error('[Api] Token refresh failed:', e)
          return null
        })
        .finally(() => {
          this.refreshing = null
        })
    }
    return this.refreshing
  }

  // Called when any request is refused because the account was deleted - a
  // token issued before the deletion stays valid until it expires, so the
  // session is ended here rather than on the next sign-in.
  setAccountDeletedHandler(handler: (() => void) | null) {
    this.accountDeletedHandler = handler
  }

  private async fetch<T>(
    endpoint: string,
    options: RequestInit = {},
    retried = false
  ): Promise<T> {
    const startTime = performance.now()
    const method = options.method || 'GET'
    const requestBody = options.body as string | undefined

    const headers: Record<string, string> = {
      'Content-Type': 'application/json',
    }

    const sentToken = this.token
    if (sentToken) {
      headers['Authorization'] = `Bearer ${sentToken}`
    }

    // Merge with options headers if provided
    if (options.headers) {
      Object.assign(headers, options.headers)
    }

    let responseBody: string | undefined
    let statusCode: number
    let error: Error | undefined
    let tokenRefused = false

    try {
      const response = await fetch(`${API_BASE_URL}${endpoint}`, {
        ...options,
        headers,
      })

      statusCode = response.status

      if (!response.ok) {
        responseBody = await response.text().catch(() => undefined)
        let data: { error?: string; message?: string; code?: string } | undefined
        try {
          data = responseBody ? JSON.parse(responseBody) : undefined
        } catch {
          data = undefined
        }
        const code = typeof data?.code === 'string' ? data.code : null
        error = new ApiError(
          data?.error || data?.message || `API Error: ${response.statusText}`,
          response.status,
          code
        )
        if (response.status === 401 && code === 'account_deleted') this.accountDeletedHandler?.()
        else if (response.status === 401 && sentToken && !retried) tokenRefused = true
      } else {
        const responseText = await response.text()
        responseBody = responseText

        const endTime = performance.now()
        const duration = Math.round(endTime - startTime)

        // Log the successful API call (only in dev mode)
        if (import.meta.env.DEV) {
          this.logApiCall(method, endpoint, statusCode, requestBody, responseBody, duration)
        }

        // DELETE /v1/models/{ref} answers 204 with no body.
        return (responseText ? JSON.parse(responseText) : undefined) as T
      }
    } catch (e) {
      statusCode = 0
      error = e as Error
      responseBody = error.message
    }

    const endTime = performance.now()
    const duration = Math.round(endTime - startTime)

    // Log the failed API call (only in dev mode)
    if (import.meta.env.DEV) {
      this.logApiCall(method, endpoint, statusCode, requestBody, responseBody, duration)
    }

    // An expired token: retry once with a new one. A request sent before
    // another one's refresh finished just retries with the new token.
    if (tokenRefused) {
      const token = this.token !== sentToken ? this.token : await this.refreshToken()
      if (token) return this.fetch<T>(endpoint, options, true)
    }

    throw error!
  }

  private logApiCall(
    method: string,
    url: string,
    statusCode: number,
    requestBody: string | undefined,
    responseBody: string | undefined,
    durationMs: number
  ): void {
    // Fire and forget - don't await or block the API call
    invoke('log_rest_api_call', {
      method,
      url,
      statusCode,
      requestBody,
      responseBody,
      durationMs,
    }).catch(err => {
      console.error('Failed to log API call:', err)
    })
  }

  // API Keys
  async getApiKeys(): Promise<ApiKeyResponse[]> {
    return this.fetch<ApiKeyResponse[]>('/v1/api-keys')
  }

  async createApiKey(name: string): Promise<ApiKeyResponse> {
    return this.fetch<ApiKeyResponse>('/v1/api-keys', {
      method: 'POST',
      body: JSON.stringify({ name }),
    })
  }

  async deleteApiKey(id: number): Promise<void> {
    return this.fetch<void>(`/v1/api-keys/${id}`, {
      method: 'DELETE',
    })
  }

  // Models
  async getOrgModels(): Promise<OrgModel[]> {
    return this.fetch<OrgModel[]>('/v1/models')
  }

  async getModelCatalog(): Promise<ModelCatalog> {
    return this.fetch<ModelCatalog>('/v1/model-catalog')
  }

  async addModel(ref: string): Promise<OrgModel> {
    return this.fetch<OrgModel>('/v1/models', {
      method: 'POST',
      body: JSON.stringify({ ref }),
    })
  }

  async setModelEnabled(ref: string, enabled: boolean): Promise<OrgModel> {
    return this.fetch<OrgModel>(`/v1/models/${encodeURIComponent(ref)}`, {
      method: 'PATCH',
      body: JSON.stringify({ enabled }),
    })
  }

  async removeModel(ref: string): Promise<void> {
    return this.fetch<void>(`/v1/models/${encodeURIComponent(ref)}`, {
      method: 'DELETE',
    })
  }

  // Models some device is serving right now - the ones a request can use.
  async getAvailableModels(): Promise<string[]> {
    return this.fetch<string[]>('/v1/available-models')
  }

  // Setup checklist
  async getOnboardingStatus(): Promise<OnboardingStatus> {
    return this.fetch<OnboardingStatus>('/v1/onboarding/status')
  }

  async updateOnboarding(data: { dismissed?: boolean; request_confirmed?: boolean }): Promise<OnboardingStatus> {
    return this.fetch<OnboardingStatus>('/v1/onboarding', {
      method: 'PATCH',
      body: JSON.stringify(data),
    })
  }

  // Devices
  async getUserDevices(): Promise<DeviceResponse[]> {
    return this.fetch<DeviceResponse[]>('/v1/user-devices')
  }

  async getDevice(deviceId: string): Promise<DeviceDetailResponse> {
    return this.fetch<DeviceDetailResponse>(`/v1/devices/${deviceId}`)
  }

  // Only the user who enrolled the device can rename it; anything else 404s.
  async updateDevice(deviceId: string, data: { name: string }): Promise<DeviceDetailResponse> {
    return this.fetch<DeviceDetailResponse>(`/v1/devices/${deviceId}`, {
      method: 'PATCH',
      body: JSON.stringify(data),
    })
  }

  // Token Stats
  async getConsumedTokens(range: TokenStatsRange = '1h'): Promise<TokenStatsResponse[]> {
    return this.fetch<TokenStatsResponse[]>(`/v1/token-stats?range=${range}`)
  }

  /** Tokens the user's devices served; `deviceId` narrows it to one of them. */
  async getGeneratedTokens(range: TokenStatsRange = '1h', deviceId?: string): Promise<TokenStatsResponse[]> {
    const device = deviceId ? `&device_id=${encodeURIComponent(deviceId)}` : ''
    return this.fetch<TokenStatsResponse[]>(`/v1/generated-tokens-ts?range=${range}${device}`)
  }

  // Completions
  async createCompletion(data: CompletionRequest): Promise<CompletionResponse> {
    return this.fetch<CompletionResponse>('/v1/completions/streams', {
      method: 'POST',
      body: JSON.stringify(data),
    })
  }

  // SSE streams
  createEventSource(endpoint: string): EventSource {
    const url = `${API_BASE_URL}${endpoint}`

    // Append token as query parameter if available (EventSource doesn't support custom headers)
    if (this.token) {
      const separator = endpoint.includes('?') ? '&' : '?'
      const authenticatedUrl = `${url}${separator}token=${encodeURIComponent(this.token)}`
      return new EventSource(authenticatedUrl)
    }

    return new EventSource(url)
  }

  createStreamEventSource(requestId: string): EventSource {
    return this.createEventSource(`/v1/completions/streams?request_id=${requestId}`)
  }

  // The caller's own devices. The organization-wide roster is the fleet
  // stream below - the two are different resources.
  createDevicesStream(): EventSource {
    return this.createEventSource('/v1/user-devices-stream')
  }

  createFleetStream(): EventSource {
    return this.createEventSource('/v1/fleet/stream')
  }

  createModelsStream(): EventSource {
    return this.createEventSource('/v1/available-models-stream')
  }

  createEventsStream(): EventSource {
    return this.createEventSource('/v1/events')
  }

  // The caller's own account
  async getMe(): Promise<Me> {
    return this.fetch<Me>('/v1/me')
  }

  // `confirm` is the organization's name, typed by the user.
  async leaveOrganization(confirm: string): Promise<{ organization_deleted: boolean }> {
    return this.fetch<{ organization_deleted: boolean }>('/v1/me/leave-organization', {
      method: 'POST',
      body: JSON.stringify({ confirm }),
    })
  }

  // `confirm` is the account's email, typed by the user.
  async deleteAccount(confirm: string): Promise<{ organization_deleted: boolean; auth_user_deleted: boolean }> {
    return this.fetch<{ organization_deleted: boolean; auth_user_deleted: boolean }>('/v1/me/delete', {
      method: 'POST',
      body: JSON.stringify({ confirm }),
    })
  }

  // Organizations
  async getOrganization(): Promise<Organization> {
    return this.fetch<Organization>('/v1/organization')
  }

  async updateOrganization(data: { name?: string }): Promise<Organization> {
    return this.fetch<Organization>('/v1/organization', {
      method: 'PUT',
      body: JSON.stringify(data),
    })
  }

  // Onboarding
  // The backend names the organization after the user.
  async createOrganizationOnboarding(): Promise<{ organization: Organization }> {
    return this.fetch<{ organization: Organization }>('/v1/onboarding/organization', {
      method: 'POST',
      body: JSON.stringify({}),
    })
  }

  // Organization Members
  async getOrganizationMembers(): Promise<{ users: OrganizationMember[], total_count: number }> {
    return this.fetch<{ users: OrganizationMember[], total_count: number }>('/v1/users')
  }

  async updateOrganizationMember(
    userId: string,
    data: { role?: 'admin' | 'standard' }
  ): Promise<OrganizationMember> {
    return this.fetch<OrganizationMember>(`/v1/users/${userId}`, {
      method: 'PATCH',
      body: JSON.stringify(data),
    })
  }

  async deactivateOrganizationMember(userId: string): Promise<void> {
    return this.fetch<void>(`/v1/users/${userId}`, {
      method: 'DELETE',
    })
  }

  // Invitations
  async createInvitation(data: {
    email: string
    role: 'admin' | 'standard'
  }): Promise<UserInvitation> {
    return this.fetch<UserInvitation>('/v1/invitations', {
      method: 'POST',
      body: JSON.stringify(data),
    })
  }

  async getInvitations(): Promise<UserInvitation[]> {
    const response = await this.fetch<{
      invitations: UserInvitation[]
      page: number
      per_page: number
      total_count: number
    }>('/v1/invitations')
    return response.invitations
  }

  async revokeInvitation(invitationUuid: string): Promise<void> {
    return this.fetch<void>(`/v1/invitations/${invitationUuid}`, {
      method: 'DELETE',
    })
  }

  async acceptInvitation(token: string): Promise<void> {
    return this.fetch<void>(`/v1/invitations/${token}/accept`, {
      method: 'POST',
    })
  }

  async signupWithInvitation(
    token: string,
    password: string
  ): Promise<{ email: string; organization_id: number; role: 'admin' | 'standard' }> {
    return this.fetch(`/v1/invitations/${token}/signup`, {
      method: 'POST',
      body: JSON.stringify({ password }),
    })
  }

  async checkInvitation(token: string): Promise<InvitationCheckResponse> {
    return this.fetch<InvitationCheckResponse>(`/v1/invitations/check/${token}`)
  }

  // Signup / email verification
  async signup(email: string, password: string): Promise<SignupResponse> {
    return this.fetch<SignupResponse>('/v1/signup', {
      method: 'POST',
      body: JSON.stringify({ email, password }),
    })
  }

  async confirmEmail(token: string): Promise<ConfirmEmailResponse> {
    return this.fetch<ConfirmEmailResponse>(`/v1/confirm-email/${token}`)
  }

  async resendConfirmation(email: string): Promise<{ message: string }> {
    return this.fetch<{ message: string }>('/v1/confirm-email/resend', {
      method: 'POST',
      body: JSON.stringify({ email }),
    })
  }

  // Forgot password - public, the user cannot sign in. The emailed link is a
  // nodea:// deep link back into this app (client: 'desktop').
  async requestPasswordReset(email: string): Promise<{ message: string }> {
    return this.fetch<{ message: string }>('/v1/password-reset', {
      method: 'POST',
      body: JSON.stringify({ email, client: 'desktop' }),
    })
  }

  // Answers 410 for a link that is unknown, used, replaced or expired.
  async checkPasswordReset(token: string): Promise<{ email: string }> {
    return this.fetch<{ email: string }>(`/v1/password-reset/${encodeURIComponent(token)}`)
  }

  async resetPassword(token: string, password: string): Promise<{ message: string; email: string }> {
    return this.fetch<{ message: string; email: string }>(`/v1/password-reset/${encodeURIComponent(token)}`, {
      method: 'POST',
      body: JSON.stringify({ password }),
    })
  }
}


// One served-tokens bucket, as /v1/generated-tokens-ts reports it.
interface DeviceTokenPoint extends TokenStatsResponse {
  chat?: number
  embedding?: number
}

// A managed device as the backend knows it (GET /device/v1/self).
interface DeviceSelf {
  device: {
    id: string
    name: string
    hostname: string | null
    status: string
    waiting_for_capacity: boolean
    connected: boolean | null
    serving_model_ref: string | null
    tokens_last_day: number
    tokens_last_week: number
  }
  organization: { id: string; name: string }
  member: { name: string | null; email: string | null } | null
  /** Shaped like GET /site/v1/models. */
  models: OrgModel[]
  available_models: string[]
}

/**
 * The device API, for a managed device: read only, authenticated with the
 * device access token the host holds (`device_access_token`), never a user's.
 * Errors carry the backend's `error_code` (invalid_token, device_pending,
 * device_revoked, ...); 404 means the organization has it switched off.
 */
class DeviceApiClient {
  private async fetch<T>(endpoint: string): Promise<T> {
    const token = await deviceAccessToken()
    if (!token) throw new ApiError('No device access token', 401, 'device_token_required')
    const response = await fetch(`${DEVICE_API_BASE_URL}${endpoint}`, {
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${token}` },
    })
    const text = await response.text().catch(() => '')
    if (!response.ok) {
      let data: { error?: string; message?: string; error_code?: string; code?: string } | undefined
      try {
        data = text ? JSON.parse(text) : undefined
      } catch {
        data = undefined
      }
      const code = data?.error_code ?? data?.code ?? null
      throw new ApiError(data?.error || data?.message || `API Error: ${response.statusText}`, response.status, code)
    }
    return JSON.parse(text) as T
  }

  async getSelf(): Promise<DeviceSelf> {
    return this.fetch<DeviceSelf>('/self')
  }

  /** Tokens this device served. */
  async getTokens(range: TokenStatsRange = '1h'): Promise<DeviceTokenPoint[]> {
    return this.fetch<DeviceTokenPoint[]>(`/self/tokens-ts?range=${range}`)
  }
}

// Create API client - use mock in demo mode
const createApiClient = (): ApiClient => {
  // The DEV check is repeated here so a production build drops mockApi entirely.
  if (import.meta.env.DEV && isDemoMode()) {
    console.log('🎭 Running in DEMO MODE - using mock data')
    return mockApiClient as any
  }
  return new ApiClient()
}

// Export a singleton instance
const apiClient = createApiClient()

const deviceApiClient: DeviceApiClient =
  import.meta.env.DEV && isDemoMode() ? (mockDeviceApiClient as unknown as DeviceApiClient) : new DeviceApiClient()

export { apiClient, deviceApiClient, ApiError, DeviceApiClient }
export type {
  DeviceSelf,
  DeviceTokenPoint,
  Me,
  ApiKeyResponse,
  OrgModel,
  PoolView,
  PoolHop,
  PoolMemberView,
  FleetPool,
  CatalogModel,
  ModelCatalog,
  OnboardingStatus,
  DeviceResponse,
  DeviceDetailResponse,
  TokenStatsResponse,
  TokenStatsRange,
  Organization,
  OrganizationMember,
  UserInvitation,
  InvitationCheckResponse,
  SignupResponse,
  ConfirmEmailResponse,
}
