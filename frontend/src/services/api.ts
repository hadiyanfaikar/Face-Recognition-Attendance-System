import type {
  AttendanceRecord,
  AuditLog,
  DashboardSummary,
  EnrollResponse,
  RecognitionStatus,
  RuntimeSettings,
  SystemStatus,
  User,
} from "../types";

const API_BASE = "/api";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    ...init,
  });

  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      if (body?.detail) detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      // ignore non-json error body
    }
    throw new Error(detail);
  }

  if (res.status === 204) return undefined as T;
  return res.json() as Promise<T>;
}

export const api = {
  getSystemStatus: () => request<SystemStatus>("/system/status"),
  getDashboardSummary: () => request<DashboardSummary>("/dashboard/summary"),

  startRecognition: (cameraSource?: string) =>
    request<RecognitionStatus>("/recognition/start", {
      method: "POST",
      body: JSON.stringify({ camera_source: cameraSource ?? null }),
    }),
  stopRecognition: () =>
    request<RecognitionStatus>("/recognition/stop", { method: "POST" }),
  getRecognitionStatus: () => request<RecognitionStatus>("/recognition/status"),
  captureSnapshot: (cameraSource?: string) =>
    request<{ image_base64: string }>(
      `/recognition/snapshot${cameraSource ? `?camera_source=${encodeURIComponent(cameraSource)}` : ""}`
    ),
  streamUrl: `${API_BASE}/recognition/stream`,

  listUsers: (search?: string, department?: string) => {
    const params = new URLSearchParams();
    if (search) params.set("search", search);
    if (department && department !== "all") params.set("department", department);
    const qs = params.toString();
    return request<User[]>(`/users${qs ? `?${qs}` : ""}`);
  },
  createUser: (payload: {
    employee_code: string;
    full_name: string;
    email?: string | null;
    department: string;
    role: string;
  }) => request<User>("/users", { method: "POST", body: JSON.stringify(payload) }),
  updateUser: (
    userId: number,
    payload: Partial<Pick<User, "full_name" | "email" | "department" | "role" | "is_active">>
  ) => request<User>(`/users/${userId}`, { method: "PATCH", body: JSON.stringify(payload) }),
  deleteUser: (userId: number) => request<void>(`/users/${userId}`, { method: "DELETE" }),

  enrollFace: (userId: number, framesBase64: string[], consentGiven: boolean) =>
    request<EnrollResponse>(`/users/${userId}/enroll`, {
      method: "POST",
      body: JSON.stringify({ frames_base64: framesBase64, consent_given: consentGiven }),
    }),
  deleteBiometric: (userId: number) =>
    request<{ deleted: boolean; user_id: number }>(`/users/${userId}/biometric`, {
      method: "DELETE",
    }),

  listAttendance: (filters?: { date?: string; status?: string; search?: string }) => {
    const params = new URLSearchParams();
    if (filters?.date) params.set("attendance_date", filters.date);
    if (filters?.status && filters.status !== "all") params.set("status", filters.status);
    if (filters?.search) params.set("search", filters.search);
    const qs = params.toString();
    return request<AttendanceRecord[]>(`/attendance${qs ? `?${qs}` : ""}`);
  },
  correctAttendance: (
    recordId: number,
    payload: { status?: string; notes?: string }
  ) =>
    request<AttendanceRecord>(`/attendance/${recordId}/correct`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),
  listAuditLogs: (limit = 50) => request<AuditLog[]>(`/attendance/audit-logs?limit=${limit}`),

  getSettings: () => request<RuntimeSettings>("/settings"),
  updateSettings: (payload: Partial<RuntimeSettings>) =>
    request<RuntimeSettings>("/settings", { method: "PATCH", body: JSON.stringify(payload) }),
};
