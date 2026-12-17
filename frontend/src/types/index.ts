export type PageKey =
  | "dashboard"
  | "live"
  | "users"
  | "registration"
  | "attendance"
  | "reports"
  | "settings";

export interface GPUStatus {
  gpu_detected: boolean;
  device_name: string | null;
  driver_version: string | null;
  vram_total_mb: number | null;
  vram_used_mb: number | null;
  gpu_utilization_pct: number | null;
  cuda_provider_available: boolean;
  cuda_verified: boolean;
  active_provider: string;
  inference_test_ms: number | null;
  fallback_reason: string | null;
}

export interface CameraDevice {
  id: number;
  name: string;
  width: number;
  height: number;
  fps: number;
}

export interface ActiveFace {
  bbox: [number, number, number, number];
  detection_score: number;
  status: "recognized" | "uncertain" | "unknown";
  user_id: number | null;
  identity_name: string | null;
  similarity: number;
}

export interface RecognitionEvent {
  timestamp: string;
  user_id: number;
  full_name: string;
  action: "checked_in" | "checked_out";
  status: string;
  similarity: number;
}

export interface RecognitionStatus {
  running: boolean;
  camera_source: string;
  camera_status: string;
  camera_error: string | null;
  fps: number;
  inference_ms: number;
  active_faces: ActiveFace[];
  recent_events: RecognitionEvent[];
  gallery_size: number;
}

export interface SystemStatus {
  gpu: GPUStatus;
  recognition: RecognitionStatus;
  cameras: CameraDevice[];
}

export interface DashboardSummary {
  total_users: number;
  enrolled_users: number;
  present_today: number;
  late_today: number;
  absent_today: number;
  attendance_percentage: number;
  weekly_chart: Array<{
    date: string;
    label: string;
    present: number;
    late: number;
    absent: number;
  }>;
  distribution: Array<{
    name: string;
    value: number;
    color: string;
  }>;
  recent_recognized: Array<{
    id: number;
    user_id: number;
    employee_code: string;
    full_name: string;
    department: string;
    status: string;
    check_in_time: string | null;
    check_out_time: string | null;
    similarity_score: number | null;
  }>;
}

export interface User {
  id: number;
  employee_code: string;
  full_name: string;
  email: string | null;
  department: string;
  role: string;
  photo_path: string | null;
  is_active: boolean;
  consent_given: boolean;
  consent_timestamp: string | null;
  face_enrolled: boolean;
  sample_count: number;
  created_at: string;
}

export interface EnrollResponse {
  success: boolean;
  message: string;
  valid_samples: number;
  total_samples: number;
  duplicate_user_id: number | string | null;
  duplicate_identity_name: string | null;
  duplicate_similarity: number | null;
  sample_issues: string[];
}

export interface AttendanceRecord {
  id: number;
  user_id: number;
  employee_code: string;
  full_name: string;
  department: string;
  attendance_date: string;
  check_in_time: string | null;
  check_out_time: string | null;
  status: string;
  similarity_score: number | null;
  liveness_verified: boolean;
  source: string;
  notes: string | null;
}

export interface AuditLog {
  id: number;
  actor: string;
  action: string;
  target_type: string;
  target_id: string;
  details: Record<string, unknown> | null;
  created_at: string;
}

export interface RuntimeSettings {
  camera_source: string;
  camera_width: number;
  camera_height: number;
  camera_fps: number;
  use_gpu: boolean;
  gpu_device_id: number;
  recognition_similarity_threshold: number;
  duplicate_attendance_window_seconds: number;
  work_start_time: string;
  late_grace_minutes: number;
}
