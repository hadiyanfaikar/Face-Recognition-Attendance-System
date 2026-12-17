import { useEffect, useState } from "react";
import { AlertCircle, Camera, CheckCircle2, RefreshCw, Trash2 } from "lucide-react";
import { api } from "../services/api";
import type { EnrollResponse, User } from "../types";
import { Button, Panel, StatusTag } from "../components/ui";

export function FaceRegistrationPage({ preselectedUserId }: { preselectedUserId?: number | null }) {
  const [users, setUsers] = useState<User[]>([]);
  const [selectedUserId, setSelectedUserId] = useState<number | "">("");
  const [previewImg, setPreviewImg] = useState<string | null>(null);
  const [samples, setSamples] = useState<string[]>([]);
  const [consentGiven, setConsentGiven] = useState(false);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<EnrollResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.listUsers().then((list) => {
      setUsers(list);
      if (preselectedUserId) {
        setSelectedUserId(preselectedUserId);
      } else if (list.length > 0 && !selectedUserId) {
        setSelectedUserId(list[0].id);
      }
    });
  }, [preselectedUserId]);

  const captureSample = async () => {
    setError(null);
    setBusy(true);
    try {
      const { image_base64 } = await api.captureSnapshot();
      setPreviewImg(image_base64);
      setSamples((prev) => (prev.length < 5 ? [...prev, image_base64] : prev));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to capture camera frame");
    } finally {
      setBusy(false);
    }
  };

  const handleEnroll = async () => {
    if (!selectedUserId) {
      setError("Select a user first.");
      return;
    }
    if (!consentGiven) {
      setError("Explicit biometric consent (UU PDP) is required.");
      return;
    }
    if (samples.length < 3) {
      setError("Capture at least 3 face samples.");
      return;
    }

    setBusy(true);
    setError(null);
    setResult(null);
    try {
      const res = await api.enrollFace(Number(selectedUserId), samples, consentGiven);
      setResult(res);
      if (res.success) {
        setSamples([]);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Enrollment failed");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      <Panel className="lg:col-span-8 overflow-hidden">
        <div className="flex items-center justify-between border-b border-[#26282d] px-4 py-3">
          <div>
            <h2 className="text-sm font-semibold text-zinc-100">Biometric Capture</h2>
            <p className="text-xs text-zinc-500">
              Center face inside the frame and capture 3 to 5 clear samples
            </p>
          </div>
          <StatusTag variant={samples.length >= 3 ? "success" : "accent"} className="font-mono-num">
            {samples.length} / 3+ samples
          </StatusTag>
        </div>

        <div className="relative flex aspect-video items-center justify-center bg-[#0a0b0d]">
          {previewImg ? (
            <img src={previewImg} alt="Captured Preview" className="h-full w-full object-contain" />
          ) : (
            <div className="text-center text-zinc-500 space-y-2 px-4">
              <Camera className="h-8 w-8 mx-auto text-zinc-600" />
              <p className="text-sm text-zinc-400">
                Click "Capture Sample" to take a snapshot from the camera
              </p>
            </div>
          )}

          {/* Calibration Frame */}
          <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
            <div className="h-64 w-48 rounded-md border border-dashed border-zinc-400/50" />
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[#26282d] p-4">
          <div className="flex items-center gap-2">
            <Button variant="primary" onClick={captureSample} disabled={busy || samples.length >= 5}>
              <Camera className="h-4 w-4" />
              Capture Sample
            </Button>
            <Button
              variant="secondary"
              onClick={() => {
                setSamples([]);
                setPreviewImg(null);
                setResult(null);
              }}
              disabled={busy || samples.length === 0}
            >
              <RefreshCw className="h-4 w-4" />
              Reset
            </Button>
          </div>
          <span className="text-xs text-zinc-500">
            Checks sharpness, lighting, size, and duplicate identity
          </span>
        </div>
      </Panel>

      <div className="space-y-5 lg:col-span-4">
        <Panel className="p-5 space-y-4">
          <h3 className="text-sm font-semibold text-zinc-100">Enrollment Target</h3>

          <div>
            <label className="block text-xs text-zinc-400 mb-1.5">Person</label>
            <select
              value={selectedUserId}
              onChange={(e) => setSelectedUserId(Number(e.target.value))}
              className="w-full rounded-[5px] border border-[#2e3138] bg-[#111214] px-3 py-2 text-sm text-zinc-100"
            >
              <option value="">Select person...</option>
              {users.map((u) => (
                <option key={u.id} value={u.id}>
                  {u.full_name} ({u.employee_code}) {u.face_enrolled ? "[Enrolled]" : ""}
                </option>
              ))}
            </select>
          </div>

          <div>
            <div className="text-xs text-zinc-400 mb-2">Sample Strip ({samples.length})</div>
            {samples.length === 0 ? (
              <div className="rounded-[5px] border border-dashed border-[#2e3138] p-4 text-center text-xs text-zinc-500">
                No samples captured yet
              </div>
            ) : (
              <div className="grid grid-cols-3 gap-2">
                {samples.map((src, idx) => (
                  <div key={idx} className="group relative overflow-hidden rounded-[4px] border border-[#2e3138]">
                    <img src={src} alt={`Sample ${idx + 1}`} className="h-16 w-full object-cover" />
                    <button
                      onClick={() => setSamples((prev) => prev.filter((_, i) => i !== idx))}
                      aria-label={`Remove sample ${idx + 1}`}
                      className="absolute right-1 top-1 rounded bg-black/80 p-1 text-red-400 opacity-0 group-hover:opacity-100 transition-opacity cursor-pointer"
                    >
                      <Trash2 className="h-3 w-3" />
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>

          <label className="flex items-start gap-2.5 rounded-[5px] border border-[#26282d] bg-[#131417] p-3 text-xs text-zinc-300 cursor-pointer">
            <input
              type="checkbox"
              checked={consentGiven}
              onChange={(e) => setConsentGiven(e.target.checked)}
              className="mt-0.5 accent-[#e05d44]"
            />
            <span>
              I confirm explicit user consent for facial biometric processing under{" "}
              <strong className="text-zinc-100">UU PDP (Indonesia)</strong>. Biometric templates can be deleted on request.
            </span>
          </label>

          <Button
            variant="primary"
            className="w-full"
            onClick={handleEnroll}
            disabled={busy || samples.length < 3 || !consentGiven || !selectedUserId}
          >
            Enroll Biometric Template
          </Button>

          {error && (
            <div className="rounded-[5px] border border-red-900/60 bg-red-950/30 p-3 text-xs text-red-300 flex items-start gap-2">
              <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
              <span>{error}</span>
            </div>
          )}

          {result && (
            <div
              className={`rounded-[5px] border p-3 text-xs space-y-1.5 ${
                result.success
                  ? "border-emerald-900/60 bg-emerald-950/30 text-emerald-300"
                  : "border-amber-900/60 bg-amber-950/30 text-amber-300"
              }`}
            >
              <div className="flex items-center gap-1.5 font-medium">
                <CheckCircle2 className="h-4 w-4 shrink-0" />
                <span>{result.message}</span>
              </div>
              {result.sample_issues.length > 0 && (
                <ul className="list-disc pl-4 space-y-0.5 text-[11px] opacity-90">
                  {result.sample_issues.map((issue, i) => (
                    <li key={i}>{issue}</li>
                  ))}
                </ul>
              )}
            </div>
          )}
        </Panel>
      </div>
    </div>
  );
}
