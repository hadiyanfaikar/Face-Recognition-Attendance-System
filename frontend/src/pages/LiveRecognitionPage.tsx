import { useEffect, useState } from "react";
import { AlertTriangle, Play, Square, VideoOff } from "lucide-react";
import { api } from "../services/api";
import type { SystemStatus } from "../types";
import { Button, Panel, StatusTag } from "../components/ui";

export function LiveRecognitionPage({
  systemStatus,
  onRefreshStatus,
}: {
  systemStatus: SystemStatus | null;
  onRefreshStatus: () => void;
}) {
  const [selectedCamera, setSelectedCamera] = useState<string>("0");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const rec = systemStatus?.recognition;
  const gpu = systemStatus?.gpu;
  const cameras = systemStatus?.cameras ?? [];

  useEffect(() => {
    if (rec?.camera_source) {
      setSelectedCamera(rec.camera_source);
    }
  }, [rec?.camera_source]);

  const handleStart = async () => {
    setBusy(true);
    setError(null);
    try {
      await api.startRecognition(selectedCamera);
      onRefreshStatus();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start camera stream");
    } finally {
      setBusy(false);
    }
  };

  const handleStop = async () => {
    setBusy(true);
    setError(null);
    try {
      await api.stopRecognition();
      onRefreshStatus();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to stop camera stream");
    } finally {
      setBusy(false);
    }
  };

  const streamStateTag = () => {
    if (!rec) return <StatusTag>Loading</StatusTag>;
    if (rec.camera_status === "unavailable" || rec.camera_status === "error") {
      return <StatusTag variant="danger">Camera Unavailable</StatusTag>;
    }
    if (rec.camera_status === "starting") {
      return <StatusTag variant="accent">Starting</StatusTag>;
    }
    if (rec.running) {
      return <StatusTag variant="success">Active</StatusTag>;
    }
    return <StatusTag>Standby</StatusTag>;
  };

  return (
    <div className="space-y-5">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2.5">
          <select
            value={selectedCamera}
            onChange={(e) => setSelectedCamera(e.target.value)}
            disabled={rec?.running}
            aria-label="Select camera source"
            className="rounded-[5px] border border-[#2e3138] bg-[#18191c] px-3 py-2 text-sm text-zinc-200 disabled:opacity-50"
          >
            {cameras.length === 0 ? (
              <option value="0">Camera 0 (Default)</option>
            ) : (
              cameras.map((c) => (
                <option key={c.id} value={String(c.id)}>
                  {c.name} ({c.width}x{c.height})
                </option>
              ))
            )}
          </select>
          {streamStateTag()}
          <StatusTag variant={gpu?.cuda_verified ? "success" : "warning"}>
            {gpu?.cuda_verified
              ? `${gpu.device_name?.replace("NVIDIA GeForce ", "") ?? "GPU"} · ${gpu.gpu_utilization_pct ?? 0}%`
              : "CPU Fallback"}
          </StatusTag>
        </div>

        <div className="flex items-center gap-2">
          {!rec?.running ? (
            <Button variant="primary" onClick={handleStart} disabled={busy}>
              <Play className="h-4 w-4" />
              Start Stream
            </Button>
          ) : (
            <Button variant="danger" onClick={handleStop} disabled={busy}>
              <Square className="h-4 w-4" />
              Stop Stream
            </Button>
          )}
        </div>
      </div>

      {(error || rec?.camera_error) && (
        <Panel className="border-red-900/60 bg-red-950/30 p-3.5 text-sm text-red-300 flex items-center gap-2.5">
          <AlertTriangle className="h-4 w-4 shrink-0" />
          <span>{error || rec?.camera_error}</span>
        </Panel>
      )}

      {/* Optical Viewport + Inspector */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <Panel className="xl:col-span-8 overflow-hidden">
          <div className="flex items-center justify-between border-b border-[#26282d] px-4 py-2.5 text-xs">
            <span className="font-medium text-zinc-300">Optical Feed</span>
            <div className="flex items-center gap-4 font-mono-num text-zinc-400">
              <span>{(rec?.fps ?? 0).toFixed(1)} FPS</span>
              <span>{(rec?.inference_ms ?? 0).toFixed(1)} ms</span>
            </div>
          </div>

          <div className="relative flex aspect-video items-center justify-center bg-[#0a0b0d]">
            {rec?.running ? (
              <img
                src={api.streamUrl}
                alt="Live Face Recognition Stream"
                className="h-full w-full object-contain"
              />
            ) : (
              <div className="flex flex-col items-center gap-2 px-4 text-center text-zinc-500">
                <VideoOff className="h-8 w-8 text-zinc-600" />
                <p className="text-sm text-zinc-400">Camera feed is inactive</p>
                <p className="text-xs text-zinc-600">
                  Start the stream to run RetinaFace detection and ArcFace matching on GPU.
                </p>
              </div>
            )}
          </div>
        </Panel>

        <div className="space-y-5 xl:col-span-4">
          <Panel className="p-4">
            <h2 className="text-sm font-semibold text-zinc-100">Active Detections</h2>
            <p className="text-xs text-zinc-500 mb-3">
              Cosine similarity is evaluated separately from detection confidence.
            </p>
            {!rec?.active_faces?.length ? (
              <p className="py-5 text-center text-xs text-zinc-500">
                {rec?.running ? "Scanning frame for faces..." : "Stream stopped"}
              </p>
            ) : (
              <div className="space-y-2.5">
                {rec.active_faces.map((face, idx) => (
                  <div
                    key={idx}
                    className="rounded-[5px] border border-[#26282d] bg-[#131417] p-3 space-y-2"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="truncate text-sm font-medium text-zinc-100">
                        {face.identity_name || "Unknown"}
                      </span>
                      <StatusTag
                        variant={
                          face.status === "recognized"
                            ? "success"
                            : face.status === "uncertain"
                              ? "warning"
                              : "danger"
                        }
                      >
                        {face.status}
                      </StatusTag>
                    </div>
                    <div className="grid grid-cols-2 gap-2 font-mono-num text-xs text-zinc-400">
                      <div>Sim: {face.similarity.toFixed(3)}</div>
                      <div className="text-right">Det: {face.detection_score.toFixed(3)}</div>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </Panel>

          <Panel className="p-4">
            <h2 className="text-sm font-semibold text-zinc-100 mb-3">Session Check-Ins</h2>
            {!rec?.recent_events?.length ? (
              <p className="py-5 text-center text-xs text-zinc-500">
                Recognized check-ins will appear here.
              </p>
            ) : (
              <div className="divide-y divide-[#26282d] max-h-60 overflow-y-auto">
                {rec.recent_events.map((ev, idx) => (
                  <div key={idx} className="flex items-center justify-between py-2.5 text-xs">
                    <div>
                      <div className="font-medium text-zinc-200">{ev.full_name}</div>
                      <div className="font-mono-num text-zinc-500">
                        {new Date(ev.timestamp).toLocaleTimeString()}
                      </div>
                    </div>
                    <StatusTag variant={ev.action === "checked_in" ? "success" : "accent"}>
                      {ev.action.replace("_", " ")}
                    </StatusTag>
                  </div>
                ))}
              </div>
            )}
          </Panel>
        </div>
      </div>
    </div>
  );
}
