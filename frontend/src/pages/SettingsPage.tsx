import React, { useEffect, useState } from "react";
import { CheckCircle2, Save } from "lucide-react";
import { api } from "../services/api";
import type { RuntimeSettings, SystemStatus } from "../types";
import { Button, Panel, StatusTag } from "../components/ui";

export function SettingsPage({ systemStatus }: { systemStatus: SystemStatus | null }) {
  const [form, setForm] = useState<RuntimeSettings | null>(null);
  const [saved, setSaved] = useState(false);

  useEffect(() => {
    api.getSettings().then(setForm);
  }, []);

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!form) return;
    setSaved(false);
    const updated = await api.updateSettings({
      camera_source: form.camera_source,
      camera_width: form.camera_width,
      camera_height: form.camera_height,
      recognition_similarity_threshold: form.recognition_similarity_threshold,
      duplicate_attendance_window_seconds: form.duplicate_attendance_window_seconds,
      work_start_time: form.work_start_time,
      late_grace_minutes: form.late_grace_minutes,
    });
    setForm(updated);
    setSaved(true);
  };

  if (!form) return <Panel className="p-6 text-sm text-zinc-400">Loading settings...</Panel>;

  const gpu = systemStatus?.gpu;

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      <form onSubmit={handleSave} className="lg:col-span-8">
        <Panel className="p-6 space-y-5">
          <div>
            <h2 className="text-sm font-semibold text-zinc-100">Recognition & Schedule Rules</h2>
            <p className="text-xs text-zinc-500">
              Adjust matching threshold, cooldown window, and attendance schedule.
            </p>
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div>
              <label className="block text-xs text-zinc-400 mb-1">
                Cosine Similarity Threshold ({form.recognition_similarity_threshold.toFixed(2)})
              </label>
              <input
                type="range"
                min={0.25}
                max={0.85}
                step={0.01}
                value={form.recognition_similarity_threshold}
                onChange={(e) =>
                  setForm({ ...form, recognition_similarity_threshold: Number(e.target.value) })
                }
                className="w-full accent-[#e05d44]"
              />
            </div>
            <div>
              <label className="block text-xs text-zinc-400 mb-1">
                Duplicate Cooldown (seconds)
              </label>
              <input
                type="number"
                value={form.duplicate_attendance_window_seconds}
                onChange={(e) =>
                  setForm({ ...form, duplicate_attendance_window_seconds: Number(e.target.value) })
                }
                className="w-full rounded-[5px] border border-[#2e3138] bg-[#111214] px-3 py-2 text-sm text-zinc-100"
              />
            </div>
            <div>
              <label className="block text-xs text-zinc-400 mb-1">Work Start Time</label>
              <input
                type="time"
                value={form.work_start_time}
                onChange={(e) => setForm({ ...form, work_start_time: e.target.value })}
                className="w-full rounded-[5px] border border-[#2e3138] bg-[#111214] px-3 py-2 text-sm text-zinc-100"
              />
            </div>
            <div>
              <label className="block text-xs text-zinc-400 mb-1">Late Grace (minutes)</label>
              <input
                type="number"
                value={form.late_grace_minutes}
                onChange={(e) => setForm({ ...form, late_grace_minutes: Number(e.target.value) })}
                className="w-full rounded-[5px] border border-[#2e3138] bg-[#111214] px-3 py-2 text-sm text-zinc-100"
              />
            </div>
          </div>

          <div className="border-t border-[#26282d] pt-4">
            <h3 className="text-sm font-semibold text-zinc-100 mb-3">Camera Input</h3>
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
              <div>
                <label className="block text-xs text-zinc-400 mb-1">Source / RTSP URL</label>
                <input
                  value={form.camera_source}
                  onChange={(e) => setForm({ ...form, camera_source: e.target.value })}
                  className="w-full rounded-[5px] border border-[#2e3138] bg-[#111214] px-3 py-2 text-sm text-zinc-100"
                />
              </div>
              <div>
                <label className="block text-xs text-zinc-400 mb-1">Width (px)</label>
                <input
                  type="number"
                  value={form.camera_width}
                  onChange={(e) => setForm({ ...form, camera_width: Number(e.target.value) })}
                  className="w-full rounded-[5px] border border-[#2e3138] bg-[#111214] px-3 py-2 text-sm text-zinc-100"
                />
              </div>
              <div>
                <label className="block text-xs text-zinc-400 mb-1">Height (px)</label>
                <input
                  type="number"
                  value={form.camera_height}
                  onChange={(e) => setForm({ ...form, camera_height: Number(e.target.value) })}
                  className="w-full rounded-[5px] border border-[#2e3138] bg-[#111214] px-3 py-2 text-sm text-zinc-100"
                />
              </div>
            </div>
          </div>

          <div className="flex items-center justify-between pt-2">
            {saved ? (
              <span className="flex items-center gap-1.5 text-xs text-emerald-400">
                <CheckCircle2 className="h-4 w-4" /> Settings saved
              </span>
            ) : (
              <span />
            )}
            <Button type="submit" variant="primary">
              <Save className="h-4 w-4" />
              Save Settings
            </Button>
          </div>
        </Panel>
      </form>

      <Panel className="lg:col-span-4 p-5 space-y-4 h-fit">
        <div className="flex items-center justify-between">
          <h2 className="text-sm font-semibold text-zinc-100">GPU Hardware</h2>
          <StatusTag variant={gpu?.cuda_verified ? "success" : "warning"}>
            {gpu?.cuda_verified ? "CUDA Verified" : "CPU Fallback"}
          </StatusTag>
        </div>
        <div className="divide-y divide-[#26282d] text-xs">
          <div className="flex justify-between py-2.5 text-zinc-400">
            <span>Device</span>
            <span className="text-zinc-200 text-right">{gpu?.device_name ?? "None"}</span>
          </div>
          <div className="flex justify-between py-2.5 text-zinc-400">
            <span>Provider</span>
            <span className="font-mono-num text-zinc-200">{gpu?.active_provider ?? "--"}</span>
          </div>
          <div className="flex justify-between py-2.5 text-zinc-400">
            <span>VRAM</span>
            <span className="font-mono-num text-zinc-200">
              {gpu?.vram_used_mb ?? 0} / {gpu?.vram_total_mb ?? 0} MB
            </span>
          </div>
          <div className="flex justify-between py-2.5 text-zinc-400">
            <span>Driver</span>
            <span className="font-mono-num text-zinc-200">{gpu?.driver_version ?? "--"}</span>
          </div>
        </div>
      </Panel>
    </div>
  );
}
