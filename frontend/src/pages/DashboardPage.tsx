import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../services/api";
import type { DashboardSummary, PageKey } from "../types";
import { Button, Panel, StatusTag } from "../components/ui";

export function DashboardPage({
  onNavigate,
}: {
  onNavigate?: (page: PageKey) => void;
}) {
  const [summary, setSummary] = useState<DashboardSummary | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = async () => {
    try {
      const data = await api.getDashboardSummary();
      setSummary(data);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load attendance summary");
    }
  };

  useEffect(() => {
    load();
    const timer = setInterval(load, 8000);
    return () => clearInterval(timer);
  }, []);

  if (error) {
    return (
      <Panel className="border-red-900/60 bg-red-950/30 p-5 text-sm text-red-300">
        Unable to load attendance summary: {error}. Verify the FastAPI server is running on port 8000.
      </Panel>
    );
  }

  if (!summary) {
    return (
      <Panel className="p-8 text-sm text-zinc-400">
        Loading attendance ledger...
      </Panel>
    );
  }

  return (
    <div className="space-y-6">
      {/* Operational Header */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-zinc-100">
            Daily Attendance Ledger
          </h1>
          <p className="mt-1 text-sm text-zinc-400">
            Live headcount, 7-day punctuality trend, and verified facial check-ins.
          </p>
        </div>
        {onNavigate && (
          <div className="flex items-center gap-2">
            <Button variant="secondary" onClick={() => onNavigate("registration")}>
              Enroll Face
            </Button>
            <Button variant="primary" onClick={() => onNavigate("live")}>
              Open Live Monitor
            </Button>
          </div>
        )}
      </div>

      {/* Horizontal Ledger Strip (replaces generic 5-card icon grid) */}
      <Panel className="grid grid-cols-2 divide-y divide-[#26282d] sm:grid-cols-5 sm:divide-x sm:divide-y-0">
        <div className="p-4 sm:p-5">
          <div className="text-xs text-zinc-400">Registered</div>
          <div className="font-mono-num mt-1.5 text-2xl font-semibold text-zinc-100">
            {summary.total_users}
          </div>
          <div className="mt-1 text-xs text-zinc-500">
            {summary.enrolled_users} face-enrolled
          </div>
        </div>
        <div className="p-4 sm:p-5">
          <div className="text-xs text-zinc-400">Present Today</div>
          <div className="font-mono-num mt-1.5 text-2xl font-semibold text-emerald-400">
            {summary.present_today}
          </div>
          <div className="mt-1 text-xs text-zinc-500">On-time check-ins</div>
        </div>
        <div className="p-4 sm:p-5">
          <div className="text-xs text-zinc-400">Late Arrivals</div>
          <div className="font-mono-num mt-1.5 text-2xl font-semibold text-amber-400">
            {summary.late_today}
          </div>
          <div className="mt-1 text-xs text-zinc-500">Past grace window</div>
        </div>
        <div className="p-4 sm:p-5">
          <div className="text-xs text-zinc-400">Absent</div>
          <div className="font-mono-num mt-1.5 text-2xl font-semibold text-zinc-300">
            {summary.absent_today}
          </div>
          <div className="mt-1 text-xs text-zinc-500">No scan today</div>
        </div>
        <div className="col-span-2 p-4 sm:col-span-1 sm:p-5">
          <div className="text-xs text-zinc-400">Attendance Rate</div>
          <div className="font-mono-num mt-1.5 text-2xl font-semibold text-zinc-100">
            {summary.attendance_percentage}%
          </div>
          <div className="mt-1 text-xs text-zinc-500">Of active roster</div>
        </div>
      </Panel>

      {/* Asymmetric 2-Column Workspace */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* 7-Day Trend */}
        <Panel className="p-5 lg:col-span-7">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-zinc-100">
                How did check-ins trend over the past 7 days?
              </h2>
              <p className="text-xs text-zinc-500">
                Daily count of on-time vs. late arrivals
              </p>
            </div>
            <div className="flex items-center gap-4 text-xs text-zinc-400">
              <span className="flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-[2px] bg-emerald-500" />
                Present
              </span>
              <span className="flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-[2px] bg-amber-500" />
                Late
              </span>
            </div>
          </div>

          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={summary.weekly_chart} barGap={3}>
                <CartesianGrid stroke="#26282d" strokeDasharray="3 3" vertical={false} />
                <XAxis
                  dataKey="label"
                  stroke="#71717a"
                  fontSize={12}
                  tickLine={false}
                  axisLine={{ stroke: "#26282d" }}
                />
                <YAxis
                  stroke="#71717a"
                  fontSize={12}
                  tickLine={false}
                  axisLine={false}
                  allowDecimals={false}
                />
                <Tooltip
                  cursor={{ fill: "rgba(255,255,255,0.03)" }}
                  contentStyle={{
                    backgroundColor: "#18191c",
                    borderColor: "#2e3138",
                    borderRadius: "6px",
                    fontSize: "12px",
                    color: "#f4f4f5",
                  }}
                />
                <Bar dataKey="present" fill="#22c55e" radius={[2, 2, 0, 0]} />
                <Bar dataKey="late" fill="#f59e0b" radius={[2, 2, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Panel>

        {/* Recent Scans */}
        <Panel className="flex flex-col lg:col-span-5">
          <div className="border-b border-[#26282d] px-5 py-4">
            <h2 className="text-sm font-semibold text-zinc-100">Latest Verified Scans</h2>
            <p className="text-xs text-zinc-500">Most recent check-ins recorded today</p>
          </div>

          {summary.recent_recognized.length === 0 ? (
            <div className="flex flex-1 flex-col items-start justify-center p-5 text-sm text-zinc-400 space-y-3">
              <p>
                No check-ins recorded today. Add a user in Directory, enroll their face, or start the Live Monitor camera.
              </p>
              {onNavigate && (
                <Button variant="secondary" onClick={() => onNavigate("users")}>
                  Go to Directory
                </Button>
              )}
            </div>
          ) : (
            <div className="divide-y divide-[#26282d]">
              {summary.recent_recognized.map((row) => (
                <div key={row.id} className="flex items-center justify-between px-5 py-3">
                  <div className="min-w-0">
                    <div className="truncate text-sm font-medium text-zinc-100">
                      {row.full_name}
                    </div>
                    <div className="font-mono-num text-xs text-zinc-500">
                      {row.employee_code} · {row.department}
                    </div>
                  </div>
                  <div className="flex items-center gap-3 shrink-0">
                    <div className="text-right font-mono-num text-xs">
                      <div className="text-zinc-300">
                        {row.check_in_time
                          ? new Date(row.check_in_time).toLocaleTimeString([], {
                              hour: "2-digit",
                              minute: "2-digit",
                            })
                          : "--:--"}
                      </div>
                      <div className="text-zinc-500">
                        {row.similarity_score !== null
                          ? `sim ${row.similarity_score.toFixed(2)}`
                          : "manual"}
                      </div>
                    </div>
                    <StatusTag variant={row.status === "late" ? "warning" : "success"}>
                      {row.status}
                    </StatusTag>
                  </div>
                </div>
              ))}
            </div>
          )}
        </Panel>
      </div>
    </div>
  );
}
