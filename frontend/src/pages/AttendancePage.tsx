import React, { useEffect, useState } from "react";
import { Edit2, History, Search } from "lucide-react";
import { api } from "../services/api";
import type { AttendanceRecord, AuditLog } from "../types";
import { Button, Panel, StatusTag } from "../components/ui";

export function AttendancePage() {
  const [records, setRecords] = useState<AttendanceRecord[]>([]);
  const [auditLogs, setAuditLogs] = useState<AuditLog[]>([]);
  const [tab, setTab] = useState<"records" | "audit">("records");
  const [dateFilter, setDateFilter] = useState("");
  const [statusFilter, setStatusFilter] = useState("all");
  const [search, setSearch] = useState("");

  const [correcting, setCorrecting] = useState<AttendanceRecord | null>(null);
  const [corrStatus, setCorrStatus] = useState("present");
  const [corrNotes, setCorrNotes] = useState("");

  const load = async () => {
    const [recs, logs] = await Promise.all([
      api.listAttendance({
        date: dateFilter || undefined,
        status: statusFilter,
        search: search || undefined,
      }),
      api.listAuditLogs(50),
    ]);
    setRecords(recs);
    setAuditLogs(logs);
  };

  useEffect(() => {
    load();
  }, [dateFilter, statusFilter, search]);

  useEffect(() => {
    if (!correcting) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setCorrecting(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [correcting]);

  const submitCorrection = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!correcting) return;
    await api.correctAttendance(correcting.id, {
      status: corrStatus,
      notes: corrNotes || undefined,
    });
    setCorrecting(null);
    await load();
  };

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2.5">
          <div className="relative">
            <Search className="absolute left-3 top-2.5 h-4 w-4 text-zinc-500" />
            <input
              type="text"
              placeholder="Search person..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              className="rounded-[5px] border border-[#2e3138] bg-[#18191c] pl-9 pr-3 py-2 text-sm text-zinc-200"
            />
          </div>
          <input
            type="date"
            value={dateFilter}
            onChange={(e) => setDateFilter(e.target.value)}
            aria-label="Filter by date"
            className="rounded-[5px] border border-[#2e3138] bg-[#18191c] px-3 py-2 text-sm text-zinc-200"
          />
          <select
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            aria-label="Filter by status"
            className="rounded-[5px] border border-[#2e3138] bg-[#18191c] px-3 py-2 text-sm text-zinc-200"
          >
            <option value="all">All Status</option>
            <option value="present">Present</option>
            <option value="late">Late</option>
            <option value="absent">Absent</option>
          </select>
        </div>

        <div className="flex items-center gap-2">
          <Button
            variant={tab === "records" ? "primary" : "secondary"}
            onClick={() => setTab("records")}
          >
            Records
          </Button>
          <Button
            variant={tab === "audit" ? "primary" : "secondary"}
            onClick={() => setTab("audit")}
          >
            <History className="h-4 w-4" />
            Audit Log ({auditLogs.length})
          </Button>
        </div>
      </div>

      {tab === "records" ? (
        <Panel className="overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-[#26282d] bg-[#141518] text-xs font-medium text-zinc-400">
                <tr>
                  <th className="px-4 py-3">Date</th>
                  <th className="px-4 py-3">Person</th>
                  <th className="px-4 py-3">Check-In</th>
                  <th className="px-4 py-3">Check-Out</th>
                  <th className="px-4 py-3">Similarity</th>
                  <th className="px-4 py-3">Source</th>
                  <th className="px-4 py-3">Status</th>
                  <th className="px-4 py-3 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#26282d]">
                {records.length === 0 ? (
                  <tr>
                    <td colSpan={8} className="px-4 py-8 text-center text-xs text-zinc-400">
                      No attendance records match the current filter.
                    </td>
                  </tr>
                ) : (
                  records.map((r) => (
                    <tr key={r.id} className="hover:bg-[#1e2024]">
                      <td className="font-mono-num px-4 py-3 text-xs text-zinc-300">
                        {r.attendance_date}
                      </td>
                      <td className="px-4 py-3">
                        <div className="font-medium text-zinc-100">{r.full_name}</div>
                        <div className="font-mono-num text-xs text-zinc-500">
                          {r.employee_code} · {r.department}
                        </div>
                      </td>
                      <td className="font-mono-num px-4 py-3 text-xs text-zinc-300">
                        {r.check_in_time ? new Date(r.check_in_time).toLocaleTimeString() : "--"}
                      </td>
                      <td className="font-mono-num px-4 py-3 text-xs text-zinc-300">
                        {r.check_out_time ? new Date(r.check_out_time).toLocaleTimeString() : "--"}
                      </td>
                      <td className="font-mono-num px-4 py-3 text-xs text-zinc-300">
                        {r.similarity_score !== null ? r.similarity_score.toFixed(3) : "--"}
                      </td>
                      <td className="px-4 py-3">
                        <StatusTag variant={r.source === "manual" ? "warning" : "neutral"}>
                          {r.source}
                        </StatusTag>
                      </td>
                      <td className="px-4 py-3">
                        <StatusTag
                          variant={
                            r.status === "present"
                              ? "success"
                              : r.status === "late"
                                ? "warning"
                                : "danger"
                          }
                        >
                          {r.status}
                        </StatusTag>
                      </td>
                      <td className="px-4 py-3 text-right">
                        <Button
                          variant="ghost"
                          className="min-h-[30px] px-2.5 py-1 text-xs"
                          onClick={() => {
                            setCorrecting(r);
                            setCorrStatus(r.status);
                            setCorrNotes(r.notes ?? "");
                          }}
                        >
                          <Edit2 className="h-3.5 w-3.5" />
                          Correct
                        </Button>
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </Panel>
      ) : (
        <Panel className="overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-[#26282d] bg-[#141518] text-xs font-medium text-zinc-400">
                <tr>
                  <th className="px-4 py-3">Timestamp</th>
                  <th className="px-4 py-3">Actor</th>
                  <th className="px-4 py-3">Action</th>
                  <th className="px-4 py-3">Target</th>
                  <th className="px-4 py-3">Details</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#26282d]">
                {auditLogs.map((log) => (
                  <tr key={log.id} className="hover:bg-[#1e2024]">
                    <td className="font-mono-num px-4 py-3 text-xs text-zinc-400">
                      {new Date(log.created_at).toLocaleString()}
                    </td>
                    <td className="px-4 py-3 text-zinc-200">{log.actor}</td>
                    <td className="px-4 py-3">
                      <StatusTag variant="accent">{log.action}</StatusTag>
                    </td>
                    <td className="font-mono-num px-4 py-3 text-xs text-zinc-300">
                      {log.target_type} #{log.target_id}
                    </td>
                    <td className="font-mono-num px-4 py-3 text-xs text-zinc-400 max-w-md truncate">
                      {log.details ? JSON.stringify(log.details) : "--"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>
      )}

      {correcting && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4"
          role="dialog"
          aria-modal="true"
        >
          <Panel className="w-full max-w-md p-6 space-y-4">
            <h3 className="text-base font-semibold text-zinc-100">
              Manual Attendance Correction
            </h3>
            <p className="text-xs text-zinc-400">
              Editing <strong className="text-zinc-200">{correcting.full_name}</strong> ({correcting.attendance_date}). Every edit is logged.
            </p>
            <form onSubmit={submitCorrection} className="space-y-3.5">
              <div>
                <label className="block text-xs text-zinc-400 mb-1">Status</label>
                <select
                  value={corrStatus}
                  onChange={(e) => setCorrStatus(e.target.value)}
                  className="w-full rounded-[5px] border border-[#2e3138] bg-[#111214] px-3 py-2 text-sm text-zinc-100"
                >
                  <option value="present">Present</option>
                  <option value="late">Late</option>
                  <option value="absent">Absent</option>
                </select>
              </div>
              <div>
                <label className="block text-xs text-zinc-400 mb-1">Reason / Notes</label>
                <textarea
                  rows={3}
                  value={corrNotes}
                  onChange={(e) => setCorrNotes(e.target.value)}
                  placeholder="Reason for manual adjustment..."
                  className="w-full rounded-[5px] border border-[#2e3138] bg-[#111214] px-3 py-2 text-sm text-zinc-100"
                />
              </div>
              <div className="flex justify-end gap-2 pt-2">
                <Button type="button" variant="ghost" onClick={() => setCorrecting(null)}>
                  Cancel
                </Button>
                <Button type="submit" variant="primary">
                  Save Correction
                </Button>
              </div>
            </form>
          </Panel>
        </div>
      )}
    </div>
  );
}
