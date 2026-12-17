import { useEffect, useState } from "react";
import { Download } from "lucide-react";
import { api } from "../services/api";
import type { AttendanceRecord } from "../types";
import { Button, Panel, StatusTag } from "../components/ui";

export function ReportsPage() {
  const [records, setRecords] = useState<AttendanceRecord[]>([]);

  useEffect(() => {
    api.listAttendance().then(setRecords);
  }, []);

  const total = records.length;
  const present = records.filter((r) => r.status === "present" || r.status === "checked_out").length;
  const late = records.filter((r) => r.status === "late").length;
  const onTimePct = total > 0 ? ((present / total) * 100).toFixed(1) : "0.0";

  const exportCsv = () => {
    const header = [
      "Date",
      "Employee Code",
      "Full Name",
      "Department",
      "Check-In",
      "Check-Out",
      "Status",
      "Similarity",
      "Source",
    ];
    const rows = records.map((r) => [
      r.attendance_date,
      r.employee_code,
      r.full_name,
      r.department,
      r.check_in_time ?? "",
      r.check_out_time ?? "",
      r.status,
      r.similarity_score?.toFixed(4) ?? "",
      r.source,
    ]);
    const csv = [header, ...rows]
      .map((line) => line.map((c) => `"${String(c).replace(/"/g, '""')}"`).join(","))
      .join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `attendance-report-${new Date().toISOString().slice(0, 10)}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-lg font-semibold text-zinc-100">Attendance Reports</h1>
          <p className="text-xs text-zinc-400">
            Punctuality summary and CSV export
          </p>
        </div>
        <Button variant="primary" onClick={exportCsv}>
          <Download className="h-4 w-4" />
          Export CSV
        </Button>
      </div>

      <Panel className="grid grid-cols-1 divide-y divide-[#26282d] sm:grid-cols-3 sm:divide-x sm:divide-y-0">
        <div className="p-4">
          <div className="text-xs text-zinc-400">Total Records</div>
          <div className="font-mono-num mt-1 text-2xl font-semibold text-zinc-100">{total}</div>
        </div>
        <div className="p-4">
          <div className="text-xs text-zinc-400">On-Time Rate</div>
          <div className="font-mono-num mt-1 text-2xl font-semibold text-emerald-400">{onTimePct}%</div>
        </div>
        <div className="p-4">
          <div className="text-xs text-zinc-400">Late Arrivals</div>
          <div className="font-mono-num mt-1 text-2xl font-semibold text-amber-400">{late}</div>
        </div>
      </Panel>

      <Panel className="overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="border-b border-[#26282d] bg-[#141518] text-xs font-medium text-zinc-400">
              <tr>
                <th className="px-4 py-3">Date</th>
                <th className="px-4 py-3">Person</th>
                <th className="px-4 py-3">Department</th>
                <th className="px-4 py-3">Status</th>
                <th className="px-4 py-3">Notes</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#26282d]">
              {records.length === 0 ? (
                <tr>
                  <td colSpan={5} className="px-4 py-8 text-center text-xs text-zinc-400">
                    No attendance records available to report yet.
                  </td>
                </tr>
              ) : (
                records.map((r) => (
                  <tr key={r.id} className="hover:bg-[#1e2024]">
                    <td className="font-mono-num px-4 py-3 text-xs text-zinc-300">
                      {r.attendance_date}
                    </td>
                    <td className="px-4 py-3 text-zinc-100">{r.full_name}</td>
                    <td className="px-4 py-3 text-zinc-400">{r.department}</td>
                    <td className="px-4 py-3">
                      <StatusTag variant={r.status === "late" ? "warning" : "success"}>
                        {r.status}
                      </StatusTag>
                    </td>
                    <td className="px-4 py-3 text-xs text-zinc-400">{r.notes || "--"}</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </Panel>
    </div>
  );
}
