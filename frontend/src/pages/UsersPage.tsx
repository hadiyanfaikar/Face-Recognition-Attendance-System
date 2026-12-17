import React, { useEffect, useState } from "react";
import { Edit2, Plus, Search, ShieldOff, Trash2 } from "lucide-react";
import { api } from "../services/api";
import type { User } from "../types";
import { Button, Panel, StatusTag } from "../components/ui";

export function UsersPage({
  onEnrollUser,
}: {
  onEnrollUser: (userId: number) => void;
}) {
  const [users, setUsers] = useState<User[]>([]);
  const [loading, setLoading] = useState(true);
  const [search, setSearch] = useState("");
  const [department, setDepartment] = useState("all");
  const [showModal, setShowModal] = useState(false);
  const [editing, setEditing] = useState<User | null>(null);
  const [form, setForm] = useState({
    employee_code: "",
    full_name: "",
    email: "",
    department: "Engineering",
    role: "employee",
  });
  const [error, setError] = useState<string | null>(null);

  const load = async () => {
    setLoading(true);
    try {
      const data = await api.listUsers(search, department);
      setUsers(data);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load directory");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, [search, department]);

  useEffect(() => {
    if (!showModal) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setShowModal(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [showModal]);

  const openCreate = () => {
    setEditing(null);
    setForm({
      employee_code: "",
      full_name: "",
      email: "",
      department: "Engineering",
      role: "employee",
    });
    setError(null);
    setShowModal(true);
  };

  const openEdit = (u: User) => {
    setEditing(u);
    setForm({
      employee_code: u.employee_code,
      full_name: u.full_name,
      email: u.email ?? "",
      department: u.department,
      role: u.role,
    });
    setError(null);
    setShowModal(true);
  };

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    try {
      if (editing) {
        await api.updateUser(editing.id, {
          full_name: form.full_name,
          email: form.email || null,
          department: form.department,
          role: form.role,
        });
      } else {
        await api.createUser({
          employee_code: form.employee_code,
          full_name: form.full_name,
          email: form.email || null,
          department: form.department,
          role: form.role,
        });
      }
      setShowModal(false);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Save failed");
    }
  };

  const handleDeleteUser = async (u: User) => {
    if (!confirm(`Delete "${u.full_name}" and all associated attendance/biometric records?`)) return;
    await api.deleteUser(u.id);
    await load();
  };

  const handleEraseBiometric = async (u: User) => {
    if (!confirm(`Erase facial biometric embedding for "${u.full_name}" (UU PDP)?`)) return;
    await api.deleteBiometric(u.id);
    await load();
  };

  const departments = Array.from(new Set(users.map((u) => u.department))).sort();

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2.5 flex-1 min-w-[240px]">
          <div className="relative flex-1 max-w-xs">
            <Search className="absolute left-3 top-2.5 h-4 w-4 text-zinc-500" />
            <input
              type="text"
              placeholder="Search name, ID, email..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              className="w-full rounded-[5px] border border-[#2e3138] bg-[#18191c] pl-9 pr-3 py-2 text-sm text-zinc-200 placeholder:text-zinc-500"
            />
          </div>
          <select
            value={department}
            onChange={(e) => setDepartment(e.target.value)}
            aria-label="Filter by department"
            className="rounded-[5px] border border-[#2e3138] bg-[#18191c] px-3 py-2 text-sm text-zinc-200"
          >
            <option value="all">All Departments</option>
            {departments.map((d) => (
              <option key={d} value={d}>
                {d}
              </option>
            ))}
          </select>
        </div>

        <Button variant="primary" onClick={openCreate}>
          <Plus className="h-4 w-4" />
          Add Person
        </Button>
      </div>

      {error && (
        <Panel className="border-red-900/60 bg-red-950/30 p-3.5 text-sm text-red-300">
          {error}
        </Panel>
      )}

      <Panel className="overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="border-b border-[#26282d] bg-[#141518] text-xs font-medium text-zinc-400">
              <tr>
                <th className="px-4 py-3">Person</th>
                <th className="px-4 py-3">ID Code</th>
                <th className="px-4 py-3">Department</th>
                <th className="px-4 py-3">Added</th>
                <th className="px-4 py-3">Biometric</th>
                <th className="px-4 py-3 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#26282d]">
              {loading ? (
                <tr>
                  <td colSpan={6} className="px-4 py-8 text-center text-xs text-zinc-500">
                    Loading directory...
                  </td>
                </tr>
              ) : users.length === 0 ? (
                <tr>
                  <td colSpan={6} className="px-4 py-8 text-center text-xs text-zinc-400">
                    No people match this filter. Click "Add Person" to register a new employee or student.
                  </td>
                </tr>
              ) : (
                users.map((u) => (
                  <tr key={u.id} className="hover:bg-[#1e2024]">
                    <td className="px-4 py-3">
                      <div className="font-medium text-zinc-100">{u.full_name}</div>
                      <div className="text-xs text-zinc-500">{u.email || u.role}</div>
                    </td>
                    <td className="font-mono-num px-4 py-3 text-xs text-zinc-300">
                      {u.employee_code}
                    </td>
                    <td className="px-4 py-3 text-zinc-300">{u.department}</td>
                    <td className="font-mono-num px-4 py-3 text-xs text-zinc-400">
                      {new Date(u.created_at).toLocaleDateString()}
                    </td>
                    <td className="px-4 py-3">
                      {u.face_enrolled ? (
                        <StatusTag variant="success">
                          Enrolled ({u.sample_count})
                        </StatusTag>
                      ) : (
                        <StatusTag variant="warning">Not Enrolled</StatusTag>
                      )}
                    </td>
                    <td className="px-4 py-3 text-right">
                      <div className="inline-flex items-center gap-1">
                        <Button
                          variant="secondary"
                          className="min-h-[30px] px-2.5 py-1 text-xs"
                          onClick={() => onEnrollUser(u.id)}
                        >
                          {u.face_enrolled ? "Re-enroll" : "Enroll"}
                        </Button>
                        <Button
                          variant="ghost"
                          className="min-h-[30px] p-1.5"
                          onClick={() => openEdit(u)}
                          title="Edit"
                          aria-label={`Edit ${u.full_name}`}
                        >
                          <Edit2 className="h-3.5 w-3.5" />
                        </Button>
                        {u.face_enrolled && (
                          <Button
                            variant="ghost"
                            className="min-h-[30px] p-1.5 text-amber-400 hover:text-amber-300"
                            onClick={() => handleEraseBiometric(u)}
                            title="Delete Biometric Data (UU PDP)"
                            aria-label={`Erase biometric data for ${u.full_name}`}
                          >
                            <ShieldOff className="h-3.5 w-3.5" />
                          </Button>
                        )}
                        <Button
                          variant="ghost"
                          className="min-h-[30px] p-1.5 text-red-400 hover:text-red-300"
                          onClick={() => handleDeleteUser(u)}
                          title="Delete User"
                          aria-label={`Delete ${u.full_name}`}
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </Button>
                      </div>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </Panel>

      {showModal && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4"
          role="dialog"
          aria-modal="true"
        >
          <Panel className="w-full max-w-md p-6 space-y-4">
            <h3 className="text-base font-semibold text-zinc-100">
              {editing ? "Edit Profile" : "Add Person"}
            </h3>
            <form onSubmit={handleSave} className="space-y-3.5">
              <div>
                <label className="block text-xs text-zinc-400 mb-1">Employee / Student ID</label>
                <input
                  required
                  disabled={Boolean(editing)}
                  value={form.employee_code}
                  onChange={(e) => setForm({ ...form, employee_code: e.target.value })}
                  placeholder="ID Code"
                  className="w-full rounded-[5px] border border-[#2e3138] bg-[#111214] px-3 py-2 text-sm text-zinc-100 disabled:opacity-50"
                />
              </div>
              <div>
                <label className="block text-xs text-zinc-400 mb-1">Full Name</label>
                <input
                  required
                  value={form.full_name}
                  onChange={(e) => setForm({ ...form, full_name: e.target.value })}
                  placeholder="Full Name"
                  className="w-full rounded-[5px] border border-[#2e3138] bg-[#111214] px-3 py-2 text-sm text-zinc-100"
                />
              </div>
              <div>
                <label className="block text-xs text-zinc-400 mb-1">Email (optional)</label>
                <input
                  type="email"
                  value={form.email}
                  onChange={(e) => setForm({ ...form, email: e.target.value })}
                  placeholder="email@company.com"
                  className="w-full rounded-[5px] border border-[#2e3138] bg-[#111214] px-3 py-2 text-sm text-zinc-100"
                />
              </div>
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="block text-xs text-zinc-400 mb-1">Department</label>
                  <input
                    required
                    value={form.department}
                    onChange={(e) => setForm({ ...form, department: e.target.value })}
                    className="w-full rounded-[5px] border border-[#2e3138] bg-[#111214] px-3 py-2 text-sm text-zinc-100"
                  />
                </div>
                <div>
                  <label className="block text-xs text-zinc-400 mb-1">Role</label>
                  <select
                    value={form.role}
                    onChange={(e) => setForm({ ...form, role: e.target.value })}
                    className="w-full rounded-[5px] border border-[#2e3138] bg-[#111214] px-3 py-2 text-sm text-zinc-100"
                  >
                    <option value="employee">Employee</option>
                    <option value="student">Student</option>
                    <option value="admin">Admin</option>
                  </select>
                </div>
              </div>
              {error && <p className="text-xs text-red-400">{error}</p>}
              <div className="flex justify-end gap-2 pt-2">
                <Button type="button" variant="ghost" onClick={() => setShowModal(false)}>
                  Cancel
                </Button>
                <Button type="submit" variant="primary">
                  {editing ? "Save Changes" : "Create"}
                </Button>
              </div>
            </form>
          </Panel>
        </div>
      )}
    </div>
  );
}
