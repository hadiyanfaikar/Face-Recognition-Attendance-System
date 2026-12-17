import React, { useState } from "react";
import { Menu, X } from "lucide-react";
import type { PageKey, SystemStatus } from "../types";
import { StatusTag, cn } from "../components/ui";

const NAV_ITEMS: Array<{ key: PageKey; label: string }> = [
  { key: "dashboard", label: "Overview" },
  { key: "live", label: "Live Monitor" },
  { key: "users", label: "Directory" },
  { key: "registration", label: "Enrollment" },
  { key: "attendance", label: "Attendance" },
  { key: "reports", label: "Reports" },
  { key: "settings", label: "Settings" },
];

export function AppLayout({
  activePage,
  onNavigate,
  systemStatus,
  children,
}: {
  activePage: PageKey;
  onNavigate: (page: PageKey) => void;
  systemStatus: SystemStatus | null;
  children: React.ReactNode;
}) {
  const [mobileOpen, setMobileOpen] = useState(false);
  const gpu = systemStatus?.gpu;
  const rec = systemStatus?.recognition;

  const handleNav = (key: PageKey) => {
    onNavigate(key);
    setMobileOpen(false);
  };

  return (
    <div className="flex min-h-screen flex-col bg-[#111214] text-zinc-100">
      {/* Top Command Bar */}
      <header className="sticky top-0 z-30 border-b border-[#26282d] bg-[#141518]">
        <div className="mx-auto flex h-13 max-w-[1440px] items-center justify-between px-4 sm:px-6">
          <div className="flex items-center gap-6">
            {/* Brand Wordmark */}
            <button
              onClick={() => handleNav("dashboard")}
              className="flex items-center gap-2.5 text-left cursor-pointer"
            >
              <span className="inline-block h-2.5 w-2.5 rounded-[2px] bg-[#e05d44]" />
              <span className="text-sm font-semibold tracking-tight text-zinc-100">
                SentinelFace
              </span>
            </button>

            {/* Desktop Navigation */}
            <nav className="hidden items-center gap-1 md:flex" aria-label="Primary">
              {NAV_ITEMS.map((item) => {
                const active = activePage === item.key;
                return (
                  <button
                    key={item.key}
                    onClick={() => handleNav(item.key)}
                    className={cn(
                      "rounded-[4px] px-2.5 py-1.5 text-[13px] font-medium transition-colors cursor-pointer",
                      active
                        ? "bg-[#24262c] text-zinc-100"
                        : "text-zinc-400 hover:text-zinc-200 hover:bg-[#1c1e23]"
                    )}
                  >
                    {item.label}
                  </button>
                );
              })}
            </nav>
          </div>

          {/* Right Telemetry & Mobile Toggle */}
          <div className="flex items-center gap-2.5">
            <div className="hidden items-center gap-2 sm:flex">
              <StatusTag variant={gpu?.cuda_verified ? "success" : "warning"}>
                {gpu?.cuda_verified ? "CUDA GPU" : "CPU Mode"}
              </StatusTag>
              {rec?.running && (
                <StatusTag variant="accent" className="font-mono-num">
                  LIVE {rec.fps.toFixed(1)} FPS
                </StatusTag>
              )}
              <span className="font-mono-num text-xs text-zinc-400 pl-1">
                {rec?.gallery_size ?? 0} enrolled
              </span>
            </div>

            <button
              type="button"
              onClick={() => setMobileOpen((v) => !v)}
              aria-label="Toggle navigation menu"
              className="inline-flex h-10 w-10 items-center justify-center rounded-[5px] text-zinc-300 hover:bg-[#22242a] md:hidden cursor-pointer"
            >
              {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
            </button>
          </div>
        </div>

        {/* Mobile Drawer */}
        {mobileOpen && (
          <nav className="border-t border-[#26282d] bg-[#141518] px-4 py-2 md:hidden" aria-label="Mobile">
            <div className="grid grid-cols-2 gap-1">
              {NAV_ITEMS.map((item) => {
                const active = activePage === item.key;
                return (
                  <button
                    key={item.key}
                    onClick={() => handleNav(item.key)}
                    className={cn(
                      "rounded-[4px] px-3 py-2.5 text-left text-sm font-medium cursor-pointer",
                      active ? "bg-[#24262c] text-zinc-100" : "text-zinc-400 hover:bg-[#1c1e23]"
                    )}
                  >
                    {item.label}
                  </button>
                );
              })}
            </div>
          </nav>
        )}
      </header>

      <main className="mx-auto w-full max-w-[1440px] flex-1 px-4 py-6 sm:px-6">
        {children}
      </main>
    </div>
  );
}
