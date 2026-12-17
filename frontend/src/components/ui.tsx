import React from "react";
import { clsx } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: Array<string | undefined | null | false>) {
  return twMerge(clsx(inputs));
}

export function Panel({
  className,
  children,
}: {
  className?: string;
  children?: React.ReactNode;
}) {
  return (
    <div
      className={cn(
        "rounded-md border border-[#26282d] bg-[#18191c]",
        className
      )}
    >
      {children}
    </div>
  );
}

type TagVariant = "neutral" | "success" | "warning" | "danger" | "accent";

const TAG_STYLES: Record<TagVariant, string> = {
  neutral: "bg-[#22242a] text-zinc-300 border-[#2e3138]",
  success: "bg-emerald-950/60 text-emerald-400 border-emerald-800/60",
  warning: "bg-amber-950/60 text-amber-400 border-amber-800/60",
  danger: "bg-red-950/60 text-red-400 border-red-800/60",
  accent: "bg-[#e05d44]/15 text-[#f0836e] border-[#e05d44]/35",
};

export function StatusTag({
  variant = "neutral",
  className,
  children,
}: {
  variant?: TagVariant;
  className?: string;
  children: React.ReactNode;
}) {
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1.5 rounded-[4px] border px-2 py-0.5 text-[11px] font-medium leading-4",
        TAG_STYLES[variant],
        className
      )}
    >
      {children}
    </span>
  );
}

type ButtonVariant = "primary" | "secondary" | "danger" | "ghost";

const BUTTON_STYLES: Record<ButtonVariant, string> = {
  primary:
    "bg-[#e05d44] text-white hover:bg-[#c94e37] font-medium",
  secondary:
    "bg-[#22242a] text-zinc-200 hover:bg-[#2a2d35] border border-[#32353e]",
  danger:
    "bg-red-950/70 text-red-300 hover:bg-red-900/70 border border-red-800/60",
  ghost: "text-zinc-400 hover:text-zinc-100 hover:bg-[#22242a]",
};

export function Button({
  variant = "secondary",
  className,
  children,
  ...props
}: React.ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: ButtonVariant;
}) {
  return (
    <button
      className={cn(
        "inline-flex items-center justify-center gap-2 rounded-[5px] px-3.5 py-2 text-sm min-h-[38px] transition-colors disabled:opacity-45 disabled:pointer-events-none cursor-pointer",
        BUTTON_STYLES[variant],
        className
      )}
      {...props}
    >
      {children}
    </button>
  );
}
