"use client";

import { forwardRef } from "react";

import { cn } from "@/lib/utils";

/** Small, shadcn-shaped primitives written directly against the design tokens. */

export const Panel = forwardRef<HTMLDivElement, React.HTMLAttributes<HTMLDivElement>>(
  ({ className, ...props }, ref) => (
    <div ref={ref} className={cn("panel", className)} {...props} />
  ),
);
Panel.displayName = "Panel";

export function SectionLabel({
  children,
  className,
  action,
}: {
  children: React.ReactNode;
  className?: string;
  action?: React.ReactNode;
}) {
  return (
    <div className={cn("flex items-center justify-between gap-3", className)}>
      <span className="eyebrow min-w-0 truncate">{children}</span>
      {action}
    </div>
  );
}

type ButtonProps = React.ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: "default" | "ghost" | "outline" | "solid";
  size?: "sm" | "md";
  active?: boolean;
};

export const Button = forwardRef<HTMLButtonElement, ButtonProps>(
  ({ className, variant = "default", size = "sm", active, ...props }, ref) => (
    <button
      ref={ref}
      data-active={active || undefined}
      className={cn(
        "focus-ring inline-flex select-none items-center justify-center gap-1.5 rounded-md",
        "font-medium transition-colors disabled:pointer-events-none disabled:opacity-40",
        size === "sm" ? "h-7 px-2.5 text-[12px]" : "h-9 px-4 text-[13px]",
        variant === "default" &&
          "border border-line bg-surface-2 text-ink-secondary hover:border-line-strong hover:text-ink data-[active]:border-accent/45 data-[active]:bg-accent-dim data-[active]:text-ink",
        variant === "ghost" &&
          "text-ink-muted hover:bg-surface-2 hover:text-ink data-[active]:bg-surface-3 data-[active]:text-ink",
        variant === "outline" &&
          "border border-line-strong text-ink-secondary hover:bg-surface-2 hover:text-ink",
        variant === "solid" && "bg-ink text-surface-0 hover:bg-white",
        className,
      )}
      {...props}
    />
  ),
);
Button.displayName = "Button";

export function Chip({
  color,
  label,
  count,
  active = true,
  onClick,
  title,
}: {
  color?: string;
  label: string;
  count?: number;
  active?: boolean;
  onClick?: () => void;
  title?: string;
}) {
  const Tag = onClick ? "button" : "div";
  return (
    <Tag
      onClick={onClick}
      title={title}
      className={cn(
        "focus-ring inline-flex h-6 items-center gap-1.5 rounded-full border px-2 text-[11px] transition-all",
        active
          ? "border-line-strong bg-surface-2 text-ink-secondary"
          : "border-line bg-transparent text-ink-faint",
        onClick && "cursor-pointer hover:border-white/25 hover:text-ink",
      )}
    >
      {color && (
        <span
          className="h-1.5 w-1.5 shrink-0 rounded-full transition-opacity"
          style={{ background: color, opacity: active ? 1 : 0.3 }}
        />
      )}
      <span className="truncate">{label}</span>
      {count !== undefined && <span className="numeral text-ink-faint">{count}</span>}
    </Tag>
  );
}

export function Stat({
  label,
  value,
  sub,
  className,
  accent,
}: {
  label: string;
  value: React.ReactNode;
  sub?: React.ReactNode;
  className?: string;
  accent?: string;
}) {
  return (
    <div className={cn("min-w-0", className)}>
      <div className="eyebrow truncate">{label}</div>
      <div
        className="numeral mt-1 truncate text-[19px] font-medium tracking-tight"
        style={accent ? { color: accent } : undefined}
      >
        {value}
      </div>
      {sub && <div className="mt-0.5 truncate text-2xs text-ink-faint">{sub}</div>}
    </div>
  );
}

/** Range input styled to match the rest of the chrome. */
export function Slider({
  value,
  min = 0,
  max = 1,
  step = 0.01,
  onChange,
  className,
  ariaLabel,
}: {
  value: number;
  min?: number;
  max?: number;
  step?: number;
  onChange: (v: number) => void;
  className?: string;
  ariaLabel: string;
}) {
  const t = ((value - min) / (max - min)) * 100;
  return (
    <input
      type="range"
      aria-label={ariaLabel}
      value={value}
      min={min}
      max={max}
      step={step}
      onChange={(e) => onChange(Number(e.target.value))}
      className={cn(
        "h-1 w-full cursor-pointer appearance-none rounded-full outline-none",
        "[&::-webkit-slider-thumb]:h-3 [&::-webkit-slider-thumb]:w-3 [&::-webkit-slider-thumb]:appearance-none",
        "[&::-webkit-slider-thumb]:rounded-full [&::-webkit-slider-thumb]:bg-ink",
        "[&::-webkit-slider-thumb]:shadow-[0_0_0_3px_rgba(8,8,11,0.9)]",
        "[&::-moz-range-thumb]:h-3 [&::-moz-range-thumb]:w-3 [&::-moz-range-thumb]:rounded-full",
        "[&::-moz-range-thumb]:border-0 [&::-moz-range-thumb]:bg-ink",
        className,
      )}
      style={{
        background: `linear-gradient(90deg, rgba(255,255,255,0.42) ${t}%, rgba(255,255,255,0.09) ${t}%)`,
      }}
    />
  );
}

export function Switch({
  checked,
  onChange,
  label,
}: {
  checked: boolean;
  onChange: (v: boolean) => void;
  label: string;
}) {
  return (
    <button
      role="switch"
      aria-checked={checked}
      onClick={() => onChange(!checked)}
      className="focus-ring group flex w-full items-center justify-between gap-3 py-1 text-left"
    >
      <span className="text-[12px] text-ink-secondary transition-colors group-hover:text-ink">
        {label}
      </span>
      <span
        className={cn(
          "relative h-[15px] w-[26px] shrink-0 rounded-full border transition-colors",
          checked ? "border-accent/50 bg-accent/30" : "border-line-strong bg-surface-3",
        )}
      >
        <span
          className={cn(
            "absolute top-1/2 h-[9px] w-[9px] -translate-y-1/2 rounded-full transition-all",
            checked ? "left-[13px] bg-accent-soft" : "left-[2px] bg-ink-faint",
          )}
        />
      </span>
    </button>
  );
}

export function Empty({ children }: { children: React.ReactNode }) {
  return (
    <div className="flex h-full items-center justify-center px-8 py-14 text-center">
      <p className="max-w-[34ch] text-[12px] leading-relaxed text-ink-faint">{children}</p>
    </div>
  );
}

export function Meter({
  value,
  max = 1,
  color = "var(--series-1)",
  negative = false,
}: {
  value: number;
  max?: number;
  color?: string;
  negative?: boolean;
}) {
  const w = Math.max(0, Math.min(1, Math.abs(value) / max)) * 100;
  return (
    <div className="relative h-1.5 w-full overflow-hidden rounded-full bg-white/[0.06]">
      <div
        className="absolute inset-y-0 rounded-full transition-[width] duration-500"
        style={{
          width: `${w}%`,
          background: color,
          left: negative ? "auto" : 0,
          right: negative ? 0 : "auto",
        }}
      />
    </div>
  );
}
