import React from "react";
import { LucideIcon } from "lucide-react";

interface PageHeaderProps {
  eyebrow?: string;
  title: string;
  subtitle: string;
  actions?: React.ReactNode;
}

export const PageHeader: React.FC<PageHeaderProps> = ({
  eyebrow = "Geospatial Intelligence Module",
  title,
  subtitle,
  actions,
}) => (
  <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[#E9E2D3]/15 pb-4">
    <div className="space-y-1">
      <div className="text-[10px] font-mono uppercase tracking-[0.18em] text-[#C49BFF]">
        {eyebrow}
      </div>
      <h1 className="text-xl sm:text-2xl font-semibold tracking-tight text-[#F3EFE6]">
        {title}
      </h1>
      <p className="text-xs text-[#C9C1B1] max-w-3xl leading-relaxed">{subtitle}</p>
    </div>
    {actions && <div className="flex flex-wrap items-center gap-2.5">{actions}</div>}
  </div>
);

interface MetricCardProps {
  label: string;
  value: React.ReactNode;
  context?: string;
  icon?: LucideIcon;
  tone?: "beige" | "olive";
  accent?: "purple" | "olive" | "success" | "warning" | "danger";
}

export const MetricCard: React.FC<MetricCardProps> = ({
  label,
  value,
  context,
  icon: Icon,
  tone = "olive",
  accent = "purple",
}) => {
  const isBeige = tone === "beige";

  const valueColor = isBeige
    ? accent === "danger"
      ? "text-red-700"
      : accent === "warning"
      ? "text-amber-700"
      : accent === "success"
      ? "text-[#1E5631]"
      : accent === "purple"
      ? "text-[#5C1EC2]"
      : "text-[#182922]"
    : accent === "danger"
    ? "text-red-300"
    : accent === "warning"
    ? "text-amber-300"
    : accent === "success"
    ? "text-emerald-300"
    : accent === "purple"
    ? "text-[#C49BFF]"
    : "text-[#F3EFE6]";

  const iconBox = isBeige
    ? accent === "purple"
      ? "bg-[#8B45F7]/15 text-[#6D28D9] border-[#8B45F7]/25"
      : accent === "warning"
      ? "bg-amber-600/15 text-amber-800 border-amber-700/20"
      : accent === "danger"
      ? "bg-red-600/15 text-red-800 border-red-700/20"
      : "bg-[#263F36]/12 text-[#263F36] border-[#263F36]/20"
    : accent === "purple"
    ? "bg-[#8B45F7]/20 text-[#C49BFF] border-[#8B45F7]/35"
    : accent === "warning"
    ? "bg-amber-500/15 text-amber-300 border-amber-500/30"
    : accent === "danger"
    ? "bg-red-500/15 text-red-300 border-red-500/30"
    : "bg-[#E9E2D3]/10 text-[#E9E2D3] border-[#E9E2D3]/20";

  return (
    <div
      className={`rounded-xl p-4 transition duration-200 ${
        isBeige
          ? "geo-panel-beige hover:border-[#8B45F7]/50"
          : "geo-panel hover:border-[#E9E2D3]/30"
      }`}
    >
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <div
            className={`text-[10.5px] leading-snug font-medium uppercase tracking-wider ${
              isBeige ? "text-[#3B5248]" : "text-[#C9C1B1]"
            }`}
          >
            {label}
          </div>
          <div className={`mt-1.5 text-xl sm:text-2xl font-bold tracking-tight whitespace-nowrap ${valueColor}`}>
            {value}
          </div>
          {context && (
            <div
              className={`mt-1 text-[11px] truncate ${
                isBeige ? "text-[#4D655B]" : "text-[#9E9687]"
              }`}
            >
              {context}
            </div>
          )}
        </div>
        {Icon && (
          <div className={`rounded-lg border p-2 shrink-0 ${iconBox}`}>
            <Icon className="h-4 w-4" />
          </div>
        )}
      </div>
    </div>
  );
};

interface EmptyStateProps {
  icon?: LucideIcon;
  title: string;
  description: string;
  action?: React.ReactNode;
}

export const EmptyState: React.FC<EmptyStateProps> = ({
  icon: Icon,
  title,
  description,
  action,
}) => (
  <div className="geo-panel rounded-xl p-8 text-center space-y-2.5 max-w-xl">
    {Icon && (
      <div className="mx-auto flex h-10 w-10 items-center justify-center rounded-xl bg-[#8B45F7]/15 border border-[#8B45F7]/30 text-[#C49BFF]">
        <Icon className="h-5 w-5" />
      </div>
    )}
    <div className="text-sm font-semibold text-[#F3EFE6]">{title}</div>
    <p className="text-xs text-[#C9C1B1] leading-relaxed">{description}</p>
    {action && <div className="pt-1">{action}</div>}
  </div>
);
