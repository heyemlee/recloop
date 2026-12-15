"use client";

import { Menu } from "@base-ui/react/menu";
import Link from "next/link";
import { useState } from "react";

import { ChevronIcon, MoreIcon, ReportIcon } from "@/components/icons";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { formatPrice } from "@/lib/api";
import {
  type Campaign,
  type CampaignPatch,
  type Report,
  type ReportDay,
  centsToDollars,
  conflictCampaign,
  dollarsToCents,
  endCampaign,
  getReport,
  patchCampaign,
} from "@/lib/ads";
import { cn } from "@/lib/utils";

const STATUS_STYLE = {
  active: "bg-accent text-accent-foreground",
  paused: "bg-amber-50 text-amber-900",
  ended: "bg-muted text-muted-foreground",
};

function SpendBar({ c }: { c: Campaign }) {
  const { spent_cents: spent, budget_cents: budget } = c.today;
  const used = budget > 0 ? Math.min(100, (100 * spent) / budget) : 0;
  const high = used >= 90;
  return (
    <div className="flex flex-col gap-2 text-[13px] tabular-nums" data-testid="spend">
      <span className="text-muted-foreground">
        <span className={cn("font-medium text-foreground", high && "text-destructive")}>{formatPrice(spent)}</span>
        {" / "}
        {formatPrice(budget)}
        <span className="lg:hidden"> today</span>
      </span>
      <div
        role="meter"
        aria-label="Daily budget used"
        aria-valuenow={Math.round(used)}
        className="h-1.5 overflow-hidden rounded-full bg-muted"
      >
        <div
          className={cn("h-full rounded-full", high ? "bg-destructive" : "bg-brand")}
          style={{ width: `${used}%` }}
        />
      </div>
    </div>
  );
}

function pct(v: number | null) {
  return v === null ? "—" : `${(100 * v).toFixed(1)}%`;
}

const series = [
  { key: "ctr", label: "Actual CTR", color: "text-brand" },
  { key: "pred_ctr", label: "Predicted CTR", color: "text-[#b35525]" },
] as const;

const shortDate = new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric", timeZone: "UTC" });

function DailyCTR({ days }: { days: ReportDay[] }) {
  const [focus, setFocus] = useState<number | null>(null);
  const peak = Math.max(0, ...days.flatMap((d) => [d.ctr ?? 0, d.pred_ctr ?? 0]));
  const ceiling = Math.max(0.002, Math.ceil(peak * 500) / 500);
  if (days.length < 2 || !days.some((d) => d.ctr != null || d.pred_ctr != null)) return null;
  const step = 100 / (days.length - 1);
  const x = (i: number) => step * i;
  const y = (v: number) => 100 * (1 - v / ceiling);

  return (
    <figure aria-label="Daily click-through rates" className="pt-2">
      <div className="relative mr-4 mb-6 ml-12 h-32 sm:mr-6 sm:h-40">
        {[ceiling, ceiling / 2, 0].map((v) => (
          <div key={v} className="absolute w-full border-t" style={{ top: `${y(v)}%` }}>
            <span className="absolute right-full -translate-y-1/2 pr-2 text-[11px] tabular-nums text-muted-foreground">
              {pct(v)}
            </span>
          </div>
        ))}
        {series.map(({ key, color }) => (
          <div key={key} className={cn("absolute inset-0", color)} aria-hidden="true">
            <svg className="absolute size-full overflow-visible" viewBox="0 0 100 100" preserveAspectRatio="none">
              <path
                fill="none"
                stroke="currentColor"
                strokeWidth="2.25"
                strokeLinejoin="round"
                vectorEffect="non-scaling-stroke"
                strokeDasharray={key === "pred_ctr" ? "5 5" : undefined}
                d={days
                  .map((d, i) => {
                    const value = d[key];
                    if (value == null) return "";
                    // Restart the line after a missing day instead of connecting the two observations.
                    return `${days[i - 1]?.[key] == null ? "M" : "L"}${x(i)} ${y(value)}`;
                  })
                  .join(" ")}
              />
            </svg>
            {days.map((d, i) => {
              const value = d[key];
              return value == null ? null : (
                <span
                  key={d.day}
                  className={cn(
                    "absolute size-2 -translate-x-1/2 -translate-y-1/2 rounded-full border-2",
                    key === "ctr" ? "border-card bg-current" : "border-current bg-card",
                  )}
                  style={{ left: `${x(i)}%`, top: `${y(value)}%` }}
                />
              );
            })}
          </div>
        ))}
        {days.map((d, i) => {
          const date = shortDate.format(new Date(d.day));
          return (
            <button
              key={d.day}
              type="button"
              aria-label={`${date}, actual CTR ${pct(d.ctr)}, predicted CTR ${pct(d.pred_ctr ?? null)}${d.pctr_fixed ? ", includes fixed estimate" : ""}`}
              className="absolute top-0 h-full cursor-crosshair outline-none focus-visible:ring-2 focus-visible:ring-ring"
              style={{
                left: `${Math.max(0, x(i) - step / 2)}%`,
                width: `${i === 0 || i === days.length - 1 ? step / 2 : step}%`,
              }}
              onMouseEnter={() => setFocus(i)}
              onMouseLeave={() => setFocus(null)}
              onFocus={() => setFocus(i)}
              onBlur={() => setFocus(null)}
              onClick={() => setFocus(i)}
              onKeyDown={(e) => {
                if (e.key === "Escape") setFocus(null);
              }}
            >
              <span
                className={cn(
                  "absolute top-full mt-2 -translate-x-1/2 text-[11px] whitespace-nowrap text-muted-foreground",
                  i === 0 ? "left-0" : i === days.length - 1 ? "left-full" : "left-1/2",
                  i % 2 && i !== days.length - 1 && "max-sm:hidden",
                )}
              >
                {date}
              </span>
              {focus === i && (
                <span
                  className={cn(
                    "pointer-events-none absolute top-0 z-10 grid w-40 gap-1 rounded-xl border bg-card p-3 text-left text-xs tabular-nums shadow-card",
                    x(i) < 33 ? "left-0" : x(i) > 67 ? "right-0" : "left-1/2 -translate-x-1/2",
                  )}
                >
                  <strong>{date}</strong>
                  {series.map(({ key, label, color }) => (
                    <span key={key} className={cn("flex justify-between gap-2", color)}>
                      {label}
                      <b>{pct(d[key] ?? null)}</b>
                    </span>
                  ))}
                  {d.pctr_fixed && <span>Includes fixed estimate</span>}
                </span>
              )}
            </button>
          );
        })}
      </div>
    </figure>
  );
}

function ReportView({ report }: { report: Report }) {
  const t = report.total;
  const stats: [string, string][] = [
    ["Impressions", t.impressions.toLocaleString("en-US")],
    ["Clicks", t.clicks.toLocaleString("en-US")],
    ["Actual CTR", pct(t.ctr)],
    ["Predicted CTR", pct(t.pred_ctr ?? null)],
    ["Avg CPC", t.avg_cpc_cents === null ? "—" : formatPrice(Math.round(t.avg_cpc_cents))],
    ["Spend", formatPrice(t.billed_cents)],
    ["Not billed", formatPrice(t.unbilled_cents)],
  ];
  return (
    <div className="flex flex-col gap-5 rounded-2xl border bg-background/65 p-4 sm:gap-6 sm:p-6" data-testid="report">
      <div className="flex flex-wrap items-baseline justify-between gap-1.5">
        <h3 className="font-semibold tracking-tight text-primary">Campaign performance</h3>
        <span className="text-xs text-muted-foreground">
          {report.from} – {report.to} UTC
        </span>
      </div>
      <dl className="grid grid-cols-2 gap-x-2 gap-y-4 sm:grid-cols-4 lg:grid-cols-7">
        {stats.map(([label, value]) => {
          const metric = series.find((s) => s.label === label);
          return (
            <div key={label} className={cn("flex flex-col gap-1", metric?.color)}>
              <dt className={cn("flex items-center gap-1 text-xs font-medium", !metric && "text-muted-foreground")}>
                {metric && (
                  <span
                    aria-hidden="true"
                    className={cn("w-3 border-t-2 border-current", metric.key === "pred_ctr" && "border-dashed")}
                  />
                )}
                {label}
              </dt>
              <dd className="text-xl font-semibold tracking-[-0.04em] tabular-nums sm:text-2xl">{value}</dd>
            </div>
          );
        })}
      </dl>
      {t.pctr_fixed && t.pred_ctr != null && (
        <p className="-mt-2 text-xs text-muted-foreground">Predicted CTR includes fixed estimates.</p>
      )}
      <DailyCTR days={report.days} />
      <details className="border-t pt-3 text-xs leading-relaxed text-muted-foreground">
        <summary className="w-fit cursor-pointer font-medium">How rates and billing work</summary>
        <p className="mt-2">
          Actual CTR is charged clicks divided by impressions. Predicted CTR averages the auction estimates recorded for
          displayed ads at the model’s reference position. Impressions without an estimate are excluded from that
          average.
        </p>
        <p>
          A click is charged once per impression. Not billed is the portion of the auction price above the remaining
          daily budget.
        </p>
        {(t.repeat_clicks > 0 || t.expired_clicks > 0 || t.mismatch_clicks > 0) && (
          <p>
            Excluded clicks · {t.repeat_clicks} repeats, {t.expired_clicks} expired tokens, {t.mismatch_clicks}{" "}
            mismatched tokens.
          </p>
        )}
      </details>
    </div>
  );
}

/** One campaign: status, bid, budget and spend, with edit, pause / resume, end and report. */
export function CampaignRow({
  campaign: c,
  onChange,
  onMessage,
}: {
  campaign: Campaign;
  onChange: (c: Campaign) => void;
  onMessage: (msg: string | null) => void;
}) {
  // The campaign as it was when editing started: the save sends its version in If-Match, so a
  // change made elsewhere meanwhile (the list refreshes underneath) is a 412, not overwritten.
  const [editing, setEditing] = useState<Campaign | null>(null);
  const [budget, setBudget] = useState("");
  const [bid, setBid] = useState("");
  const [busy, setBusy] = useState(false);
  const [report, setReport] = useState<Report | null>(null);
  const [reportLoading, setReportLoading] = useState(false);
  const ended = c.status === "ended";

  async function run(action: () => Promise<Campaign>, done?: () => void) {
    setBusy(true);
    onMessage(null);
    try {
      onChange(await action());
      done?.();
    } catch (e) {
      const current = conflictCampaign(e);
      if (current) {
        // Optimistic lock: someone changed the campaign since we read it.
        onChange(current);
        setEditing(null);
        onMessage(`“${c.name}” was changed elsewhere (now version ${current.version}); review it and try again.`);
      } else {
        onMessage(e instanceof Error ? e.message : String(e));
      }
    } finally {
      setBusy(false);
    }
  }

  function save() {
    const base = editing;
    if (base === null) return;
    const patch: CampaignPatch = {};
    const b = dollarsToCents(budget);
    const p = dollarsToCents(bid);
    if (Number.isNaN(b) || Number.isNaN(p)) {
      onMessage("Budget and bid must be positive dollar amounts.");
      return;
    }
    if (b !== base.daily_budget_cents) patch.daily_budget_cents = b;
    if (p !== base.bid_cpc_cents) patch.bid_cpc_cents = p;
    if (Object.keys(patch).length === 0) {
      setEditing(null);
      return;
    }
    run(
      () => patchCampaign(base, patch),
      () => setEditing(null),
    );
  }

  async function toggleReport() {
    if (report) {
      setReport(null);
      return;
    }
    // The report reads a week of events: it can take several seconds.
    onMessage(null);
    setReportLoading(true);
    try {
      setReport(await getReport(c.campaign_id));
    } catch (e) {
      onMessage(e instanceof Error ? e.message : String(e));
    } finally {
      setReportLoading(false);
    }
  }

  return (
    <li className="flex flex-col gap-4 px-4 py-5 sm:px-6" data-testid="campaign" data-campaign-id={c.campaign_id}>
      <div className="campaign-grid grid grid-cols-[minmax(0,1fr)_auto] items-center gap-x-4 gap-y-3">
        <div className="min-w-0">
          <h2 className="font-semibold tracking-[-0.025em] [overflow-wrap:anywhere]">{c.name}</h2>
          <div
            className="mt-1 text-xs leading-relaxed text-muted-foreground"
            title={`Version ${c.version} · at most ${c.freq_cap_per_day} impressions per user per day`}
          >
            #{c.campaign_id} · {c.item_ids.length === 1 ? "Item" : "Items"}{" "}
            {c.item_ids.map((id, i) => (
              <span key={id}>
                {i > 0 && ", "}
                <Link href={`/items/${id}`} className="underline underline-offset-2 hover:text-foreground">
                  {id}
                </Link>
              </span>
            ))}
          </div>
        </div>
        <Badge
          className={cn(
            "h-6 gap-1.5 px-2.5 tracking-normal capitalize max-lg:justify-self-end",
            STATUS_STYLE[c.status],
          )}
        >
          <span className="size-1.5 rounded-full bg-current" />
          {c.status}
        </Badge>
        <div className="text-sm font-medium tabular-nums max-lg:col-start-2 max-lg:row-start-2 max-lg:text-right">
          <span className="block text-xs font-normal text-muted-foreground lg:hidden">Max CPC</span>
          {formatPrice(c.bid_cpc_cents)}
        </div>
        <SpendBar c={c} />
        <div className="flex items-center justify-end gap-1.5 max-lg:col-span-2">
          <Button
            variant={report ? "secondary" : "outline"}
            size="sm"
            disabled={reportLoading}
            aria-expanded={!!report}
            onClick={toggleReport}
            className="cursor-pointer gap-1.5 px-3 text-primary"
          >
            <ReportIcon />
            {reportLoading ? "Loading…" : report ? "Hide report" : "Report"}
            <ChevronIcon className={cn("size-3.5", report && "rotate-180")} />
          </Button>
          {!ended && (
            <Menu.Root>
              <Menu.Trigger
                aria-label={`Manage ${c.name}`}
                disabled={busy || !!editing}
                className="flex size-9 cursor-pointer items-center justify-center rounded-full text-muted-foreground hover:bg-muted focus-visible:outline-ring disabled:opacity-40"
              >
                <MoreIcon className="size-5" />
              </Menu.Trigger>
              <Menu.Portal>
                <Menu.Positioner align="end" sideOffset={5} collisionPadding={12} className="z-30">
                  <Menu.Popup className="w-44 rounded-2xl border bg-card p-1.5 text-sm shadow-float outline-none [&_[role=menuitem]]:cursor-pointer [&_[role=menuitem]]:rounded-xl [&_[role=menuitem]]:px-3 [&_[role=menuitem]]:py-2 [&_[role=menuitem]]:outline-none [&_[data-highlighted]]:bg-muted">
                    <Menu.Item
                      onClick={() => {
                        setBudget(centsToDollars(c.daily_budget_cents));
                        setBid(centsToDollars(c.bid_cpc_cents));
                        setEditing(c);
                      }}
                    >
                      Edit budget &amp; bid
                    </Menu.Item>
                    <Menu.Item
                      onClick={() =>
                        run(() => patchCampaign(c, { status: c.status === "active" ? "paused" : "active" }))
                      }
                    >
                      {c.status === "active" ? "Pause" : "Resume"}
                    </Menu.Item>
                    <Menu.Separator className="my-1 border-t" />
                    <Menu.Item
                      className="text-destructive"
                      onClick={() => {
                        if (window.confirm(`End “${c.name}”? An ended campaign cannot be resumed.`))
                          run(() => endCampaign(c));
                      }}
                    >
                      End campaign
                    </Menu.Item>
                  </Menu.Popup>
                </Menu.Positioner>
              </Menu.Portal>
            </Menu.Root>
          )}
        </div>
      </div>
      {editing && (
        <form
          className="flex flex-wrap items-end gap-3 rounded-2xl bg-background p-4"
          onSubmit={(e) => {
            e.preventDefault();
            save();
          }}
        >
          <label className="flex flex-col gap-1.5 text-xs text-muted-foreground">
            Daily budget ($)
            <Input className="w-28" inputMode="decimal" value={budget} onChange={(e) => setBudget(e.target.value)} />
          </label>
          <label className="flex flex-col gap-1.5 text-xs text-muted-foreground">
            Max CPC ($)
            <Input className="w-24" inputMode="decimal" value={bid} onChange={(e) => setBid(e.target.value)} />
          </label>
          <Button type="submit" disabled={busy}>
            Save
          </Button>
          <Button type="button" variant="ghost" disabled={busy} onClick={() => setEditing(null)}>
            Cancel
          </Button>
        </form>
      )}
      {report && <ReportView report={report} />}
    </li>
  );
}
