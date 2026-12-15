"use client";

import { Tabs } from "@base-ui/react/tabs";
import { useId, useState } from "react";

import { formatPrice } from "@/lib/api";
import { decodeEntities } from "@/lib/entities";
import { displayName, milliseconds, rankerName, traceJSON } from "@/lib/explorer";
import type { AdsDebug, Debug, RecResponse } from "@/lib/types";
import { cn } from "@/lib/utils";

import { DebugShopper } from "./debug-shopper";
import { ChevronIcon, PulseIcon } from "./icons";
import { Pipeline } from "./pipeline";

const sections = ["Pipeline", "User context", "Experiments", "Advertising", "Raw data"];

function UserContext({ trace, unavailable }: { trace: Debug; unavailable: boolean }) {
  return (
    <>
      <h3 className="mb-4 font-medium">
        Shopper {trace.user_id} · History version <span data-testid="hv">{trace.hv}</span>
      </h3>
      <p className="mb-3 text-sm text-muted-foreground">
        {unavailable
          ? "History unavailable for this request."
          : trace.history?.length
            ? "Recent activity from Redis, newest first."
            : "This shopper has no recorded history yet."}
      </p>
      <ol data-testid="history" className="divide-y text-sm">
        {trace.history?.map((h, index) => (
          <li key={index} data-item-id={h.item_id} className="flex items-baseline gap-4 py-2.5">
            <span className="w-10 shrink-0 font-mono text-xs text-muted-foreground">{h.item_id}</span>
            <span>{decodeEntities(h.title)}</span>
          </li>
        ))}
      </ol>
    </>
  );
}

function Experiments({ resp }: { resp: RecResponse }) {
  return (
    <>
      <p className="text-sm text-muted-foreground">
        Config {resp.config_version} · Model{" "}
        <span data-testid="model-version" className="font-mono text-xs">
          {resp.model_version}
        </span>
      </p>
      <ul className="mt-4 divide-y text-sm">
        {Object.entries(resp.experiments).map(([layer, a]) => (
          <li
            key={layer}
            data-testid={`exp-${layer}`}
            className="grid grid-cols-2 gap-2 py-3 sm:grid-cols-[1fr_2fr_1fr_1fr]"
          >
            <span className="font-semibold capitalize">{layer}</span>
            <span>{a.exp_id || "Default"}</span>
            <span>{a.variant}</span>
            <span className="text-muted-foreground">Bucket {a.bucket}</span>
          </li>
        ))}
      </ul>
      <div className="mt-4 flex flex-wrap gap-2">
        <h3 className="mr-2 py-1 text-sm font-medium">RRF weights</h3>
        {Object.entries(resp.debug?.rrf_weights ?? {}).map(([source, weight]) => (
          <span key={source} className="rounded-md bg-muted px-2 py-1 text-xs">
            {displayName(source)} · {weight}
          </span>
        ))}
      </div>
    </>
  );
}

function Advertising({ ads }: { ads?: AdsDebug }) {
  if (!ads) return <p className="text-sm text-muted-foreground">This request did not include an ad auction.</p>;
  const s = ads.stats;
  return (
    <div data-testid="debug-ads" className="space-y-4 text-sm">
      <h3 className="font-semibold">Auction outcome · {ads.outcome.replaceAll("_", " ")}</h3>
      <dl className="grid gap-x-8 sm:grid-cols-2 lg:grid-cols-3">
        {Object.entries({
          "Active campaigns": s.campaigns,
          "In flight": s.in_flight,
          "Eligible candidates": s.candidates,
          "No eligible item": s.no_item,
          "Stopped by budget": s.budget,
          "Frequency capped": s.freq_cap,
          "Held by pacing": s.pacing,
          "Auction winners": s.winners,
          "Safety margin": `${ads.policy.safety_margin_clicks} clicks`,
        }).map(([label, value]) => (
          <div key={label} className="flex justify-between gap-3 border-b py-2">
            <dt className="text-muted-foreground">{label}</dt>
            <dd className="font-medium">{value}</dd>
          </div>
        ))}
      </dl>
      <p>
        Pacing {ads.policy.pacing ? "on" : "off"} · Minimum predicted CTR {(ads.policy.min_pctr * 100).toFixed(2)}%
      </p>
      {ads.slots?.map((slot) => (
        <p key={slot.pos} className="rounded-xl bg-muted px-3 py-2">
          Slot #{slot.pos} · Campaign {slot.campaign_id} · Item {slot.item_id} · {formatPrice(slot.price)} per click
        </p>
      ))}
    </div>
  );
}

/** All tabs describe the same first-page request, including after cursor pagination. */
export function DebugPanel({ resp }: { resp: RecResponse }) {
  const [open, setOpen] = useState(false);
  const panelId = useId();
  const d = resp.debug;
  const degraded = resp.degraded.length > 0;
  const metrics = [
    ["Latency", d ? milliseconds(d.took_ms) : "—"],
    ["Candidates", d?.candidates ?? "—"],
    ["Ranker", resp.degraded.includes("static_popular") ? "Popularity" : rankerName(resp)],
    ["Cache", d?.candidate_cache?.toUpperCase() ?? "—"],
  ];
  return (
    <section
      data-testid="debug-panel"
      aria-label="Recommendation request"
      className="min-w-0 rounded-[20px] border bg-card px-5 shadow-pill sm:px-6"
    >
      <div className="flex flex-wrap items-center justify-between gap-4 py-4 sm:gap-6">
        <DebugShopper />
        <dl className="grid w-full grid-cols-2 gap-4 sm:grid-cols-5 sm:max-lg:order-last lg:w-auto lg:flex-1">
          {metrics.map(([label, value]) => (
            <div key={label} className="min-w-0">
              <dt className="text-xs font-medium text-muted-foreground">{label}</dt>
              <dd
                data-testid={label === "Ranker" ? "ranker" : undefined}
                className="mt-1 text-base font-semibold tracking-[-0.035em] tabular-nums"
              >
                {value}
              </dd>
            </div>
          ))}
          <div className="max-sm:col-span-2 max-sm:flex max-sm:items-center max-sm:gap-3">
            <dt className="text-xs font-medium text-muted-foreground">Status</dt>
            <dd
              className={cn(
                "flex items-center gap-2 text-sm font-semibold sm:mt-1 sm:h-6",
                degraded && "text-amber-800",
              )}
            >
              <span className="size-2 rounded-full bg-current" />
              {degraded ? "Degraded" : "Healthy"}
            </dd>
          </div>
        </dl>
        <button
          type="button"
          aria-expanded={open}
          aria-controls={panelId}
          onClick={() => setOpen(!open)}
          className="flex h-10 cursor-pointer items-center justify-center gap-2 rounded-full bg-brand/7 px-4 text-[13px] font-semibold text-brand transition-colors hover:bg-brand/12 focus-visible:outline-2 max-sm:w-full"
        >
          <PulseIcon /> {open ? "Hide details" : "Explore pipeline"}
          <ChevronIcon className={cn("size-4 transition-transform", open && "rotate-180")} />
        </button>
      </div>
      {degraded && (
        <p className="pb-4 text-sm text-amber-800 [overflow-wrap:anywhere]">{resp.degraded.join(" · ")}</p>
      )}
      <div id={panelId} hidden={!open}>
        {open &&
          (d ? (
            <Tabs.Root defaultValue="Pipeline" className="min-w-0 border-t pb-5 [overflow-wrap:anywhere]">
              <Tabs.List aria-label="Request details" className="mb-5 flex flex-wrap gap-x-5 border-b">
                {sections.map((name) => (
                  <Tabs.Tab
                    key={name}
                    value={name}
                    className="cursor-pointer border-b-2 border-transparent py-3 text-[13px] font-medium text-muted-foreground hover:text-foreground focus-visible:outline-2 data-active:border-brand data-active:text-brand"
                  >
                    {name}
                  </Tabs.Tab>
                ))}
              </Tabs.List>
              <Tabs.Panel value="Pipeline">
                <Pipeline resp={resp} trace={d} />
              </Tabs.Panel>
              <Tabs.Panel value="User context">
                <UserContext trace={d} unavailable={resp.degraded.some((x) => x.startsWith("user_state_"))} />
              </Tabs.Panel>
              <Tabs.Panel value="Experiments">
                <Experiments resp={resp} />
              </Tabs.Panel>
              <Tabs.Panel value="Advertising">
                <Advertising ads={d.ads} />
              </Tabs.Panel>
              <Tabs.Panel value="Raw data">
                <p className="mb-3 text-xs text-muted-foreground">
                  First-page trace · Product payloads, signed tokens and cursors omitted
                </p>
                <pre
                  tabIndex={0}
                  className="max-h-96 overflow-auto rounded-2xl bg-muted p-4 text-xs leading-relaxed tracking-normal whitespace-pre-wrap"
                >
                  {traceJSON(resp)}
                </pre>
              </Tabs.Panel>
            </Tabs.Root>
          ) : (
            <p className="pb-5 text-sm">This response has no request trace.</p>
          ))}
      </div>
    </section>
  );
}
