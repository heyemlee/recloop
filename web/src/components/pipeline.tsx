import { useState } from "react";

import { displayName, milliseconds, rankerName } from "@/lib/explorer";
import type { Debug, RecResponse, SourceDebug } from "@/lib/types";
import { cn } from "@/lib/utils";

import { ChevronIcon } from "./icons";

const stages = [
  ["user_context", "User context", "user_state_"],
  ["cache_get", "Candidate cache", "candidate_cache_"],
  ["recall", "Parallel retrieval", ""],
  ["rank", "Fusion & ranking", "rank_"],
  ["filter", "Filtering & diversity", ""],
  ["ads", "Ad auction", "ads_"],
  ["page_store", "Page storage", "pages_"],
  ["render", "Response", ""],
] as const;

type Stage = (typeof stages)[number][0];

const descriptions: Record<string, string> = {
  sasrec:
    "The Python model server runs SASRec in ONNX Runtime over recent activity, then searches a FAISS index for related products.",
  itemcf: "ItemCF looks up products that share shoppers with the seed items. Recent interactions carry more weight.",
  pop: "The popularity list ranks products by interaction count in the training data.",
  gen: "MiniOneRec generates candidates ahead of time. This step reads the saved list for the shopper.",
  text: "A pgvector search compares the current product’s title and features with other listings.",
};

function Source({ source: s, trace }: { source: SourceDebug; trace: Debug }) {
  // The Go fan-out also returns an empty OK result for inapplicable sources.
  const skipped = s.status === "skipped" || s.status === "circuit_open";
  const failed = !skipped && (s.error || (s.status && s.status !== "ok"));
  const inactive = !failed && !skipped && s.candidates === 0 && !s.version && s.took_ms === 0;
  const status =
    skipped || failed
      ? s.status?.replaceAll("_", " ") || "error"
      : inactive
        ? "Inactive"
        : s.weight <= 0
          ? "Zero weight"
          : `${s.candidates} items`;
  return (
    <details className="group/source border-t border-black/10">
      <summary className="flex cursor-pointer list-none items-center gap-2 py-3 text-xs tabular-nums [&::-webkit-details-marker]:hidden">
        <span
          className={cn(
            "size-1.5 shrink-0 rounded-full",
            failed ? "bg-destructive" : inactive || skipped || s.weight <= 0 ? "bg-neutral-400" : "bg-foreground",
          )}
        />
        <span className="mr-auto font-semibold">{displayName(s.source)}</span>
        <span className={cn("text-right capitalize text-muted-foreground", failed && "text-destructive")}>
          {status}
        </span>
        <span className="w-16 shrink-0 text-right">{skipped || inactive ? "—" : milliseconds(s.took_ms)}</span>
        <ChevronIcon className="size-3.5 shrink-0 transition-transform group-open/source:rotate-180" />
      </summary>
      <div className="space-y-1 pb-4 pl-3.5 text-xs leading-relaxed">
        <p>{descriptions[s.source]}</p>
        <p>
          RRF weight {s.weight}
          {s.version && ` · ${s.version}`}
        </p>
        {s.source === "gen" && trace.gen && (
          <p>
            Saved result · {trace.gen.status} · {trace.gen.ver}
          </p>
        )}
      </div>
    </details>
  );
}

const cacheMessages = {
  hit: "Redis returned the ranked candidates. This request skipped retrieval and ranking, then applied current filters.",
  miss: "Redis had no matching list. The service retrieved and ranked candidates for this request.",
  off: "The candidate cache is disabled.",
  skip: "The service skipped the cache lookup and computed a fresh list.",
  error: "The cache lookup failed. The service computed a fresh list.",
};

function StageDetails({ stage, resp, trace: d }: { stage: Stage; resp: RecResponse; trace: Debug }) {
  const cached = d.candidate_cache === "hit";
  switch (stage) {
    case "user_context":
      return resp.degraded.some((reason) => reason.startsWith("user_state_"))
        ? "Redis user state was unavailable. This response could not use shopping history."
        : `Redis supplied the shopper’s recent activity, purchases and previously seen products. The history window contains ${d.history?.length ?? 0} items.`;
    case "cache_get":
      return d.candidate_cache ? cacheMessages[d.candidate_cache] : "Cache status unavailable for this request.";
    case "recall":
      if (cached) return cacheMessages.hit;
      return (
        <>
          <p className="mb-3">Sources run in parallel. Select one to inspect how it retrieves candidates.</p>
          {d.sources?.length ? (
            d.sources.map((s) => <Source key={s.source} source={s} trace={d} />)
          ) : (
            <p>No source measurements returned.</p>
          )}
        </>
      );
    case "rank":
      if (cached) return cacheMessages.hit;
      return (
        <>
          <p>Weighted RRF merges the source lists. Each match contributes weight / (60 + rank).</p>
          <p className="mt-3 font-medium text-foreground">
            {d.candidates} candidates · {rankerName(resp)} order
          </p>
          {d.ranker === "lightgbm" && (
            <p className="mt-2">LightGBM reorders the merged list using source scores, ranks and product features.</p>
          )}
          {d.ranker === "deep" && (
            <p className="mt-2">
              The deep ranker combines feature crosses with attention over the shopper’s recent items.
            </p>
          )}
          {resp.degraded.some((reason) => reason.startsWith("rank_")) && (
            <p className="mt-2 text-amber-800">The model call failed or was skipped. The feed kept the RRF order.</p>
          )}
        </>
      );
    case "filter":
      return (
        <>
          <p>Excluded before display</p>
          <dl className="mt-2 grid grid-cols-[1fr_auto] gap-y-1 tabular-nums">
            <dt>Previously purchased</dt>
            <dd>{d.filters.bought}</dd>
            <dt>Seen in the last 24 hours</dt>
            <dd data-testid="filter-seen">{d.filters.seen}</dd>
            <dt>Sold out</dt>
            <dd>{d.filters.sold_out}</dd>
            <dt>Current item</dt>
            <dd>{d.filters.seed}</dd>
            <dt>Unknown product</dt>
            <dd>{d.filters.unknown}</dd>
          </dl>
          <p className="mt-3">
            {d.diversity_promotions} promoted for brand diversity · {d.backfill} popular items added to the stored
            list
          </p>
        </>
      );
    case "ads":
      return d.ads
        ? `Outcome · ${d.ads.outcome.replaceAll("_", " ")}. The auction selected ${d.ads.stats.winners} of ${d.ads.stats.candidates} eligible candidates. See Advertising for budget and frequency checks.`
        : "No auction details returned.";
    case "page_store":
      return resp.degraded.some((reason) => reason.startsWith("pages_"))
        ? "Page storage failed. Further pages are unavailable."
        : "The API stores the ordered list in Redis for ten minutes. Loading more items reads from this list.";
    case "render":
      return `The API returned ${resp.items.length} items on the first page. Each placement has an impression ID to link views and clicks.`;
  }
}

/** Stage times are elapsed durations. The API does not report start offsets. */
export function Pipeline({ resp, trace: d }: { resp: RecResponse; trace: Debug }) {
  const cached = d.candidate_cache === "hit";
  const [selected, select] = useState<Stage>(cached ? "cache_get" : "recall");
  const timing = d.stages_ms ?? {};
  return (
    <div className="grid gap-5 lg:grid-cols-[1.15fr_1fr]">
      <div className="min-w-0">
        <h3 className="mb-3 text-xs font-medium text-muted-foreground">Stage duration · first page</h3>
        {stages.map(([id, label, prefix]) => {
          const ms = timing[id];
          const skipped = cached && (id === "recall" || id === "rank");
          if (ms === undefined && !skipped && id !== "cache_get" && id !== "recall" && id !== "rank") return null;
          const issue = prefix
            ? resp.degraded.some((x) => x.startsWith(prefix))
            : id === "recall" && d.sources?.some((x) => x.status !== "ok" && x.status);
          const active = id === selected;
          const duration = skipped ? "Skipped" : ms !== undefined ? milliseconds(ms) : "—";
          return (
            <button
              key={id}
              type="button"
              aria-pressed={active}
              onClick={() => select(id)}
              className={cn(
                "flex min-h-10 w-full cursor-pointer items-center gap-2 rounded-xl px-2 text-left text-[13px] transition-colors focus-visible:outline-2 sm:gap-4 sm:px-3",
                active ? "bg-accent font-semibold text-accent-foreground" : "hover:bg-muted",
              )}
            >
              <span
                className={cn(
                  "size-2 shrink-0 rounded-full",
                  issue
                    ? "bg-amber-600"
                    : skipped || ms === undefined
                      ? "bg-neutral-300"
                      : active
                        ? "bg-action"
                        : "bg-muted-foreground",
                )}
              />
              <span className="w-36 shrink-0">{label}</span>
              <span className="h-1.5 flex-1 overflow-hidden rounded-full bg-black/5" aria-hidden="true">
                {ms !== undefined && d.took_ms > 0 && (
                  <span
                    className={cn(
                      "block h-full rounded-full",
                      issue ? "bg-amber-600" : active ? "bg-action" : "bg-muted-foreground/70",
                    )}
                    style={{ width: `${Math.min(100, (ms / d.took_ms) * 100)}%` }}
                  />
                )}
              </span>
              <span className="w-16 shrink-0 text-right text-xs tabular-nums">{duration}</span>
            </button>
          );
        })}
      </div>
      <section aria-live="polite" className="min-w-0 rounded-[20px] bg-muted p-5 [overflow-wrap:anywhere]">
        <h3 className="mb-2 text-base font-semibold tracking-[-0.03em]">
          {stages.find(([id]) => id === selected)?.[1]}
        </h3>
        <div className="text-sm leading-relaxed text-foreground/80">
          <StageDetails stage={selected} resp={resp} trace={d} />
        </div>
      </section>
    </div>
  );
}
