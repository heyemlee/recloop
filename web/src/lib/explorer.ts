import { decodeEntities } from "./entities";
import type { RecItem, RecResponse } from "./types";

const names: Record<string, string> = {
  sasrec: "SASRec",
  itemcf: "ItemCF",
  pop: "Popularity",
  text: "Text similarity",
  gen: "MiniOneRec",
  backfill: "Popular backfill",
  rrf: "RRF",
  lightgbm: "LightGBM",
  deep: "Deep ranker",
};

export const displayName = (key: string) => names[key] ?? key;

// The API omits ranker for item pages and bundles without a learned model.
// Both use RRF. A response without a trace gives no evidence of the ranking method.
export function rankerName(resp: RecResponse) {
  return resp.debug ? displayName(resp.debug.ranker || "rrf") : "Unknown";
}

export function scoreLabel(rec: RecItem, resp: RecResponse) {
  if (rec.slot === "sponsored" || rec.source === "backfill") return null;
  const name = rankerName(resp);
  return name === "Unknown" ? "Ranking score" : `${name} score`;
}

export function itemReason(rec: RecItem, resp: RecResponse) {
  if (rec.slot === "sponsored") return "An advertiser won this sponsored placement in the auction.";
  if (rec.source === "backfill") return "A popular choice added to fill an open spot in your recommendations.";
  if (resp.surface === "item") {
    if (rec.sources.some((hit) => hit.source === "text")) {
      return "Its title and features are similar to the product you’re viewing.";
    }
    return "Shoppers who interacted with the product you’re viewing also showed interest in this one.";
  }
  const via = rec.sources.find((hit) => hit.source === "itemcf")?.via;
  const seed = resp.debug?.history?.find((entry) => entry.item_id === via);
  if (seed)
    return `Shoppers interested in “${decodeEntities(seed.title)}” from your recent history also showed interest in this item.`;
  if (rec.sources.some((hit) => hit.source === "sasrec" || hit.source === "gen" || hit.source === "itemcf")) {
    return "This item matches patterns in your recent shopping activity.";
  }
  if (rec.source === "pop") return "This item is popular with other shoppers.";
  return "This item was selected for your feed.";
}

export function milliseconds(ms: number) {
  return ms > 0 && ms < 0.1 ? "<0.1 ms" : `${ms.toFixed(1)} ms`;
}

// Project just the diagnostic fields. Both items and auction slots can carry signed tokens.
export function traceJSON(resp: RecResponse) {
  const { request_id, surface, model_version, config_version, experiments, degraded, debug } = resp;
  const ads = debug?.ads;
  return JSON.stringify(
    {
      request_id,
      surface,
      model_version,
      config_version,
      experiments,
      degraded,
      debug: {
        ...debug,
        ads: ads && {
          ...ads,
          slots:
            ads.slots?.map(({ pos, campaign_id, item_id, price, pctr_ppm }) => ({
              pos,
              campaign_id,
              item_id,
              price,
              pctr_ppm,
            })) ?? null,
        },
      },
    },
    null,
    2,
  );
}
