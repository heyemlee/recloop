"use client";

import Link from "next/link";
import { useEffect, useRef } from "react";

import { formatPrice } from "@/lib/api";
import { decodeEntities } from "@/lib/entities";
import { trackImpression } from "@/lib/events";
import { displayName, scoreLabel } from "@/lib/explorer";
import type { RecItem, RecResponse } from "@/lib/types";

import { ItemExplanation } from "./item-explanation";
import { ProductImage } from "./product-image";

/** Reports an impression once the tile is at least 50% visible for 1 second (design §7.1). */
export function useImpression(
  ref: React.RefObject<HTMLElement | null>,
  userId: number | null,
  itemId: number,
  impressionId: string,
  adToken?: string,
) {
  useEffect(() => {
    const el = ref.current;
    if (!el || userId === null) return;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const obs = new IntersectionObserver(
      (entries) => {
        for (const e of entries) {
          if (e.intersectionRatio >= 0.5) {
            timer ??= setTimeout(() => {
              trackImpression(userId, itemId, impressionId, adToken);
              obs.disconnect();
            }, 1000);
          } else if (timer !== undefined) {
            clearTimeout(timer);
            timer = undefined;
          }
        }
      },
      { threshold: [0, 0.5, 1] },
    );
    obs.observe(el);
    return () => {
      obs.disconnect();
      if (timer !== undefined) clearTimeout(timer);
    };
  }, [ref, userId, itemId, impressionId, adToken]);
}

export function ItemTile({
  rec,
  photos,
  userId,
  debug,
  resp,
  onOpen,
}: {
  rec: RecItem;
  photos: string[];
  userId: number | null;
  debug: boolean;
  resp: RecResponse;
  onOpen: (rec: RecItem) => void;
}) {
  const ref = useRef<HTMLDivElement>(null);
  useImpression(ref, userId, rec.item_id, rec.impression_id, rec.ad_token);
  const it = rec.item;
  const sponsored = rec.slot === "sponsored";
  const label = scoreLabel(rec, resp);

  return (
    <div
      ref={ref}
      data-testid="rec-tile"
      data-item-id={rec.item_id}
      data-slot={rec.slot}
      data-sources={rec.sources.map((h) => h.source).join(",")}
      data-via={rec.sources
        .filter((h) => h.source === "itemcf" && h.via !== undefined)
        .map((h) => h.via)
        .join(",")}
      className="flex min-w-0 flex-col"
    >
      <Link
        href={`/items/${rec.item_id}`}
        onClick={(e) => {
          e.preventDefault();
          onOpen(rec);
        }}
        className="group flex flex-1 flex-col gap-2.5"
      >
        <div className="relative flex aspect-square items-center justify-center overflow-hidden rounded-[18px] border border-border/70 bg-card transition-shadow group-hover:shadow-card">
          <ProductImage
            item={it}
            sources={photos}
            lazy
            placeholder
            className="absolute inset-[12%] size-[76%] object-contain motion-safe:transition-transform motion-safe:duration-300 motion-safe:group-hover:scale-[1.05]"
          />
          {sponsored && (
            <span
              data-testid="sponsored-label"
              className="absolute top-2.5 left-2.5 rounded-lg border bg-card px-2 py-1 text-[11px] font-medium tracking-normal text-muted-foreground"
            >
              {rec.label ?? "Sponsored"}
            </span>
          )}
          {debug && (
            <span className="absolute bottom-2.5 left-2.5 rounded-xl bg-muted px-2 py-1 text-[11px] font-medium tracking-normal text-muted-foreground tabular-nums">
              #{rec.position}
            </span>
          )}
        </div>
        <div className="flex flex-col gap-1 px-1">
          <div className="line-clamp-2 min-h-[2lh] text-sm leading-[1.35] font-medium [overflow-wrap:anywhere]">
            {decodeEntities(it?.title ?? `Item ${rec.item_id}`)}
          </div>
          <div className="text-sm leading-[1.35] text-muted-foreground [overflow-wrap:anywhere]">
            {it?.brand ? `${it.brand} · ` : ""}
            <span className="font-semibold text-primary">{formatPrice(it?.price_cents)}</span>
          </div>
        </div>
      </Link>
      {debug && (
        <div data-testid="tile-debug" className="mt-3 space-y-2 px-1 text-xs tracking-normal">
          {sponsored ? (
            <p className="text-muted-foreground">Campaign {rec.campaign_id}</p>
          ) : (
            <div className="flex flex-wrap gap-1">
              {rec.sources.map((hit) => (
                <span key={hit.source} className="rounded-md bg-secondary px-1.5 py-1 font-medium text-foreground">
                  {displayName(hit.source)}
                </span>
              ))}
            </div>
          )}
          {label && (
            <p className="text-muted-foreground">
              {label} <span className="font-mono text-foreground">{rec.score.toFixed(4)}</span>
            </p>
          )}
        </div>
      )}
      <ItemExplanation rec={rec} resp={resp} photos={photos} debug={debug} />
    </div>
  );
}
