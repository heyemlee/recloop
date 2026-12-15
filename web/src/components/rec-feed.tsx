"use client";

import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";

import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { getRecommendations } from "@/lib/api";
import { newEvent, sendNow } from "@/lib/events";
import { distinctPhotoSources } from "@/lib/product-photo";
import type { Item, RecItem, RecResponse } from "@/lib/types";
import { useUser } from "@/lib/user";

import { DebugPanel } from "./debug-panel";
import { DebugShopper } from "./debug-shopper";
import { ItemTile } from "./item-tile";

const HOME_GRID = "grid grid-cols-2 gap-x-3 gap-y-5 sm:grid-cols-3 sm:gap-x-4 md:grid-cols-4 lg:grid-cols-6";
const SIMILAR_GRID =
  "grid grid-cols-[repeat(auto-fill,minmax(min(100%,138px),1fr))] gap-x-3 gap-y-6 sm:grid-cols-[repeat(auto-fill,minmax(182px,1fr))] sm:gap-x-4 sm:gap-y-8";

/** A recommendation list (home feed or "similar items"), with paging and the debug panel. */
export function RecFeed({
  surface,
  itemId,
  currentItem,
  limit,
  title,
  header,
}: {
  surface: "home" | "item";
  itemId?: number;
  currentItem?: Item | null;
  limit: number;
  title: string;
  /** Drawn above the list from its first page (the home page's hero). */
  header?: (feed: { items: RecItem[]; photos: string[][]; onOpen: (rec: RecItem) => void }) => React.ReactNode;
}) {
  const { userId, debug } = useUser();
  const router = useRouter();
  const grid = surface === "home" ? HOME_GRID : SIMILAR_GRID;
  // Results are keyed by the request parameters; a change of user or item starts over.
  const key = `${userId}|${surface}|${itemId}|${limit}`;
  const [state, setState] = useState<{ key: string; pages: RecResponse[]; error: string | null }>({
    key: "",
    pages: [],
    error: null,
  });
  const [moreLoading, setMoreLoading] = useState(false);

  useEffect(() => {
    if (userId === null) return;
    let cancelled = false;
    getRecommendations({ userId, surface, itemId, limit })
      .then((r) => !cancelled && setState({ key, pages: [r], error: null }))
      .catch((e) => !cancelled && setState({ key, pages: [], error: String(e) }));
    return () => {
      cancelled = true;
    };
  }, [key, userId, surface, itemId, limit]);

  const current = state.key === key ? state : null;
  const pages = current?.pages ?? [];
  const error = current?.error ?? null;
  const loading = current === null || moreLoading;
  const first = pages[0];
  const last = pages[pages.length - 1];
  const items = pages.flatMap((p) => p.items);
  const photos = distinctPhotoSources(pages.map((page) => page.items.map((rec) => rec.item)), currentItem);

  async function loadMore() {
    if (!last?.next_cursor || userId === null) return;
    setMoreLoading(true);
    try {
      const r = await getRecommendations({ userId, surface, cursor: last.next_cursor, limit });
      setState((s) => (s.key === key ? { ...s, pages: [...s.pages, r] } : s));
    } catch (e) {
      setState((s) => (s.key === key ? { ...s, error: String(e) } : s));
    } finally {
      setMoreLoading(false);
    }
  }

  async function open(rec: RecItem) {
    if (userId !== null) {
      // A sponsored slot's click carries its ad_token: billing charges it (design §9.3).
      const ev = newEvent("click", userId, rec.item_id, {
        impressionId: rec.impression_id,
        adToken: rec.ad_token,
        props: { surface, position: rec.position, source: rec.source, slot: rec.slot },
      });
      // Wait (briefly) for the click to be stored, so the next page already reflects it.
      await sendNow(ev, 1500).catch(() => undefined);
    }
    router.push(`/items/${rec.item_id}`);
  }

  return (
    <>
      {header?.({ items: first?.items ?? [], photos, onOpen: open })}
      <section className="flex flex-col gap-4" data-testid={`feed-${surface}`} data-request-id={first?.request_id}>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-[22px] leading-tight font-semibold tracking-[-0.04em] text-primary">{title}</h2>
          {debug && first && (
            <span className="text-xs text-muted-foreground">
              {items.length} items · {first.surface === "home" ? "Home feed" : "Similar items"}
            </span>
          )}
        </div>
        {debug && first && <DebugPanel key={first.request_id} resp={first} />}
        {debug && !first && error && <DebugShopper />}
        {error && <p className="text-sm text-destructive">Could not load recommendations: {error}</p>}
        {!first && loading && (
          <div className={grid}>
            {Array.from({ length: limit }, (_, i) => (
              <Skeleton key={i} className="aspect-square rounded-[20px]" />
            ))}
          </div>
        )}
        {first && (
          <div className={grid} data-testid="product-grid">
            {items.map((rec, i) => (
              <ItemTile
                key={rec.impression_id}
                rec={rec}
                photos={photos[i]}
                userId={userId}
                debug={debug}
                resp={first}
                onOpen={open}
              />
            ))}
          </div>
        )}
        {last?.next_cursor && (
          <div className="flex justify-center pt-4">
            <Button
              variant="outline"
              className="h-12 px-7 text-base shadow-pill"
              onClick={loadMore}
              disabled={loading}
            >
              {loading ? "Loading…" : "Load more"}
            </Button>
          </div>
        )}
      </section>
    </>
  );
}
