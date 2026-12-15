import { Dialog } from "@base-ui/react/dialog";

import { formatPrice } from "@/lib/api";
import { decodeEntities } from "@/lib/entities";
import { displayName, itemReason, scoreLabel } from "@/lib/explorer";
import type { RecItem, RecResponse } from "@/lib/types";
import { cn } from "@/lib/utils";

import { CloseIcon, HelpCircleIcon } from "./icons";
import { ProductImage } from "./product-image";

type Props = { rec: RecItem; resp: RecResponse; debug: boolean };

function RankingDetails({ rec, resp }: Omit<Props, "debug">) {
  const sponsored = rec.slot === "sponsored";
  const slot = resp.debug?.ads?.slots?.find((s) => s.pos === rec.position && s.item_id === rec.item_id);
  const label = scoreLabel(rec, resp);
  const layer = sponsored ? "ads" : resp.surface === "home" ? "rank" : "recall";
  const experiment = resp.experiments[layer];
  return (
    <div className="mt-7 space-y-6 border-t pt-6 text-sm">
      <div className="flex items-baseline justify-between gap-3">
        <h3 className="font-semibold">{sponsored ? "Ad auction" : "Ranking details"}</h3>
        <span className="text-muted-foreground">
          Item {rec.item_id} · Position #{rec.position}
        </span>
      </div>
      {sponsored ? (
        <dl className="grid grid-cols-2 gap-2">
          <dt>Campaign</dt>
          <dd className="text-right">{rec.campaign_id ?? "Unavailable"}</dd>
          {slot && (
            <>
              <dt>Auction CPC</dt>
              <dd className="text-right">{formatPrice(slot.price)}</dd>
              <dt>Predicted CTR</dt>
              <dd className="text-right">{(slot.pctr_ppm / 10000).toFixed(2)}%</dd>
            </>
          )}
        </dl>
      ) : (
        <div>
          <table className="w-full text-right tabular-nums">
            <thead className="text-xs text-muted-foreground">
              <tr>
                <th className="pb-2 text-left font-medium">Source</th>
                <th className="pb-2 font-medium">Rank</th>
                <th className="pb-2 font-medium">Source score</th>
              </tr>
            </thead>
            <tbody>
              {rec.sources.map((hit) => (
                <tr key={hit.source} className="border-t">
                  <th className="py-3 text-left font-medium">{displayName(hit.source)}</th>
                  <td>#{hit.rank}</td>
                  <td>{hit.source === "backfill" ? "—" : hit.score.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {label && (
            <div className="flex justify-between rounded-xl bg-muted px-3 py-3 font-semibold text-primary">
              <span>{label}</span>
              <span className="tabular-nums">{rec.score.toFixed(4)}</span>
            </div>
          )}
          {rec.sources.length > 1 && (
            <p className="mt-3 text-xs leading-relaxed text-muted-foreground">
              Each source uses its own scoring scale. Weighted RRF combines ranks before the final sort.
            </p>
          )}
        </div>
      )}
      <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-2.5 text-right text-xs [overflow-wrap:anywhere] [&_dt]:text-left [&_dt]:text-muted-foreground">
        {!sponsored && (
          <>
            <dt>Model bundle</dt>
            <dd>{resp.model_version}</dd>
          </>
        )}
        {experiment && (
          <>
            <dt className="capitalize">{layer} group</dt>
            <dd>
              {experiment.exp_id && `${experiment.exp_id} / `}
              {experiment.variant} · bucket {experiment.bucket}
            </dd>
          </>
        )}
        <dt>Degradation</dt>
        <dd>{resp.degraded.join(", ") || "None"}</dd>
      </dl>
    </div>
  );
}

/** Outside the product link so inspecting a placement never records a click. */
export function ItemExplanation({ rec, resp, photos, debug }: Props & { photos: string[] }) {
  const question = rec.slot === "sponsored" ? "Why this ad?" : "Why this item?";
  return (
    <Dialog.Root>
      <Dialog.Trigger className="mt-1 flex min-h-9 cursor-pointer items-center gap-1.5 self-start rounded-lg px-1 text-xs font-medium text-muted-foreground transition-colors hover:text-brand focus-visible:outline-2">
        <HelpCircleIcon className="size-3.5" /> {question}
      </Dialog.Trigger>
      <Dialog.Portal>
        <Dialog.Backdrop className="fixed inset-0 z-40 bg-black/25 transition-opacity duration-200 data-ending-style:opacity-0 data-starting-style:opacity-0 motion-reduce:transition-none" />
        <Dialog.Popup
          className={cn(
            "fixed z-50 max-w-[450px] overflow-y-auto overscroll-contain bg-card px-6 shadow-float outline-none sm:px-8",
            debug
              ? "inset-y-0 right-0 w-full pb-10 transition-transform duration-200 ease-out data-ending-style:translate-x-full data-starting-style:translate-x-full motion-reduce:transition-none"
              : "top-1/2 left-1/2 max-h-[calc(100dvh-2rem)] w-[calc(100%-2rem)] -translate-x-1/2 -translate-y-1/2 rounded-[28px] pb-7",
          )}
        >
          <div className="sticky top-0 flex items-center justify-between gap-3 bg-card py-5">
            <Dialog.Title className="text-xl font-semibold tracking-[-0.04em]">{question}</Dialog.Title>
            <Dialog.Close
              aria-label="Close explanation"
              className="flex size-10 cursor-pointer items-center justify-center rounded-full bg-muted hover:bg-border"
            >
              <CloseIcon className="size-5" />
            </Dialog.Close>
          </div>
          <div className="mb-5 flex items-center gap-4 rounded-[22px] bg-muted p-4">
            <ProductImage
              item={rec.item}
              sources={photos}
              className="size-20 shrink-0 rounded-xl bg-card object-contain p-1.5"
            />
            <div className="min-w-0">
              <p className="line-clamp-3 text-sm font-semibold [overflow-wrap:anywhere]">
                {decodeEntities(rec.item?.title ?? "Product")}
              </p>
              <p className="mt-1 text-sm text-muted-foreground">{formatPrice(rec.item?.price_cents)}</p>
            </div>
          </div>
          <Dialog.Description className="text-[15px] leading-relaxed text-foreground/85 [overflow-wrap:anywhere]">
            {itemReason(rec, resp)}
          </Dialog.Description>
          {debug && <RankingDetails rec={rec} resp={resp} />}
        </Dialog.Popup>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
