"use client";

import { Popover } from "@base-ui/react/popover";
import { useEffect, useRef, useState } from "react";

import { decodeEntities } from "@/lib/entities";
import { distinctPhotoSources } from "@/lib/product-photo";
import type { DemoUser } from "@/lib/types";
import { useUser } from "@/lib/user";
import { cn } from "@/lib/utils";

import { CategoryIcon, ChevronIcon, UserIcon } from "./icons";
import { ProductImage } from "./product-image";

const PILL =
  "flex h-10 shrink-0 cursor-pointer items-center gap-1.5 rounded-full border px-3 text-[13px] font-medium tracking-[-0.015em] transition-colors focus-visible:outline-2";

/**
 * A category's name as a pill: its first term, without the generic last word ("Writing &
 * Correction Supplies" -> "Writing", "Desk Accessories & Workspace Organizers" -> "Desk",
 * "Printer Ink & Toner" -> "Printer Ink"). The full name is in the pill's tooltip.
 */
function shortName(category: string): string {
  const first = category.split(/,| & /)[0].trim();
  return first.replace(/ (Products|Supplies|Accessories)$/, "") || category;
}

// Demo history contains listing titles only. These small illustrations cover products
// without a shared catalog illustration. Keep the original title for the expanded row.
const HISTORY_PHOTOS = [
  "invisible tape", "keyboard drawer", "mini sorter", "replacement blades", "thermal ribbon",
  "writing pad", "envelope moistener", "lanyards", "file jacket",
];

function activityName(title: string) {
  // Keep the product name even when the listing leads with model numbers or pack sizes.
  const product = title.match(
    /\b(invisible tape|cordless phone|keyboard drawer|file folder|replacement blades|desk (?:supplies )?organizer|ink cartridge|thermal ribbon refill|dry erase markers|copy paper|writing pad|ballpoint pens|pencil cup|tinted envelopes|envelope moistener|blue lanyards|erasable gel pens)\b/i,
  );
  if (product && product.index) {
    const brand = title.match(/^(?:Quality Park|DG Collection|\S+)/i)?.[0];
    return `${brand} ${product[0]}`;
  }
  return title.split(/, | \(| - | with | for /i)[0] || title;
}

function RecentActivity({ titles }: { titles: string[] }) {
  const [expanded, setExpanded] = useState<number | null>(null);
  const expandedRow = useRef<HTMLButtonElement>(null);
  // `title` stays as sent (productPhoto decodes it itself); the row reads `shown`, its HTML
  // entities decoded.
  const items = titles.slice(0, 3).map((title) => {
    const shown = decodeEntities(title);
    const photo = HISTORY_PHOTOS.find((phrase) => shown.toLowerCase().includes(phrase));
    return { title, shown, image_url: photo ? `/studio/${photo.replaceAll(" ", "-")}.webp` : undefined };
  });
  const photos = distinctPhotoSources([items]);

  useEffect(() => {
    // On short screens the popup scrolls independently of the feed.
    expandedRow.current?.scrollIntoView({ block: "nearest" });
  }, [expanded]);

  return (
    <div className="mt-4 border-t pt-3.5">
      <h3 className="mb-1.5 text-xs font-medium text-muted-foreground">Recent activity</h3>
      <ul>
        {items.map((item, index) => {
          const { shown } = item;
          const name = activityName(shown);
          const open = expanded === index;
          const expandable = name !== shown || shown.length > 32;
          const content = (
            <>
              <span className="grid size-11 shrink-0 place-items-center rounded-xl bg-background p-1">
                <ProductImage item={item} sources={photos[index]} className="size-9 object-contain mix-blend-multiply" />
                <span className="hidden text-muted-foreground only:block">
                  <CategoryIcon category="Other" className="size-5" />
                </span>
              </span>
              <span className={cn("min-w-0 flex-1 [overflow-wrap:anywhere]", !open && expandable && "line-clamp-2")}>
                {open ? shown : name}
              </span>
            </>
          );
          return (
            <li key={index} className="text-[13px] leading-5 font-medium">
              {expandable ? (
                <button
                  ref={open ? expandedRow : null}
                  type="button"
                  aria-expanded={open}
                  onClick={() => setExpanded(open ? null : index)}
                  className="-mx-2 flex w-[calc(100%+1rem)] scroll-my-3 cursor-pointer items-center gap-3 rounded-xl px-2 py-1.5 text-left transition-colors hover:bg-muted/70 focus-visible:outline-2"
                >
                  {content}
                  <ChevronIcon className={cn("size-3.5 shrink-0 text-muted-foreground", open && "rotate-180")} />
                </button>
              ) : (
                <div className="flex items-center gap-3 py-1.5">{content}</div>
              )}
            </li>
          );
        })}
      </ul>
    </div>
  );
}

function ShopperProfile({ shopper }: { shopper: DemoUser }) {
  const { category, history_len: count, recent } = shopper;
  return (
    <Popover.Root>
      <Popover.Trigger className="group flex h-10 shrink-0 cursor-pointer items-center gap-1.5 rounded-lg text-[13px] text-muted-foreground hover:text-foreground focus-visible:outline-2 aria-expanded:text-brand">
        <UserIcon />
        <span className="max-sm:sr-only">Shopper profile</span>
        <ChevronIcon className="size-3.5 group-aria-expanded:rotate-180" />
      </Popover.Trigger>
      <Popover.Portal>
        <Popover.Positioner align="start" sideOffset={8} collisionPadding={16} className="z-30">
          <Popover.Popup className="max-h-[var(--available-height)] w-[min(360px,calc(100vw-2rem))] overflow-y-auto overscroll-contain rounded-[22px] border bg-popover p-5 text-sm shadow-float outline-none">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <Popover.Title className="text-lg leading-tight font-semibold tracking-[-0.035em] text-primary">
                {category ? `${shortName(category)} shopper` : "New shopper"}
              </Popover.Title>
              <span className="rounded-full bg-muted px-2.5 py-1 text-xs font-medium text-muted-foreground tabular-nums">
                {count} past {count === 1 ? "item" : "items"}
              </span>
            </div>
            <Popover.Description className="mt-4 flex items-center gap-3">
              <span className="grid size-10 shrink-0 place-items-center rounded-full bg-accent text-brand">
                <CategoryIcon category={category} className="size-5" />
              </span>
              {category ? (
                <span>
                  <span className="block text-xs text-muted-foreground">Top interest</span>
                  <span className="mt-0.5 block font-medium text-primary">{category}</span>
                </span>
              ) : (
                <span className="text-muted-foreground">This profile starts with popular items.</span>
              )}
            </Popover.Description>
            {recent?.length > 0 && <RecentActivity titles={recent} />}
          </Popover.Popup>
        </Popover.Positioner>
      </Popover.Portal>
    </Popover.Root>
  );
}

/**
 * Whose feed this is: one pill per demo user, named after the category the user bought most.
 * A user chosen by ID (the debug panel) who is not one of them gets a pill of their own.
 */
export function UserPills() {
  const { userId, setUserId, demoUsers, debug } = useUser();
  const shopper = demoUsers.find((u) => u.user_id === userId);
  const selected = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    const pill = selected.current;
    const strip = pill?.parentElement;
    if (!pill || !strip) return;
    // Scroll only the profile strip, leaving the page's vertical position alone.
    const { left, right } = pill.getBoundingClientRect();
    const bounds = strip.getBoundingClientRect();
    if (left < bounds.left || right > bounds.right) {
      strip.scrollLeft += (left + right - bounds.left - bounds.right) / 2;
    }
  }, [shopper]);

  return (
    <div className="flex w-full items-center justify-center gap-2 sm:gap-3">
      {shopper && <ShopperProfile key={shopper.user_id} shopper={shopper} />}
      <div
        data-testid="user-pills"
        role="group"
        aria-label="Shopper profiles"
        className="flex min-w-0 items-center gap-2 overflow-x-auto px-0.5 py-0.5"
      >
        {!shopper && userId !== null && (
          <span className={cn(PILL, "border-brand/25 bg-accent text-accent-foreground")}>
            <UserIcon />
            {debug ? `User ${userId}` : "Custom shopper"}
          </span>
        )}
        {demoUsers.map((u) => {
          const active = u.user_id === userId;
          return (
            <button
              key={u.user_id}
              ref={active ? selected : null}
              type="button"
              aria-pressed={active}
              title={`${u.category ?? "New shopper"} · ${u.history_len} items in the starting history${debug ? ` · user ${u.user_id}` : ""}`}
              onClick={() => setUserId(u.user_id)}
              className={cn(
                PILL,
                active
                  ? "border-brand/25 bg-accent text-accent-foreground"
                  : "bg-card hover:border-input hover:bg-muted",
              )}
            >
              <CategoryIcon
                category={u.category}
                className={cn("size-4", active ? "text-brand" : "text-muted-foreground")}
              />
              <span className="max-w-40 truncate">{u.category ? shortName(u.category) : "New shopper"}</span>
            </button>
          );
        })}
      </div>
    </div>
  );
}
