"use client";

import { Popover } from "@base-ui/react/popover";
import { useEffect, useRef } from "react";

import { useUser } from "@/lib/user";
import { cn } from "@/lib/utils";

import { CategoryIcon, ChevronIcon, UserIcon } from "./icons";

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

/**
 * Whose feed this is: one pill per demo user, named after the category the user bought most.
 * A user chosen by id (the top bar) who is not one of them gets a pill of their own.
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
      {shopper && (
        <Popover.Root key={shopper.user_id}>
          <Popover.Trigger className="flex h-10 shrink-0 cursor-pointer items-center gap-1.5 rounded-lg text-[13px] text-muted-foreground hover:text-foreground focus-visible:outline-2">
            <UserIcon />
            <span className="max-sm:sr-only">Shopper profile</span>
            <ChevronIcon className="size-3.5" />
          </Popover.Trigger>
          <Popover.Portal>
            <Popover.Positioner sideOffset={6} collisionPadding={16} className="z-30">
              <Popover.Popup className="w-[min(340px,calc(100vw-2rem))] rounded-2xl border bg-popover p-5 text-sm shadow-card outline-none">
                <Popover.Title className="font-semibold text-foreground">
                  {shopper.category
                    ? `${shortName(shopper.category)} shopper · ${shopper.history_len} past items`
                    : "New shopper · No starting history"}
                </Popover.Title>
                <Popover.Description className="mt-1 text-muted-foreground">
                  {shopper.category
                    ? `Top interest · ${shopper.category}`
                    : "This profile starts with popular items."}
                </Popover.Description>
                {shopper.recent?.length > 0 && (
                  <ul className="mt-3 list-disc space-y-1 pl-4 text-[13px] text-muted-foreground">
                    {shopper.recent.map((title, i) => (
                      <li key={i} className="[overflow-wrap:anywhere]">
                        {title}
                      </li>
                    ))}
                  </ul>
                )}
              </Popover.Popup>
            </Popover.Positioner>
          </Popover.Portal>
        </Popover.Root>
      )}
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
