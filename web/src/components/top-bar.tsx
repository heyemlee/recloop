"use client";

import { usePathname } from "next/navigation";
import { useState } from "react";

import { useUser } from "@/lib/user";
import { cn } from "@/lib/utils";

import { AskBar } from "./ask-bar";
import { PhotoIcon, PulseIcon, StoreIcon, UserIcon } from "./icons";
import { MainNavigation } from "./main-navigation";

/** Both modes inspect the same feed. Only Explorer exposes raw user IDs. */
function Controls() {
  const { userId, setUserId, debug, setDebug, studio, setStudio } = useUser();
  const [custom, setCustom] = useState("");
  return (
    <div className="flex max-w-full flex-wrap-reverse items-center justify-center gap-2 max-lg:w-full max-lg:border-t max-lg:py-2 sm:gap-3 lg:ml-auto lg:justify-end">
      <button
        type="button"
        onClick={() => setStudio(!studio)}
        aria-label="Use illustrative photos"
        aria-pressed={studio}
        title={
          studio
            ? "Showing category illustrations where available. Switch to original photos."
            : "Show studio illustrations"
        }
        className="flex h-9 cursor-pointer items-center gap-1.5 rounded-full px-1 text-xs sm:gap-2 sm:px-3 font-medium text-muted-foreground transition-colors hover:bg-muted hover:text-brand focus-visible:outline-2"
      >
        <PhotoIcon className="hidden size-4 sm:block" />
        <span className="hidden sm:inline">{studio ? "Illustrative photos" : "Original photos"}</span>
        <span className="sm:hidden">{studio ? "Illustrations" : "Originals"}</span>
        <span
          className={cn(
            "flex h-4 w-7 items-center rounded-full px-0.5",
            studio ? "bg-action" : "bg-muted-foreground",
          )}
        >
          <span className={cn("size-3 rounded-full bg-white transition-transform", studio && "translate-x-3")} />
        </span>
      </button>
      {debug && (
        <form
          className="flex h-10 items-center gap-1.5 rounded-full border bg-card px-3 text-sm focus-within:border-ring"
          onSubmit={(e) => {
            e.preventDefault();
            if (/^\d+$/.test(custom) && Number.isSafeInteger(Number(custom))) setUserId(Number(custom));
            setCustom("");
          }}
        >
          <UserIcon className="size-4 text-muted-foreground" />
          <input
            className="w-20 outline-none placeholder:text-foreground"
            inputMode="numeric"
            placeholder={userId === null ? "user id" : `user ${userId}`}
            value={custom}
            onChange={(e) => setCustom(e.target.value)}
            aria-label="Switch to user id"
          />
        </form>
      )}
      <div role="group" aria-label="View mode" className="flex rounded-full bg-muted p-1">
        {[
          { name: "Storefront", inspect: false, Icon: StoreIcon },
          { name: "System Explorer", inspect: true, Icon: PulseIcon },
        ].map(({ name, inspect, Icon }) => (
          <button
            key={name}
            type="button"
            aria-pressed={debug === inspect}
            onClick={() => setDebug(inspect)}
            className={cn(
              "flex h-9 cursor-pointer items-center gap-1.5 rounded-full px-2 text-xs font-medium transition-colors focus-visible:outline-2 min-[410px]:px-3 sm:px-3.5 sm:text-[13px]",
              debug === inspect
                ? "bg-primary text-primary-foreground"
                : "text-muted-foreground hover:text-foreground",
            )}
          >
            <Icon className="hidden size-4 sm:block" /> {name}
          </button>
        ))}
      </div>
    </div>
  );
}

export function TopBar() {
  const pathname = usePathname();
  const item = pathname.startsWith("/items/");
  const store = pathname === "/" || item || pathname === "/chat";
  return (
    <>
      <header className="sticky top-0 z-20 border-b bg-card/95 backdrop-blur-md">
        <div className="mx-auto flex max-w-[1248px] flex-wrap items-center gap-x-4 px-4 sm:px-6">
          <MainNavigation pathname={pathname} />
          {store && <Controls />}
        </div>
      </header>
      {item && (
        <div className="px-4 sm:px-6">
          <AskBar className="mx-auto mt-6" />
        </div>
      )}
    </>
  );
}
