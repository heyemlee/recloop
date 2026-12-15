"use client";

import { usePathname, useRouter } from "next/navigation";
import { useRef } from "react";

import { ArrowLeftIcon } from "./icons";

// Only step back within this app. A new tab or external entry should open Home instead.
function hasInternalPreviousPage(entryPath: string, pathname: string) {
  const { navigation } = window as Window & {
    navigation?: {
      currentEntry: { index: number } | null;
      entries(): NavigationHistoryEntry[];
    };
  };
  if (navigation?.currentEntry && navigation.currentEntry.index >= 0) {
    const previous = navigation.entries()[navigation.currentEntry.index - 1];
    if (previous?.sameDocument) return true;
    if (!previous?.url) return false;
    const url = new URL(previous.url);
    return url.origin === window.location.origin && /^\/(?:items\/\d+|chat|advertiser|admin)?$/.test(url.pathname);
  }
  // The root layout persists across client transitions on older browsers.
  return window.history.length > 1 && entryPath !== pathname;
}

export function BackButton() {
  const pathname = usePathname();
  const entryPath = useRef(pathname);
  const router = useRouter();
  // Remain mounted in the shared layout so the initial route is available on older browsers.
  if (pathname === "/") return null;
  return (
    <button
      type="button"
      onClick={() => {
        if (hasInternalPreviousPage(entryPath.current, pathname)) router.back();
        else router.replace("/");
      }}
      className="flex h-11 shrink-0 cursor-pointer items-center justify-center gap-1.5 rounded-full text-sm font-medium text-primary transition-colors hover:text-brand focus-visible:outline-2 max-sm:size-11 max-sm:bg-muted"
    >
      <ArrowLeftIcon className="size-5 sm:size-4" />
      <span className="max-sm:sr-only">Back</span>
    </button>
  );
}
