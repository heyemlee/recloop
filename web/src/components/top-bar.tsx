"use client";

import { usePathname } from "next/navigation";

import { useUser } from "@/lib/user";

import { AskBar } from "./ask-bar";
import { MainNavigation } from "./main-navigation";
import { Switch } from "./ui/switch";

function InsightsToggle() {
  const { debug, setDebug } = useUser();
  return (
    <div className="flex flex-1 justify-end">
      <label className="flex h-11 cursor-pointer items-center gap-2 text-[13px] font-medium text-muted-foreground hover:text-foreground has-checked:text-brand max-[430px]:text-xs sm:gap-2.5 sm:text-sm">
        <span className="text-right">Show Insights</span>
        <Switch
          checked={debug}
          onCheckedChange={setDebug}
          className="after:-inset-x-2 data-checked:bg-brand data-unchecked:bg-muted-foreground/75"
        />
      </label>
    </div>
  );
}

export function TopBar() {
  const pathname = usePathname();
  const item = pathname.startsWith("/items/");
  const assistant = pathname === "/chat" && process.env.NEXT_PUBLIC_CHAT_BACKEND !== "off";
  return (
    <>
      <header className="sticky top-0 z-20 border-b bg-card/95 backdrop-blur-md">
        <div className="mx-auto flex max-w-[1248px] flex-wrap items-center gap-x-3 px-4 max-[430px]:gap-x-2 max-[430px]:px-2 sm:gap-x-4 sm:px-6">
          <MainNavigation pathname={pathname} />
          {(pathname === "/" || item || assistant) && <InsightsToggle />}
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
