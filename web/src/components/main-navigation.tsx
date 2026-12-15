import Link from "next/link";

import { cn } from "@/lib/utils";

import { BackButton } from "./back-button";
import { LoopMark, SparkIcon } from "./icons";

const LINKS = [
  { href: "/", name: "Home", label: "Home" },
  { href: "/chat", name: "AI Assistant", label: "AI Assistant" },
  { href: "/advertiser", name: "Ads", label: "Advertiser console" },
  ...(process.env.NEXT_PUBLIC_ADMIN === "on" ? [{ href: "/admin", name: "Admin", label: "Admin" }] : []),
];

export function MainNavigation({ pathname }: { pathname: string }) {
  const home = pathname === "/";
  return (
    <div className="flex h-14 shrink-0 items-center gap-3 min-[450px]:gap-5 only:w-full sm:gap-6 lg:h-[67px]">
      <BackButton />
      <Link
        href="/"
        aria-label="RecLoop home"
        className={cn(
          "flex size-11 shrink-0 items-center justify-center rounded-lg text-brand focus-visible:outline-2 sm:-ml-2",
          !home && "max-sm:hidden",
        )}
      >
        <LoopMark className="size-8" />
      </Link>
      <span aria-hidden="true" className="h-5 w-px bg-border max-sm:hidden" />
      <nav
        aria-label="Main"
        className="flex h-full items-stretch gap-2.5 text-[13px] font-medium max-[370px]:text-xs min-[450px]:gap-5 max-sm:ml-auto sm:gap-7 sm:text-sm"
      >
        {LINKS.map(({ href, name, label }) => {
          const active = pathname === href || (href === "/" && pathname.startsWith("/items/"));
          return (
            <Link
              key={href}
              href={href}
              aria-label={label}
              title={label}
              aria-current={active ? "page" : undefined}
              className={cn(
                "relative flex items-center gap-1.5 whitespace-nowrap transition-colors hover:text-brand focus-visible:outline-2",
                active
                  ? "text-brand after:absolute after:inset-x-0 after:bottom-0 after:h-0.5 after:rounded-full after:bg-brand"
                  : "text-muted-foreground",
              )}
            >
              {href === "/chat" && <SparkIcon className="size-[18px] text-brand max-[350px]:hidden" />}
              {name}
            </Link>
          );
        })}
      </nav>
    </div>
  );
}
