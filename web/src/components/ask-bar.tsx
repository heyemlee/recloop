"use client";

import { useRouter } from "next/navigation";
import { useState } from "react";

import { cn } from "@/lib/utils";

import { ArrowUpIcon, SparkIcon } from "./icons";

/**
 * The search pill of the store pages. There is no keyword search: what is typed goes to the
 * shopping assistant (/chat?q=...), which answers it as its first message.
 */
export function AskBar({ size = "md", className }: { size?: "md" | "lg"; className?: string }) {
  const router = useRouter();
  const [text, setText] = useState("");
  // Built without an assistant (the Kubernetes image): nothing to ask.
  if (process.env.NEXT_PUBLIC_CHAT_BACKEND === "off") return null;
  return (
    <form
      role="search"
      className={cn(
        "flex w-full items-center gap-3 rounded-full border border-input bg-card shadow-float transition-colors focus-within:border-brand focus-within:ring-4 focus-within:ring-brand/10",
        size === "lg" ? "h-16 max-w-[600px] py-2 pr-2 pl-5" : "h-14 max-w-[520px] py-1 pr-1 pl-5",
        className,
      )}
      onSubmit={(e) => {
        e.preventDefault();
        const q = text.trim();
        if (q) router.push(`/chat?q=${encodeURIComponent(q)}`);
      }}
    >
      <SparkIcon className="size-5 shrink-0 text-brand max-[360px]:hidden" />
      <input
        data-testid="ask-input"
        value={text}
        onChange={(e) => setText(e.target.value)}
        maxLength={2000}
        placeholder="What are you shopping for?"
        aria-label="Ask the shopping assistant"
        className="min-w-0 flex-1 bg-transparent text-base tracking-[-0.031em] outline-none placeholder:text-muted-foreground"
      />
      <button
        type="submit"
        aria-label="Ask the assistant"
        className="flex size-12 shrink-0 items-center justify-center rounded-full bg-primary text-white transition-colors hover:bg-brand"
      >
        <ArrowUpIcon className="size-5" />
      </button>
    </form>
  );
}
