"use client";

import { useId } from "react";

import { useUser } from "@/lib/user";

export function DebugShopper() {
  const { userId, setUserId } = useUser();
  const inputId = useId();

  return (
    <form
      className="flex items-center gap-2.5 text-[13px] font-medium"
      onSubmit={(event) => {
        event.preventDefault();
        setUserId(Number(new FormData(event.currentTarget).get("shopper")));
      }}
    >
      <label htmlFor={inputId} className="shrink-0 text-muted-foreground">
        Shopper ID
      </label>
      <div className="flex h-10 min-w-0 items-center rounded-full border border-input bg-card pl-3 focus-within:border-brand focus-within:ring-2 focus-within:ring-brand/10">
        <input
          key={userId}
          id={inputId}
          name="shopper"
          defaultValue={userId ?? ""}
          required
          inputMode="numeric"
          pattern="[0-9]+"
          onFocus={(event) => event.currentTarget.select()}
          onChange={({ currentTarget }) => {
            currentTarget.setCustomValidity(
              Number.isSafeInteger(Number(currentTarget.value)) ? "" : "Enter a valid numeric shopper ID.",
            );
          }}
          className="w-20 min-w-0 text-sm tabular-nums outline-none"
        />
        <button
          type="submit"
          className="h-full cursor-pointer rounded-full px-3 font-semibold text-brand hover:bg-accent focus-visible:outline-2"
        >
          Apply
        </button>
      </div>
    </form>
  );
}
