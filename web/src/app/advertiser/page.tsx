"use client";

import { useEffect, useState } from "react";

import { CampaignRow } from "@/components/campaign-row";
import { ChevronIcon, PlusIcon, StoreIcon } from "@/components/icons";
import { NewCampaignForm } from "@/components/new-campaign-form";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { formatPrice } from "@/lib/api";
import { cn } from "@/lib/utils";
import { type Advertiser, type Campaign, createAdvertiser, listAdvertisers, listCampaigns } from "@/lib/ads";

const REFRESH_MS = 5000;

/** The advertiser console (design §9.5, §22.1): campaigns, budgets, bids and today's spend. */
export default function AdvertiserPage() {
  const [advertisers, setAdvertisers] = useState<Advertiser[] | null>(null);
  const [selected, setSelected] = useState<number | null>(null);
  // Campaigns per advertiser, so a slow answer for another advertiser cannot replace these.
  const [campaigns, setCampaigns] = useState<Record<number, Campaign[]>>({});
  const [message, setMessage] = useState<string | null>(null);
  const [newName, setNewName] = useState("");
  const [newBrand, setNewBrand] = useState("");
  const [adding, setAdding] = useState(false);
  const [creating, setCreating] = useState(false);
  const [status, setStatus] = useState<"all" | Campaign["status"]>("all");

  useEffect(() => {
    listAdvertisers()
      .then((list) => {
        setAdvertisers(list);
        setSelected((cur) => cur ?? list[0]?.advertiser_id ?? null);
      })
      .catch((e) => setMessage(`Could not load advertisers: ${e}`));
  }, []);

  // Today's spend moves as clicks are billed: poll while the page is visible.
  useEffect(() => {
    if (selected === null) return;
    let cancelled = false;
    const load = () =>
      listCampaigns(selected)
        .then((list) => !cancelled && setCampaigns((cur) => ({ ...cur, [selected]: list })))
        .catch((e) => !cancelled && setMessage(`Could not load campaigns: ${e}`));
    load();
    const t = setInterval(() => {
      if (document.visibilityState === "visible") load();
    }, REFRESH_MS);
    return () => {
      cancelled = true;
      clearInterval(t);
    };
  }, [selected]);

  function replace(c: Campaign) {
    setCampaigns((cur) => ({
      ...cur,
      [c.advertiser_id]: (cur[c.advertiser_id] ?? []).map((x) => (x.campaign_id === c.campaign_id ? c : x)),
    }));
  }

  async function addAdvertiser(e: React.FormEvent) {
    e.preventDefault();
    try {
      const a = await createAdvertiser(newName, newBrand);
      setAdvertisers((cur) => [...(cur ?? []), a]);
      setSelected(a.advertiser_id);
      setStatus("all");
      setNewName("");
      setNewBrand("");
      setAdding(false);
      setMessage(null);
    } catch (err) {
      setMessage(err instanceof Error ? err.message : String(err));
    }
  }

  const shown = selected === null ? null : (campaigns[selected] ?? null);
  const current = advertisers?.find((a) => a.advertiser_id === selected);

  const filtered = shown?.filter((c) => status === "all" || c.status === status);
  const spend = shown?.reduce((sum, c) => sum + c.today.spent_cents, 0);

  return (
    <main className="flex flex-col gap-5 pt-6 sm:gap-7 sm:pt-10">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-3xl font-semibold tracking-[-0.05em] text-primary sm:text-4xl">Campaigns</h1>
          {spend !== undefined && (
            <p className="mt-1.5 text-sm text-muted-foreground">
              <span className="font-medium tabular-nums text-foreground">{formatPrice(spend)}</span> spent today (UTC)
            </p>
          )}
        </div>
        <div className="flex min-w-0 items-center gap-2 max-sm:w-full">
          <div className="relative flex min-w-0 items-center max-sm:flex-1">
            <StoreIcon className="pointer-events-none absolute left-3.5 size-4 text-brand max-sm:hidden" />
            <select
              data-testid="advertiser-select"
              aria-label="Advertiser"
              className="h-11 w-full cursor-pointer appearance-none truncate rounded-full border bg-card pr-8 pl-3 text-[13px] font-medium focus-visible:outline-ring sm:max-w-60 sm:pr-9 sm:pl-10 sm:text-sm"
              value={selected ?? ""}
              onChange={(e) => {
                if (!e.target.value) return;
                setSelected(Number(e.target.value));
                setCreating(false);
                setStatus("all");
                setMessage(null);
              }}
            >
              {advertisers?.length === 0 && <option value="">No advertiser yet</option>}
              {advertisers?.map((a) => (
                <option key={a.advertiser_id} value={a.advertiser_id}>
                  {a.name}
                  {a.brand && a.brand !== a.name ? ` (${a.brand})` : ""}
                </option>
              ))}
            </select>
            <ChevronIcon className="pointer-events-none absolute right-3.5 size-4 text-muted-foreground" />
          </div>
          <Button
            variant="outline"
            className={cn("h-11", selected !== null && "w-11 px-0")}
            aria-label="Add advertiser"
            title="Add advertiser"
            aria-expanded={adding}
            onClick={() => {
              setAdding(!adding);
              setCreating(false);
              setMessage(null);
            }}
          >
            <PlusIcon />
            {selected === null && "Advertiser"}
          </Button>
          {selected !== null && (
            <Button
              className="h-11 px-3.5 max-[365px]:text-xs sm:ml-2 sm:px-5"
              aria-expanded={creating}
              onClick={() => {
                setCreating(!creating);
                setAdding(false);
                setMessage(null);
              }}
            >
              <PlusIcon className="max-sm:hidden" />
              New campaign
            </Button>
          )}
        </div>
      </div>

      {message && (
        <p
          role="status"
          data-testid="message"
          className="rounded-2xl bg-destructive/10 px-4 py-3 text-sm text-destructive"
        >
          {message}
        </p>
      )}
      {adding && (
        <form onSubmit={addAdvertiser} className="flex flex-wrap items-end gap-3 rounded-2xl border bg-card p-5">
          <label className="flex basis-44 flex-col gap-2 text-sm grow">
            Advertiser name
            <Input
              required
              autoFocus
              value={newName}
              onChange={(e) => setNewName(e.target.value)}
              aria-label="New advertiser name"
            />
          </label>
          <label className="flex basis-44 flex-col gap-2 text-sm grow">
            Brand
            <Input placeholder="Optional" value={newBrand} onChange={(e) => setNewBrand(e.target.value)} />
          </label>
          <Button type="submit">Add</Button>
          <Button type="button" variant="ghost" onClick={() => setAdding(false)}>
            Cancel
          </Button>
        </form>
      )}

      {selected !== null && creating && (
        <section
          aria-label={`New campaign${current ? ` for ${current.name}` : ""}`}
          className="rounded-2xl border bg-card p-5"
        >
          <NewCampaignForm
            key={selected}
            advertiserId={selected}
            onMessage={setMessage}
            onCreated={(c) => {
              setCampaigns((cur) => ({ ...cur, [c.advertiser_id]: [...(cur[c.advertiser_id] ?? []), c] }));
              setCreating(false);
              setStatus("all");
            }}
          />
        </section>
      )}

      <section aria-label="Campaigns" className="rounded-[22px] border bg-card shadow-pill">
        {shown && shown.length > 0 && (
          <div
            role="group"
            aria-label="Campaign status"
            className="flex items-center gap-4 overflow-x-auto border-b px-4 sm:gap-7 sm:px-6"
          >
            {(["all", "active", "paused", "ended"] as const).map((s) => (
              <button
                key={s}
                type="button"
                aria-pressed={status === s}
                className="flex h-14 shrink-0 cursor-pointer items-center gap-1.5 border-b-2 border-transparent text-[13px] font-medium text-muted-foreground capitalize hover:text-primary focus-visible:outline-offset-[-3px] aria-pressed:border-brand aria-pressed:text-brand sm:text-sm"
                onClick={() => setStatus(s)}
              >
                {s}
                <span className="text-xs tabular-nums max-[375px]:hidden">
                  {s === "all" ? shown.length : shown.filter((c) => c.status === s).length}
                </span>
              </button>
            ))}
          </div>
        )}
        {advertisers?.length === 0 && <p className="p-6 text-sm text-muted-foreground">Add an advertiser to start.</p>}
        {filtered?.length === 0 && (
          <p className="p-6 text-sm text-muted-foreground">
            {status === "all" ? "No campaigns yet." : `No ${status} campaigns.`}
          </p>
        )}
        {filtered && filtered.length > 0 && (
          <>
            <div
              className="campaign-grid hidden border-b bg-background/70 px-6 py-3 text-xs font-medium text-muted-foreground lg:grid"
              aria-hidden="true"
            >
              <span>Campaign</span>
              <span>Status</span>
              <span>Max CPC</span>
              <span>Daily spend / budget</span>
            </div>
            <ul className="divide-y" data-testid="campaigns">
              {filtered.map((c) => (
                <CampaignRow key={c.campaign_id} campaign={c} onChange={replace} onMessage={setMessage} />
              ))}
            </ul>
          </>
        )}
        {shown === null && advertisers?.length !== 0 && <p className="p-6 text-sm text-muted-foreground">Loading…</p>}
      </section>
      {shown && shown.length > 0 && (
        <p className="-mt-2 px-1 text-xs text-muted-foreground">
          Today’s spend updates every {REFRESH_MS / 1000} seconds. Daily budgets reset at midnight UTC.
        </p>
      )}
    </main>
  );
}
