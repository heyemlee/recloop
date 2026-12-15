"use client";

import { useRouter } from "next/navigation";
import { useEffect, useRef, useState } from "react";

import { ChatItemCard } from "@/components/chat-card";
import { ArrowUpIcon, ArrowUpRightIcon, SparkIcon } from "@/components/icons";
import { STAGE_LABEL, streamChat, type ChatCard, type ChatDone, type ChatReply } from "@/lib/chat";
import { newEvent, sendNow } from "@/lib/events";
import { useUser } from "@/lib/user";
import { cn } from "@/lib/utils";

// Shopping assistant (design §10, §22.1): each message is one turn of the agent. Items come as
// cards; prices, titles and compatibility come from the listings, a sponsored item carries its
// label. Every turn remembers the user it was asked as, so its events stay that user's.
type Turn = {
  id: number;
  userId: number;
  message: string;
  parser?: string;
  stage?: string;
  reply?: ChatReply;
  done?: ChatDone;
  error?: string;
};

const EXAMPLES = [
  { text: "Ink for my Canon PIXMA MG3620 under $25", image: "/studio/ink-color.webp" },
  { text: "Gel pens from the brand I bought last time", image: "/studio/gel.webp" },
  { text: "Sticky notes for my desk under $10", image: "/studio/notes.webp" },
];

function Debug({ turn }: { turn: Turn }) {
  const r = turn.reply;
  const d = turn.done;
  if (!r) return null;
  const stages = d
    ? Object.entries(d.timings_ms)
        .filter(([k]) => k !== "total")
        .map(([k, v]) => `${k} ${v.toFixed(1)}`)
        .join(" · ")
    : "";
  return (
    <div
      data-testid="chat-debug"
      className="space-y-0.5 rounded-[20px] bg-card px-4 py-3 font-mono text-[11px] leading-relaxed tracking-normal text-muted-foreground"
    >
      <div>
        reply {r.reply_id} · parser {turn.parser} ({r.parse.source}, {r.parse.attempts} attempt
        {r.parse.attempts === 1 ? "" : "s"}) · status {r.status}
      </div>
      {r.constraints && <div className="break-all">constraints {JSON.stringify(r.constraints)}</div>}
      {r.personal && (
        <div>
          personalised: seeds {r.personal.seeds.join(",")} · {r.personal.hits} also recommended ·{" "}
          {r.personal.moved ? "order changed" : "order kept"}
        </div>
      )}
      {r.ads && (
        <div>
          ads:{" "}
          {r.ads.called
            ? `${r.ads.candidates} candidates · ${r.ads.outcome ?? "failed"}`
            : "not asked (no candidate)"}
        </div>
      )}
      <div>degraded {r.degraded.length ? r.degraded.join(", ") : "none"}</div>
      {d && (
        <div>
          {d.timings_ms.total?.toFixed(1)} ms ({stages}) · LLM calls {d.llm.calls} · ${d.llm.cost_usd.toFixed(4)}
        </div>
      )}
    </div>
  );
}

export default function ChatPage() {
  const { userId, debug } = useUser();
  const router = useRouter();
  const [turns, setTurns] = useState<Turn[]>([]);
  const empty = turns.length === 0;
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const nextId = useRef(1);
  const bottom = useRef<HTMLDivElement>(null);
  const abort = useRef<AbortController | null>(null);
  const asked = useRef(false);

  useEffect(() => {
    if (turns.length) bottom.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [turns]);
  useEffect(() => () => abort.current?.abort(), []);

  function update(id: number, patch: Partial<Turn>) {
    setTurns((ts) => ts.map((t) => (t.id === id ? { ...t, ...patch } : t)));
  }

  async function send(text: string) {
    const message = text.trim();
    if (!message || userId === null || busy) return;
    const id = nextId.current++;
    setTurns((ts) => [...ts, { id, userId, message }]);
    setDraft("");
    setBusy(true);
    const ctrl = new AbortController();
    abort.current = ctrl;
    try {
      await streamChat(
        userId,
        message,
        (ev) => {
          switch (ev.event) {
            case "meta":
              update(id, { parser: ev.data.parser });
              break;
            case "status":
              update(id, { stage: ev.data.stage });
              break;
            case "reply":
              update(id, { reply: ev.data, stage: undefined });
              break;
            case "done":
              update(id, { done: ev.data });
              break;
            case "error":
              update(id, { error: ev.data.message, stage: undefined });
              break;
          }
        },
        ctrl.signal,
      );
    } catch (e) {
      if (!ctrl.signal.aborted) update(id, { error: String(e), stage: undefined });
    } finally {
      setBusy(false);
    }
  }

  // The store pages' search pill lands here with ?q=...: asked once, as the first message, and
  // taken out of the address so a reload does not ask again. The timer keeps the state updates
  // of send() out of the effect itself.
  useEffect(() => {
    if (userId === null || asked.current) return;
    const q = new URLSearchParams(window.location.search).get("q")?.trim();
    if (!q) return;
    const t = setTimeout(() => {
      asked.current = true;
      window.history.replaceState(null, "", window.location.pathname);
      void send(q);
    }, 0);
    return () => clearTimeout(t);
    // send is recreated on every render; this runs once per page, when the user is known.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [userId]);

  async function open(turn: Turn, card: ChatCard) {
    // A sponsored card's click carries its ad_token: billing charges it (design §9.3).
    const ev = newEvent("click", turn.userId, card.item_id, {
      impressionId: card.impression_id,
      adToken: card.ad_token,
      props: { surface: "chat", position: card.position, slot: card.slot, reply_id: turn.reply?.reply_id },
    });
    await sendNow(ev, 1500).catch(() => undefined);
    router.push(`/items/${card.item_id}`);
  }

  // Built without an assistant (the Kubernetes image, next.config.ts): say so instead of
  // sending messages that cannot be answered.
  if (process.env.NEXT_PUBLIC_CHAT_BACKEND === "off") {
    return (
      <main className="mx-auto mt-9 flex w-full max-w-[720px] flex-1 flex-col gap-2">
        <h1 className="text-xl leading-tight font-semibold tracking-[-0.05em]">Shopping assistant</h1>
        <p className="text-sm text-muted-foreground" data-testid="chat-unavailable">
          The shopping assistant is not part of this deployment. It runs with the local compose setup; this store runs
          on the Kubernetes deployment, which has the recommendation services only.
        </p>
      </main>
    );
  }

  return (
    <main
      data-chat=""
      className={cn(
        "mx-auto flex w-full max-w-[720px] flex-1 flex-col",
        empty ? "justify-center gap-5 py-8 sm:gap-6 sm:pb-[10dvh]" : "gap-4 pt-6",
      )}
    >
      {empty ? (
        <h1 className="flex flex-col items-center gap-3 text-center text-3xl font-semibold tracking-[-0.05em] text-balance text-primary sm:text-[40px] sm:leading-tight">
          <SparkIcon className="size-10 text-brand" />
          What can I help you find?
        </h1>
      ) : (
        <h1 className="flex items-center gap-2 text-lg font-semibold tracking-[-0.035em] text-primary">
          <SparkIcon className="size-5 text-brand" />
          AI Assistant
        </h1>
      )}
      <div className={cn("flex flex-1 flex-col gap-6", empty && "hidden")} data-testid="chat-turns">
        {turns.map((t) => (
          <section
            key={t.id}
            className="flex flex-col gap-4"
            data-testid="chat-turn"
            data-reply-id={t.reply?.reply_id}
          >
            <div className="max-w-[80%] self-end rounded-[20px] bg-primary px-[18px] py-[11px] leading-[1.38] tracking-[-0.031em] text-primary-foreground">
              {t.message}
            </div>
            {t.stage && <p className="text-sm text-muted-foreground">{STAGE_LABEL[t.stage] ?? "Working…"}</p>}
            {!t.reply && !t.error && !t.stage && <p className="text-sm text-muted-foreground">Sending…</p>}
            {t.error && <p className="text-sm text-destructive">The assistant could not answer: {t.error}</p>}
            {t.reply && (
              <>
                {t.reply.intro.map((line, i) => (
                  <p key={i} className="leading-[1.38] tracking-[-0.031em]">
                    {line}
                  </p>
                ))}
                {(t.reply.items.length > 0 || t.reply.sponsored) && (
                  <div className="grid gap-3 sm:grid-cols-2">
                    {t.reply.items.map((c) => (
                      <ChatItemCard
                        key={c.impression_id}
                        card={c}
                        userId={t.userId}
                        debug={debug}
                        onOpen={(card) => open(t, card)}
                      />
                    ))}
                    {t.reply.sponsored && (
                      <ChatItemCard
                        card={t.reply.sponsored}
                        userId={t.userId}
                        debug={debug}
                        onOpen={(card) => open(t, card)}
                      />
                    )}
                  </div>
                )}
                {t.reply.footer.map((line, i) => (
                  <p key={i} className="text-xs leading-[1.4] text-muted-foreground">
                    {line}
                  </p>
                ))}
                {debug && <Debug turn={t} />}
              </>
            )}
          </section>
        ))}
        <div ref={bottom} className="scroll-mb-28" />
      </div>

      <div
        className={cn(
          !empty && "sticky bottom-0 -mx-2 bg-linear-to-t from-background from-70% to-transparent px-2 pt-4 pb-4",
        )}
      >
        <form
          className="flex h-16 items-center gap-3 rounded-full border border-input bg-card py-2 pr-2 pl-6 shadow-float focus-within:border-brand focus-within:ring-4 focus-within:ring-brand/10"
          onSubmit={(e) => {
            e.preventDefault();
            void send(draft);
          }}
        >
          <input
            data-testid="chat-input"
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            placeholder={empty ? "Describe what you need" : "Ask another question"}
            maxLength={2000}
            aria-label="Message"
            className="min-w-0 flex-1 bg-transparent text-base tracking-[-0.031em] outline-none placeholder:text-muted-foreground"
          />
          <button
            type="submit"
            aria-label="Send"
            disabled={busy || userId === null || !draft.trim()}
            className="flex size-12 shrink-0 cursor-pointer items-center justify-center rounded-full bg-primary text-white transition-colors hover:bg-brand disabled:cursor-default disabled:bg-input"
          >
            <ArrowUpIcon className="size-5" />
          </button>
        </form>
      </div>
      {empty && (
        <div role="group" aria-label="Suggested questions" className="grid gap-3 sm:grid-cols-3">
          {EXAMPLES.map(({ text, image }) => (
            <button
              key={text}
              type="button"
              onClick={() => void send(text)}
              disabled={busy || userId === null}
              className="group grid cursor-pointer grid-cols-[auto_1fr_auto] items-center gap-3 rounded-[20px] border border-border/70 bg-card p-3.5 text-left text-sm leading-snug font-medium transition hover:border-brand/30 hover:shadow-card focus-visible:outline-2 disabled:opacity-50 sm:grid-cols-[1fr_auto] sm:gap-y-2 sm:p-4"
            >
              <span
                aria-hidden="true"
                className="size-12 bg-contain bg-center bg-no-repeat mix-blend-multiply sm:size-16"
                style={{ backgroundImage: `url(${image})` }}
              />
              <span className="sm:col-span-2 sm:row-start-2">{text}</span>
              <ArrowUpRightIcon className="size-4 text-muted-foreground group-hover:text-brand sm:col-start-2 sm:row-start-1 sm:self-start" />
            </button>
          ))}
        </div>
      )}
    </main>
  );
}
