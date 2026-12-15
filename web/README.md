# web

RecLoop's storefront uses Next.js 16, the App Router and shadcn/ui. The home feed requests
12 items per page, arranged in two rows of six on desktop. Choose a shopper to change the
feed, or open **Shopper profile** to inspect their starting history. **Why this item?**
explains a recommendation without logging a click. It also works on similar items.
**AI Assistant** at `/chat` accepts a shopping question or one of three suggested prompts.

**Ads** at `/advertiser` groups campaigns by status. Open **Report** on a campaign to compare
actual and predicted CTR for the last seven UTC days. Actual CTR uses charged clicks per
unique impression. Predicted CTR averages the reference-position scores logged at auction
time for those impressions with a score. The report flags any fixed estimates and leaves
missing predictions blank in the chart. The menu beside **Report** contains campaign actions.

Product cards use local, AI-generated illustrations and original listing photos. Each feed
assigns a photo only once across loaded pages, including sponsored slots. Items without
listing photos get first choice of shared illustrations within each page. The hero and
explanations reuse the corresponding card's image. Each assistant reply and profile history
uses the same selection rules within its own list.

**Show Insights** reveals the current request's stage timings, cache state, retrieval sources,
filters, experiment assignments and ad auction. Each product's explanation adds its actual
ranking method and score. Sponsored placements and popular backfill are separate cases.
The first page includes the trace in both modes so switching views preserves the list and
impression IDs. Cursor pages reuse that trace. To change shoppers, enter a **Shopper ID** in
the insights panel and press Enter or select **Apply**. In chat, **Show Insights** displays
the assistant's constraints and timings for each reply.

The browser only talks to this app; `/api/v1/*` is rewritten to the Go api (`RECLOOP_API_URL`,
default `http://127.0.0.1:18080`), except `/api/v1/chat`, which goes to the shopping assistant's
service (`RECLOOP_AGENT_URL`, default `http://127.0.0.1:18083`) for the `/chat` page.

Events follow design §7.1: impressions when a tile or chat card is at least 50% visible for 1 s,
batched every 2 s and sent with `navigator.sendBeacon` when the page is hidden; clicks,
add-to-cart and purchases right away. Every event has a UUIDv7 `event_id` that retries reuse;
sponsored items (feed slots, the chat's sponsored card) send their `ad_token` with both.

From the repo root: `make web-install`, `make serve-web` (port 13000), `make test-web`,
`make e2e` (Playwright with the local Chrome, servers running).
The debug and navigation tests use API fixtures. With only the web server running, run
`cd web && npx playwright test e2e/explorer.spec.ts e2e/navigation.spec.ts` for desktop and mobile layouts.
