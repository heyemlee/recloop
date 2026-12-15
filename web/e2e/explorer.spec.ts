import { expect, test, type Page } from "@playwright/test";

import { decodeEntities } from "../src/lib/entities";

// Run against the web app alone. Keep model variants and failures deterministic and
// never deliver a real event or sponsored click while testing the explanation drawer.
// A 1x1 PNG stands in for a listing photo (Chrome under Playwright does not load
// /favicon.ico as an <img>).
const PHOTO = "/listing-photo.png";
const PNG = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==",
  "base64",
);

for (const width of [390, 1440]) {
  test(`toggling debug preserves the feed at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    const requests: URL[] = [];
    const events: { type: string }[] = [];
    await page.route(`**${PHOTO}`, (route) => route.fulfill({ contentType: "image/png", body: PNG }));
    await page.route("**/api/v1/events", async (route) => {
      events.push(...route.request().postDataJSON().events);
      await route.fulfill({ status: 202, json: {} });
    });
    await page.route("**/api/v1/demo/users", (route) =>
      route.fulfill({
        json: [
          {
            user_id: 22,
            category: "Paper",
            history_len: 4,
            recent: ["Fiskars 157400-1001 Titanium TripleTrack Replacement Blades", "Index cards", "Desk organizer"],
          },
          { user_id: 33, category: "Writing & Correction Supplies", history_len: 1 },
          { user_id: 44, category: null, history_len: 0 },
        ],
      }),
    );
    await page.route("**/api/v1/recommendations?*", async (route) => {
      const url = new URL(route.request().url());
      requests.push(url);
      const id = Number(url.searchParams.get("user_id"));
      const hit = id === 33;
      const fault = id === 44;
      const more = url.searchParams.has("cursor");
      const first = {
        item_id: 7,
        position: 1,
        item: { title: "Corded Phone", price_cents: 150, image_url: PHOTO },
        slot: "organic",
        source: "itemcf",
        score: fault ? 0.016 : -0.31,
        impression_id: `${id}-1`,
        sources: [{ source: "itemcf", score: 0.45, rank: 2, via: 11 }],
      };
      await route.fulfill({
        json: {
          request_id: `feed-${id}`,
          model_version: "demo",
          config_version: 7,
          surface: "home",
          experiments: { rank: { variant: "control", bucket: 31 } },
          degraded: fault ? ["rank_timeout"] : [],
          next_cursor: more ? undefined : "private-cursor",
          items: more
            ? [{ ...first, position: 4, item_id: 10, impression_id: `${id}-4` }]
            : [
                first,
                {
                  ...first,
                  position: 2,
                  item: { title: "Corded phone stand", price_cents: 275, image_url: PHOTO },
                  item_id: 8,
                  impression_id: `${id}-2`,
                  source: "backfill",
                  score: 0,
                  sources: [{ source: "backfill", score: 0, rank: 9 }],
                },
                {
                  ...first,
                  position: 3,
                  item: { title: "Index cards", price_cents: 400 },
                  item_id: 9,
                  impression_id: `${id}-3`,
                  slot: "sponsored",
                  source: "ads",
                  sources: [],
                  score: 0,
                  campaign_id: 2,
                  ad_token: "private-click-token",
                },
              ],
          debug: more
            ? undefined
            : {
                user_id: id,
                hv: 3,
                history: [{ item_id: 11, title: "Index cards" }],
                took_ms: 5,
                stages_ms: { filter: 0.2, cache_get: 0.5, ...(!hit && { recall: 2, rank: 1 }) },
                ranker: hit ? "deep" : fault ? "rrf" : "lightgbm",
                candidate_cache: hit ? "hit" : "miss",
                candidates: 42,
                backfill: 1,
                diversity_promotions: 1,
                filters: { seen: 3, bought: 2, unknown: 0, sold_out: 1, seed: 0 },
                sources: hit ? [] : [{ source: "itemcf", weight: 1, candidates: 42, status: "ok", took_ms: 2 }],
                ads: {
                  outcome: "filled",
                  stats: { campaigns: 2, candidates: 1, winners: 1 },
                  policy: { min_pctr: 0.01, pacing: true, safety_margin_clicks: 5 },
                  slots: [
                    {
                      pos: 3,
                      item_id: 9,
                      campaign_id: 2,
                      price: 39,
                      pctr_ppm: 15000,
                      ad_token: "private-slot-token",
                    },
                  ],
                },
              },
        },
      });
    });
    await page.goto("/");
    const button = (name: string) => page.getByRole("button", { name, exact: true });
    const tab = (name: string) => page.getByRole("tab", { name });
    const panel = page.getByTestId("debug-panel");
    const insights = page.getByRole("switch", { name: "Show Insights" });
    const shopperId = page.getByLabel("Shopper ID");
    const drawer = page.getByRole("dialog");
    const tiles = page.getByTestId("rec-tile");
    const why = tiles.first().getByRole("button", { name: "Why this item?" });
    const fits = async () =>
      expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);

    await expect(tiles).toHaveCount(3);
    expect(requests[0].searchParams.get("limit")).toBe("12");
    await expect(insights).not.toBeChecked();
    await expect(panel).toHaveCount(0);
    await expect(shopperId).toHaveCount(0);
    await expect(page.getByTestId("sponsored-label")).toBeVisible();
    await expect(button("Use illustrative photos")).toHaveCount(0);
    await expect(tiles.first().locator("img")).toHaveAttribute("src", "/studio/duo.webp");
    await expect(tiles.nth(1).locator("img")).toHaveAttribute("src", PHOTO);
    await expect(tiles.nth(2).locator("img")).toHaveAttribute("src", "/studio/index-cards.webp");
    await expect(tiles.first()).toContainText("Corded Phone");
    await expect(tiles.first()).toContainText("$1.50");
    expect(requests).toHaveLength(1);
    await fits();
    await button("Shopper profile").click();
    await expect(drawer.getByRole("heading", { name: "Paper shopper" })).toBeVisible();
    await expect(drawer.getByText("4 past items")).toBeVisible();
    await expect(drawer.getByRole("listitem")).toHaveCount(3);
    const recent = drawer.getByRole("listitem").first();
    await expect(recent.locator("img")).toHaveAttribute("src", "/studio/replacement-blades.webp");
    await recent.getByRole("button", { name: "Fiskars Replacement Blades" }).click();
    await expect(recent).toContainText("157400-1001 Titanium TripleTrack");
    await fits();
    await recent.getByRole("button").press("Enter");
    await expect(recent).not.toContainText("157400-1001");
    await page.keyboard.press("Escape");
    await expect(drawer).toBeHidden();
    await why.click();
    await expect(drawer.locator("img")).toHaveAttribute("src", "/studio/duo.webp");
    await expect(drawer).toContainText("Index cards");
    await expect(drawer).not.toContainText("LightGBM");
    expect((await drawer.boundingBox())!.height).toBeLessThan(600);
    await page.keyboard.press("Escape");
    await expect(drawer).toBeHidden();
    await insights.click();
    await expect(insights).toBeChecked();
    await expect(panel.getByLabel("Shopper ID")).toHaveValue("22");
    await expect(panel).toContainText("LightGBM");
    await expect(tiles.first()).toContainText("LightGBM score -0.3100");
    await expect(tiles.nth(1)).not.toContainText("score");
    await expect(tiles.nth(2)).not.toContainText("score");
    await button("Explore pipeline").click();
    await expect(panel).toContainText("ItemCF");
    await fits();
    await tab("User context").click();
    await expect(page.getByTestId("history")).toContainText("Index cards");
    await tab("Experiments").click();
    await expect(page.getByTestId("exp-rank")).toContainText("Bucket 31");
    await tab("Advertising").click();
    await expect(page.getByTestId("debug-ads")).toContainText("$0.39");
    await tab("Raw data").click();
    await expect(panel.locator("pre")).toContainText("feed-22");
    await expect(panel.locator("pre")).not.toContainText(/private-|ad_token|next_cursor/);
    await fits();
    await button("Why this ad?").click();
    await expect(drawer).toContainText("$0.39");
    await button("Close explanation").click();
    await expect(drawer).toBeHidden();
    await why.click();
    await expect(drawer).toContainText("LightGBM score");
    await fits();
    await button("Close explanation").click();
    await insights.click();
    await expect(insights).not.toBeChecked();
    await expect(shopperId).toHaveCount(0);
    await expect(page.getByTestId("feed-home")).toHaveAttribute("data-request-id", "feed-22");
    expect(requests).toHaveLength(1);
    expect(events.some((e) => e.type === "click")).toBe(false);

    await button("Load more").click();
    await expect(tiles).toHaveCount(4);
    expect(requests[1].searchParams.get("limit")).toBe("12");
    expect(requests[1].searchParams.has("debug")).toBe(false);
    await insights.press("Space");
    await expect(tiles.last()).toContainText("LightGBM score");
    await button("Writing").click();
    await expect(panel).toContainText("HIT");
    await button("Explore pipeline").click();
    await expect(panel).toContainText("Skipped");
    await expect(tiles.first()).toContainText("Deep ranker score");
    await button("New shopper").click();
    await expect(panel).toContainText("rank_timeout");
    await expect(tiles.first()).toContainText("RRF score");
    await button("Shopper profile").click();
    await expect(drawer).toContainText("This profile starts with popular items.");
    await expect(drawer.getByRole("listitem")).toHaveCount(0);
    await page.keyboard.press("Escape");
    await expect(shopperId).toHaveValue("44");
    await shopperId.fill("9007199254740992");
    await button("Apply").click();
    expect(await shopperId.evaluate((input) => input.matches(":invalid"))).toBe(true);
    await shopperId.fill("55");
    await button("Apply").click();
    await expect(page.getByTestId("feed-home")).toHaveAttribute("data-request-id", "feed-55");
    await expect(shopperId).toHaveValue("55");
  });
}

// Catalog titles come straight from the dataset's metadata, and some still carry HTML entities
// ("eBerry&reg; Leather Notebook"): every surface shows them decoded (lib/entities).
const RAW_ENTITY = /&[#a-zA-Z0-9]+;/;

test("character references decode as the browser reads them", async ({ page }) => {
  // The catalog's references, the last name of each run of the table's code points, numeric
  // ones (128-159 are Windows-1252 in browsers) and text that holds no reference.
  const samples = [
    "eBerry&reg; Leather Notebook &amp; Record Book",
    "8.5&rdquo; x 11&rdquo;, &ldquo;Happy&rdquo; &ndash; America&rsquo;s N&#39; Go&hellip; 360&deg; 13 &times; 10&Prime;",
    "Neat-Flo&trade; R&eacute;sum&eacute; erh&ouml;hte &quot;&apos;&lt;&gt; &lang;&rang;",
    "&yuml; &Yuml; &tilde; &Omega; &omega; &piv; &euro; &alefsym; &hArr; &sdot; &rfloor; &loz; &diams;",
    "&#39; &#x2019; &#X201C; &#150; &#146; &#129; &#0; &#xD800; &#x110000; &#000065;",
    "Work & Office, Life&Success, AT&T, &Reg;, &amp;reg;, &#;",
  ];
  const browser = await page.evaluate(
    (texts) => texts.map((t) => new DOMParser().parseFromString(t, "text/html").body.textContent ?? ""),
    samples,
  );
  expect(samples.map(decodeEntities)).toEqual(browser);
  expect(decodeEntities("eBerry&reg; Leather Notebook &amp; Record Book")).toBe("eBerry® Leather Notebook & Record Book");
  // Unlike the browser, a non-breaking space becomes a plain one, so the words around it can wrap.
  expect(decodeEntities("Pencil Eraser&nbsp;(Pack&#160;of 3)")).toBe("Pencil Eraser (Pack of 3)");
});

/** Text and accessible names on the page: none may show a reference as written. */
async function expectNoRawEntity(page: Page) {
  const shown = await page.evaluate(() =>
    [
      document.body.innerText,
      ...[...document.querySelectorAll("[aria-label], [title]")].map(
        (el) => `${el.getAttribute("aria-label") ?? ""} ${el.getAttribute("title") ?? ""}`,
      ),
    ].join("\n"),
  );
  expect(shown).not.toMatch(RAW_ENTITY);
}

test("titles with HTML entities are shown decoded on every surface", async ({ page }) => {
  // Five organic items without a category illustration, each with its own photo: the hero
  // shows three as cut-outs and two as side cards.
  const organic = [
    [
      "eBerry&reg; Leather Record Book &amp; Memo Pad, Life&Success, 240 Lined Pages",
      "eBerry® Leather Record Book & Memo Pad, Life&Success, 240 Lined Pages",
    ],
    ["Helix 360&deg; Angle and Circle Maker, Assorted Colors (36002)", "Helix 360° Angle and Circle Maker, Assorted Colors (36002)"],
    ["Ram-Pro 3pc World&#39;s Most Efficient 3&rdquo; Letter Opener", "Ram-Pro 3pc World's Most Efficient 3” Letter Opener"],
    ["Custom Engraved Name Tag Badges &ndash; Pin or Magnetic Backing", "Custom Engraved Name Tag Badges – Pin or Magnetic Backing"],
    ["Milliard Memory Foam Seat Cushion 18 x 16 x 3&rdquo; with Washable Cover", "Milliard Memory Foam Seat Cushion 18 x 16 x 3” with Washable Cover"],
  ];
  const sponsored = ["Scotch&reg; Transparent Glossy Tape, 3/4&quot; x 1296&quot;", 'Scotch® Transparent Glossy Tape, 3/4" x 1296"'];
  const seed = ["Southworth 100% Cotton R&eacute;sum&eacute; Paper, 8.5&rdquo; x 11&quot;", 'Southworth 100% Cotton Résumé Paper, 8.5” x 11"'];
  // The item page: words joined by &nbsp; must still wrap at phone width.
  const listing = [
    "Saunders SlimMate Storage Clipboard&nbsp;&ndash; Light Weight,&nbsp;Polypropylene&nbsp;Clipboard&nbsp;for Students",
    "Saunders SlimMate Storage Clipboard – Light Weight, Polypropylene Clipboard for Students",
  ];

  const rec = (position: number, title: string) => ({
    item_id: 100 + position,
    position,
    item: { title, price_cents: 100 * position, image_url: `/listing-photo-${position}.png`, stock: 5 },
    slot: "organic",
    source: "itemcf",
    score: 0.5,
    impression_id: `imp-${position}`,
    sources: [{ source: "itemcf", score: 0.4, rank: position, via: 3090 }],
  });
  const ad = {
    ...rec(3, sponsored[0]),
    slot: "sponsored",
    label: "Sponsored",
    source: "ads",
    sources: [],
    campaign_id: 2,
    ad_token: "private-click-token",
  };
  const feed = (surface: string) => ({
    request_id: `feed-${surface}`,
    model_version: "demo",
    config_version: 7,
    surface,
    experiments: { rank: { variant: "control", bucket: 31 } },
    degraded: [],
    items:
      surface === "home"
        ? [rec(1, organic[0][0]), rec(2, organic[1][0]), ad, rec(4, organic[2][0]), rec(5, organic[3][0]), rec(6, organic[4][0])]
        : organic.map(([title], i) => rec(i + 1, title)),
    debug: {
      user_id: 22,
      hv: 3,
      history: [{ item_id: 3090, title: seed[0] }],
      took_ms: 5,
      stages_ms: { filter: 0.2, recall: 2, rank: 1 },
      ranker: "lightgbm",
      candidate_cache: "miss",
      candidates: 42,
      backfill: 0,
      diversity_promotions: 0,
      filters: { seen: 3, bought: 2, unknown: 0, sold_out: 1, seed: 0 },
      sources: [{ source: "itemcf", weight: 1, candidates: 42, status: "ok", took_ms: 2 }],
    },
  });
  const card = (position: number, item_id: number, title: string, reason: string) => ({
    position,
    slot: "organic",
    impression_id: `reply-1:${position}`,
    item_id,
    title,
    brand: "Scotch",
    price_cents: 399,
    image_url: null,
    stock: 10,
    reason,
    compat: null,
  });
  const reply = {
    reply_id: "reply-1",
    user_id: 22,
    status: "ok",
    text: "",
    intro: [`Your last purchase of this kind: ${sponsored[0]} (Scotch).`, "Here are 2 options: tape, in stock."],
    items: [
      {
        ...card(1, 608, organic[0][0], "Holds receipts &amp; notes."),
        compat: {
          status: "confirmed",
          source: "code",
          line: "Works with Scotch C38: confirmed, title: “Scotch&reg; C38 refill”",
          evidence: [],
          note: "",
        },
      },
      card(2, 702, organic[1][0], "A top match among drafting tools."),
    ],
    sponsored: {
      ...card(3, 2503, sponsored[0], "Placed by an advertiser; it passed the same checks as the options above."),
      slot: "sponsored",
      label: "Sponsored",
      impression_id: "ads-imp-1",
      ad_token: "private-chat-token",
      campaign_id: 2,
      request_id: "ads-req-1",
    },
    footer: [],
    summary: null,
    constraints: null,
    reference_item_id: 608,
    parse: { source: "rules", attempts: 1 },
    personal: null,
    ads: null,
    degraded: [],
  };
  const sse = (event: string, data: unknown) => `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`;

  await page.route(/\/listing-photo-\d\.png$/, (route) => route.fulfill({ contentType: "image/png", body: PNG }));
  await page.route("**/api/v1/**", (route) => {
    const url = new URL(route.request().url());
    if (url.pathname.endsWith("/events")) return route.fulfill({ status: 202, json: {} });
    if (url.pathname.endsWith("/demo/users")) {
      return route.fulfill({
        json: [
          {
            user_id: 22,
            category: "Paper",
            history_len: 3,
            recent: [
              "Post-it Notes, America&rsquo;s #1 Favorite Sticky Note, 3 x 3-Inches, Canary Yellow",
              "Prismacolor Scholar Pencil Eraser&nbsp;(Pack of 3)",
              "Avery Carters(R) Neat-Flo&trade; Stamp Pad Inker, Red - 21447",
            ],
          },
        ],
      });
    }
    if (url.pathname.endsWith("/recommendations")) return route.fulfill({ json: feed(url.searchParams.get("surface")!) });
    if (url.pathname.endsWith("/items/1581")) {
      return route.fulfill({
        json: {
          item_id: 1581,
          title: listing[0],
          brand: "Saunders",
          categories: ["Office Products", "Office & School Supplies", "Clipboards"],
          price_cents: 499,
          image_url: "/listing-photo-7.png",
          features: ["Durable polypropylene &ndash; won&rsquo;t crack"],
          description: "You won&rsquo;t believe how light it is.",
          stock: 4,
        },
      });
    }
    if (url.pathname.endsWith("/chat")) {
      return route.fulfill({
        headers: { "content-type": "text/event-stream" },
        body:
          sse("meta", { reply_id: "reply-1", parser: "rules" }) +
          sse("reply", reply) +
          sse("done", { timings_ms: { total: 12 }, server_ms: 12, llm: { calls: 0, cost_usd: 0, input_tokens: 0, output_tokens: 0 } }),
      });
    }
    return route.abort();
  });
  const tiles = page.getByTestId("rec-tile");
  const dialog = page.getByRole("dialog");
  const fits = async () =>
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);

  // Feed tiles, the hero's cut-outs (named by their aria-label) and side cards.
  await page.goto("/");
  await expect(tiles).toHaveCount(6);
  const shown = [organic[0][1], organic[1][1], sponsored[1], organic[2][1], organic[3][1], organic[4][1]];
  for (const [i, title] of shown.entries()) await expect(tiles.nth(i)).toContainText(title);
  const hero = page.getByTestId("hero");
  const cutouts = hero.locator("a[aria-label]");
  await expect(cutouts).toHaveCount(3);
  const titles = organic.map(([, title]) => title);
  for (const label of await cutouts.evaluateAll((links) => links.map((a) => a.getAttribute("aria-label")))) {
    expect(titles).toContain(label);
  }
  const cards = hero.locator("a:not([aria-label])");
  await expect(cards).toHaveCount(2);
  for (const text of await cards.allTextContents()) expect(titles.some((title) => text.startsWith(title))).toBe(true);
  await expectNoRawEntity(page);

  // "Why this item?" names the item and the history item it came from.
  await tiles.first().getByRole("button", { name: "Why this item?" }).click();
  await expect(dialog).toContainText(organic[0][1]);
  await expect(dialog).toContainText(`Shoppers interested in “${seed[1]}”`);
  await expectNoRawEntity(page);
  await page.keyboard.press("Escape");
  await expect(dialog).toBeHidden();

  // The shopper profile shortens decoded titles and expands to the whole one.
  await page.getByRole("button", { name: "Shopper profile", exact: true }).click();
  const rows = dialog.getByRole("listitem");
  await expect(rows).toHaveCount(3);
  await expect(rows.nth(1).getByRole("button", { name: "Prismacolor Scholar Pencil Eraser", exact: true })).toBeVisible();
  await rows.first().getByRole("button", { name: "Post-it Notes" }).click();
  await expect(rows.first()).toContainText("Post-it Notes, America’s #1 Favorite Sticky Note");
  await expectNoRawEntity(page);
  await page.keyboard.press("Escape");
  await expect(dialog).toBeHidden();

  // Insights: the history the feed was built from.
  const insights = page.getByRole("switch", { name: "Show Insights" });
  await insights.click();
  await page.getByRole("button", { name: "Explore pipeline", exact: true }).click();
  await page.getByRole("tab", { name: "User context" }).click();
  await expect(page.getByTestId("history")).toContainText(seed[1]);
  await expectNoRawEntity(page);
  await insights.click();
  await expect(insights).not.toBeChecked();

  // The item page: title, features, description and its similar items.
  await page.goto("/items/1581");
  await expect(page.getByTestId("item-title")).toHaveText(listing[1]);
  await expect(page.getByRole("listitem").filter({ hasText: "Durable" })).toHaveText("Durable polypropylene – won’t crack");
  await expect(page.getByText("You won’t believe how light it is.")).toBeVisible();
  await expect(tiles).toHaveCount(5);
  for (const [i, title] of titles.entries()) await expect(tiles.nth(i)).toContainText(title);
  await expectNoRawEntity(page);
  await page.setViewportSize({ width: 390, height: 900 });
  await fits();
  await page.setViewportSize({ width: 1440, height: 1000 });

  // The assistant: its intro, the cards' titles, reasons and compatibility lines, the sponsored card.
  await page.goto("/chat?q=tape");
  const turn = page.getByTestId("chat-turn");
  const chatCards = turn.getByTestId("chat-card");
  await expect(chatCards).toHaveCount(3);
  await expect(turn).toContainText(`Your last purchase of this kind: ${sponsored[1]} (Scotch).`);
  await expect(chatCards.first()).toContainText(organic[0][1]);
  await expect(chatCards.first()).toContainText("Holds receipts & notes.");
  await expect(chatCards.first().getByTestId("compat-line")).toHaveText("Works with Scotch C38: confirmed, title: “Scotch® C38 refill”");
  await expect(chatCards.nth(1)).toContainText(organic[1][1]);
  await expect(chatCards.nth(2)).toContainText(sponsored[1]);
  await expectNoRawEntity(page);
});
