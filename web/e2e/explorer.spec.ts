import { expect, test } from "@playwright/test";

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
