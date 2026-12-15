import { expect, test } from "@playwright/test";

for (const width of [390, 1440]) {
  test(`Back follows in-store navigation and handles direct links at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    // Keep navigation checks independent of the demo user's history and the live catalog.
    const item = (id: number) => ({ item_id: id, title: `Notebook ${id}`, stock: 4, price_cents: 650 });
    await page.route("**/api/v1/**", (route) => {
      const url = new URL(route.request().url());
      if (url.pathname.endsWith("/demo/users")) {
        return route.fulfill({ json: [{ user_id: 22, category: null, history_len: 0 }] });
      }
      if (url.pathname.includes("/items/")) {
        return route.fulfill({ json: item(Number(url.pathname.split("/").pop())) });
      }
      if (url.pathname.endsWith("/events")) return route.fulfill({ status: 202, json: {} });
      if (!url.pathname.endsWith("/recommendations")) return route.abort();
      const surface = url.searchParams.get("surface");
      const id = surface === "home" ? 7 : 8;
      return route.fulfill({
        json: {
          request_id: `feed-${id}`,
          surface,
          degraded: [],
          experiments: {},
          items: Array.from({ length: surface === "home" ? 12 : 1 }, (_, i) => ({
            item_id: id + i,
            item: item(id + i),
            position: i + 1,
            slot: "organic",
            source: "pop",
            score: 1,
            sources: [],
            impression_id: `impression-${id + i}`,
          })),
        },
      });
    });

    const nav = page.getByRole("navigation", { name: "Main" });
    const back = page.getByRole("button", { name: "Back", exact: true });
    // cacheComponents keeps the page being left in the DOM, hidden, while the next one shows
    // (two item titles at once for a moment): match only what the shopper can see.
    const visible = (id: string) => page.getByTestId(id).filter({ visible: true });
    const title = visible("item-title");
    await page.goto("/items/7");
    await expect(title).toHaveText("Notebook 7");
    await back.click();
    await expect(page).toHaveURL("/");
    await expect(back).toHaveCount(0);
    await expect(nav).toHaveCSS("flex-direction", "row");
    const feed = visible("feed-home");
    await expect(feed).toBeVisible();
    const tiles = feed.getByTestId("rec-tile");
    await expect(tiles).toHaveCount(12);
    const columns = width === 1440 ? 6 : 2;
    const grid = feed.getByTestId("product-grid");
    expect(await grid.evaluate((el) => getComputedStyle(el).gridTemplateColumns.split(" ").length)).toBe(columns);
    expect(await grid.evaluate((el) => getComputedStyle(el).gridTemplateRows.split(" ").length)).toBe(12 / columns);
    await expect(page.getByRole("banner")).toHaveCSS("position", "sticky");
    const bounds = await feed.boundingBox();
    expect(bounds).not.toBeNull();
    expect(Math.abs(bounds!.x + bounds!.width / 2 - width / 2)).toBeLessThan(1);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);

    const assistant = nav.getByRole("link", { name: "AI Assistant" });
    await assistant.click();
    await expect(assistant).toHaveAttribute("aria-current", "page");
    await expect(page.getByTestId("chat-input").or(page.getByTestId("chat-unavailable"))).toBeVisible();
    if (!(await page.getByTestId("chat-unavailable").count())) {
      await expect(page.getByTestId("chat-turns")).toBeHidden();
      await expect(page.getByRole("group", { name: "Suggested questions" }).getByRole("button")).toHaveCount(3);
    }
    await back.click();
    await expect(page).toHaveURL("/");

    await visible("feed-home").getByRole("link").first().click();
    await expect(title).toHaveText("Notebook 7");
    await visible("feed-item").getByRole("link").first().click();
    await expect(title).toHaveText("Notebook 8");
    await back.click();
    await expect(title).toHaveText("Notebook 7");
    await back.click();
    await expect(page).toHaveURL("/");
    await expect(nav.getByRole("link", { name: "Home" })).toHaveAttribute("aria-current", "page");
  });
}
