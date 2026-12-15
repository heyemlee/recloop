import { expect, test } from "@playwright/test";

for (const width of [390, 1280]) {
  test(`campaign reports compare actual and predicted CTR at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    const day = {
      day: "2026-12-14",
      impressions: 100,
      clicks: 5,
      ctr: 0.05,
      avg_cpc_cents: 20,
      billed_cents: 100,
      unbilled_cents: 0,
    };
    const forecasts = [
      { pred_ctr: 0.0321, pctr_fixed: false },
      { pred_ctr: 0, pctr_fixed: true },
      { pred_ctr: null },
      {},
    ];
    let reports = 0;
    await page.route("**/api/v1/**", (route) => {
      const { pathname } = new URL(route.request().url());
      if (pathname.endsWith("/demo/users")) return route.fulfill({ json: [] });
      if (pathname.endsWith("/advertisers")) {
        return route.fulfill({ json: [{ advertiser_id: 1, name: "Studio Supply" }] });
      }
      if (pathname.endsWith("/campaigns")) {
        return route.fulfill({
          json: [
            {
              campaign_id: 1,
              advertiser_id: 1,
              name: "Paper",
              status: "active",
              item_ids: [7],
              bid_cpc_cents: 35,
              daily_budget_cents: 3000,
              today: { spent_cents: 100, budget_cents: 3000 },
              version: 1,
              freq_cap_per_day: 3,
            },
          ],
        });
      }
      if (!pathname.endsWith("/campaigns/1/report")) return route.abort();
      const total = { ...day, ...forecasts[reports++] };
      const days = Array.from({ length: 7 }, (_, i) => ({
        ...total,
        day: `2026-12-${String(8 + i).padStart(2, "0")}`,
      }));
      return route.fulfill({ json: { campaign_id: 1, from: days[0].day, to: day.day, days, total } });
    });
    await page.goto("/advertiser");
    await expect(page.getByTestId("campaign")).toBeVisible();
    expect(reports).toBe(0);
    const report = page.getByTestId("report");
    for (const [index, expected] of ["3.2%", "0.0%", "—", "—"].entries()) {
      await page.getByRole("button", { name: "Report", exact: true }).click();
      await expect(report.locator("dt")).toHaveText([
        "Impressions",
        "Clicks",
        "Actual CTR",
        "Predicted CTR",
        "Avg CPC",
        "Spend",
        "Not billed",
      ]);
      await expect(report.locator("dd").nth(2)).toHaveText("5.0%");
      await expect(report.locator("dd").nth(3)).toHaveText(expected);
      await expect(report.getByText("Predicted CTR includes fixed estimates.")).toHaveCount(index === 1 ? 1 : 0);
      const positions = await report
        .locator("dt")
        .evaluateAll((nodes) => nodes.map((n) => n.getBoundingClientRect().top));
      expect(positions[2]).toBe(positions[3]);
      expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
      const date = report.getByRole("button", { name: /Dec 10,/ });
      await date.click();
      await expect(date).toContainText(expected);
      await page.getByRole("button", { name: "Hide report" }).click();
      await expect(report).toHaveCount(0);
    }
  });
}
