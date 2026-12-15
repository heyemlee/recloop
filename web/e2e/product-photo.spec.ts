import { expect, test } from "@playwright/test";
import { existsSync } from "node:fs";
import { join } from "node:path";

import { distinctPhotoSources, productPhoto } from "../src/lib/product-photo";

test("specific writing supplies get different local illustrations", () => {
  const items = [
    "Micron Ink Pen Set, Black",
    "Flair Felt Tip Pens, Assorted Colors",
    "Dry Erase Markers, Ultra Fine Tip, Fashion Colors",
    "Dry Erase Marker, Fine Point, Black",
    "King Size Permanent Marker, Chisel Tip, Black, 4-Count",
    "Permanent Markers, Chisel Tip, Black, 12 Count",
  ].map((title) => ({ title }));
  const photos = items.map(productPhoto);
  expect(new Set(photos).size).toBe(items.length);
  for (const src of photos) {
    expect(src).toMatch(/^\/studio\//);
    expect(existsSync(join(__dirname, "../public", src!))).toBe(true);
  }
});

test("a listing without its own photo gets the shared illustration first", () => {
  const items = [{ title: "Notebook A", image_url: "/a.jpg" }, { title: "Notebook B" }];
  const next = [{ title: "Notebook C", image_url: "/c.jpg" }];
  const initial = distinctPhotoSources([items]);
  expect(initial).toEqual([["/a.jpg"], ["/studio/notebook.webp"]]);
  expect(distinctPhotoSources([items, next])).toEqual([...initial, ["/c.jpg"]]);
});

test("a later page cannot take an earlier image and a backup cannot repeat another card", () => {
  const phone = { title: "Corded phone", image_url: "/shared.jpg" };
  const stand = { title: "Phone stand", image_url: "/shared.jpg" };
  expect(distinctPhotoSources([[phone]])).toEqual([["/studio/duo.webp", "/shared.jpg"]]);
  expect(distinctPhotoSources([[phone, stand], [{ title: "Cordless phone" }, stand, undefined]])).toEqual([
    ["/studio/duo.webp"], ["/shared.jpg"], [], [], [],
  ]);
});

test("similar items exclude the detail image and its backup", () => {
  const detail = { title: "Black gel pen", image_url: "/main.jpg" };
  const similar = [detail, { title: "Black gel pens", image_url: "/second.jpg" }];
  expect(distinctPhotoSources([similar], detail)).toEqual([[], ["/second.jpg"]]);
});
