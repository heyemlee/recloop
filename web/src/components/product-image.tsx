"use client";

import { useState, type CSSProperties } from "react";

import { productPhoto } from "@/lib/product-photo";

type Props = {
  item: Parameters<typeof productPhoto>[0];
  /** In lists, only try images assigned to this placement, including on failure. */
  sources?: string[];
  className: string;
  style?: CSSProperties;
  lazy?: boolean;
  placeholder?: boolean;
};

/** All product surfaces share the same display choice and image failure handling. */
export function ProductImage({ item, sources, className, style, lazy, placeholder }: Props) {
  const [failed, setFailed] = useState<string[]>([]);
  const src = (sources ?? [productPhoto(item), item?.image_url]).find((url) => url && !failed.includes(url));
  if (!src) {
    return placeholder ? <span className="text-center text-xs text-muted-foreground">Image unavailable</span> : null;
  }
  return (
    // eslint-disable-next-line @next/next/no-img-element
    <img
      src={src}
      alt=""
      loading={lazy ? "lazy" : "eager"}
      className={className}
      style={style}
      onError={() => setFailed((urls) => [...urls, src])}
    />
  );
}
