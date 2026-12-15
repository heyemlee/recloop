"use client";

import { useState, type CSSProperties } from "react";

import { productPhoto } from "@/lib/product-photo";
import { useUser } from "@/lib/user";

type Props = {
  item: Parameters<typeof productPhoto>[0];
  className: string;
  style?: CSSProperties;
  lazy?: boolean;
  placeholder?: boolean;
};

/** All product surfaces share the same display choice and image failure handling. */
export function ProductImage({ item, className, style, lazy, placeholder }: Props) {
  const { studio } = useUser();
  const [failed, setFailed] = useState<string[]>([]);
  const preferred = productPhoto(item, studio);
  const src = preferred && !failed.includes(preferred) ? preferred : item?.image_url;
  if (!src || failed.includes(src)) {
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
