import type { Metadata } from "next";
import { Suspense } from "react";
import { Geist_Mono, Inter } from "next/font/google";

import { TopBar } from "@/components/top-bar";
import { UserProvider } from "@/lib/user";

import "./globals.css";

const inter = Inter({
  variable: "--font-inter",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "RecLoop",
  description: "Personalised recommendations for an office-supplies store (RecLoop demo)",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={`${inter.variable} ${geistMono.variable} h-full antialiased`}>
      <body className="min-h-full bg-background">
        <UserProvider>
          <div className="flex min-h-dvh flex-col">
            <Suspense fallback={<div className="h-28 border-b bg-card lg:h-[68px]" />}>
              <TopBar />
            </Suspense>
            <div className="mx-auto flex w-full max-w-[1248px] min-w-0 flex-1 flex-col px-4 pb-16 has-[main[data-chat]]:pb-0 sm:px-6">
              {children}
            </div>
          </div>
        </UserProvider>
      </body>
    </html>
  );
}
