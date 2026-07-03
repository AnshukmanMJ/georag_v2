import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "GeoRAG — Geospatial Intelligence",
  description:
    "Multi-modal geospatial RAG platform. Query a knowledge base built from satellite imagery and earth observation reports, powered by Gemini 2.0 Flash via OpenRouter.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
