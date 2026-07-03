import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "GeoRAG — Geospatial Intelligence",
  description:
    "Multi-modal geospatial RAG platform. Query a knowledge base built from satellite imagery and earth observation reports, powered by Llama 3.3 70B via OpenRouter.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
