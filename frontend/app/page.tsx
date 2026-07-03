"use client";

import { useState, useEffect, useCallback, useRef } from "react";

// ── Types ────────────────────────────────────────────────────────────────────

type JobStatus = "running" | "completed" | "failed";

interface IndexStats {
  total_documents: number;
  image_count: number;
  text_count: number;
  index_ready: boolean;
}

interface JobResult {
  job_id: string;
  status: JobStatus;
  response: string | null;
  error: string | null;
}

// ── Config ───────────────────────────────────────────────────────────────────

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

const EXAMPLE_QUERIES = [
  "Analyze glacial melt patterns and downstream flooding risk",
  "Identify terrain deformation signatures near fault lines",
  "Correlate vegetation loss with hydrological anomalies",
  "Detect urban heat islands from multi-spectral imagery",
];

// ── Micro-components ─────────────────────────────────────────────────────────

function Tag({ children, color = "#22d3ee" }: { children: React.ReactNode; color?: string }) {
  return (
    <span
      className="mono text-[10px] px-2 py-0.5 rounded-sm border font-medium"
      style={{ color, borderColor: color + "44", backgroundColor: color + "10" }}
    >
      {children}
    </span>
  );
}

function SectionLabel({ children }: { children: React.ReactNode }) {
  return (
    <div className="flex items-center gap-3 mb-6">
      <span className="text-[10px] mono uppercase tracking-[0.2em] text-[#444] shrink-0">{children}</span>
      <span className="flex-1 h-px bg-[#1a1a1a]" />
    </div>
  );
}

function KpiCard({ label, value, sub, color = "#efefef" }: {
  label: string; value: string; sub?: string; color?: string;
}) {
  return (
    <div className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg p-4">
      <p className="text-[10px] uppercase tracking-widest text-[#444] mono mb-2">{label}</p>
      <p className="text-xl font-semibold mono" style={{ color }}>{value}</p>
      {sub && <p className="text-[11px] text-[#555] mt-1">{sub}</p>}
    </div>
  );
}

// ── Inline markdown renderer ─────────────────────────────────────────────────

function renderInline(text: string): React.ReactNode {
  const segments = text.split(/(\*\*[^*]+\*\*|\[(?:Image|Document) ID:[^\]]+\])/g);
  return segments.map((seg, idx) => {
    if (seg.startsWith("**") && seg.endsWith("**"))
      return <strong key={idx} className="text-[#ddd] font-semibold">{seg.slice(2, -2)}</strong>;
    if (/^\[(?:Image|Document) ID:/.test(seg))
      return <sup key={idx} className="mono text-[#22d3ee] text-[10px] ml-0.5">{seg}</sup>;
    return <span key={idx}>{seg}</span>;
  });
}

function GeoTable({ rows }: { rows: string[][] }) {
  if (rows.length < 2) return null;
  const headers = rows[0];
  const body    = rows.slice(2); // skip separator row
  return (
    <div className="overflow-x-auto mb-6 rounded-lg border border-[#1e1e1e]">
      <table className="w-full text-[12px] mono border-collapse">
        <thead>
          <tr className="border-b border-[#1e1e1e] bg-[#0a0a0a]">
            {headers.map((h, i) => (
              <th key={i} className="px-3 py-2 text-left text-[#22d3ee] font-semibold uppercase tracking-wider whitespace-nowrap">
                {h.trim()}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {body.map((row, ri) => (
            <tr key={ri} className="border-b border-[#141414] hover:bg-[#0f0f0f] transition-colors">
              {row.map((cell, ci) => (
                <td key={ci} className="px-3 py-2 text-[#888] leading-relaxed align-top">
                  {renderInline(cell.trim())}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function GeoReport({ content }: { content: string }) {
  const lines = content.split("\n");
  const elements: React.ReactNode[] = [];
  let listBuf:  React.ReactNode[] = [];
  let tableBuf: string[][]        = [];
  let listKey  = 0;
  let tableKey = 0;

  function flushList() {
    if (!listBuf.length) return;
    elements.push(
      <ul key={`ul-${listKey++}`} className="space-y-2 mb-4">
        {listBuf.map((item, i) => <li key={i}>{item}</li>)}
      </ul>
    );
    listBuf = [];
  }

  function flushTable() {
    if (!tableBuf.length) return;
    elements.push(<GeoTable key={`tbl-${tableKey++}`} rows={tableBuf} />);
    tableBuf = [];
  }

  lines.forEach((line, idx) => {
    const t   = line.trim();
    const key = `ln-${idx}`;

    if (t.startsWith("|")) {
      flushList();
      tableBuf.push(t.split("|").slice(1, -1));
      return;
    }

    flushTable();

    if (t.startsWith("# ") && !t.startsWith("## ")) {
      flushList();
      elements.push(<h1 key={key} className="text-2xl font-bold text-[#efefef] mb-4 mt-2">{renderInline(t.slice(2))}</h1>);
    } else if (t.startsWith("## ")) {
      flushList();
      elements.push(<h2 key={key} className="text-base font-semibold text-[#22d3ee] mt-8 mb-3 pb-2 border-b border-[#1a1a1a]">{renderInline(t.slice(3))}</h2>);
    } else if (t.startsWith("### ")) {
      flushList();
      elements.push(<h3 key={key} className="text-sm font-semibold text-[#ccc] mt-4 mb-2">{renderInline(t.slice(4))}</h3>);
    } else if (/^\d+\.\s/.test(t)) {
      listBuf.push(
        <span className="flex gap-2 text-[13px] text-[#888] leading-relaxed">
          <span className="text-[#22d3ee] shrink-0 mono mt-[2px]">{t.match(/^\d+/)![0]}.</span>
          <span>{renderInline(t.replace(/^\d+\.\s/, ""))}</span>
        </span>
      );
    } else if (t.startsWith("- ") || t.startsWith("* ")) {
      listBuf.push(
        <span className="flex gap-2 text-[13px] text-[#888] leading-relaxed">
          <span className="text-[#444] shrink-0 mt-[2px]">▸</span>
          <span>{renderInline(t.slice(2))}</span>
        </span>
      );
    } else if (t === "---") {
      flushList();
      elements.push(<hr key={key} className="border-[#1a1a1a] my-6" />);
    } else if (t === "") {
      flushList();
    } else {
      flushList();
      elements.push(<p key={key} className="text-[13px] text-[#888] leading-relaxed mb-3">{renderInline(t)}</p>);
    }
  });

  flushList();
  flushTable();
  return <div>{elements}</div>;
}

// ── Main page ────────────────────────────────────────────────────────────────

export default function Page() {
  const [query,   setQuery]   = useState("");
  const [job,     setJob]     = useState<JobResult | null>(null);
  const [elapsed, setElapsed] = useState(0);
  const [copied,  setCopied]  = useState(false);
  const [phase,   setPhase]   = useState<"idle" | "submitting" | "running" | "done">("idle");
  const [error,   setError]   = useState<string | null>(null);
  const [stats,   setStats]   = useState<IndexStats | null>(null);

  const pollRef    = useRef<ReturnType<typeof setInterval> | null>(null);
  const timerRef   = useRef<ReturnType<typeof setInterval> | null>(null);
  const TIMEOUT_S  = 120;

  const stopPolling = useCallback(() => {
    if (pollRef.current)  clearInterval(pollRef.current);
    if (timerRef.current) clearInterval(timerRef.current);
  }, []);

  useEffect(() => () => stopPolling(), [stopPolling]);

  useEffect(() => {
    const fetchStats = async () => {
      try {
        const res = await fetch(`${API_URL}/stats`);
        if (res.ok) setStats(await res.json());
      } catch { /* backend not ready yet */ }
    };
    fetchStats();
    const interval = setInterval(fetchStats, 10000);
    return () => clearInterval(interval);
  }, []);

  const poll = useCallback(async (id: string) => {
    try {
      const res  = await fetch(`${API_URL}/query/${id}`);
      if (res.status === 404) {
        stopPolling();
        setError("Query session lost — server restarted. Please try again.");
        setPhase("idle");
        return;
      }
      if (!res.ok) return;
      const data: JobResult = await res.json();
      setJob(data);
      if (data.status !== "running") {
        stopPolling();
        setPhase("done");
        return;
      }
      setElapsed(prev => {
        if (prev >= TIMEOUT_S) {
          stopPolling();
          setError("Analysis timed out after 2 minutes — try again.");
          setPhase("idle");
        }
        return prev;
      });
    } catch { /* retry next tick */ }
  }, [stopPolling]);

  const submit = async () => {
    if (!query.trim()) return;
    setError(null);
    setPhase("submitting");
    setElapsed(0);
    setJob(null);

    try {
      const res = await fetch(`${API_URL}/query`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: query.trim() }),
      });

      if (!res.ok) {
        const err = await res.json().catch(() => ({})) as { detail?: string };
        throw new Error(err.detail ?? `HTTP ${res.status}`);
      }

      const data: { job_id: string; status: string } = await res.json();
      setPhase("running");
      timerRef.current = setInterval(() => setElapsed(e => e + 1), 1000);
      pollRef.current  = setInterval(() => poll(data.job_id), 2000);
      poll(data.job_id);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "Request failed");
      setPhase("idle");
    }
  };

  const reset = () => {
    stopPolling();
    setPhase("idle");
    setJob(null);
    setElapsed(0);
    setError(null);
  };

  const fmtElapsed = (s: number) => `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;

  return (
    <div className="min-h-screen bg-[#080808] text-[#efefef]">

      {/* ── NAV ── */}
      <nav className="sticky top-0 z-50 border-b border-[#161616] bg-[#080808]/96 backdrop-blur-sm">
        <div className="max-w-4xl mx-auto px-4 h-12 flex items-center justify-between">
          <button onClick={reset} className="mono text-[#22d3ee] font-bold text-sm tracking-tight hover:opacity-70 transition-opacity">
            GEORAG
          </button>
          <div className="hidden sm:flex items-center gap-2">
            {(["Multi-Modal", "Gemini 2.0 Flash", "BM25", "BigEarthNet"] as const).map((t, i) => (
              <Tag key={t} color={["#22d3ee", "#a78bfa", "#4ade80", "#fbbf24"][i]}>{t}</Tag>
            ))}
          </div>
        </div>
      </nav>

      <div className="max-w-4xl mx-auto px-4 py-12">

        {/* ═══ IDLE ═══ */}
        {phase === "idle" && (
          <div className="fade-up max-w-2xl mx-auto">
            <div className="mb-10 text-center">
              <div className="flex justify-center gap-2 mb-5 flex-wrap">
                {(["Geospatial RAG", "Satellite Imagery", "Gemini 2.0 Flash", "Multi-Hop Reasoning"] as const).map((t, i) => (
                  <Tag key={t} color={["#22d3ee", "#4ade80", "#a78bfa", "#fbbf24"][i]}>{t}</Tag>
                ))}
              </div>
              <h1 className="text-3xl font-bold tracking-tight mb-3">GeoRAG Intelligence</h1>
              <p className="text-[#555] text-sm leading-relaxed max-w-lg mx-auto">
                Query a multi-modal geospatial knowledge base built from satellite imagery and
                earth observation reports. Powered by Gemini 2.0 Flash via OpenRouter.
              </p>
            </div>

            {/* Index stats bar */}
            {stats && (
              <div className="mb-5 flex items-center gap-3 px-4 py-2.5 rounded-lg border border-[#1a1a1a] bg-[#0a0a0a]">
                <span
                  className="w-2 h-2 rounded-full shrink-0"
                  style={{ backgroundColor: stats.index_ready ? "#4ade80" : "#f87171" }}
                />
                <span className="mono text-[11px] text-[#444]">
                  Index: {stats.total_documents} docs
                  {stats.text_count > 0 && ` · ${stats.text_count} text`}
                  {stats.image_count > 0 && ` · ${stats.image_count} images`}
                </span>
                <span className="flex-1" />
                <span className="mono text-[10px]" style={{ color: stats.index_ready ? "#4ade80" : "#f87171" }}>
                  {stats.index_ready ? "ready" : "indexing…"}
                </span>
              </div>
            )}

            {error && (
              <div className="mb-4 p-3 bg-[#f87171]/10 border border-[#f87171]/30 rounded-lg">
                <p className="text-[#f87171] text-sm mono">{error}</p>
              </div>
            )}

            <div className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-xl p-6 space-y-5">
              <div>
                <label className="block text-[10px] mono uppercase tracking-widest text-[#444] mb-2">
                  Geospatial Query <span className="text-[#f87171]">*</span>
                </label>
                <textarea
                  rows={3}
                  value={query}
                  onChange={e => setQuery(e.target.value)}
                  placeholder="e.g. Analyze glacial melt patterns and downstream flooding risk…"
                  className="w-full bg-[#0a0a0a] border border-[#1e1e1e] rounded-lg px-4 py-3 text-[#ddd] text-sm mono placeholder-[#333] focus:outline-none focus:border-[#22d3ee]/50 transition-colors resize-none"
                />
              </div>

              <div>
                <p className="text-[10px] mono uppercase tracking-widest text-[#444] mb-3">Example Queries</p>
                <div className="space-y-2">
                  {EXAMPLE_QUERIES.map(q => (
                    <button
                      key={q}
                      onClick={() => setQuery(q)}
                      className="w-full text-left px-3 py-2 rounded border border-[#1a1a1a] text-[11px] text-[#444] mono hover:border-[#22d3ee]/30 hover:text-[#22d3ee] transition-colors"
                    >
                      ▸ {q}
                    </button>
                  ))}
                </div>
              </div>

              <button
                onClick={submit}
                disabled={!query.trim()}
                className="w-full py-3 rounded-lg mono text-sm font-semibold transition-all disabled:opacity-25 disabled:cursor-not-allowed"
                style={{
                  borderWidth: 1,
                  borderStyle: "solid",
                  borderColor: query.trim() ? "#22d3ee55" : "#1e1e1e",
                  backgroundColor: query.trim() ? "#22d3ee12" : "transparent",
                  color: query.trim() ? "#22d3ee" : "#333",
                }}
              >
                ANALYZE →
              </button>
            </div>
          </div>
        )}

        {/* ═══ SUBMITTING ═══ */}
        {phase === "submitting" && (
          <div className="fade-up max-w-2xl mx-auto text-center py-24">
            <div className="w-8 h-8 border-2 border-[#22d3ee]/20 border-t-[#22d3ee] rounded-full animate-spin mx-auto mb-5" />
            <p className="mono text-[#444] text-sm">Submitting query…</p>
          </div>
        )}

        {/* ═══ RUNNING ═══ */}
        {phase === "running" && (
          <div className="fade-up max-w-2xl mx-auto">
            <div className="text-center mb-10">
              <p className="text-[10px] mono uppercase tracking-[0.2em] text-[#444] mb-2">Analyzing</p>
              <h2 className="text-lg font-bold text-[#efefef] mb-2 max-w-md mx-auto line-clamp-2">{query}</h2>
              <p className="mono text-[#22d3ee] text-sm tabular-nums">{fmtElapsed(elapsed)}</p>
            </div>

            <div className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-xl p-6">
              <SectionLabel>Agent Pipeline</SectionLabel>
              <div className="space-y-4">
                {[
                  { label: "BM25 Keyword Search", color: "#22d3ee" },
                  { label: "Context Assembly",     color: "#4ade80" },
                  { label: "LLM Synthesis",        color: "#a78bfa" },
                  { label: "Report Generation",    color: "#fbbf24" },
                ].map(step => (
                  <div key={step.label} className="flex items-center gap-3">
                    <div
                      className="w-5 h-5 rounded-full border flex items-center justify-center shrink-0"
                      style={{ borderColor: step.color + "44", backgroundColor: step.color + "0d" }}
                    >
                      <div className="w-1.5 h-1.5 rounded-full animate-pulse" style={{ backgroundColor: step.color }} />
                    </div>
                    <span className="text-sm text-[#666]">{step.label}</span>
                    <span className="flex-1 h-px bg-[#161616]" />
                    <span className="mono text-[10px] text-[#2a2a2a]">running…</span>
                  </div>
                ))}
              </div>
              <p className="text-[11px] text-[#333] mono mt-6 text-center">
                Typical completion: 30 – 90 s · timeout: 2 min
              </p>
            </div>
          </div>
        )}

        {/* ═══ DONE ═══ */}
        {phase === "done" && job && (
          <div className="fade-up space-y-8">
            <div className="flex items-start justify-between flex-wrap gap-3">
              <div>
                <p className="text-[10px] mono uppercase tracking-[0.2em] text-[#444] mb-1">Geospatial Intelligence Report</p>
                <h2 className="text-lg font-bold text-[#efefef] max-w-xl">{query}</h2>
              </div>
              <div className="flex gap-2 flex-wrap">
                {job.response && (
                  <button
                    onClick={async () => {
                      await navigator.clipboard.writeText(job.response!);
                      setCopied(true);
                      setTimeout(() => setCopied(false), 2000);
                    }}
                    className="px-3 py-1.5 rounded border border-[#1e1e1e] text-[11px] mono text-[#444] hover:text-[#22d3ee] hover:border-[#22d3ee]/30 transition-colors"
                  >
                    {copied ? "copied ✓" : "copy report"}
                  </button>
                )}
                <button
                  onClick={reset}
                  className="px-3 py-1.5 rounded border border-[#22d3ee]/40 text-[11px] mono text-[#22d3ee] hover:bg-[#22d3ee]/10 transition-colors"
                >
                  new query →
                </button>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <KpiCard
                label="Status"
                value={job.status}
                color={job.status === "completed" ? "#4ade80" : "#f87171"}
              />
              <KpiCard
                label="Elapsed"
                value={fmtElapsed(elapsed)}
                color="#22d3ee"
                sub="wall clock"
              />
            </div>

            {job.status !== "completed" && (
              <div className="p-4 bg-[#f87171]/10 border border-[#f87171]/30 rounded-lg">
                <p className="text-[#f87171] text-sm mono">{job.error ?? `Run ended with status: ${job.status}`}</p>
              </div>
            )}

            {job.response && (
              <div>
                <SectionLabel>Intelligence Report</SectionLabel>
                <div className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-xl p-6 sm:p-8">
                  <GeoReport content={job.response} />
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* ── FOOTER ── */}
      <footer className="border-t border-[#141414] mt-20 py-6">
        <div className="max-w-4xl mx-auto px-4 flex flex-col sm:flex-row items-center justify-between gap-3">
          <p className="text-[11px] mono text-[#2a2a2a]">
            georag · gemini-2.0-flash · bm25 · next.js 14
          </p>
          <div className="flex gap-2 flex-wrap justify-center">
            {(["Satellite", "Multi-Modal", "RAG", "Geospatial"] as const).map((t, i) => (
              <Tag key={t} color={["#22d3ee", "#4ade80", "#a78bfa", "#fbbf24"][i]}>{t}</Tag>
            ))}
          </div>
        </div>
      </footer>
    </div>
  );
}
