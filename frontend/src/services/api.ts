// API client. All pages must call the backend through this module only.

const BASE_URL: string =
  (import.meta as { env?: Record<string, string> }).env?.VITE_API_BASE_URL ?? "/api";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE_URL}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!res.ok) {
    throw new Error(`API ${res.status}: ${await res.text()}`);
  }
  return res.json() as Promise<T>;
}

export interface KPI {
  metric_name: string;
  value: number;
  unit?: string | null;
  period?: string | null;
  confidence?: number | null;
}

export interface Document {
  document_id: number;
  company_id: number;
  ticker: string;
  filing_type: string;
  period_end?: string | null;
  source_path?: string | null;
  ingested_at?: string | null;
}

export interface IngestRequest {
  ticker: string;
  name: string;
  source_path: string;
  sector?: string;
  filing_type?: string;
  period_end?: string | null;
}

export interface IngestResponse {
  document: Document;
  chunks: number;
  kpis: KPI[];
}

export interface DashboardSummary {
  companies: number;
  documents: number;
  kpis: number;
  top_metrics: Record<string, unknown>[];
}

export interface CompareRequest {
  tickers: string[];
  metrics?: string[];
  periods?: string[];
}

export interface ComparisonRow {
  ticker: string;
  metric: string;
  value: number;
  period?: string | null;
}

export interface CompareResponse {
  rows: ComparisonRow[];
  as_of: string;
}

export interface ResearchQuery {
  question: string;
  tickers?: string[];
  top_k?: number;
}

export interface CitedChunk {
  text: string;
  source: string;
  score: number;
}

export interface ResearchResponse {
  answer: string;
  citations: CitedChunk[];
}

export interface Health {
  status: string;
  version: string;
  services: Record<string, string>;
}

export const api = {
  health: () => request<Health>("/health"),
  listDocuments: () => request<Document[]>("/documents"),
  ingest: (body: IngestRequest) =>
    request<IngestResponse>("/documents/ingest", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  dashboard: () => request<DashboardSummary>("/dashboard/summary"),
  compare: (body: CompareRequest) =>
    request<CompareResponse>("/compare", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  research: (body: ResearchQuery) =>
    request<ResearchResponse>("/research", {
      method: "POST",
      body: JSON.stringify(body),
    }),
};
