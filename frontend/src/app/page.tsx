
"use client";

import { useCallback, useMemo, useState } from "react";

import {
  Activity,
  BrainCircuit,
  Network,
  Search,
  Database,
  MessageSquare,
  ChevronRight,
  Loader2,
  Sparkles,
  FileText,
  Zap,
  CircleCheck,
  AlertCircle,
} from "lucide-react";

import GraphExplorer from "@/components/GraphExplorer";

const API_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

type JsonObject = Record<string, any>;

type GraphData = {
  nodes: JsonObject[];
  edges: JsonObject[];
  statistics?: JsonObject;
};

function getText(value: any): string {
  if (typeof value === "string") return value;
  if (typeof value === "number") return String(value);
  return "";
}

function StatCard({
  label,
  value,
  icon: Icon,
  color,
}: {
  label: string;
  value: string | number;
  icon: any;
  color: string;
}) {
  return (
    <div className="rounded-xl border border-white/10 bg-[#171c2b] p-4 transition hover:border-white/20">
      <div className="flex items-center justify-between">
        <span className="text-sm text-slate-400">{label}</span>
        <Icon size={18} className={color} />
      </div>

      <p className="mt-3 text-2xl font-bold text-white">
        {value}
      </p>
    </div>
  );
}

export default function Home() {
  const [question, setQuestion] = useState(
    "Which software skills are associated with Chief Executives?"
  );

  const [topK, setTopK] = useState(4);
  const [graphTopK, setGraphTopK] = useState(5);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const [response, setResponse] = useState<JsonObject | null>(null);
  const [activeTab, setActiveTab] = useState("overview");

  // --------------------------------------------------
  // API SEARCH
  // --------------------------------------------------

  const runSearch = useCallback(async () => {
    if (!question.trim() || loading) return;

    setLoading(true);
    setError("");

    try {
      const res = await fetch(`${API_URL}/chat`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          question: question.trim(),
          top_k: topK,
          graph_top_k: graphTopK,
        }),
      });

      const contentType = res.headers.get("content-type");

      if (!contentType?.includes("application/json")) {
        throw new Error(
          `Unexpected API response: ${res.status}. Check the backend URL.`
        );
      }

      const data = await res.json();

      if (!res.ok) {
        throw new Error(
          data?.detail
            ? JSON.stringify(data.detail)
            : `API error: ${res.status}`
        );
      }

      setResponse(data);
      setActiveTab("overview");
    } catch (err: any) {
      setError(
        err.message ||
          "Unable to connect to FastAPI. Check that the backend is running."
      );
    } finally {
      setLoading(false);
    }
  }, [question, topK, graphTopK, loading]);

  // --------------------------------------------------
  // NORMALIZE API RESPONSE
  // --------------------------------------------------

  const graph: GraphData = useMemo(() => {
    const raw = response?.graph_visualization;

    return {
      nodes: Array.isArray(raw?.nodes) ? raw.nodes : [],
      edges: Array.isArray(raw?.edges) ? raw.edges : [],
      statistics: raw?.statistics || {},
    };
  }, [response]);

  const semanticSources = useMemo(() => {
    const sources = response?.sources?.semantic;

    return Array.isArray(sources) ? sources : [];
  }, [response]);

  const graphSources = useMemo(() => {
    const sources = response?.sources?.graph;

    return Array.isArray(sources) ? sources : [];
  }, [response]);

  // --------------------------------------------------
  // ANSWER AND CONTEXT
  // --------------------------------------------------

  const answer = response?.answer;

  const answerText =
    typeof answer === "string"
      ? answer
      : answer?.text || "";

  const retrieval = response?.retrieval || {};
  const contexts = response?.contexts || {};

  const warnings = Array.isArray(response?.warnings)
    ? response.warnings
    : [];

  // --------------------------------------------------
  // GRAPH STATISTICS
  // --------------------------------------------------

  const statistics = graph.statistics || {};

  const graphNodesCount =
    statistics.total_nodes ?? graph.nodes.length;

  const graphEdgesCount =
    statistics.total_edges ?? graph.edges.length;

  // --------------------------------------------------
  // NAVIGATION
  // --------------------------------------------------

  const tabs = [
    {
      id: "overview",
      label: "Overview",
      icon: Activity,
    },
    {
      id: "graph",
      label: "Knowledge Graph",
      icon: Network,
    },
    {
      id: "semantic",
      label: "Semantic Search",
      icon: Database,
    },
    {
      id: "sources",
      label: "Sources & Context",
      icon: FileText,
    },
  ];

  return (
    <main className="min-h-screen bg-[#0c1020] text-white">
      <div className="flex min-h-screen">

        {/* =========================================
            SIDEBAR
        ========================================= */}

        <aside className="hidden w-64 shrink-0 border-r border-white/10 bg-[#111627] p-5 lg:flex lg:flex-col">

          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-blue-600">
              <BrainCircuit size={23} />
            </div>

            <div>
              <h1 className="font-bold tracking-wide">
                JobScope AI
              </h1>

              <p className="text-xs text-slate-500">
                Intelligence Platform
              </p>
            </div>
          </div>

          <div className="mt-10">
            <p className="mb-3 text-[10px] font-semibold uppercase tracking-widest text-slate-500">
              Workspace
            </p>

            {tabs.map((tab) => {
              const Icon = tab.icon;

              return (
                <button
                  key={tab.id}
                  onClick={() => setActiveTab(tab.id)}
                  className={`mb-1 flex w-full items-center gap-3 rounded-lg px-3 py-3 text-sm transition ${
                    activeTab === tab.id
                      ? "bg-blue-600/15 text-blue-400"
                      : "text-slate-400 hover:bg-white/5 hover:text-white"
                  }`}
                >
                  <Icon size={18} />

                  {tab.label}

                  {activeTab === tab.id && (
                    <ChevronRight
                      size={15}
                      className="ml-auto"
                    />
                  )}
                </button>
              );
            })}
          </div>

          <div className="mt-auto rounded-xl border border-white/10 bg-[#171c2b] p-4">
            <div className="flex items-center gap-2 text-sm font-medium">
              <CircleCheck
                size={16}
                className="text-emerald-400"
              />

              Hybrid RAG
            </div>

            <p className="mt-2 text-xs leading-5 text-slate-500">
              Semantic retrieval, metadata filtering and knowledge graph.
            </p>
          </div>
        </aside>

        {/* =========================================
            MAIN CONTENT
        ========================================= */}

        <section className="min-w-0 flex-1">

          {/* HEADER */}

          <header className="flex flex-wrap items-center justify-between gap-4 border-b border-white/10 px-5 py-5 md:px-8">

            <div>
              <div className="flex items-center gap-2 text-sm text-slate-500">
                <span>JobScope AI</span>

                <ChevronRight size={14} />

                <span className="text-slate-300">
                  Workspace
                </span>
              </div>

              <h2 className="mt-2 text-xl font-bold">
                Intelligent Skills Explorer
              </h2>

              <p className="mt-1 text-xs text-slate-500">
                Explore occupations, software skills and competencies.
              </p>
            </div>

            <div className="flex items-center gap-2 rounded-lg border border-white/10 bg-[#171c2b] px-3 py-2 text-xs text-slate-400">
              <span className="h-2 w-2 rounded-full bg-emerald-400" />

              API: {API_URL}
            </div>
          </header>

          <div className="space-y-6 p-5 md:p-8">

            {/* =====================================
                SEARCH SECTION
            ===================================== */}

            <section className="rounded-2xl border border-white/10 bg-[#171c2b] p-5 md:p-6">

              <div className="mb-4 flex items-center gap-2">
                <Sparkles
                  size={18}
                  className="text-blue-400"
                />

                <h3 className="font-semibold">
                  Ask JobScope AI
                </h3>

                <span className="ml-auto rounded-full bg-blue-500/10 px-3 py-1 text-xs text-blue-400">
                  Hybrid RAG
                </span>
              </div>

              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  runSearch();
                }}
              >
                <textarea
                  value={question}
                  onChange={(e) => setQuestion(e.target.value)}
                  placeholder="Ask about occupations, software skills or competencies..."
                  rows={3}
                  className="w-full resize-none rounded-xl border border-white/10 bg-[#0c1020] p-4 text-sm text-white outline-none transition placeholder:text-slate-600 focus:border-blue-500"
                />

                <div className="mt-4 flex flex-wrap items-center gap-4">

                  {/* Semantic Top K */}

                  <label className="text-xs text-slate-400">
                    Semantic Top-K

                    <select
                      value={topK}
                      onChange={(e) => setTopK(Number(e.target.value))}
                      className="ml-2 rounded-lg border border-white/10 bg-[#0c1020] px-3 py-2 text-white"
                    >
                      {[1, 2, 3, 4].map((n) => (
                        <option key={n} value={n}>
                          {n}
                        </option>
                      ))}
                    </select>
                  </label>

                  {/* Graph Top K */}

                  <label className="text-xs text-slate-400">
                    Graph Top-K

                    <select
                      value={graphTopK}
                      onChange={(e) => setGraphTopK(Number(e.target.value))}
                      className="ml-2 rounded-lg border border-white/10 bg-[#0c1020] px-3 py-2 text-white"
                    >
                      {[1, 2, 3, 4, 5, 10].map((n) => (
                        <option key={n} value={n}>
                          {n}
                        </option>
                      ))}
                    </select>
                  </label>

                  {/* Search Button */}

                  <button
                    type="submit"
                    disabled={loading || !question.trim()}
                    className="ml-auto flex items-center gap-2 rounded-xl bg-blue-600 px-5 py-3 text-sm font-semibold transition hover:bg-blue-500 disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    {loading ? (
                      <Loader2
                        size={17}
                        className="animate-spin"
                      />
                    ) : (
                      <Search size={17} />
                    )}

                    {loading ? "Analyzing..." : "Search"}
                  </button>
                </div>
              </form>

              {/* API Error */}

              {error && (
                <div className="mt-4 flex items-start gap-2 rounded-lg border border-red-500/20 bg-red-500/10 p-3 text-sm text-red-300">
                  <AlertCircle
                    size={18}
                    className="shrink-0"
                  />

                  <span>{error}</span>
                </div>
              )}
            </section>

            {/* =====================================
                NAVIGATION TABS
            ===================================== */}

            <nav className="flex gap-2 overflow-x-auto border-b border-white/10 pb-3">

              {tabs.map((tab) => {
                const Icon = tab.icon;

                return (
                  <button
                    key={tab.id}
                    onClick={() => setActiveTab(tab.id)}
                    className={`flex shrink-0 items-center gap-2 rounded-lg px-4 py-2 text-sm transition ${
                      activeTab === tab.id
                        ? "bg-blue-600 text-white"
                        : "text-slate-400 hover:bg-white/5 hover:text-white"
                    }`}
                  >
                    <Icon size={16} />

                    {tab.label}
                  </button>
                );
              })}
            </nav>

            {/* =====================================
                EMPTY STATE
            ===================================== */}

            {!response && (
              <div className="flex min-h-[350px] flex-col items-center justify-center rounded-2xl border border-dashed border-white/10 bg-[#111627] text-center">

                <div className="mb-4 rounded-2xl bg-blue-500/10 p-5">
                  <BrainCircuit
                    size={35}
                    className="text-blue-400"
                  />
                </div>

                <h3 className="text-lg font-semibold">
                  Explore professional skills
                </h3>

                <p className="mt-2 max-w-md text-sm text-slate-500">
                  Ask a question to retrieve software skills, explore RDF
                  competencies and visualize the knowledge graph.
                </p>
              </div>
            )}

            {/* =====================================
                SEARCH RESULTS
            ===================================== */}

            {response && (
              <>

                {/* ---------------------------------
                    OVERVIEW
                --------------------------------- */}

                {activeTab === "overview" && (
                  <div className="space-y-6">

                    {/* Statistics */}

                    <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">

                      <StatCard
                        label="Semantic Results"
                        value={semanticSources.length}
                        icon={Database}
                        color="text-blue-400"
                      />

                      <StatCard
                        label="Graph Results"
                        value={graphSources.length}
                        icon={Network}
                        color="text-violet-400"
                      />

                      <StatCard
                        label="Graph Nodes"
                        value={graphNodesCount}
                        icon={BrainCircuit}
                        color="text-emerald-400"
                      />

                      <StatCard
                        label="Graph Relations"
                        value={graphEdgesCount}
                        icon={Activity}
                        color="text-amber-400"
                      />
                    </div>

                    {/* AI Answer */}

                    <section className="rounded-2xl border border-white/10 bg-[#171c2b] p-6">

                      <div className="mb-4 flex items-center gap-2">
                        <MessageSquare
                          size={18}
                          className="text-blue-400"
                        />

                        <h3 className="font-semibold">
                          AI Generated Answer
                        </h3>
                      </div>

                      {answerText ? (
                        <p className="whitespace-pre-wrap text-sm leading-7 text-slate-300">
                          {answerText}
                        </p>
                      ) : (
                        <p className="text-sm text-slate-500">
                          No answer text was returned by the API.
                        </p>
                      )}

                      <div className="mt-5 flex flex-wrap gap-3 border-t border-white/10 pt-4 text-xs text-slate-500">

                        <span>
                          Model: {answer?.model || "Not provided"}
                        </span>

                        <span>
                          Status: {answer?.status || "Not provided"}
                        </span>

                        <span>
                          Strategy: {retrieval.strategy || "Hybrid"}
                        </span>
                      </div>
                    </section>

                    {/* Warnings */}

                    {warnings.length > 0 && (
                      <section className="rounded-xl border border-amber-500/20 bg-amber-500/5 p-4">

                        <h3 className="mb-2 text-sm font-semibold text-amber-300">
                          Warnings
                        </h3>

                        {warnings.map((warning: any, i: number) => (
                          <p
                            key={i}
                            className="text-xs text-amber-200/70"
                          >
                            {getText(warning)}
                          </p>
                        ))}
                      </section>
                    )}

                    {/* Retrieval Architecture */}

                    <div className="grid gap-4 md:grid-cols-2">

                      <div className="rounded-xl border border-white/10 bg-[#171c2b] p-5">

                        <div className="mb-3 flex items-center gap-2">
                          <Database
                            size={17}
                            className="text-blue-400"
                          />

                          <h3 className="font-semibold">
                            Semantic RAG
                          </h3>
                        </div>

                        <p className="text-sm text-slate-400">
                          Vector retrieval from Qdrant with metadata filtering.
                        </p>

                        <p className="mt-3 text-2xl font-bold">
                          {semanticSources.length}

                          <span className="ml-2 text-xs font-normal text-slate-500">
                            sources
                          </span>
                        </p>
                      </div>

                      <div className="rounded-xl border border-white/10 bg-[#171c2b] p-5">

                        <div className="mb-3 flex items-center gap-2">
                          <Network
                            size={17}
                            className="text-violet-400"
                          />

                          <h3 className="font-semibold">
                            GraphRAG
                          </h3>
                        </div>

                        <p className="text-sm text-slate-400">
                          Occupation, software and RDF competency relationships.
                        </p>

                        <p className="mt-3 text-2xl font-bold">
                          {graphSources.length}

                          <span className="ml-2 text-xs font-normal text-slate-500">
                            sources
                          </span>
                        </p>
                      </div>
                    </div>
                  </div>
                )}

                {/* ---------------------------------
                    KNOWLEDGE GRAPH
                --------------------------------- */}

                {activeTab === "graph" && (
                  <div className="space-y-4">

                    <GraphExplorer graph={graph} />

                    <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">

                      <StatCard
                        label="Nodes"
                        value={graphNodesCount}
                        icon={Network}
                        color="text-blue-400"
                      />

                      <StatCard
                        label="Edges"
                        value={graphEdgesCount}
                        icon={Activity}
                        color="text-violet-400"
                      />

                      <StatCard
                        label="Graph Sources"
                        value={graphSources.length}
                        icon={Database}
                        color="text-emerald-400"
                      />

                      <StatCard
                        label="Strategy"
                        value={retrieval.strategy || "Hybrid"}
                        icon={Zap}
                        color="text-amber-400"
                      />
                    </div>
                  </div>
                )}

                {/* ---------------------------------
                    SEMANTIC SEARCH
                --------------------------------- */}

                {activeTab === "semantic" && (
                  <section className="space-y-4">

                    <div>
                      <h3 className="font-semibold">
                        Semantic Search Results
                      </h3>

                      <p className="mt-1 text-xs text-slate-500">
                        Documents retrieved from Qdrant.
                      </p>
                    </div>

                    {semanticSources.length === 0 ? (
                      <p className="rounded-xl bg-[#171c2b] p-6 text-sm text-slate-500">
                        No semantic sources returned.
                      </p>
                    ) : (
                      semanticSources.map(
                        (item: JsonObject, index: number) => (
                          <article
                            key={item.id ?? index}
                            className="rounded-xl border border-white/10 bg-[#171c2b] p-5 transition hover:border-white/20"
                          >

                            <div className="flex items-center justify-between gap-3">

                              <h4 className="font-semibold">
                                {item.title ||
                                  item.workplace_example ||
                                  item.name ||
                                  `Result ${index + 1}`}
                              </h4>

                              <span className="rounded-lg bg-blue-500/10 px-2 py-1 text-xs text-blue-400">
                                {item.score ??
                                  item.similarity ??
                                  "Retrieved"}
                              </span>
                            </div>

                            <div className="mt-3 grid gap-2 text-xs text-slate-400 sm:grid-cols-2">

                              <p>
                                Occupation: {item.title || item.occupation || "—"}
                              </p>

                              <p>
                                Software: {item.workplace_example || item.software || "—"}
                              </p>

                              <p>
                                Category: {item.element_name || item.category || "—"}
                              </p>

                              <p>
                                O*NET Code: {item.onetsoc_code || "—"}
                              </p>

                              <p>
                                Hot Technology: {item.hot_technology ?? "—"}
                              </p>

                              <p>
                                In Demand: {item.in_demand ?? "—"}
                              </p>
                            </div>

                            {item.text && (
                              <p className="mt-3 text-sm leading-6 text-slate-400">
                                {item.text}
                              </p>
                            )}
                          </article>
                        )
                      )
                    )}
                  </section>
                )}

                {/* ---------------------------------
                    SOURCES AND CONTEXT
                --------------------------------- */}

                {activeTab === "sources" && (
                  <section className="space-y-5">

                    {/* Semantic Context */}

                    <div className="rounded-xl border border-white/10 bg-[#171c2b] p-5">

                      <h3 className="mb-3 flex items-center gap-2 font-semibold">
                        <Database
                          size={17}
                          className="text-blue-400"
                        />

                        Semantic Context
                      </h3>

                      <pre className="max-h-72 overflow-auto whitespace-pre-wrap break-words text-xs leading-6 text-slate-400">
                        {getText(contexts.semantic) ||
                          "No semantic context returned."}
                      </pre>
                    </div>

                    {/* Graph Context */}

                    <div className="rounded-xl border border-white/10 bg-[#171c2b] p-5">

                      <h3 className="mb-3 flex items-center gap-2 font-semibold">
                        <Network
                          size={17}
                          className="text-violet-400"
                        />

                        Graph Context
                      </h3>

                      <pre className="max-h-72 overflow-auto whitespace-pre-wrap break-words text-xs leading-6 text-slate-400">
                        {getText(contexts.graph) ||
                          "No graph context returned."}
                      </pre>
                    </div>

                    {/* Combined Context */}

                    <div className="rounded-xl border border-white/10 bg-[#171c2b] p-5">

                      <h3 className="mb-3 flex items-center gap-2 font-semibold">
                        <Sparkles
                          size={17}
                          className="text-emerald-400"
                        />

                        Combined Context
                      </h3>

                      <pre className="max-h-96 overflow-auto whitespace-pre-wrap break-words text-xs leading-6 text-slate-400">
                        {getText(contexts.combined) ||
                          "No combined context returned."}
                      </pre>
                    </div>

                    {/* Raw API Response */}

                    <div className="rounded-xl border border-white/10 bg-[#171c2b] p-5">

                      <h3 className="mb-3 font-semibold">
                        Raw API Response
                      </h3>

                      <pre className="max-h-96 overflow-auto whitespace-pre-wrap break-words text-xs leading-5 text-slate-400">
                        {JSON.stringify(response, null, 2)}
                      </pre>
                    </div>
                  </section>
                )}
              </>
            )}
          </div>

          {/* FOOTER */}

          <footer className="border-t border-white/10 px-8 py-5 text-center text-xs text-slate-600">
            JobScope AI · Hybrid Search · Semantic RAG · GraphRAG · Knowledge Graph
          </footer>
        </section>
      </div>
    </main>
  );
}
