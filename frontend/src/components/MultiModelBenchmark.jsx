import { useState, useEffect } from 'react';

const API_BASE = 'http://localhost:8000';

export default function MultiModelBenchmark() {
  // Model discovery and runner state
  const [models, setModels] = useState([]);
  const [selectedModels, setSelectedModels] = useState([]);
  const [loadingModels, setLoadingModels] = useState(true);
  const [running, setRunning] = useState(false);
  const [experimentName, setExperimentName] = useState('Phase 5 Multi-Model Baseline');
  const [questionLimit, setQuestionLimit] = useState(5);
  const [error, setError] = useState(null);

  // Phase 6 Intelligence & History State
  const [history, setHistory] = useState([]);
  const [selectedExpId, setSelectedExpId] = useState(null);
  const [analysisData, setAnalysisData] = useState(null);
  const [comparisonData, setComparisonData] = useState(null);
  const [loadingAnalysis, setLoadingAnalysis] = useState(false);
  const [showFormulaExplainer, setShowFormulaExplainer] = useState(false);
  const [activeTab, setActiveTab] = useState('overview'); // 'overview' | 'questions' | 'reasoning' | 'failures'

  // Fetch initial history and model availability on mount
  useEffect(() => {
    fetchModelAvailability();
    fetchExperimentHistory();
  }, []);

  const fetchModelAvailability = async () => {
    setLoadingModels(true);
    try {
      const res = await fetch(`${API_BASE}/api/experiments/models`);
      if (res.ok) {
        const data = await res.json();
        setModels(data);
        const available = data.filter((m) => m.available).map((m) => m.model_id);
        setSelectedModels(available);
      }
    } catch (err) {
      console.error('Failed to fetch model availability:', err);
    } finally {
      setLoadingModels(false);
    }
  };

  const fetchExperimentHistory = async () => {
    try {
      const res = await fetch(`${API_BASE}/api/experiments/history`);
      if (res.ok) {
        const data = await res.json();
        setHistory(data);
        if (data.length > 0) {
          // Select newest completed experiment by default
          loadExperimentIntelligence(data[0].experiment_id);
        }
      }
    } catch (err) {
      console.warn('Failed to load experiment history:', err);
    }
  };

  const loadExperimentIntelligence = async (expId) => {
    if (!expId) return;
    setSelectedExpId(expId);
    setLoadingAnalysis(true);
    setError(null);

    try {
      const [analysisRes, compRes] = await Promise.all([
        fetch(`${API_BASE}/api/experiments/${expId}/analysis`),
        fetch(`${API_BASE}/api/experiments/${expId}/comparison`),
      ]);

      if (analysisRes.ok && compRes.ok) {
        const aData = await analysisRes.json();
        const cData = await compRes.json();
        setAnalysisData(aData);
        setComparisonData(cData);
      } else {
        throw new Error('Failed to retrieve experiment intelligence data.');
      }
    } catch (err) {
      console.error('Error loading experiment analysis:', err);
      setError(err.message || 'Could not load experiment analysis.');
    } finally {
      setLoadingAnalysis(false);
    }
  };

  const toggleModelSelection = (modelId) => {
    setSelectedModels((prev) =>
      prev.includes(modelId) ? prev.filter((id) => id !== modelId) : [...prev, modelId]
    );
  };

  const handleRunBenchmark = async () => {
    if (selectedModels.length === 0) {
      setError('Please select at least one available model.');
      return;
    }

    setRunning(true);
    setError(null);

    try {
      const res = await fetch(`${API_BASE}/api/experiments/run`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          name: experimentName || 'Multi-Model Benchmark',
          model_ids: selectedModels,
          question_limit: questionLimit,
        }),
      });

      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `Server returned HTTP ${res.status}`);
      }

      const report = await res.json();
      await fetchExperimentHistory();
      loadExperimentIntelligence(report.experiment_id);
    } catch (err) {
      console.error('Experiment failed:', err);
      setError(err.message || 'Benchmark execution failed.');
    } finally {
      setRunning(false);
    }
  };

  // Helper for array or single object winner rendering
  const renderModelBadgeItems = (item) => {
    if (!item) return <span className="text-surface-200/40 italic">None</span>;
    const items = Array.isArray(item) ? item : [item];
    return items.map((m, idx) => (
      <span key={idx} className="font-semibold text-surface-100">
        {m.display_name} {items.length > 1 && idx < items.length - 1 ? '· ' : ''}
      </span>
    ));
  };

  return (
    <div className="space-y-8">
      {/* ── Top Header & Experiment Selector ──────────────────────── */}
      <div className="rounded-2xl border border-surface-800/60 bg-surface-900/40 p-6 backdrop-blur-sm shadow-sm">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-6">
          <div>
            <div className="inline-flex items-center gap-2 rounded-full border border-primary-500/30 bg-primary-500/10 px-3 py-0.5 text-xs text-primary-300 mb-2">
              <span className="h-1.5 w-1.5 rounded-full bg-primary-400 animate-pulse" />
              <span>Phase 6 · Multi-Model Intelligence &amp; Analysis</span>
            </div>
            <h3 className="text-2xl font-bold tracking-tight text-surface-100">
              Multi-Model Analysis Dashboard
            </h3>
            <p className="text-xs sm:text-sm text-surface-200/60 mt-1">
              Transparent, deterministic evaluation comparing local LLMs under frozen Phase 4/5 benchmark rules.
            </p>
          </div>

          {/* Historical Experiment Selector */}
          <div className="flex flex-col sm:flex-row items-stretch sm:items-center gap-3 bg-surface-950/60 p-3 rounded-xl border border-surface-800/80">
            <div className="text-xs text-surface-200/70 font-medium whitespace-nowrap">
              📁 Stored Experiments:
            </div>
            <select
              value={selectedExpId || ''}
              onChange={(e) => loadExperimentIntelligence(e.target.value)}
              disabled={loadingAnalysis || history.length === 0}
              className="rounded-lg border border-surface-700/60 bg-surface-800/80 px-3 py-1.5 text-xs text-surface-100 font-medium focus:border-primary-500 focus:outline-none cursor-pointer max-w-xs truncate"
            >
              {history.map((exp) => (
                <option key={exp.experiment_id} value={exp.experiment_id}>
                  {exp.name} ({exp.model_count} Models · {exp.question_count} Qs)
                </option>
              ))}
            </select>
            <button
              onClick={fetchExperimentHistory}
              title="Refresh Experiment History"
              className="rounded-lg border border-surface-700/60 bg-surface-800/40 p-2 text-surface-200 hover:text-white hover:bg-surface-700/40 transition-colors"
            >
              <svg className="h-3.5 w-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 4v5h.582m15.356 2A8.001 8.001 0 004.582 9m0 0H9m11 11v-5h-.581m0 0a8.003 8.003 0 01-15.357-2m15.357 2H15" />
              </svg>
            </button>
          </div>
        </div>

        {error && (
          <div className="mt-4 rounded-xl border border-red-500/30 bg-red-500/10 p-3 text-xs text-red-300">
            {error}
          </div>
        )}
      </div>

      {/* ── Main Intelligence View (When Data Loaded) ─────────────── */}
      {analysisData && comparisonData && (
        <div className="space-y-8">
          {/* 1. Winner & Dimension Cards (5 Badges) */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
            <WinnerCard
              badge="🏆"
              title="Best Overall"
              content={renderModelBadgeItems(comparisonData.winner)}
              subtitle={
                analysisData.winner
                  ? `Overall Score: ${analysisData.winner.overall_score.toFixed(4)}`
                  : 'Highest multi-factor rank'
              }
              accent="border-amber-500/40 bg-amber-500/10 text-amber-300"
            />
            <WinnerCard
              badge="🎯"
              title="Highest Accuracy"
              content={renderModelBadgeItems(comparisonData.highest_accuracy_model)}
              subtitle={
                comparisonData.highest_accuracy_model
                  ? `${((Array.isArray(comparisonData.highest_accuracy_model) ? comparisonData.highest_accuracy_model[0] : comparisonData.highest_accuracy_model).effective_accuracy * 100).toFixed(1)}% Effective Acc`
                  : 'Effective accuracy'
              }
              accent="border-primary-500/40 bg-primary-500/10 text-primary-300"
            />
            <WinnerCard
              badge="🛡️"
              title="Most Reliable"
              content={renderModelBadgeItems(comparisonData.most_reliable_model)}
              subtitle={
                comparisonData.most_reliable_model
                  ? `${((Array.isArray(comparisonData.most_reliable_model) ? comparisonData.most_reliable_model[0] : comparisonData.most_reliable_model).completion_reliability * 100).toFixed(1)}% Reliable`
                  : 'Zero failure rate'
              }
              accent="border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
            />
            <WinnerCard
              badge="⚡"
              title="Fastest Latency"
              content={renderModelBadgeItems(comparisonData.fastest_model)}
              subtitle={
                comparisonData.fastest_model
                  ? `${Math.round((Array.isArray(comparisonData.fastest_model) ? comparisonData.fastest_model[0] : comparisonData.fastest_model).average_request_latency_ms)} ms avg`
                  : 'Fastest request time'
              }
              accent="border-sky-500/40 bg-sky-500/10 text-sky-300"
            />
            <WinnerCard
              badge="📉"
              title="Lowest Truncation"
              content={renderModelBadgeItems(comparisonData.lowest_truncation_model)}
              subtitle={
                comparisonData.lowest_truncation_model
                  ? `${((Array.isArray(comparisonData.lowest_truncation_model) ? comparisonData.lowest_truncation_model[0] : comparisonData.lowest_truncation_model).truncation_rate * 100).toFixed(1)}% Truncated`
                  : 'Fewest budget limits'
              }
              accent="border-indigo-500/40 bg-indigo-500/10 text-indigo-300"
            />
          </div>

          {/* Navigation Sub-Tabs */}
          <div className="flex items-center gap-2 border-b border-surface-800/80 pb-3">
            {[
              { id: 'overview', label: '📊 Model Comparison & Leaderboard' },
              { id: 'questions', label: '📋 Question-by-Question Diagnostics' },
              { id: 'reasoning', label: '🧠 Reasoning & Visible Tokens' },
              { id: 'failures', label: '⚠️ Failure Taxonomy Distribution' },
            ].map((tab) => (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                className={`rounded-lg px-3.5 py-1.5 text-xs font-semibold transition-all cursor-pointer ${
                  activeTab === tab.id
                    ? 'bg-primary-500/15 text-primary-300 border border-primary-500/30'
                    : 'text-surface-200/60 hover:text-surface-100 hover:bg-surface-800/40'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>

          {/* ── TAB 1: Overview & Comparative Leaderboard ─────────── */}
          {activeTab === 'overview' && (
            <div className="space-y-6">
              {/* Leaderboard Table */}
              <div className="overflow-x-auto rounded-2xl border border-surface-800/60 bg-surface-900/40">
                <table className="w-full text-left text-xs border-collapse">
                  <thead>
                    <tr className="border-b border-surface-800/80 bg-surface-900/80 text-surface-200/60 font-semibold">
                      <th className="py-3.5 px-4">Rank &amp; Model</th>
                      <th className="py-3.5 px-4 text-center">Status</th>
                      <th className="py-3.5 px-4 text-right">Effective Accuracy</th>
                      <th className="py-3.5 px-4 text-right">Answer Accuracy</th>
                      <th className="py-3.5 px-4 text-right">Reliability</th>
                      <th className="py-3.5 px-4 text-right">Truncation Rate</th>
                      <th className="py-3.5 px-4 text-right">Avg Latency</th>
                      <th className="py-3.5 px-4 text-right">Tok / Sec</th>
                      <th className="py-3.5 px-4 text-right">Speed Factor</th>
                      <th className="py-3.5 px-4 text-right">Overall Score</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-surface-800/40">
                    {comparisonData.results.map((r, idx) => {
                      const isWinner = r.best_overall && r.status === 'completed';
                      return (
                        <tr
                          key={r.model_id}
                          className={`hover:bg-surface-800/20 transition-colors ${
                            isWinner ? 'bg-primary-500/5' : ''
                          }`}
                        >
                          <td className="py-3.5 px-4">
                            <div className="flex items-center gap-2">
                              <span
                                className={`flex h-6 w-6 items-center justify-center rounded-full text-xs font-bold ${
                                  r.overall_rank === 1
                                    ? 'bg-amber-400/20 text-amber-300 border border-amber-400/40'
                                    : r.overall_rank === 2
                                    ? 'bg-slate-300/20 text-slate-300 border border-slate-300/40'
                                    : 'bg-surface-800 text-surface-200/60'
                                }`}
                              >
                                {r.overall_rank || '-'}
                              </span>
                              <div>
                                <div className="font-semibold text-surface-100 flex items-center gap-1.5">
                                  {r.display_name}
                                  {r.best_overall && <span title="Best Overall">🏆</span>}
                                  {r.best_accuracy && <span title="Best Accuracy">🎯</span>}
                                  {r.best_reliability && <span title="Best Reliability">🛡️</span>}
                                  {r.best_speed && <span title="Fastest Latency">⚡</span>}
                                </div>
                                <div className="text-[10px] font-mono text-surface-200/40 truncate max-w-[180px]">
                                  {r.model_id}
                                </div>
                              </div>
                            </div>
                          </td>

                          <td className="py-3.5 px-4 text-center">
                            <span
                              className={`inline-flex items-center px-2 py-0.5 rounded-full text-[10px] font-medium border ${
                                r.status === 'completed'
                                  ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30'
                                  : r.status === 'failed'
                                  ? 'bg-red-500/15 text-red-300 border-red-500/30'
                                  : 'bg-surface-800 text-surface-200/50 border-surface-700/40'
                              }`}
                            >
                              {r.status.toUpperCase()}
                            </span>
                          </td>

                          <td className="py-3.5 px-4 text-right font-medium">
                            {r.status === 'completed' ? (
                              <span className="text-surface-100 font-semibold">
                                {(r.effective_accuracy * 100).toFixed(1)}%
                              </span>
                            ) : (
                              <span className="text-surface-200/40">—</span>
                            )}
                          </td>

                          <td className="py-3.5 px-4 text-right font-medium">
                            {r.status === 'completed' ? (
                              <span className="text-surface-200/80">
                                {(r.answer_accuracy * 100).toFixed(1)}%
                              </span>
                            ) : (
                              <span className="text-surface-200/40">—</span>
                            )}
                          </td>

                          <td className="py-3.5 px-4 text-right font-medium">
                            {r.status === 'completed' ? (
                              <span className="text-surface-100">
                                {(r.completion_reliability * 100).toFixed(1)}%
                              </span>
                            ) : (
                              <span className="text-surface-200/40">—</span>
                            )}
                          </td>

                          <td className="py-3.5 px-4 text-right font-medium">
                            {r.status === 'completed' ? (
                              <span
                                className={
                                  r.truncation_rate > 0 ? 'text-amber-400 font-semibold' : 'text-emerald-400'
                                }
                              >
                                {(r.truncation_rate * 100).toFixed(1)}%
                              </span>
                            ) : (
                              <span className="text-surface-200/40">—</span>
                            )}
                          </td>

                          <td className="py-3.5 px-4 text-right font-mono text-surface-200/80">
                            {r.status === 'completed' && r.average_request_latency_ms > 0 ? (
                              `${Math.round(r.average_request_latency_ms)} ms`
                            ) : (
                              <span className="text-surface-200/40">—</span>
                            )}
                          </td>

                          <td className="py-3.5 px-4 text-right font-mono text-surface-200/80">
                            {r.status === 'completed' && r.average_tokens_per_second ? (
                              `${r.average_tokens_per_second.toFixed(1)} tok/s`
                            ) : (
                              <span className="text-surface-200/40">—</span>
                            )}
                          </td>

                          <td className="py-3.5 px-4 text-right font-mono text-surface-200/80">
                            {r.status === 'completed' ? (
                              r.speed_factor.toFixed(4)
                            ) : (
                              <span className="text-surface-200/40">—</span>
                            )}
                          </td>

                          <td className="py-3.5 px-4 text-right">
                            {r.status === 'completed' ? (
                              <span className="font-bold text-sm text-primary-400">
                                {r.overall_score.toFixed(4)}
                              </span>
                            ) : (
                              <span className="text-surface-200/40">—</span>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              {/* Analytical Callout Summaries */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                {analysisData.model_analysis.map((m) => (
                  <div
                    key={m.model_id}
                    className="rounded-2xl border border-surface-800/60 bg-surface-900/40 p-5 space-y-4 shadow-sm"
                  >
                    <div className="flex items-center justify-between">
                      <h4 className="font-bold text-sm text-surface-100 flex items-center gap-2">
                        <span>🤖</span> {m.display_name}
                      </h4>
                      <span className="text-xs font-mono font-bold text-primary-400">
                        Score: {m.overall_score.toFixed(4)}
                      </span>
                    </div>

                    <p className="text-xs text-surface-200/80 leading-relaxed bg-surface-950/40 p-3 rounded-xl border border-surface-800/60">
                      {m.interpretation}
                    </p>

                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
                      <div>
                        <div className="font-semibold text-emerald-400 mb-1.5 flex items-center gap-1">
                          <span>✓</span> Strengths
                        </div>
                        {m.strengths.length > 0 ? (
                          <ul className="space-y-1 text-surface-200/70 text-[11px] list-disc list-inside">
                            {m.strengths.map((s, idx) => (
                              <li key={idx}>{s}</li>
                            ))}
                          </ul>
                        ) : (
                          <span className="text-surface-200/40 text-[11px] italic">None noted</span>
                        )}
                      </div>

                      <div>
                        <div className="font-semibold text-amber-400 mb-1.5 flex items-center gap-1">
                          <span>⚠</span> Constraints &amp; Weaknesses
                        </div>
                        {m.weaknesses.length > 0 ? (
                          <ul className="space-y-1 text-surface-200/70 text-[11px] list-disc list-inside">
                            {m.weaknesses.map((w, idx) => (
                              <li key={idx}>{w}</li>
                            ))}
                          </ul>
                        ) : (
                          <span className="text-surface-200/40 text-[11px] italic">None noted</span>
                        )}
                      </div>
                    </div>
                  </div>
                ))}
              </div>

              {/* Expandable "How is the score calculated?" Section */}
              <div className="rounded-2xl border border-surface-800/60 bg-surface-900/30 p-5">
                <button
                  onClick={() => setShowFormulaExplainer(!showFormulaExplainer)}
                  className="w-full flex items-center justify-between text-xs font-semibold text-surface-200 hover:text-surface-100 transition-colors cursor-pointer"
                >
                  <span className="flex items-center gap-2 text-sm">
                    <span>📐</span> How is the Overall Benchmark Score Calculated?
                  </span>
                  <span>{showFormulaExplainer ? '▲ Hide Formula' : '▼ View Mathematical Formula & Step-by-Step Substitution'}</span>
                </button>

                {showFormulaExplainer && (
                  <div className="mt-4 pt-4 border-t border-surface-800/60 space-y-4 text-xs">
                    <div className="bg-surface-950/60 p-4 rounded-xl border border-surface-800/80 font-mono text-[11px] text-primary-300">
                      overall_score = (0.50 × effective_accuracy) + (0.30 × speed_factor) + (0.20 × completion_reliability)
                      <div className="mt-2 text-[10px] text-surface-200/60 font-sans">
                        where speed_factor = 1 / (1 + average_request_latency_ms / 4000)
                      </div>
                    </div>

                    <div className="space-y-2">
                      <h5 className="font-semibold text-surface-100">Step-by-Step Values for Tested Models:</h5>
                      {analysisData.model_analysis.map((m) => (
                        <div key={m.model_id} className="p-3 rounded-lg bg-surface-900/80 border border-surface-800/50 space-y-1">
                          <div className="font-semibold text-surface-100">{m.display_name}:</div>
                          <div className="font-mono text-[11px] text-primary-400">{m.score_breakdown.formatted_equation}</div>
                          <div className="text-[10px] text-surface-200/50">
                            Accuracy Component: {m.score_breakdown.accuracy_component.toFixed(4)} · Speed Component: {m.score_breakdown.speed_component.toFixed(4)} · Reliability Component: {m.score_breakdown.reliability_component.toFixed(4)}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* ── TAB 2: Question-by-Question Diagnostics ──────────── */}
          {activeTab === 'questions' && (
            <div className="space-y-6">
              <div className="flex items-center justify-between">
                <h4 className="text-base font-semibold text-surface-100 flex items-center gap-2">
                  <span>📋</span> Side-by-Side Question Diagnostics
                </h4>
                <span className="text-xs text-surface-200/50">
                  {analysisData.question_analysis.length} questions evaluated under frozen budgets
                </span>
              </div>

              <div className="space-y-4">
                {analysisData.question_analysis.map((q, qIdx) => (
                  <div
                    key={q.question_id || qIdx}
                    className="rounded-2xl border border-surface-800/60 bg-surface-900/40 p-5 space-y-4 shadow-sm"
                  >
                    <div className="flex items-start justify-between gap-4">
                      <div>
                        <span className="inline-flex items-center px-2 py-0.5 rounded text-[10px] font-mono font-semibold bg-surface-800 text-surface-200/70 border border-surface-700/50 mb-1.5 uppercase">
                          {q.question_type}
                        </span>
                        <h5 className="font-semibold text-sm text-surface-100">
                          Q{qIdx + 1}: {q.question_text}
                        </h5>
                      </div>
                    </div>

                    {/* Side-by-Side Model Responses */}
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-2">
                      {Object.values(q.model_results).map((mRes) => {
                        const isCorrect = mRes.evaluation_status === 'ANSWER_CORRECT';
                        const isTruncated = mRes.evaluation_status === 'TRUNCATED_OUTPUT';

                        return (
                          <div
                            key={mRes.model_id}
                            className={`rounded-xl border p-4 text-xs space-y-2.5 transition-all ${
                              isCorrect
                                ? 'border-emerald-500/30 bg-emerald-500/5'
                                : isTruncated
                                ? 'border-amber-500/30 bg-amber-500/5'
                                : 'border-red-500/30 bg-red-500/5'
                            }`}
                          >
                            <div className="flex items-center justify-between gap-2">
                              <span className="font-bold text-surface-100">{mRes.display_name}</span>
                              <span
                                className={`px-2 py-0.5 rounded text-[10px] font-semibold border ${
                                  isCorrect
                                    ? 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40'
                                    : isTruncated
                                    ? 'bg-amber-500/20 text-amber-300 border-amber-500/40'
                                    : 'bg-red-500/20 text-red-300 border-red-500/40'
                                }`}
                              >
                                {mRes.status_label}
                              </span>
                            </div>

                            {/* Distinguish Truncated with correct answer from Incorrect Answer */}
                            {mRes.distinction_note && (
                              <div className="p-2 rounded bg-amber-500/10 border border-amber-500/20 text-[11px] text-amber-200">
                                ℹ️ {mRes.distinction_note}
                              </div>
                            )}

                            <div className="space-y-1 text-[11px]">
                              <div className="flex items-baseline gap-2">
                                <span className="text-surface-200/50">Model Answer:</span>
                                <span className="font-mono font-medium text-surface-100 truncate">
                                  {mRes.parsed_answer || '<Empty / Incomplete>'}
                                </span>
                              </div>
                              <div className="flex items-center justify-between text-surface-200/60 font-mono text-[10px] pt-1">
                                <span>Score: {mRes.correctness_score}</span>
                                <span>Latency: {Math.round(mRes.latency_ms)} ms</span>
                                <span>Max Tokens: {mRes.max_tokens_used || '—'}</span>
                              </div>
                              <div className="flex items-center justify-between text-surface-200/50 font-mono text-[10px]">
                                <span>Reasoning: {mRes.reasoning_tokens} tok</span>
                                <span>Visible: {mRes.visible_tokens} tok</span>
                                <span>Total: {mRes.total_output_tokens} tok</span>
                              </div>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* ── TAB 3: Reasoning & Visible Tokens ─────────────────── */}
          {activeTab === 'reasoning' && (
            <div className="space-y-6">
              <div className="rounded-2xl border border-surface-800/60 bg-surface-900/40 p-6 space-y-6">
                <div>
                  <h4 className="text-base font-semibold text-surface-100 flex items-center gap-2">
                    <span>🧠</span> Internal Reasoning vs Visible Output Accounting
                  </h4>
                  <p className="text-xs text-surface-200/60 mt-1">
                    Comparing internal reasoning consumption (<code className="text-primary-300">reasoning_tokens</code>) against visible answer JSON payload (<code className="text-primary-300">visible_tokens</code>).
                  </p>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                  {analysisData.model_analysis.map((m) => {
                    const rTokens = m.reasoning_efficiency.average_reasoning_tokens;
                    const vTokens = m.reasoning_efficiency.average_visible_tokens;
                    const totalTokens = rTokens + vTokens;
                    const reasoningPct = totalTokens > 0 ? (rTokens / totalTokens) * 100 : 0;
                    const visiblePct = totalTokens > 0 ? (vTokens / totalTokens) * 100 : 0;

                    return (
                      <div
                        key={m.model_id}
                        className="rounded-xl border border-surface-800/80 bg-surface-950/40 p-5 space-y-4"
                      >
                        <div className="flex items-center justify-between">
                          <h5 className="font-bold text-sm text-surface-100">{m.display_name}</h5>
                          <span className="text-xs font-mono text-primary-400 font-semibold">
                            Ratio: {m.reasoning_efficiency.reasoning_to_visible_ratio}x
                          </span>
                        </div>

                        {/* Stacked Bar */}
                        <div className="space-y-1.5">
                          <div className="flex justify-between text-[11px] text-surface-200/70">
                            <span>Reasoning: {rTokens.toFixed(1)} tok ({reasoningPct.toFixed(0)}%)</span>
                            <span>Visible: {vTokens.toFixed(1)} tok ({visiblePct.toFixed(0)}%)</span>
                          </div>
                          <div className="h-4 w-full rounded-full bg-surface-800/80 overflow-hidden flex">
                            <div
                              style={{ width: `${reasoningPct}%` }}
                              className="bg-amber-500/80 h-full"
                              title={`Reasoning: ${rTokens.toFixed(1)} tokens`}
                            />
                            <div
                              style={{ width: `${visiblePct}%` }}
                              className="bg-primary-500 h-full"
                              title={`Visible: ${vTokens.toFixed(1)} tokens`}
                            />
                          </div>
                          <div className="flex justify-between text-[10px] text-surface-200/40">
                            <span>Total Output: {totalTokens.toFixed(1)} tok</span>
                            <span>Speed: {m.average_tokens_per_second ? `${m.average_tokens_per_second.toFixed(1)} tok/s` : '—'}</span>
                          </div>
                        </div>

                        <div className="p-3 rounded-lg bg-surface-900/60 border border-surface-800/50 text-xs text-surface-200/80">
                          ℹ️ {m.reasoning_efficiency.observation}
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>
          )}

          {/* ── TAB 4: Failure Taxonomy Distribution ─────────────── */}
          {activeTab === 'failures' && (
            <div className="space-y-6">
              <div className="rounded-2xl border border-surface-800/60 bg-surface-900/40 p-6 space-y-6">
                <div>
                  <h4 className="text-base font-semibold text-surface-100 flex items-center gap-2">
                    <span>⚠️</span> Evaluation Status &amp; Failure Distribution
                  </h4>
                  <p className="text-xs text-surface-200/60 mt-1">
                    Transparent classification across all standard benchmark outcome categories.
                  </p>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                  {analysisData.model_analysis.map((m) => (
                    <div
                      key={m.model_id}
                      className="rounded-xl border border-surface-800/80 bg-surface-950/40 p-5 space-y-4"
                    >
                      <div className="flex items-center justify-between">
                        <h5 className="font-bold text-sm text-surface-100">{m.display_name}</h5>
                        <span className="text-xs text-surface-200/50">
                          Total Attempts: {m.failure_summary.total_attempts}
                        </span>
                      </div>

                      <div className="space-y-2.5">
                        {m.failure_summary.distribution.map((d) => (
                          <div key={d.category} className="space-y-1">
                            <div className="flex justify-between text-xs">
                              <span className="font-medium text-surface-200">{d.category}</span>
                              <span className="font-mono text-surface-200/80 font-semibold">
                                {d.count} ({d.percentage}%)
                              </span>
                            </div>
                            <div className="h-2.5 w-full rounded-full bg-surface-800/60 overflow-hidden">
                              <div
                                style={{ width: `${d.percentage}%` }}
                                className={`h-full rounded-full ${
                                  d.category === 'ANSWER_CORRECT'
                                    ? 'bg-emerald-500'
                                    : d.category === 'TRUNCATED_OUTPUT'
                                    ? 'bg-amber-500'
                                    : 'bg-red-500'
                                }`}
                              />
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}
        </div>
      )}

      {/* ── Model Availability & Runner Setup Panel ──────────────── */}
      <div className="rounded-2xl border border-surface-800/60 bg-surface-900/40 p-6 backdrop-blur-sm shadow-sm">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 mb-6">
          <div>
            <h4 className="text-base font-semibold text-surface-100 flex items-center gap-2">
              <span>⚙️</span> Candidate Benchmark Models &amp; Sequential Runner
            </h4>
            <p className="text-xs text-surface-200/60 mt-0.5">
              Query LM Studio and run controlled multi-model benchmarks under frozen parameters.
            </p>
          </div>
          <button
            onClick={fetchModelAvailability}
            disabled={loadingModels || running}
            className="self-start sm:self-auto inline-flex items-center gap-1.5 rounded-lg border border-surface-700/60 bg-surface-800/40 px-3 py-1.5 text-xs font-medium text-surface-200 hover:text-white hover:bg-surface-700/40 transition-colors disabled:opacity-50"
          >
            <svg
              className={`h-3.5 w-3.5 ${loadingModels ? 'animate-spin' : ''}`}
              fill="none"
              viewBox="0 0 24 24"
              stroke="currentColor"
            >
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 4v5h.582m15.356 2A8.001 8.001 0 004.582 9m0 0H9m11 11v-5h-.581m0 0a8.003 8.003 0 01-15.357-2m15.357 2H15" />
            </svg>
            Refresh Status
          </button>
        </div>

        {/* Candidate Model Grid */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mb-6">
          {models.map((m) => {
            const isSelected = selectedModels.includes(m.model_id);
            return (
              <div
                key={m.model_id}
                onClick={() => m.available && toggleModelSelection(m.model_id)}
                className={`relative rounded-xl border p-4 transition-all duration-200 ${
                  m.available
                    ? isSelected
                      ? 'border-primary-500/60 bg-primary-500/10 cursor-pointer shadow-sm shadow-primary-500/10'
                      : 'border-surface-800/80 bg-surface-900/60 hover:border-surface-700 cursor-pointer'
                    : 'border-surface-800/40 bg-surface-950/40 opacity-60 cursor-not-allowed'
                }`}
              >
                <div className="flex items-start justify-between gap-2 mb-2">
                  <div className="flex items-center gap-2">
                    <input
                      type="checkbox"
                      checked={isSelected}
                      disabled={!m.available || running}
                      onChange={() => toggleModelSelection(m.model_id)}
                      className="rounded border-surface-700 bg-surface-800 text-primary-500 focus:ring-primary-500/20"
                    />
                    <span className="font-semibold text-sm text-surface-100">{m.display_name}</span>
                  </div>
                  <span
                    className={`inline-flex items-center px-2 py-0.5 rounded-full text-[10px] font-medium border ${
                      m.available
                        ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30'
                        : 'bg-surface-800/80 text-surface-200/50 border-surface-700/40'
                    }`}
                  >
                    {m.status}
                  </span>
                </div>
                <div className="text-[11px] font-mono text-surface-200/50 truncate mb-1">
                  {m.model_id}
                </div>
                <p className="text-xs text-surface-200/60">{m.description}</p>
              </div>
            );
          })}
        </div>

        {/* Safety Warning Banner */}
        <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-3.5 mb-6 flex items-start gap-3">
          <span className="text-lg">🛡️</span>
          <div>
            <h5 className="text-xs font-semibold text-amber-200">
              Controlled Sequential Execution Notice
            </h5>
            <p className="text-xs text-amber-300/80 mt-0.5 leading-relaxed">
              Models are executed <strong>sequentially (concurrency = 1)</strong> to protect system
              RAM/VRAM. Every model receives the exact same questions under identical token budgets.
            </p>
          </div>
        </div>

        {/* Benchmark Execution Form */}
        <div className="flex flex-col sm:flex-row items-stretch sm:items-center justify-between gap-4 pt-4 border-t border-surface-800/50">
          <div className="flex flex-wrap items-center gap-4">
            <div>
              <label className="block text-[11px] font-medium text-surface-200/60 mb-1">
                Experiment Title
              </label>
              <input
                type="text"
                value={experimentName}
                onChange={(e) => setExperimentName(e.target.value)}
                disabled={running}
                className="rounded-lg border border-surface-700/60 bg-surface-800/60 px-3 py-1.5 text-xs text-surface-100 focus:border-primary-500 focus:outline-none w-64"
                placeholder="e.g. Phase 5 Multi-Model Baseline"
              />
            </div>
            <div>
              <label className="block text-[11px] font-medium text-surface-200/60 mb-1">
                Questions / Model
              </label>
              <select
                value={questionLimit}
                onChange={(e) => setQuestionLimit(Number(e.target.value))}
                disabled={running}
                className="rounded-lg border border-surface-700/60 bg-surface-800/60 px-3 py-1.5 text-xs text-surface-100 focus:border-primary-500 focus:outline-none"
              >
                <option value={3}>3 Questions</option>
                <option value={5}>5 Questions (Standard)</option>
                <option value={10}>10 Questions (Extended)</option>
              </select>
            </div>
          </div>

          <button
            onClick={handleRunBenchmark}
            disabled={running || selectedModels.length === 0}
            className="inline-flex items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-primary-500 to-primary-600 px-5 py-2.5 text-xs sm:text-sm font-semibold text-white shadow-md shadow-primary-500/25 hover:from-primary-400 hover:to-primary-500 transition-all disabled:opacity-50 disabled:cursor-not-allowed cursor-pointer"
          >
            {running ? (
              <>
                <svg className="h-4 w-4 animate-spin text-white" fill="none" viewBox="0 0 24 24">
                  <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                  <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z" />
                </svg>
                <span>Benchmarking Models Sequentially...</span>
              </>
            ) : (
              <>
                <span>🚀 Run Multi-Model Benchmark</span>
              </>
            )}
          </button>
        </div>
      </div>
    </div>
  );
}

function WinnerCard({ badge, title, content, subtitle, accent }) {
  return (
    <div className={`rounded-2xl border p-4 backdrop-blur-sm shadow-sm flex flex-col justify-between ${accent}`}>
      <div>
        <div className="flex items-center justify-between gap-1 mb-1.5">
          <span className="text-xs font-semibold text-surface-200/90">{title}</span>
          <span className="text-base">{badge}</span>
        </div>
        <div className="text-sm font-bold text-surface-100 truncate">{content}</div>
      </div>
      <div className="text-[11px] text-surface-200/60 font-mono mt-2 pt-2 border-t border-surface-800/40">
        {subtitle}
      </div>
    </div>
  );
}
