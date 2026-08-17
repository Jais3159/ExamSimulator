import { useState, useEffect } from 'react';
import { getAIStatus, postAITest } from '../services/api';

const PROMPT_TEMPLATES = [
  {
    title: 'Explain Concept',
    prompt: 'What is polymorphism in Java? Explain with a concise 2-sentence example.',
    system: 'You are an expert computer science tutor specializing in exam preparation.',
  },
  {
    title: 'Question Breakdown',
    prompt: 'Given the MCQ question: "Which collection class allows duplicate elements and maintains insertion order? A) HashSet B) TreeSet C) ArrayList D) HashMap", explain step-by-step why C is the right answer and why others are wrong.',
    system: 'You are an accurate examination grading assistant. Provide structured, concise rationale.',
  },
  {
    title: 'Code Analysis',
    prompt: 'Analyze this snippet for potential memory leaks or bugs:\n\nList<byte[]> buffers = new ArrayList<>();\nwhile(true) {\n    buffers.add(new byte[1024 * 1024]);\n}',
    system: 'You are a senior software engineer analyzing code safety.',
  },
];

/**
 * AIConnection — LM Studio connection status, model picker & live inference sandbox.
 */
export default function AIConnection() {
  const [status, setStatus] = useState(null);
  const [checking, setChecking] = useState(true);
  const [selectedModel, setSelectedModel] = useState('');
  const [prompt, setPrompt] = useState(PROMPT_TEMPLATES[0].prompt);
  const [systemPrompt, setSystemPrompt] = useState(PROMPT_TEMPLATES[0].system);
  const [temperature, setTemperature] = useState(0.7);
  const [maxTokens, setMaxTokens] = useState(500);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [sending, setSending] = useState(false);
  const [testResult, setTestResult] = useState(null);
  const [copied, setCopied] = useState(false);

  const fetchStatus = async () => {
    setChecking(true);
    try {
      const data = await getAIStatus();
      setStatus(data);
      if (data.model && !selectedModel) {
        setSelectedModel(data.model);
      }
    } catch (err) {
      setStatus({
        available: false,
        base_url: 'http://localhost:1234/v1',
        model: null,
        models: [],
        message: err.message || 'Failed to connect to backend AI service.',
      });
    } finally {
      setChecking(false);
    }
  };

  useEffect(() => {
    fetchStatus();
  }, []);

  const handleSelectTemplate = (template) => {
    setPrompt(template.prompt);
    if (template.system) {
      setSystemPrompt(template.system);
    }
  };

  const handleSendTest = async (e) => {
    if (e) e.preventDefault();
    if (!prompt.trim() || sending) return;

    setSending(true);
    setTestResult(null);
    try {
      const payload = {
        prompt: prompt.trim(),
        model: selectedModel || undefined,
        system_prompt: systemPrompt.trim() ? systemPrompt.trim() : undefined,
        temperature: parseFloat(temperature),
        max_tokens: maxTokens ? parseInt(maxTokens, 10) : undefined,
      };
      const res = await postAITest(payload);
      setTestResult(res);
    } catch (err) {
      setTestResult({
        success: false,
        model: selectedModel || status?.model || null,
        response: null,
        latency_ms: null,
        error: err.message || 'Failed to communicate with AI endpoint.',
      });
    } finally {
      setSending(false);
    }
  };

  const handleCopy = () => {
    if (testResult?.response) {
      navigator.clipboard.writeText(testResult.response);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    }
  };

  const isConnected = status?.available;
  const availableModels = status?.models || (status?.model ? [status.model] : []);

  return (
    <div className="rounded-2xl border border-surface-800/80 bg-surface-900/60 backdrop-blur-md p-6 shadow-xl transition-all duration-300">
      {/* ── Header ─────────────────────────────────────────────── */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-6 border-b border-surface-800/60">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-primary-500/20 to-primary-700/20 border border-primary-500/30 text-primary-400">
            <svg viewBox="0 0 24 24" className="h-5 w-5" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <path d="M12 2a8 8 0 0 0-8 8c0 3.31 2.01 6.16 4.9 7.37L8 22l4-2 4 2-.9-4.63A8.003 8.003 0 0 0 20 10a8 8 0 0 0-8-8z" />
              <circle cx="9" cy="10" r="1" fill="currentColor" />
              <circle cx="15" cy="10" r="1" fill="currentColor" />
            </svg>
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h3 className="font-semibold text-surface-100 tracking-tight text-base sm:text-lg">
                LM Studio Local Engine
              </h3>
              <span className="rounded-md bg-primary-500/10 px-2 py-0.5 text-[11px] font-mono text-primary-400 border border-primary-500/20">
                Phase 2
              </span>
            </div>
            <p className="text-xs text-surface-200/60">
              High-performance offline LLM inference via OpenAI-compatible endpoints
            </p>
          </div>
        </div>

        {/* Connection Status Badge & Refresh */}
        <div className="flex items-center gap-3">
          <div className={`flex items-center gap-2 rounded-full px-3 py-1.5 text-xs font-medium border ${
            checking
              ? 'bg-warning/10 text-warning border-warning/20'
              : isConnected
              ? 'bg-success/10 text-success border-success/30 shadow-[0_0_12px_rgba(16,185,129,0.15)]'
              : 'bg-danger/10 text-danger border-danger/30'
          }`}>
            <span className="relative flex h-2 w-2">
              {isConnected && (
                <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-success opacity-75" />
              )}
              <span className={`relative inline-flex rounded-full h-2 w-2 ${
                checking ? 'bg-warning animate-pulse' : isConnected ? 'bg-success' : 'bg-danger'
              }`} />
            </span>
            <span>
              {checking ? 'Checking…' : isConnected ? 'LM Studio Connected' : 'LM Studio Offline'}
            </span>
          </div>

          <button
            onClick={fetchStatus}
            disabled={checking}
            title="Refresh LM Studio status"
            className="flex items-center gap-1.5 rounded-lg border border-surface-700 bg-surface-800/80 px-3 py-1.5 text-xs font-medium text-surface-200 hover:text-surface-50 hover:bg-surface-700 transition-colors cursor-pointer disabled:opacity-50"
          >
            <svg
              className={`h-3.5 w-3.5 ${checking ? 'animate-spin' : ''}`}
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8" />
              <path d="M21 3v5h-5" />
              <path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16" />
              <path d="M8 16H3v5" />
            </svg>
            <span>Test Connection</span>
          </button>
        </div>
      </div>

      {/* ── Server Details Grid ─────────────────────────────────── */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 my-6">
        <div className="rounded-xl border border-surface-800 bg-surface-950/40 p-3.5">
          <span className="text-[11px] uppercase tracking-wider text-surface-200/50">Base URL</span>
          <p className="font-mono text-xs text-primary-300 mt-1 truncate">
            {status?.base_url || 'http://localhost:1234/v1'}
          </p>
        </div>

        <div className="rounded-xl border border-surface-800 bg-surface-950/40 p-3.5 sm:col-span-2">
          <span className="text-[11px] uppercase tracking-wider text-surface-200/50">Active Model</span>
          <div className="mt-1 flex items-center gap-2">
            {availableModels.length > 1 ? (
              <select
                value={selectedModel}
                onChange={(e) => setSelectedModel(e.target.value)}
                className="w-full rounded-lg border border-surface-700 bg-surface-900 px-2 py-1 text-xs text-surface-100 focus:border-primary-500 focus:outline-none font-mono"
              >
                {availableModels.map((m) => (
                  <option key={m} value={m}>
                    {m}
                  </option>
                ))}
              </select>
            ) : (
              <div className="flex items-center gap-2">
                <span className={`inline-block h-1.5 w-1.5 rounded-full ${isConnected ? 'bg-primary-400' : 'bg-surface-700'}`} />
                <p className="font-mono text-xs text-surface-100 truncate">
                  {status?.model || (isConnected ? 'Auto-detecting / default' : 'None detected')}
                </p>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Offline Help Notice if disconnected */}
      {!isConnected && !checking && (
        <div className="rounded-xl border border-warning/30 bg-warning/5 p-4 mb-6 text-xs text-surface-200">
          <div className="flex items-start gap-2.5">
            <svg className="h-4 w-4 text-warning shrink-0 mt-0.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path strokeLinecap="round" strokeLinejoin="round" d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z" />
            </svg>
            <div>
              <p className="font-medium text-warning mb-1">LM Studio Server Not Detected</p>
              <p className="text-surface-200/80 leading-relaxed">
                Open <span className="text-surface-100 font-semibold">LM Studio</span>, load an instruction model (e.g. Qwen 2.5 Coder, Llama 3.2, or Mistral), switch to the <span className="text-surface-100 font-semibold">Developer / Local Server</span> tab, and click <span className="text-surface-100 font-semibold">Start Server</span> on port 1234.
              </p>
            </div>
          </div>
        </div>
      )}

      {/* ── Interactive Prompt Sandbox ──────────────────────────── */}
      <div className="space-y-4">
        <div className="flex items-center justify-between">
          <label htmlFor="test-prompt" className="block text-xs font-semibold uppercase tracking-wider text-surface-200/70">
            Prompt Sandbox
          </label>
          <button
            type="button"
            onClick={() => setShowAdvanced(!showAdvanced)}
            className="flex items-center gap-1 text-xs text-primary-400 hover:text-primary-300 transition-colors cursor-pointer"
          >
            <span>{showAdvanced ? 'Hide Parameters' : 'Inference Parameters'}</span>
            <svg
              className={`h-3 w-3 transition-transform ${showAdvanced ? 'rotate-180' : ''}`}
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
            >
              <path d="M19 9l-7 7-7-7" />
            </svg>
          </button>
        </div>

        {/* Template buttons */}
        <div className="flex flex-wrap gap-2">
          {PROMPT_TEMPLATES.map((tpl, idx) => (
            <button
              key={idx}
              type="button"
              onClick={() => handleSelectTemplate(tpl)}
              className="text-[11px] rounded-lg bg-surface-800/80 hover:bg-primary-500/20 hover:text-primary-300 border border-surface-700/60 px-2.5 py-1 text-surface-200/80 transition-colors cursor-pointer"
            >
              📋 {tpl.title}
            </button>
          ))}
        </div>

        {/* Advanced parameters panel */}
        {showAdvanced && (
          <div className="rounded-xl border border-surface-800 bg-surface-950/60 p-4 space-y-4 animate-fadeIn">
            <div>
              <label className="block text-[11px] uppercase tracking-wider text-surface-200/60 mb-1">
                System Prompt (Persona / Role)
              </label>
              <input
                type="text"
                value={systemPrompt}
                onChange={(e) => setSystemPrompt(e.target.value)}
                placeholder="e.g. You are a senior Java instructor preparing students for exams."
                className="w-full rounded-lg border border-surface-700 bg-surface-900 px-3 py-1.5 text-xs text-surface-100 placeholder-surface-200/30 focus:border-primary-500 focus:outline-none"
              />
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div>
                <div className="flex justify-between text-[11px] text-surface-200/60 mb-1">
                  <span>Temperature: {temperature}</span>
                  <span className="text-surface-200/40">0.0 (Precise) → 1.5 (Creative)</span>
                </div>
                <input
                  type="range"
                  min="0.0"
                  max="1.5"
                  step="0.05"
                  value={temperature}
                  onChange={(e) => setTemperature(parseFloat(e.target.value))}
                  className="w-full accent-primary-500 cursor-pointer"
                />
              </div>

              <div>
                <div className="flex justify-between text-[11px] text-surface-200/60 mb-1">
                  <span>Max Tokens: {maxTokens}</span>
                </div>
                <input
                  type="number"
                  min="50"
                  max="4096"
                  step="50"
                  value={maxTokens}
                  onChange={(e) => setMaxTokens(e.target.value)}
                  className="w-full rounded-lg border border-surface-700 bg-surface-900 px-3 py-1 text-xs text-surface-100 focus:border-primary-500 focus:outline-none"
                />
              </div>
            </div>
          </div>
        )}

        {/* Prompt input area */}
        <div className="relative">
          <textarea
            id="test-prompt"
            rows={3}
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder="Enter a prompt to test your local LM Studio model..."
            className="w-full rounded-xl border border-surface-700 bg-surface-950/70 p-3 text-sm text-surface-100 placeholder-surface-200/30 focus:border-primary-500 focus:ring-1 focus:ring-primary-500 focus:outline-none transition-all resize-none font-sans"
          />
        </div>

        <div className="flex justify-end">
          <button
            type="button"
            onClick={handleSendTest}
            disabled={sending || !prompt.trim()}
            className="flex items-center gap-2 rounded-xl bg-gradient-to-r from-primary-500 to-primary-600 px-5 py-2 text-sm font-medium text-white shadow-lg shadow-primary-500/25 hover:from-primary-600 hover:to-primary-700 transition-all cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed"
          >
            {sending ? (
              <>
                <svg className="h-4 w-4 animate-spin text-white" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <circle cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" className="opacity-25" />
                  <path fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z" className="opacity-75" />
                </svg>
                <span>Generating Response…</span>
              </>
            ) : (
              <>
                <svg className="h-4 w-4 text-white" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                  <line x1="22" y1="2" x2="11" y2="13" />
                  <polygon points="22 2 15 22 11 13 2 9 22 2" />
                </svg>
                <span>Send Prompt</span>
              </>
            )}
          </button>
        </div>

        {/* ── Test Output Display ─────────────────────────────────── */}
        {testResult && (
          <div className="mt-4 rounded-xl border border-surface-700/80 bg-surface-950/60 p-4 transition-all duration-200">
            <div className="flex items-center justify-between gap-2 mb-3 pb-2 border-b border-surface-800/60 text-xs">
              <div className="flex items-center gap-2">
                <span className={`inline-block h-2 w-2 rounded-full ${testResult.success ? 'bg-success' : 'bg-danger'}`} />
                <span className="font-semibold text-surface-200">
                  {testResult.success ? 'Model Response' : 'Inference Failed'}
                </span>
                {testResult.model && (
                  <span className="font-mono text-[11px] text-surface-200/50 truncate max-w-[200px]">
                    ({testResult.model})
                  </span>
                )}
              </div>

              <div className="flex items-center gap-3">
                {testResult.latency_ms !== null && (
                  <span className="inline-flex items-center gap-1 rounded-md bg-primary-500/10 px-2 py-0.5 text-[11px] font-mono text-primary-300 border border-primary-500/20">
                    ⚡ {testResult.latency_ms} ms
                  </span>
                )}
                {testResult.response && (
                  <button
                    type="button"
                    onClick={handleCopy}
                    className="text-surface-200/60 hover:text-surface-100 transition-colors cursor-pointer text-xs"
                    title="Copy response"
                  >
                    {copied ? '✓ Copied' : 'Copy'}
                  </button>
                )}
              </div>
            </div>

            {testResult.success ? (
              <div className="text-sm text-surface-100 leading-relaxed whitespace-pre-wrap font-sans bg-surface-900/40 rounded-lg p-3.5 border border-surface-800/40">
                {testResult.response}
              </div>
            ) : (
              <div className="text-xs text-danger font-mono bg-danger/5 rounded-lg p-3 border border-danger/20">
                {testResult.error || 'Unknown error occurred while contacting LM Studio.'}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

