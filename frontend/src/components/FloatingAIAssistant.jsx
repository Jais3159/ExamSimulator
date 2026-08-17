import { useState, useEffect, useRef } from 'react';

const API_BASE = 'http://localhost:8000';

export default function FloatingAIAssistant() {
  const [isOpen, setIsOpen] = useState(false);
  const [inputText, setInputText] = useState('');
  const [messages, setMessages] = useState([]);
  const [availableModels, setAvailableModels] = useState([]);
  const [selectedModel, setSelectedModel] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [copiedMsgId, setCopiedMsgId] = useState(null);
  const [showScrollToBottom, setShowScrollToBottom] = useState(false);

  const isDesktop = typeof window !== 'undefined' && Boolean(window.electronAPI?.isDesktop);

  const messagesEndRef = useRef(null);
  const chatContainerRef = useRef(null);
  const codeScrollRef = useRef(null);
  const textareaRef = useRef(null);
  const prevIsOpenRef = useRef(false);
  const isNearBottomRef = useRef(true);

  useEffect(() => {
    fetchModels();
  }, []);

  // Stable Focus Management: Focus textarea ONLY on panel open transition, never on render or streaming updates
  useEffect(() => {
    if (isOpen && !prevIsOpenRef.current) {
      scrollToBottom(true);
      const timer = setTimeout(() => {
        if (textareaRef.current) {
          textareaRef.current.focus();
        }
      }, 60);
      return () => clearTimeout(timer);
    }
    prevIsOpenRef.current = isOpen;
  }, [isOpen]);

  // Smart Auto-Scroll: Scroll ONLY if user is already near bottom; never forcibly jump if reading older history
  useEffect(() => {
    if (isOpen) {
      scrollToBottom(false);
    }
  }, [isOpen, messages, loading]);

  const handleChatScroll = () => {
    if (!chatContainerRef.current) return;
    const { scrollTop, scrollHeight, clientHeight } = chatContainerRef.current;
    const distanceFromBottom = scrollHeight - scrollTop - clientHeight;
    const nearBottom = distanceFromBottom <= 80;
    isNearBottomRef.current = nearBottom;
    setShowScrollToBottom(!nearBottom && messages.length >= 2);
  };

  const scrollToBottom = (force = false) => {
    if (force || isNearBottomRef.current) {
      messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
    }
  };


  const fetchModels = async () => {
    try {
      const res = await fetch(`${API_BASE}/api/ai/models`);
      if (res.ok) {
        const data = await res.json();
        const models = data.models || [];
        setAvailableModels(models);
        if (data.active_model) {
          setSelectedModel(data.active_model);
        } else if (models.length > 0) {
          setSelectedModel(models[0]);
        }
      }
    } catch (err) {
      console.warn('Failed to fetch models for assistant:', err);
    }
  };

  const toggleOpen = (openState) => {
    const nextState = typeof openState === 'boolean' ? openState : !isOpen;
    setIsOpen(nextState);
    if (window.electronAPI?.setExpanded) {
      window.electronAPI.setExpanded(nextState);
    }
  };

  const handleCopy = (msgId, text) => {
    if (!text) return;
    navigator.clipboard.writeText(text).then(() => {
      setCopiedMsgId(msgId);
      setTimeout(() => {
        setCopiedMsgId(null);
      }, 2000);
    }).catch((err) => {
      console.error('Failed to copy text:', err);
    });
  };

  const handleSubmit = async (e) => {
    if (e) e.preventDefault();
    const cleanText = inputText.trim();
    if (!cleanText) {
      setError('Please enter or paste a question.');
      return;
    }

    setError(null);
    const userMsgId = `usr-${Date.now()}`;
    const newMessages = [
      ...messages,
      {
        id: userMsgId,
        type: 'user',
        text: cleanText,
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      },
    ];

    setMessages(newMessages);
    setInputText('');
    setLoading(true);
    setTimeout(() => scrollToBottom(true), 30);


    try {
      const res = await fetch(`${API_BASE}/api/answer`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question: cleanText,
          model_id: selectedModel || undefined,
        }),
      });

      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `Server returned HTTP ${res.status}`);
      }

      const data = await res.json();

      setMessages([
        ...newMessages,
        {
          id: `ai-${Date.now()}`,
          type: 'assistant',
          answer: data.answer,
          explanation: data.explanation,
          confidence: data.confidence,
          latency_ms: data.latency_ms,
          model_id: data.model_id,
          question_type: data.question_type || 'THEORY',
          timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
        },
      ]);
    } catch (err) {
      console.error('Inference error:', err);
      setError(err.message || 'Failed to get answer from model.');
    } finally {
      setLoading(false);
    }
  };

  const handleClearChat = (e) => {
    if (e) e.stopPropagation();
    setMessages([]);
    setInputText('');
    setError(null);
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
    }
  };

  // Helper to determine if an answer is code-oriented
  const isCodeOriented = (text, qType) => {
    if (!text) return false;
    if (['CODING', 'DEBUGGING', 'SQL'].includes(qType?.toUpperCase())) return true;
    return (
      text.includes('```') ||
      text.includes('def ') ||
      text.includes('import ') ||
      text.includes('class ') ||
      text.includes('public static void') ||
      text.includes('SELECT ') ||
      text.includes('#include') ||
      text.includes('function ') ||
      (text.includes('\n') && (text.includes(';') || text.includes('=')))
    );
  };

  // Clean code fence formatting, unescape newlines, and extract code if present without modifying code content
  const formatCodeBlock = (code) => {
    if (!code) return '';
    let text = String(code).trim();

    // If it's wrapped in markdown code fence
    const fenceMatch = text.match(/^```(?:[a-zA-Z0-9_\-+]+)?\s*\n?([\s\S]*?)\n?```$/);
    if (fenceMatch) {
      text = fenceMatch[1].trim();
    } else if (text.startsWith('```')) {
      const firstNl = text.indexOf('\n');
      if (firstNl !== -1) {
        text = text.substring(firstNl + 1);
      }
      if (text.endsWith('```')) {
        text = text.slice(0, -3);
      }
      text = text.trim();
    }

    // Decode escaped control characters ONLY if literal \n is present without real newlines
    if (!text.includes('\n') && (text.includes('\\n') || text.includes('\\t'))) {
      text = text
        .replace(/\\r\\n/g, '\n')
        .replace(/\\n/g, '\n')
        .replace(/\\t/g, '\t');
    }

    // Safety fallback: only if text is genuinely a raw JSON object string
    if (text.startsWith('{') && text.endsWith('}') && text.includes('"answer"')) {
      try {
        const parsed = JSON.parse(text);
        if (parsed && typeof parsed.answer === 'string' && parsed.answer.trim()) {
          return formatCodeBlock(parsed.answer);
        }
      } catch {
        // Not valid JSON or is Python dictionary syntax, proceed
      }
    }

    return text.trim();
  };


  const renderBadge = (qType) => {
    const type = (qType || 'THEORY').toUpperCase();
    let badgeStyle = 'bg-slate-100 text-slate-700 border-slate-200';
    let icon = '📖';

    if (type === 'CODING') {
      badgeStyle = 'bg-emerald-50 text-emerald-700 border-emerald-200';
      icon = '💻';
    } else if (type === 'DEBUGGING') {
      badgeStyle = 'bg-amber-50 text-amber-700 border-amber-200';
      icon = '🐛';
    } else if (type === 'OUTPUT_PREDICTION') {
      badgeStyle = 'bg-purple-50 text-purple-700 border-purple-200';
      icon = '⚡';
    } else if (type === 'SQL') {
      badgeStyle = 'bg-blue-50 text-blue-700 border-blue-200';
      icon = '🗄️';
    } else if (type === 'MCQ') {
      badgeStyle = 'bg-indigo-50 text-indigo-700 border-indigo-200';
      icon = '🔘';
    } else if (type === 'NUMERICAL') {
      badgeStyle = 'bg-cyan-50 text-cyan-700 border-cyan-200';
      icon = '🔢';
    }

    return (
      <span className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[9px] font-bold tracking-wider border uppercase ${badgeStyle}`}>
        <span>{icon}</span> {type.replace('_', ' ')}
      </span>
    );
  };

  // Pure White Theme Popup shared between Desktop and Web modes
  const renderPopup = () => (
    <div
      onClick={(e) => e.stopPropagation()}
      className="w-full h-full flex flex-col rounded-3xl border border-slate-200/90 bg-white text-slate-900 shadow-2xl overflow-hidden transition-all duration-200 select-text"
    >
      {/* Header */}
      <div className="flex items-center justify-between px-4 py-3 border-b border-slate-100 bg-white select-none">
        <div className="flex items-center gap-2">
          <div className="flex h-7 w-7 items-center justify-center rounded-xl bg-indigo-50 text-indigo-600 border border-indigo-100 text-xs font-bold shadow-xs">
            🤖
          </div>
          <div>
            <h4 className="text-xs font-bold text-slate-900 flex items-center gap-1.5">
              ExamSimulator AI
              <span className="h-1.5 w-1.5 rounded-full bg-emerald-500 animate-pulse" />
            </h4>
            <p className="text-[10px] text-slate-500">Local LM Studio Assistant</p>
          </div>
        </div>

        <div className="flex items-center gap-1.5">
          {/* Model Dropdown */}
          <select
            value={selectedModel}
            onChange={(e) => setSelectedModel(e.target.value)}
            onClick={(e) => e.stopPropagation()}
            className="rounded-lg border border-slate-200 bg-slate-50 px-2 py-1 text-[10px] text-slate-700 font-mono focus:border-indigo-500 focus:outline-none max-w-[125px] truncate cursor-pointer"
            title="Select Local Inference Model"
          >
            {availableModels.map((m) => (
              <option key={m} value={m}>
                {m.split('/').pop()}
              </option>
            ))}
          </select>

          {/* Clear Chat Action */}
          <button
            type="button"
            onClick={handleClearChat}
            className="rounded-lg p-1.5 text-slate-400 hover:text-slate-700 hover:bg-slate-100 transition-colors cursor-pointer"
            title="Clear Chat History"
          >
            <svg className="h-3.5 w-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16" />
            </svg>
          </button>

          {/* Minimize / Close Action */}
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              toggleOpen(false);
            }}
            className="rounded-lg p-1.5 text-slate-400 hover:text-slate-700 hover:bg-slate-100 transition-colors cursor-pointer"
            title="Close Assistant"
          >
            <svg className="h-4 w-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
            </svg>
          </button>
        </div>
      </div>

      {/* Scrollable Q&A Stream */}
      <div
        ref={chatContainerRef}
        onScroll={handleChatScroll}
        className="flex-1 overflow-y-auto p-4 space-y-4 text-xs bg-white relative scrollbar-thin"
      >
        {messages.length === 0 && !loading && (
          <div className="h-full flex flex-col items-center justify-center text-center p-4 space-y-2.5 text-slate-400 select-none">
            <span className="text-3xl">✨</span>
            <p className="font-semibold text-xs text-slate-700">
              Ready to solve exam &amp; coding questions!
            </p>
            <p className="text-[11px] text-slate-500 leading-relaxed max-w-[280px]">
              Paste MCQs, Python/NumPy simulations, SDEs, debugging problems, algorithms, or SQL queries below.
            </p>
          </div>
        )}

        {messages.map((msg) => (
          <div key={msg.id} className="space-y-1">
            {msg.type === 'user' ? (
              <div className="flex flex-col items-end">
                <div className="max-w-[90%] rounded-2xl rounded-tr-sm bg-slate-100 border border-slate-200 text-slate-900 p-3 shadow-xs text-xs whitespace-pre-wrap break-words leading-relaxed font-sans">
                  {msg.text}
                </div>
                <span className="text-[9px] text-slate-400 px-1 mt-0.5 select-none">{msg.timestamp}</span>
              </div>
            ) : (
              <div className="flex flex-col items-start space-y-1.5">
                {/* Solution Card with Empty Answer Guard */}
                {(!msg.answer || !String(msg.answer).trim()) ? (
                  <div
                    onClick={(e) => e.stopPropagation()}
                    className="w-full rounded-2xl border border-amber-200/90 bg-amber-50/40 p-3.5 space-y-2.5 shadow-xs"
                  >
                    <div className="flex items-center justify-between border-b border-amber-100 pb-2">
                      <div className="flex items-center gap-2">
                        <span className="text-[10px] font-bold text-amber-600 uppercase tracking-wider flex items-center gap-1">
                          <span>⚠️</span> Incomplete Response
                        </span>
                        {renderBadge(msg.question_type)}
                      </div>
                      <div className="flex items-center gap-2 text-[10px] font-mono text-slate-400 select-none">
                        <span>Conf: {msg.confidence != null ? (msg.confidence * 100).toFixed(0) : 0}%</span>
                        <span>·</span>
                        <span>{Math.round(msg.latency_ms || 0)} ms</span>
                      </div>
                    </div>
                    <div className="p-2.5 rounded-xl bg-amber-100/60 border border-amber-200 text-[11px] text-amber-800 leading-relaxed font-sans">
                      The local model did not produce a valid solution or code output. Please re-run or select another model.
                    </div>
                    {msg.explanation && (
                      <div className="space-y-1 pt-1">
                        <div className="text-[9px] font-semibold text-slate-400 uppercase tracking-wider select-none">
                          Notes / Context:
                        </div>
                        <div className="text-[11px] text-slate-700 leading-relaxed break-words whitespace-pre-wrap font-sans">
                          {msg.explanation}
                        </div>
                      </div>
                    )}
                    <div className="text-[9px] font-mono text-slate-400 pt-1 border-t border-amber-100 flex justify-between select-none">
                      <span>Model: {msg.model_id ? msg.model_id.split('/').pop() : 'default'}</span>
                      <span>{msg.timestamp}</span>
                    </div>
                  </div>
                ) : (
                  <div
                    onClick={(e) => e.stopPropagation()}
                    className="w-full rounded-2xl border border-slate-200/90 bg-white p-3.5 space-y-2.5 shadow-xs min-w-0 min-h-0"
                    style={{ overflow: "visible" }}
                  >
                    <div className="flex items-center justify-between border-b border-slate-100 pb-2">
                      <div className="flex items-center gap-2">
                        <span className="text-[10px] font-bold text-emerald-600 uppercase tracking-wider flex items-center gap-1">
                          <span>✓</span> Answer
                        </span>
                        {renderBadge(msg.question_type)}
                      </div>
                      <div className="flex items-center gap-2 text-[10px] font-mono text-slate-400 select-none">
                        <span>Conf: {(msg.confidence * 100).toFixed(0)}%</span>
                        <span>·</span>
                        <span>{Math.round(msg.latency_ms)} ms</span>
                      </div>
                    </div>

                    {/* Prominent Answer / Code Container */}
                    {isCodeOriented(msg.answer, msg.question_type) ? (
                      <div
                        className="relative group rounded-xl border border-slate-800 bg-slate-950 p-3 text-slate-100 shadow-inner min-w-0 min-h-0"
                        style={{ overflow: "visible" }}
                      >
                        <div className="flex items-center justify-between pb-1.5 mb-1.5 border-b border-slate-800 text-[10px] text-slate-400 font-mono select-none">
                          <span>Solution Code</span>
                          <button
                            type="button"
                            onClick={() => handleCopy(msg.id, formatCodeBlock(msg.answer))}
                            className="flex items-center gap-1 px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 transition-colors cursor-pointer text-[10px]"
                            title="Copy Code to Clipboard"
                          >
                            {copiedMsgId === msg.id ? (
                              <span className="text-emerald-400 font-bold">✓ Copied!</span>
                            ) : (
                              <span>📋 Copy Code</span>
                            )}
                          </button>
                        </div>
                        <div
                          ref={codeScrollRef}
                          className="code-scroll-container select-text"
                          style={{
                            width: "100%",
                            height: "300px",
                            minHeight: "300px",
                            maxHeight: "300px",
                            minWidth: 0,
                            maxWidth: "100%",
                            overflowY: "scroll",
                            overflowX: "auto",
                            boxSizing: "border-box",
                            scrollbarGutter: "stable",
                            scrollbarWidth: "auto"
                          }}
                        >
                          <pre
                            className="font-mono text-xs text-slate-100 leading-relaxed font-normal"
                            style={{
                              margin: 0,
                              width: "max-content",
                              minWidth: "100%",
                              whiteSpace: "pre"
                            }}
                          >
                            <code>{formatCodeBlock(msg.answer)}</code>
                          </pre>
                        </div>
                      </div>
                    ) : (
                      <div className="relative group rounded-xl bg-indigo-50/80 border border-indigo-100 p-2.5 text-sm font-bold font-mono text-indigo-950 break-words flex items-center justify-between">
                        <span>{msg.answer}</span>
                        <button
                          type="button"
                          onClick={() => handleCopy(msg.id, msg.answer)}
                          className="opacity-60 hover:opacity-100 p-1 text-indigo-600 transition-opacity cursor-pointer text-xs"
                          title="Copy Answer"
                        >
                          {copiedMsgId === msg.id ? '✓' : '📋'}
                        </button>
                      </div>
                    )}

                    {/* Explanation Box */}
                    <div className="space-y-1 pt-1">
                      <div className="text-[9px] font-semibold text-slate-400 uppercase tracking-wider select-none">
                        Explanation &amp; Approach:
                      </div>
                      <div className="text-[11px] text-slate-700 leading-relaxed break-words whitespace-pre-wrap font-sans">
                        {msg.explanation}
                      </div>
                    </div>

                    <div className="text-[9px] font-mono text-slate-400 pt-1 border-t border-slate-100 flex justify-between select-none">
                      <span>Model: {msg.model_id ? msg.model_id.split('/').pop() : 'default'}</span>
                      <span>{msg.timestamp}</span>
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        ))}

        {/* Loading State */}
        {loading && (
          <div className="rounded-2xl border border-slate-100 bg-slate-50 p-3.5 space-y-2 animate-pulse select-none">
            <div className="flex items-center justify-between">
              <span className="text-[10px] font-semibold text-indigo-600 flex items-center gap-1.5">
                <svg className="h-3 w-3 animate-spin text-indigo-600" fill="none" viewBox="0 0 24 24">
                  <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                  <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z" />
                </svg>
                Generating Solution...
              </span>
              <span className="text-[10px] font-mono text-slate-400">LM Studio</span>
            </div>
            <div className="h-8 rounded-lg bg-slate-200/70" />
            <div className="h-12 rounded-lg bg-slate-200/40" />
          </div>
        )}

        {/* Floating Jump to Latest Button if Scrolled Up */}
        {showScrollToBottom && (
          <div className="sticky bottom-2 flex justify-center z-10 select-none">
            <button
              type="button"
              onClick={() => scrollToBottom(true)}
              className="flex items-center gap-1 px-2.5 py-1 rounded-full bg-slate-900/90 text-white text-[10px] font-semibold shadow-lg hover:bg-slate-800 transition-all cursor-pointer backdrop-blur-xs border border-slate-700"
            >
              <span>↓ Jump to latest</span>
            </button>
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>


      {/* Error Banner */}
      {error && (
        <div className="px-4 py-2 bg-red-50 border-t border-red-100 text-[11px] text-red-700 flex items-center justify-between select-none">
          <span>⚠️ {error}</span>
          <button
            onClick={() => setError(null)}
            className="text-xs text-red-600 hover:text-red-800 font-bold cursor-pointer"
          >
            ✕
          </button>
        </div>
      )}

      {/* Input Footer */}
      <form
        onSubmit={handleSubmit}
        onClick={(e) => e.stopPropagation()}
        className="p-3 border-t border-slate-100 bg-white space-y-2 select-none"
      >
        <div className="relative">
          <textarea
            ref={textareaRef}
            rows={2}
            value={inputText}
            onChange={(e) => setInputText(e.target.value)}
            onKeyDown={handleKeyDown}
            onClick={(e) => e.stopPropagation()}
            disabled={loading}
            placeholder="Type or paste question &amp; options... (Enter to solve)"
            className="w-full rounded-2xl border border-slate-200 bg-white p-3 pr-10 text-xs text-slate-900 placeholder-slate-400 focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500/20 focus:outline-none resize-none leading-relaxed select-text"
          />
          <button
            type="submit"
            disabled={loading || !inputText.trim()}
            onClick={(e) => e.stopPropagation()}
            className="absolute right-2.5 bottom-3.5 flex h-7 w-7 items-center justify-center rounded-xl bg-indigo-600 text-white hover:bg-indigo-700 disabled:opacity-30 transition-all cursor-pointer shadow-xs"
            title="Send Question (Enter)"
          >
            <svg className="h-3.5 w-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M14 5l7 7m0 0l-7 7m7-7H3" />
            </svg>
          </button>
        </div>

        <div className="flex items-center justify-between text-[10px] text-slate-400 px-1">
          <span>Shift+Enter for new line</span>
          <span>LM Studio Local</span>
        </div>
      </form>
    </div>
  );

  // ── Desktop Companion Mode (Window bounds controlled by Electron) ──
  if (isDesktop) {
    if (isOpen) {
      return (
        <div className="w-full h-full p-2 font-sans bg-transparent">
          {renderPopup()}
        </div>
      );
    }

    return (
      <div className="w-full h-full flex items-center justify-center font-sans p-1 bg-transparent">
        <button
          type="button"
          onClick={(e) => {
            e.stopPropagation();
            toggleOpen(true);
          }}
          className="flex h-14 w-14 min-h-[56px] min-w-[56px] items-center justify-center rounded-full bg-gradient-to-tr from-indigo-600 via-indigo-500 to-indigo-400 text-white shadow-xl shadow-indigo-500/25 hover:scale-105 active:scale-95 transition-all duration-200 cursor-pointer border border-white"
          title="Open ExamSimulator AI Assistant"
        >
          <span className="text-2xl animate-pulse">🤖</span>
        </button>
      </div>
    );
  }

  // ── Standard Web Mode (Fixed viewport positioning) ───────────────
  return (
    <div className="fixed bottom-[20px] right-[20px] z-[9999] font-sans">
      {isOpen && (
        <div className="fixed bottom-[80px] right-[20px] w-[calc(100vw-2.5rem)] sm:w-[385px] h-[560px] max-h-[85vh] z-[9999]">
          {renderPopup()}
        </div>
      )}

      <button
        type="button"
        onClick={() => toggleOpen()}
        className="flex h-14 w-14 min-h-[56px] min-w-[56px] items-center justify-center rounded-full bg-gradient-to-tr from-indigo-600 via-indigo-500 to-indigo-400 text-white shadow-xl shadow-indigo-500/25 hover:scale-105 active:scale-95 transition-all duration-200 cursor-pointer border border-white"
        title={isOpen ? 'Close Assistant' : 'Open ExamSimulator AI Assistant'}
      >
        {isOpen ? (
          <span className="text-lg font-bold">✕</span>
        ) : (
          <span className="text-2xl animate-pulse">🤖</span>
        )}
      </button>
    </div>
  );

}

