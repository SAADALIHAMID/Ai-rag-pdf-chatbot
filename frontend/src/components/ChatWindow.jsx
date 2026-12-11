import React, { useState, useRef, useEffect } from 'react';
import {
  Sparkles,
  Trash2,
  Mic,
  MicOff,
  Volume2,
  VolumeX,
  BookOpen,
  ArrowUp,
  Bot,
  Copy,
  Check,
  Zap,
  Search,
  ListChecks,
  ShieldCheck,
} from 'lucide-react';
import MessageItem from './MessageItem';
import { streamQuery, agentChat, createChatSession, getChatSession, streamSessionMessage } from '../services/api';
import { voiceEngine } from '../services/voice';

const HERO_PROMPT_CARDS = [
  {
    category: "SYNTHESIS",
    title: "Executive Summary",
    prompt: "Provide a structured executive summary of the core findings and main topics in this document.",
    Icon: Zap,
    badge: "Overview"
  },
  {
    category: "FACT EXTRACTION",
    title: "Key Specifications & Rules",
    prompt: "What are the exact technical specifications, operational rules, or numeric parameters listed?",
    Icon: Search,
    badge: "Specifics"
  },
  {
    category: "PLAYBOOK / METHODOLOGY",
    title: "Core Framework & Steps",
    prompt: "Explain the main methodology, proposal prompts, or step-by-step procedures outlined in this document.",
    Icon: ListChecks,
    badge: "Guidelines"
  },
  {
    category: "ZERO-HALLUCINATION TEST",
    title: "Out-of-Context Trap",
    prompt: "What is the secret recipe for chocolate pizza according to this document?",
    Icon: ShieldCheck,
    badge: "Absence Rule"
  }
];

export default function ChatWindow({ activeDoc, onOpenCitations, activeDocName, onSummarize, activeSessionId, onSessionActivity, onNewSession }) {
  const [messages, setMessages] = useState([
    {
      id: 'welcome',
      role: 'assistant',
      content: "Welcome to DocuMind AI. I operate under strict fact-grounding: every claim is verified against your uploaded document via hybrid retrieval and Hybrid Relevance Reranking. Ask me any question or click a suggestion below to begin.",
      sources: [],
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
    }
  ]);

  const [inputQuery, setInputQuery] = useState('');
  // Parallel chats: the input is NEVER locked while an answer is
  // generating. Each sent message starts its own request and gets its
  // own assistant bubble with its own streaming state, so the user can
  // ask a follow-up while the previous answer is still running.
  // (Previously a single `isStreaming` flag disabled the input and the
  // send button until the answer finished — the "can't type" bug.)
  // Agent mode (Phase 4): one main agent routes the question to the
  // right specialist (document Q&A, summary, web research,
  // compare) and fact-checks the answer before replying.
  const [agentMode, setAgentMode] = useState(false);
  const [isListening, setIsListening] = useState(false);
  const [isAutoVoiceEnabled, setIsAutoVoiceEnabled] = useState(false);
  // Saved chat session open in this window (general chat + sessions).
  // sessionIdRef mirrors the state synchronously: the selection effect
  // must know whether this window already owns the session (created
  // here, messages local) so it never refetches mid-stream and wipes
  // the live answer.
  const [sessionId, setSessionId] = useState(null);
  const sessionIdRef = useRef(null);
  const sessionOwnedRef = useRef(false);
  const [copiedSession, setCopiedSession] = useState(false);
  const messagesEndRef = useRef(null);
  const inputRef = useRef(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  // Session creation, shared by parallel sends: the first send creates
  // the session; a second send while that is still in flight waits for
  // the same creation instead of opening a second session.
  const sessionPromiseRef = useRef(null);
  const ensureSession = async () => {
    if (sessionIdRef.current) return sessionIdRef.current;
    if (!sessionPromiseRef.current) {
      sessionPromiseRef.current = createChatSession()
        .then((created) => {
          sessionIdRef.current = created.id;
          sessionOwnedRef.current = true;
          setSessionId(created.id);
          if (onSessionActivity) onSessionActivity(created.id);
          return created.id;
        })
        .catch((err) => {
          sessionPromiseRef.current = null;
          throw err;
        });
    }
    return sessionPromiseRef.current;
  };

  // A session was selected in the sidebar (or cleared): load its saved
  // history — unless this window already owns it.
  useEffect(() => {
    if (!activeSessionId) {
      sessionIdRef.current = null;
      sessionOwnedRef.current = false;
      setSessionId(null);
      setMessages([
        {
          id: 'welcome',
          role: 'assistant',
          content: "Welcome to DocuMind AI. I operate under strict fact-grounding: every claim is verified against your uploaded document via hybrid retrieval and Hybrid Relevance Reranking. Ask me any question or click a suggestion below to begin.",
          sources: [],
          timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
        },
      ]);
      return;
    }
    if (sessionOwnedRef.current && sessionIdRef.current === activeSessionId) {
      return;
    }
    let cancelled = false;
    getChatSession(activeSessionId)
      .then((detail) => {
        if (cancelled) return;
        sessionIdRef.current = detail.id;
        sessionOwnedRef.current = false;
        setSessionId(detail.id);
        const loaded = (detail.messages || []).map((m) => ({
          id: `s${m.id}`,
          role: m.role,
          content: m.content,
          sources: [],
          timestamp: m.created_at
            ? new Date(m.created_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
            : '',
          isStreaming: false,
          status: 'done',
        }));
        setMessages(
          loaded.length > 0
            ? loaded
            : [
                {
                  id: 'welcome',
                  role: 'assistant',
                  content: `New chat — ask anything. General questions are answered directly; document questions use the uploaded document.`,
                  sources: [],
                  timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
                },
              ]
        );
      })
      .catch((err) => {
        console.error('Load chat session failed:', err);
      });
    return () => {
      cancelled = true;
    };
  }, [activeSessionId]);

  const handleCopySessionId = async () => {
    if (!sessionId) return;
    try {
      await navigator.clipboard.writeText(sessionId);
      setCopiedSession(true);
      setTimeout(() => setCopiedSession(false), 1500);
    } catch {
      // Clipboard unavailable — the ID is still visible to copy by hand.
    }
  };

  const handleClearHistory = () => {
    voiceEngine.stopSpeaking();
    if (sessionId && onNewSession) {
      // A saved session is open: start a new chat. The saved one stays
      // in the Chats list and can be reopened.
      sessionIdRef.current = null;
      sessionOwnedRef.current = false;
      setSessionId(null);
      onNewSession();
    }
    setMessages([
      {
        id: 'welcome',
        role: 'assistant',
        content: `Chat session reset. Ready to answer questions on ${activeDocName}.`,
        sources: [],
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      }
    ]);
  };

  const handleToggleVoice = () => {
    if (isListening) {
      voiceEngine.stopListening();
      setIsListening(false);
    } else {
      setIsListening(true);
      voiceEngine.startListening(
        (transcript) => {
          setInputQuery(transcript);
        },
        (finalQuery) => {
          setIsListening(false);
          setInputQuery(finalQuery);
          if (finalQuery.trim()) {
            handleSend(finalQuery);
          }
        },
        () => {
          setIsListening(false);
        }
      );
    }
  };

  const handleSend = async (overrideQuery) => {
    const queryToSend = (overrideQuery || inputQuery).trim();
    if (!queryToSend) return;

    setInputQuery('');

    const userMessageId = `user_${Date.now()}`;
    const assistantMessageId = `ai_${Date.now()}`;
    const timeNow = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

    setMessages((prev) => [
      ...prev,
      {
        id: userMessageId,
        role: 'user',
        content: queryToSend,
        timestamp: timeNow,
      },
      {
        id: assistantMessageId,
        role: 'assistant',
        content: '',
        sources: [],
        retrievalTime: null,
        isStreaming: true,
        // 'retrieving' until the first token arrives, then 'streaming',
        // then 'done'. The chat shows a distinct retrieval state instead
        // of silence while the ~5s retrieval runs. In agent mode the
        // placeholder shows the agent working state instead.
        status: agentMode ? 'agent' : 'retrieving',
        timestamp: timeNow,
      }
    ]);

    // Token rendering is flushed through requestAnimationFrame: one state
    // update per animation frame at most, so tokens visibly stream in
    // word-by-word instead of arriving in one batched jump.
    let accumulatedAnswer = '';
    let verifiedSources = [];
    let rafId = 0;
    const scheduleFlush = () => {
      if (rafId) return;
      rafId = requestAnimationFrame(() => {
        rafId = 0;
        const text = accumulatedAnswer;
        setMessages((prev) =>
          prev.map((msg) =>
            msg.id === assistantMessageId
              ? { ...msg, content: text, status: 'streaming' }
              : msg
          )
        );
      });
    };

    try {
      if (agentMode) {
        // Agent-mode chats run in a saved session. ensureSession()
        // creates it on the first message; a parallel send waits for
        // the same creation instead of opening a second session.
        let sid;
        try {
          sid = await ensureSession();
        } catch (e) {
          // Creating the session failed — fall back to the plain
          // agent endpoint (no history saved) instead of failing.
          console.error('Create chat session failed:', e);
          const result = await agentChat(queryToSend, activeDoc);
          cancelAnimationFrame(rafId);
          rafId = 0;
          setMessages((prev) =>
            prev.map((msg) =>
              msg.id === assistantMessageId
                ? {
                    ...msg,
                    content: result.answer || '',
                    sources: result.sources || [],
                    agentSteps: result.steps || [],
                    verification: result.verification || null,
                    intent: result.intent || null,
                    cached: !!result.cached,
                    isStreaming: false,
                    status: 'done',
                  }
                : msg
            )
          );
          if (isAutoVoiceEnabled && result.answer) {
            voiceEngine.speakText(result.answer);
          }
          return;
        }
        let intent = null;
        let streamError = null;
        await streamSessionMessage(sid, queryToSend, activeDoc, {
          onIntent: (value) => {
            intent = value;
          },
          // Live agent progress: each step updates this bubble's
          // status line and grows its step timeline (shown under
          // the finished answer), without touching other bubbles.
          onStep: (stepText, node) => {
            if (!stepText) return;
            setMessages((prev) =>
              prev.map((msg) =>
                msg.id === assistantMessageId
                  ? {
                      ...msg,
                      statusText: stepText,
                      agentSteps: [
                        ...(msg.agentSteps || []),
                        { node: node || 'agent', message: stepText },
                      ],
                    }
                  : msg
              )
            );
          },
          onToken: (token) => {
            accumulatedAnswer += token;
            scheduleFlush();
          },
          onDone: ({ answer, intent: doneIntent, cached: doneCached }) => {
            cancelAnimationFrame(rafId);
            rafId = 0;
            setMessages((prev) =>
              prev.map((msg) =>
                msg.id === assistantMessageId
                  ? {
                      ...msg,
                      content: answer || accumulatedAnswer,
                      intent: doneIntent || intent,
                      cached: !!doneCached,
                      isStreaming: false,
                      status: 'done',
                    }
                  : msg
              )
            );
            if (isAutoVoiceEnabled && (answer || accumulatedAnswer)) {
              voiceEngine.speakText(answer || accumulatedAnswer);
            }
            if (onSessionActivity) onSessionActivity(sid);
          },
          onError: (err) => {
            streamError = err;
          },
        });
        if (streamError) {
          cancelAnimationFrame(rafId);
          rafId = 0;
          setMessages((prev) =>
            prev.map((msg) =>
              msg.id === assistantMessageId
                ? {
                    ...msg,
                    content: `Error retrieving response: ${streamError.message}`,
                    isStreaming: false,
                    status: 'done',
                  }
                : msg
            )
          );
        }
        return;
      }

      await streamQuery(
        queryToSend,
        activeDoc,
        (token) => {
          accumulatedAnswer += token;
          scheduleFlush();
        },
        (sources, retrievalTime) => {
          verifiedSources = sources || [];
          setMessages((prev) =>
            prev.map((msg) =>
              msg.id === assistantMessageId
                ? {
                    ...msg,
                    sources: verifiedSources,
                    retrievalTime: retrievalTime,
                  }
                : msg
            )
          );
        },
        () => {
          // Flush any tokens still queued in the animation frame, then
          // mark the answer complete.
          cancelAnimationFrame(rafId);
          rafId = 0;
          setMessages((prev) =>
            prev.map((msg) =>
              msg.id === assistantMessageId
                ? { ...msg, content: accumulatedAnswer, isStreaming: false, status: 'done' }
                : msg
            )
          );

          if (isAutoVoiceEnabled && accumulatedAnswer) {
            voiceEngine.speakText(accumulatedAnswer);
          }
        },
        undefined,
        // Server status update while the answer is being prepared.
        // Shown in place of the generic "Retrieving…" line (see MessageItem).
        (message) => {
          setMessages((prev) =>
            prev.map((msg) =>
              msg.id === assistantMessageId
                ? { ...msg, statusText: message }
                : msg
            )
          );
        }
      );
    } catch (err) {
      console.error('Chat query stream error:', err);
      cancelAnimationFrame(rafId);
      rafId = 0;
      setMessages((prev) =>
        prev.map((msg) =>
          msg.id === assistantMessageId
            ? {
                ...msg,
                content: `Error retrieving response: ${err.message}`,
                isStreaming: false,
                status: 'done',
              }
            : msg
        )
      );
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  return (
    <div className="h-full flex flex-col bg-white">
      
      {/* 1. Context Status Sub-Header — min-h, not fixed h-11, so it
          can grow instead of clipping. The left side needs min-w-0:
          without it a flex item cannot shrink below its content, so
          on a 390px phone the "Active Knowledge Context:" label
          pushed the Agent/Summary/Voice/Clear buttons off the right
          edge (main card clips overflow). The label text is hidden
          below sm; the document name still shows, truncated. */}
      <div className="min-h-11 px-4 sm:px-6 border-b border-slate-100 flex items-center justify-between bg-gradient-to-r from-indigo-50 via-violet-50 to-fuchsia-50 text-xs shrink-0 select-none">
        <div className="flex items-center space-x-2 text-slate-600 truncate pr-2 min-w-0">
          <BookOpen className="w-3.5 h-3.5 text-indigo-600 shrink-0" />
          <span className="text-slate-500 font-medium hidden sm:inline shrink-0">Active Knowledge Context:</span>
          <span className="font-bold text-slate-800 truncate">
            {activeDocName}
          </span>
        </div>

        <div className="flex items-center space-x-3 shrink-0">
          {/* Saved session id — copy it to reopen this chat later */}
          {sessionId && (
            <div className="hidden md:flex items-center space-x-1.5 text-slate-500">
              <span className="text-slate-500 font-medium">Session:</span>
              <code className="font-mono font-semibold text-slate-700">{sessionId}</code>
              <button
                type="button"
                onClick={handleCopySessionId}
                aria-label="Copy session ID"
                title="Copy session ID — reopen this chat later with its ID"
                className="text-slate-400 hover:text-indigo-600 hover:bg-slate-100 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 rounded-lg p-1.5"
              >
                {copiedSession ? (
                  <Check className="w-3.5 h-3.5 text-emerald-600" />
                ) : (
                  <Copy className="w-3.5 h-3.5" />
                )}
              </button>
            </div>
          )}

          {/* Agent mode (Phase 4): one main agent for everything */}
          <button
            type="button"
            onClick={() => setAgentMode(!agentMode)}
            aria-label={agentMode ? 'Turn off agent mode' : 'Turn on agent mode'}
            aria-pressed={agentMode}
            title={agentMode ? 'Agent mode on — the main agent routes every question and saves the chat' : 'Agent mode off — plain document Q&A'}
            className={`btn-sub ${
              agentMode
                ? 'bg-indigo-600 text-white shadow-sm'
                : 'text-slate-500 hover:text-slate-800 hover:bg-slate-200/50'
            }`}
          >
            <Bot className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">Agent mode</span>
          </button>

          <button
            type="button"
            onClick={() => {
              if (onSummarize && activeDoc) {
                onSummarize({ doc_id: activeDoc, filename: activeDocName });
              }
            }}
            disabled={!activeDoc}
            aria-label="Summarize the active document"
            className="btn-sub text-indigo-600 bg-indigo-50 hover:bg-indigo-100 disabled:opacity-40 disabled:cursor-not-allowed"
          >
            <Sparkles className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">Summary</span>
          </button>

          <button
            type="button"
            onClick={() => setIsAutoVoiceEnabled(!isAutoVoiceEnabled)}
            aria-label={isAutoVoiceEnabled ? 'Turn off auto-read aloud' : 'Turn on auto-read aloud'}
            aria-pressed={isAutoVoiceEnabled}
            className={`btn-sub ${
              isAutoVoiceEnabled
                ? 'bg-indigo-100 text-indigo-700'
                : 'text-slate-500 hover:text-slate-800 hover:bg-slate-200/50'
            }`}
          >
            {isAutoVoiceEnabled ? <Volume2 className="w-3.5 h-3.5" /> : <VolumeX className="w-3.5 h-3.5" />}
            <span className="hidden sm:inline">Voice Speech</span>
          </button>

          <button
            type="button"
            onClick={handleClearHistory}
            aria-label="Clear chat history"
            className="btn-sub text-slate-400 hover:text-rose-600 hover:bg-rose-50"
          >
            <Trash2 className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">Clear Chat</span>
          </button>
        </div>
      </div>

      {/* 2. Messages Canvas */}
      <div className="flex-1 overflow-y-auto p-4 sm:p-6 space-y-4">
        
        {/* Empty State Hero (shown when chat is new) */}
        {messages.length === 1 && (
          <div className="max-w-3xl mx-auto my-6 space-y-6">
            <div className="text-center space-y-2">
              <div className="w-11 h-11 rounded-2xl bg-gradient-to-br from-indigo-500 via-violet-500 to-fuchsia-500 text-white flex items-center justify-center mx-auto shadow-md shadow-violet-200">
                <Sparkles className="w-5 h-5" />
              </div>
              <h3 className="text-base font-bold text-slate-900 tracking-tight">
                Grounded Document Intelligence
              </h3>
              <p className="text-xs text-slate-500 max-w-md mx-auto leading-relaxed">
                Every claim is verified against your document via BM25 hybrid vector retrieval and Hybrid Relevance Reranking.
              </p>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              {HERO_PROMPT_CARDS.map((card, i) => (
                <button
                  key={i}
                  type="button"
                  onClick={() => handleSend(card.prompt)}
                  aria-label={`${card.title}: ${card.prompt}`}
                  className="p-4 rounded-xl border border-slate-200/90 bg-white hover:bg-violet-50/50 hover:border-violet-400 hover:-translate-y-0.5 hover:shadow-md transition-all duration-200 shadow-sm group flex flex-col justify-between text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-violet-500"
                >
                  <div className="flex items-start justify-between mb-2">
                    <span className="w-8 h-8 rounded-lg bg-indigo-50 border border-indigo-100 text-indigo-600 flex items-center justify-center group-hover:bg-violet-100 group-hover:text-violet-700 transition-colors">
                      <card.Icon className="w-4 h-4" />
                    </span>
                    <span className="text-[10px] font-mono px-2 py-0.5 rounded-md bg-slate-100 text-slate-600 font-semibold group-hover:bg-violet-100 group-hover:text-violet-700 transition-colors">
                      {card.badge}
                    </span>
                  </div>
                  <div>
                    <h4 className="text-xs font-bold text-slate-800 group-hover:text-indigo-900 transition-colors">
                      {card.title}
                    </h4>
                    <p className="text-[11px] text-slate-500 mt-1 line-clamp-2 leading-relaxed">
                      {card.prompt}
                    </p>
                  </div>
                </button>
              ))}
            </div>
          </div>
        )}

        {/* Message Items */}
        {messages.map((msg) => (
          <MessageItem
            key={msg.id}
            message={msg}
            onOpenCitations={onOpenCitations}
          />
        ))}

        <div ref={messagesEndRef} />
      </div>

      {/* 3. Floating Modern Input Bar */}
      <div className="p-3 sm:p-4 border-t border-slate-100 bg-white shrink-0">
        <div className="max-w-4xl mx-auto">
          <div className={`relative flex items-center bg-slate-50 border rounded-2xl transition-all duration-200 ${
            isListening
              ? 'border-indigo-500 ring-4 ring-violet-100 bg-indigo-50/40'
              : 'border-slate-300/90 focus-within:border-violet-500 focus-within:ring-4 focus-within:ring-violet-100 focus-within:bg-white shadow-sm'
          }`}>

            {/* Input field */}
            <textarea
              ref={inputRef}
              rows={1}
              value={inputQuery}
              onChange={(e) => setInputQuery(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder={isListening ? "Listening... speak now" : agentMode ? "Ask anything — documents, summaries, web research, website scraping…" : `Ask any question about ${activeDocName}...`}
              aria-label={agentMode ? 'Ask the main agent anything' : `Ask any question about ${activeDocName}`}
              className="w-full bg-transparent text-slate-800 placeholder-slate-400 text-xs sm:text-sm pl-4 pr-24 py-3.5 focus:outline-none resize-none max-h-32"
            />

            {/* Action Buttons */}
            <div className="absolute right-2.5 flex items-center space-x-1.5">

              {/* Mic Speech Button */}
              <button
                type="button"
                onClick={handleToggleVoice}
                aria-label={isListening ? 'Stop listening' : 'Speak your query'}
                aria-pressed={isListening}
                className={`p-2.5 rounded-xl transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 ${
                  isListening
                    ? 'bg-rose-500 text-white animate-pulse'
                    : 'text-slate-400 hover:text-indigo-600 hover:bg-slate-200/60'
                }`}
              >
                {isListening ? <MicOff className="w-4 h-4" /> : <Mic className="w-4 h-4" />}
              </button>

              {/* Send Button */}
              <button
                type="button"
                onClick={() => handleSend()}
                disabled={!inputQuery.trim()}
                aria-label="Send question"
                className={`p-2.5 rounded-xl transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-violet-500 ${
                  inputQuery.trim()
                    ? 'bg-gradient-to-r from-indigo-500 via-violet-500 to-fuchsia-500 hover:from-indigo-600 hover:via-violet-600 hover:to-fuchsia-600 text-white shadow-md shadow-violet-200'
                    : 'bg-slate-200 text-slate-400 cursor-not-allowed'
                }`}
              >
                <ArrowUp className="w-4 h-4" />
              </button>
            </div>
          </div>

          <div className="flex items-center justify-between text-[11px] text-slate-500 mt-2 px-1">
            {/* Phones have no Enter key — hide that hint below sm so
                the row never crowds the citations badge. */}
            <span className="hidden sm:inline">Press <kbd className="ui-kbd">Enter ↵</kbd> to query</span>
            <span className="font-mono text-[10px] text-emerald-600 font-semibold flex items-center gap-1">
              <span className="w-1.5 h-1.5 rounded-full bg-emerald-500" />
              Verified Citations Enabled
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}
