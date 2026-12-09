import React, { useState, useEffect, useCallback } from 'react';
import {
  X,
  Sparkles,
  Loader2,
  Copy,
  Check,
  RefreshCw,
  ListChecks,
  CalendarClock,
  FileText,
  AlertCircle,
} from 'lucide-react';
import { fetchSummary, requestSummary } from '../services/api';

/**
 * SummaryPanel — slide-over panel showing the structured document summary
 * (Phase 1: TL;DR + key points, and numbers/dates + action items on Detailed).
 * Fetches a cached summary first (GET); generates one on demand (POST).
 */
export default function SummaryPanel({ doc, onClose }) {
  const [detail, setDetail] = useState('short');
  const [summary, setSummary] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [errorMessage, setErrorMessage] = useState(null);
  const [copied, setCopied] = useState(false);

  const loadSummary = useCallback(async (level, force = false) => {
    if (!doc?.doc_id) return;
    setIsLoading(true);
    setErrorMessage(null);
    try {
      if (force) {
        const data = await requestSummary(doc.doc_id, level, true);
        setSummary(data);
      } else {
        const cached = await fetchSummary(doc.doc_id, level);
        if (cached) {
          setSummary(cached);
        } else {
          setSummary(null);
        }
      }
    } catch (err) {
      setErrorMessage(err.message || 'Failed to load summary');
      setSummary(null);
    } finally {
      setIsLoading(false);
    }
  }, [doc?.doc_id]);

  useEffect(() => {
    setSummary(null);
    setErrorMessage(null);
    loadSummary(detail, false);
  }, [doc?.doc_id, detail, loadSummary]);

  // Close on Escape, like the citation drawer.
  useEffect(() => {
    const onKeyDown = (e) => {
      if (e.key === 'Escape' && onClose) onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [onClose]);

  const handleGenerate = () => loadSummary(detail, true);

  const handleCopy = async () => {
    if (!summary) return;
    const lines = [`# Summary — ${summary.filename}`, '', summary.tldr, ''];
    if (summary.key_points?.length) {
      lines.push('## Key Points', ...summary.key_points.map((p) => `- ${p}`), '');
    }
    if (summary.numbers_dates?.length) {
      lines.push('## Numbers & Dates', ...summary.numbers_dates.map((p) => `- ${p}`), '');
    }
    if (summary.action_items?.length) {
      lines.push('## Action Items', ...summary.action_items.map((p) => `- ${p}`), '');
    }
    try {
      await navigator.clipboard.writeText(lines.join('\n'));
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch (_) {
      // Clipboard unavailable (non-secure context) — ignore silently.
    }
  };

  if (!doc) return null;

  return (
    <div className="fixed inset-0 z-50 flex justify-end" role="dialog" aria-modal="true" aria-label={`Summary of ${doc.filename}`}>
      <button
        type="button"
        aria-label="Close summary panel"
        onClick={onClose}
        className="absolute inset-0 z-0 bg-slate-900/40"
      />
      <aside className="relative z-10 w-full max-w-md h-full bg-white shadow-2xl flex flex-col overflow-hidden">
        {/* Header */}
        <div className="px-5 py-4 border-b border-slate-100 flex items-start justify-between gap-3 shrink-0">
          <div className="flex items-start space-x-2.5 min-w-0">
            <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-indigo-500 to-violet-500 text-white flex items-center justify-center shrink-0 shadow-md shadow-violet-200">
              <Sparkles className="w-4 h-4" />
            </div>
            <div className="min-w-0">
              <h2 className="text-sm font-bold text-slate-900 truncate">Document Summary</h2>
              <p className="text-[11px] text-slate-500 truncate flex items-center gap-1 mt-0.5">
                <FileText className="w-3 h-3 shrink-0" />
                {doc.filename}
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close summary"
            className="p-1.5 rounded-lg text-slate-400 hover:text-slate-700 hover:bg-slate-100 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 shrink-0"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Detail toggle + actions */}
        <div className="px-5 py-3 border-b border-slate-100 flex items-center justify-between gap-2 shrink-0">
          <div className="flex rounded-lg bg-slate-100 p-0.5" role="tablist" aria-label="Summary length">
            {['short', 'detailed'].map((level) => (
              <button
                key={level}
                type="button"
                role="tab"
                aria-selected={detail === level}
                // Stop the click here so it can never bubble up to a
                // backdrop/close handler — a tab click must only switch
                // the summary length, never close the panel.
                onClick={(e) => { e.stopPropagation(); setDetail(level); }}
                className={`px-3 py-1 rounded-md text-[11px] font-semibold capitalize transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 ${
                  detail === level ? 'bg-white text-indigo-700 shadow-sm' : 'text-slate-500 hover:text-slate-700'
                }`}
              >
                {level}
              </button>
            ))}
          </div>
          <div className="flex items-center gap-1.5">
            {summary && (
              <>
                <button
                  type="button"
                  onClick={handleCopy}
                  aria-label="Copy summary"
                  className="flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-[11px] font-semibold text-slate-600 hover:bg-slate-100 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
                >
                  {copied ? <Check className="w-3.5 h-3.5 text-emerald-600" /> : <Copy className="w-3.5 h-3.5" />}
                  {copied ? 'Copied' : 'Copy'}
                </button>
                <button
                  type="button"
                  onClick={handleGenerate}
                  aria-label="Regenerate summary"
                  className="flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-[11px] font-semibold text-slate-600 hover:bg-slate-100 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
                >
                  <RefreshCw className="w-3.5 h-3.5" />
                  Regenerate
                </button>
              </>
            )}
          </div>
        </div>

        {/* Body */}
        <div className="flex-1 overflow-y-auto px-5 py-4 space-y-5">
          {isLoading ? (
            <div className="space-y-3" aria-label="Loading summary">
              <div className="flex items-center gap-2 text-xs text-slate-500">
                <Loader2 className="w-4 h-4 animate-spin text-indigo-600" />
                Generating summary from document chunks…
              </div>
              {[0, 1, 2].map((i) => (
                <div key={i} className="space-y-2 animate-pulse">
                  <div className="h-3 w-1/3 rounded bg-slate-200" />
                  <div className="h-2.5 w-full rounded bg-slate-100" />
                  <div className="h-2.5 w-5/6 rounded bg-slate-100" />
                </div>
              ))}
            </div>
          ) : errorMessage ? (
            <div className="p-3 rounded-xl bg-rose-50 border border-rose-200 text-rose-700 text-xs flex items-start gap-2">
              <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
              <span className="font-medium">{errorMessage}</span>
            </div>
          ) : !summary ? (
            <div className="text-center py-12">
              <Sparkles className="w-8 h-8 mx-auto mb-3 text-violet-300" />
              <p className="text-sm font-semibold text-slate-700">No summary yet</p>
              <p className="text-xs text-slate-500 mt-1 max-w-xs mx-auto leading-relaxed">
                Generate a short, concise summary of this document. It is saved, so the next time it loads instantly.
              </p>
              <button
                type="button"
                onClick={handleGenerate}
                className="mt-4 px-4 py-2 rounded-xl bg-gradient-to-r from-indigo-500 to-violet-500 hover:from-indigo-600 hover:to-violet-600 text-white text-xs font-semibold shadow-md shadow-violet-200 transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-violet-500"
              >
                Generate Summary
              </button>
            </div>
          ) : (
            <>
              <section>
                <h3 className="text-[11px] font-bold uppercase tracking-wider text-slate-500 mb-1.5">TL;DR</h3>
                <p className="text-sm text-slate-800 leading-relaxed whitespace-pre-line">{summary.tldr}</p>
              </section>

              {summary.key_points?.length > 0 && (
                <section>
                  <h3 className="text-[11px] font-bold uppercase tracking-wider text-slate-500 mb-1.5 flex items-center gap-1.5">
                    <ListChecks className="w-3.5 h-3.5 text-indigo-600" /> Key Points
                  </h3>
                  <ul className="space-y-1.5">
                    {summary.key_points.map((point, i) => (
                      <li key={i} className="text-[13px] text-slate-700 leading-relaxed flex gap-2">
                        <span className="text-indigo-500 font-bold shrink-0">•</span>
                        <span>{point}</span>
                      </li>
                    ))}
                  </ul>
                </section>
              )}

              {summary.numbers_dates?.length > 0 && (
                <section>
                  <h3 className="text-[11px] font-bold uppercase tracking-wider text-slate-500 mb-1.5 flex items-center gap-1.5">
                    <CalendarClock className="w-3.5 h-3.5 text-indigo-600" /> Numbers &amp; Dates
                  </h3>
                  <ul className="space-y-1.5">
                    {summary.numbers_dates.map((item, i) => (
                      <li key={i} className="text-[13px] text-slate-700 leading-relaxed flex gap-2">
                        <span className="text-indigo-500 font-bold shrink-0">•</span>
                        <span>{item}</span>
                      </li>
                    ))}
                  </ul>
                </section>
              )}

              {summary.action_items?.length > 0 && (
                <section>
                  <h3 className="text-[11px] font-bold uppercase tracking-wider text-slate-500 mb-1.5">Action Items</h3>
                  <ul className="space-y-1.5">
                    {summary.action_items.map((item, i) => (
                      <li key={i} className="text-[13px] text-slate-700 leading-relaxed flex gap-2">
                        <span className="text-indigo-500 font-bold shrink-0">•</span>
                        <span>{item}</span>
                      </li>
                    ))}
                  </ul>
                </section>
              )}

              <p className="text-[11px] text-slate-400 pt-2 border-t border-slate-100">
                {summary.cached ? 'Loaded from cache' : 'Freshly generated'} • {summary.chunks_used}/{summary.chunk_count} chunks
                {summary.model ? ` • ${summary.model}` : ''}
              </p>
            </>
          )}
        </div>
      </aside>
    </div>
  );
}
