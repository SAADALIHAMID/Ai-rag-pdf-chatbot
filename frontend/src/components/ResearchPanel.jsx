import React, { useState } from 'react';
import {
  Globe,
  Loader2,
  AlertCircle,
  Search,
  ExternalLink,
  ThumbsUp,
  ThumbsDown,
  Sparkles,
  ListChecks,
} from 'lucide-react';
import { streamResearch, startResearchJob, fetchJob } from '../services/api';

/**
 * ResearchPanel — Phase 3 (Web Search Agent).
 * Name any topic (restaurant, company, product, person); the agent
 * searches the live web, reads the best pages, and writes a structured
 * report: Overview, Reviews, Menu & Prices, Competitors, AI Opportunity,
 * Sources. Steps stream live while it works.
 */
export default function ResearchPanel() {
  const [query, setQuery] = useState('');
  const [context, setContext] = useState('');
  const [background, setBackground] = useState(false);
  const [stage, setStage] = useState('idle'); // idle | working | done | error
  const [steps, setSteps] = useState([]);
  const [report, setReport] = useState(null);
  const [errorMessage, setErrorMessage] = useState(null);

  const handleSubmit = async () => {
    const trimmed = query.trim();
    if (!trimmed || stage === 'working') return;
    setErrorMessage(null);
    setReport(null);
    setSteps([]);
    setStage('working');

    // Background path: start a job, poll until it finishes.
    if (background) {
      try {
        const { job_id } = await startResearchJob(trimmed, context.trim() || null);
        for (;;) {
          await new Promise((resolve) => setTimeout(resolve, 2000));
          const job = await fetchJob(job_id);
          if (Array.isArray(job.steps)) setSteps(job.steps);
          if (job.status === 'done') {
            if (job.result) setReport(job.result);
            setStage('done');
            return;
          }
          if (job.status === 'error') {
            setErrorMessage(job.error || 'Research failed.');
            setStage('error');
            return;
          }
        }
      } catch (err) {
        setErrorMessage(err.message || 'Research failed to start.');
        setStage('error');
        return;
      }
    }

    await streamResearch(trimmed, context.trim() || null, {
      onStep: (step) => {
        if (step) setSteps((prev) => [...prev, step]);
      },
      onReport: (data) => {
        setReport(data);
        setStage('done');
      },
      onDone: () => {
        setStage((prev) => (prev === 'working' ? 'done' : prev));
      },
      onError: (err) => {
        setErrorMessage(err.message || 'Research failed.');
        setStage('error');
      },
    });
  };

  return (
    <div className="bg-gradient-to-b from-sky-50/90 to-white rounded-2xl border border-sky-200/70 shadow-md shadow-sky-100/60 p-4 flex flex-col gap-3.5">
      {/* Header */}
      <div className="flex items-start gap-2.5">
        <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-sky-500 to-cyan-500 text-white flex items-center justify-center shrink-0 shadow-md shadow-sky-200">
          <Globe className="w-5 h-5" />
        </div>
        <div className="min-w-0">
          <h2 className="text-sm font-bold text-slate-900">Web Research</h2>
          <p className="text-[11px] text-slate-500 leading-relaxed mt-0.5">
            Name a restaurant, company, product or person — the agent
            researches it on the live web and writes a report with sources.
          </p>
        </div>
      </div>

      {/* Query input */}
      <div className="flex flex-col gap-2">
        <label htmlFor="research-query" className="text-[11px] font-semibold text-slate-600">
          Topic to research
        </label>
        <input
          id="research-query"
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter') handleSubmit();
          }}
          placeholder="e.g. Veracruz All Natural, Austin"
          disabled={stage === 'working'}
          className="w-full px-3 py-2 rounded-xl border border-slate-200 text-sm text-slate-800 placeholder:text-slate-400 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500 disabled:bg-slate-50"
        />
        <input
          id="research-context"
          type="text"
          value={context}
          onChange={(e) => setContext(e.target.value)}
          placeholder="Extra context (optional) — e.g. focus on prices and opening hours"
          disabled={stage === 'working'}
          className="w-full px-3 py-2 rounded-xl border border-slate-200 text-sm text-slate-800 placeholder:text-slate-400 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500 disabled:bg-slate-50"
        />
      </div>

      {/* Submit */}
      <div className="flex items-center justify-between gap-2">
        <label className="flex items-center gap-1.5 text-[11px] text-slate-500 cursor-pointer select-none">
          <input
            type="checkbox"
            checked={background}
            onChange={(e) => setBackground(e.target.checked)}
            disabled={stage === 'working'}
            className="w-3.5 h-3.5 accent-sky-600"
          />
          Run in background
        </label>
        <button
          type="button"
          onClick={handleSubmit}
          disabled={!query.trim() || stage === 'working'}
          className="flex items-center gap-1.5 px-4 py-2 rounded-xl bg-gradient-to-r from-sky-500 to-cyan-500 hover:from-sky-600 hover:to-cyan-600 disabled:bg-slate-300 text-white text-xs font-semibold shadow-md shadow-sky-200 transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500"
        >
          {stage === 'working' ? (
            <>
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
              Researching…
            </>
          ) : (
            <>
              <Search className="w-3.5 h-3.5" />
              Research
            </>
          )}
        </button>
      </div>

      {/* Live steps */}
      {stage === 'working' && steps.length > 0 && (
        <div className="flex flex-col gap-1 p-3 rounded-xl bg-sky-50/70 border border-sky-100">
          {steps.map((step, i) => (
            <p key={i} className="text-xs text-slate-500 flex items-center gap-2">
              {i === steps.length - 1 ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin text-indigo-600 shrink-0" />
              ) : (
                <span className="w-3.5 h-3.5 rounded-full bg-emerald-500 shrink-0 flex items-center justify-center text-[8px] text-white font-bold">✓</span>
              )}
              <span className="truncate">{step}</span>
            </p>
          ))}
        </div>
      )}

      {/* Error state */}
      {stage === 'error' && errorMessage && (
        <div className="p-3 rounded-xl bg-rose-50 border border-rose-200 text-rose-700 text-xs flex items-start gap-2">
          <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
          <span className="font-medium">{errorMessage}</span>
        </div>
      )}

      {/* Report */}
      {stage === 'done' && report && (
        <div className="flex flex-col gap-3 text-xs text-slate-700 leading-relaxed">
          <div>
            <h3 className="text-[11px] font-bold uppercase tracking-wider text-slate-500 mb-1">Overview</h3>
            <p className="whitespace-pre-wrap">{report.overview || 'Not found'}</p>
          </div>

          {(report.reviews_good?.length > 0 || report.reviews_bad?.length > 0) && (
            <div>
              <h3 className="text-[11px] font-bold uppercase tracking-wider text-slate-500 mb-1">Reviews</h3>
              {report.reviews_good?.map((item, i) => (
                <p key={`g${i}`} className="flex items-start gap-1.5 mt-0.5">
                  <ThumbsUp className="w-3.5 h-3.5 text-emerald-600 shrink-0 mt-0.5" />
                  <span>{item}</span>
                </p>
              ))}
              {report.reviews_bad?.map((item, i) => (
                <p key={`b${i}`} className="flex items-start gap-1.5 mt-0.5">
                  <ThumbsDown className="w-3.5 h-3.5 text-rose-600 shrink-0 mt-0.5" />
                  <span>{item}</span>
                </p>
              ))}
            </div>
          )}

          <div>
            <h3 className="text-[11px] font-bold uppercase tracking-wider text-slate-500 mb-1">Menu &amp; Prices</h3>
            <p className="whitespace-pre-wrap">{report.menu_prices || 'Not found'}</p>
          </div>

          {report.competitors?.length > 0 && (
            <div>
              <h3 className="text-[11px] font-bold uppercase tracking-wider text-slate-500 mb-1">Competitors</h3>
              <ul className="space-y-0.5">
                {report.competitors.map((item, i) => (
                  <li key={i} className="flex items-start gap-1.5">
                    <ListChecks className="w-3.5 h-3.5 text-slate-400 shrink-0 mt-0.5" />
                    <span>{item}</span>
                  </li>
                ))}
              </ul>
            </div>
          )}

          <div>
            <h3 className="text-[11px] font-bold uppercase tracking-wider text-slate-500 mb-1 flex items-center gap-1.5">
              <Sparkles className="w-3.5 h-3.5 text-indigo-600" /> AI Opportunity
            </h3>
            <p className="whitespace-pre-wrap">{report.ai_opportunity || 'Not found'}</p>
          </div>

          {report.sources?.length > 0 && (
            <div>
              <h3 className="text-[11px] font-bold uppercase tracking-wider text-slate-500 mb-1">Sources</h3>
              <ul className="space-y-1">
                {report.sources.map((src, i) => (
                  <li key={i}>
                    <a
                      href={src.link}
                      target="_blank"
                      rel="noreferrer"
                      className="flex items-center gap-1.5 text-indigo-700 hover:text-indigo-900 hover:underline"
                    >
                      <ExternalLink className="w-3 h-3 shrink-0 text-slate-400" />
                      <span className="truncate">{src.title || src.link}</span>
                    </a>
                  </li>
                ))}
              </ul>
            </div>
          )}

          <p className="text-[11px] text-slate-400">
            {report.searches || 0} searches · {report.pages_read || 0} pages read
          </p>
        </div>
      )}
    </div>
  );
}
