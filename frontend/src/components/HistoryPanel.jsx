import React, { useState, useEffect, useCallback } from 'react';
import {
  History,
  Globe,
  Youtube,
  FileText,
  MessageSquare,
  Trash2,
  ArrowLeft,
  RefreshCw,
  Loader2,
  AlertCircle,
  ExternalLink,
  CheckCircle2,
} from 'lucide-react';
import { listRuns, fetchRun, deleteRun, fetchJob } from '../services/api';

/**
 * History — multi-agent parallel sessions.
 *
 * Every agent run is saved: web research, YouTube summaries, CV
 * analysis / JD match / rebuilds, and agent-chat answers. The list
 * shows each run's agent, status and one-line summary; clicking one
 * reopens its full saved result without re-running the agent.
 * Runs that are still working poll for live progress, so a research
 * job started in the background can be watched here while another
 * agent runs elsewhere.
 */

const AGENT_FILTERS = [
  { id: null, label: 'All' },
  { id: 'research', label: 'Research' },
  { id: 'youtube', label: 'YouTube' },
  { id: 'cv', label: 'CV' },
  { id: 'general_chat', label: 'Chat' },
];

const AGENT_META = {
  research: { label: 'Research', Icon: Globe, color: 'text-indigo-600 bg-indigo-50' },
  youtube: { label: 'YouTube', Icon: Youtube, color: 'text-rose-600 bg-rose-50' },
  cv: { label: 'CV', Icon: FileText, color: 'text-emerald-600 bg-emerald-50' },
  general_chat: { label: 'Chat', Icon: MessageSquare, color: 'text-violet-600 bg-violet-50' },
};

function agentMeta(agent) {
  return (
    AGENT_META[agent] || {
      label: agent || 'Agent',
      Icon: MessageSquare,
      color: 'text-slate-600 bg-slate-100',
    }
  );
}

function statusChip(run) {
  if (run.status === 'done')
    return (
      <span className="inline-flex items-center gap-1 text-[10px] font-semibold text-emerald-700 bg-emerald-50 px-1.5 py-0.5 rounded-full">
        <CheckCircle2 className="w-3 h-3" /> Done
      </span>
    );
  if (run.status === 'error')
    return (
      <span className="inline-flex items-center gap-1 text-[10px] font-semibold text-rose-700 bg-rose-50 px-1.5 py-0.5 rounded-full">
        <AlertCircle className="w-3 h-3" /> Failed
      </span>
    );
  return (
    <span className="inline-flex items-center gap-1 text-[10px] font-semibold text-amber-700 bg-amber-50 px-1.5 py-0.5 rounded-full">
      <Loader2 className="w-3 h-3 animate-spin" />
      {run.progress ? `${run.progress}%` : 'Working…'}
    </span>
  );
}

function formatTime(iso) {
  if (!iso) return '';
  try {
    return new Date(iso).toLocaleDateString([], {
      day: 'numeric',
      month: 'short',
      hour: '2-digit',
      minute: '2-digit',
    });
  } catch {
    return '';
  }
}

/** Render a saved result, shaped by which agent produced it. */
function RunResult({ run }) {
  const result = run.result;
  if (run.status === 'error') {
    return (
      <div className="rounded-xl bg-rose-50 border border-rose-100 p-3">
        <p className="text-xs text-rose-700 leading-relaxed">
          {run.error || 'This run failed.'}
        </p>
      </div>
    );
  }
  if (!result) {
    return (
      <p className="text-xs text-slate-500">
        {run.status === 'done'
          ? 'No saved result for this run.'
          : 'Still working — the result appears here when it finishes.'}
      </p>
    );
  }
  if (run.agent === 'research') {
    return (
      <div className="flex flex-col gap-2">
        {result.overview && (
          <p className="text-xs text-slate-700 leading-relaxed">{result.overview}</p>
        )}
        {Array.isArray(result.sources) && result.sources.length > 0 && (
          <div className="flex flex-col gap-1">
            <p className="text-[11px] font-semibold text-slate-600">Sources</p>
            {result.sources.slice(0, 8).map((s, i) => (
              <a
                key={i}
                href={s.link}
                target="_blank"
                rel="noreferrer"
                className="text-[11px] text-indigo-600 hover:underline flex items-center gap-1 truncate"
              >
                <ExternalLink className="w-3 h-3 shrink-0" />
                <span className="truncate">{s.title || s.link}</span>
              </a>
            ))}
          </div>
        )}
      </div>
    );
  }
  if (run.agent === 'youtube') {
    const summary = result.summary || {};
    return (
      <div className="flex flex-col gap-2">
        {summary.tldr && (
          <p className="text-xs text-slate-700 leading-relaxed">{summary.tldr}</p>
        )}
        {Array.isArray(summary.key_points) && summary.key_points.length > 0 && (
          <ul className="flex flex-col gap-1">
            {summary.key_points.map((point, i) => (
              <li key={i} className="text-xs text-slate-600 leading-relaxed flex gap-1.5">
                <span className="text-indigo-500 shrink-0">•</span>
                <span>{point}</span>
              </li>
            ))}
          </ul>
        )}
        {Array.isArray(result.chapters) && result.chapters.length > 0 && (
          <p className="text-[11px] text-slate-400">
            {result.chapters.length} chapters ·{' '}
            {result.duration_seconds
              ? `${Math.round(result.duration_seconds / 60)} min video`
              : 'video'}
          </p>
        )}
      </div>
    );
  }
  if (run.agent === 'cv') {
    if (typeof result.overall_score === 'number') {
      return (
        <div className="flex flex-col gap-2">
          <p className="text-sm font-bold text-slate-900">
            Score {result.overall_score}/100
          </p>
          {Array.isArray(result.top_fixes) && result.top_fixes.length > 0 && (
            <ul className="flex flex-col gap-1">
              {result.top_fixes.map((fix, i) => (
                <li key={i} className="text-xs text-slate-600 leading-relaxed flex gap-1.5">
                  <span className="text-indigo-500 shrink-0">•</span>
                  <span>{fix}</span>
                </li>
              ))}
            </ul>
          )}
        </div>
      );
    }
    if (typeof result.match_score === 'number') {
      return (
        <p className="text-sm font-bold text-slate-900">
          Match {result.match_score}/100
          {result.role_title ? ` — ${result.role_title}` : ''}
        </p>
      );
    }
    if (result.filename) {
      return (
        <p className="text-xs text-slate-600 leading-relaxed">
          Rebuilt CV ready: <span className="font-semibold">{result.filename}</span>
          <br />
          Download it again from the CV Analyzer tab.
        </p>
      );
    }
    return <p className="text-xs text-slate-500">CV run saved.</p>;
  }
  // Agent chat + anything else: plain answer text.
  return (
    <p className="text-xs text-slate-700 leading-relaxed whitespace-pre-wrap">
      {result.answer || run.result_summary || 'Saved answer.'}
    </p>
  );
}

export default function HistoryPanel() {
  const [runs, setRuns] = useState([]);
  const [loading, setLoading] = useState(true);
  const [filter, setFilter] = useState(null);
  const [selectedId, setSelectedId] = useState(null);
  const [detail, setDetail] = useState(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [deletingId, setDeletingId] = useState(null);
  const [error, setError] = useState(null);

  const loadRuns = useCallback(async () => {
    try {
      const data = await listRuns(filter);
      setRuns(Array.isArray(data) ? data : []);
      setError(null);
    } catch (e) {
      setError(e.message || 'Could not load history.');
    } finally {
      setLoading(false);
    }
  }, [filter]);

  useEffect(() => {
    setLoading(true);
    loadRuns();
  }, [loadRuns]);

  // While any run is still working, poll so live progress shows here
  // (a background job finishing elsewhere updates this list too).
  const hasActive = runs.some((r) => r.status === 'queued' || r.status === 'processing');
  useEffect(() => {
    if (!hasActive) return undefined;
    const timer = setInterval(loadRuns, 3000);
    return () => clearInterval(timer);
  }, [hasActive, loadRuns]);

  // Keep the open detail fresh while its run is still working.
  useEffect(() => {
    if (!selectedId || !detail || detail.status === 'done' || detail.status === 'error') {
      return undefined;
    }
    const timer = setInterval(async () => {
      try {
        const fresh = await fetchJob(selectedId);
        setDetail((prev) => (prev ? { ...prev, ...fresh, id: selectedId } : prev));
        if (fresh.status === 'done' || fresh.status === 'error') {
          const full = await fetchRun(selectedId);
          setDetail(full);
          loadRuns();
        }
      } catch {
        // Keep showing the last known state; the list poll retries.
      }
    }, 3000);
    return () => clearInterval(timer);
  }, [selectedId, detail, loadRuns]);

  const openRun = async (runId) => {
    setSelectedId(runId);
    setDetailLoading(true);
    try {
      const full = await fetchRun(runId);
      setDetail(full);
    } catch (e) {
      setError(e.message || 'Could not open this run.');
      setSelectedId(null);
    } finally {
      setDetailLoading(false);
    }
  };

  const handleDelete = async (e, runId) => {
    e.stopPropagation();
    setDeletingId(runId);
    try {
      await deleteRun(runId);
      if (runId === selectedId) {
        setSelectedId(null);
        setDetail(null);
      }
      await loadRuns();
    } catch (e2) {
      setError(e2.message || 'Could not delete this run.');
    } finally {
      setDeletingId(null);
    }
  };

  if (selectedId) {
    return (
      <div className="flex flex-col gap-3 min-h-0 flex-1">
        <button
          type="button"
          onClick={() => {
            setSelectedId(null);
            setDetail(null);
            loadRuns();
          }}
          className="flex items-center gap-1.5 text-xs font-semibold text-slate-500 hover:text-slate-800 self-start focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 rounded"
        >
          <ArrowLeft className="w-3.5 h-3.5" /> Back to history
        </button>
        {detailLoading || !detail ? (
          <p className="text-xs text-slate-400 text-center py-4">Loading run…</p>
        ) : (
          <div className="bg-white rounded-2xl border border-slate-200/90 shadow-sm p-4 flex flex-col gap-3 overflow-y-auto min-h-0">
            <div className="flex items-start gap-2">
              <div className="min-w-0 flex-1">
                <h3 className="text-sm font-bold text-slate-900 break-words">
                  {detail.title || 'Run'}
                </h3>
                <p className="text-[11px] text-slate-400 mt-0.5">
                  {agentMeta(detail.agent).label}
                  {detail.updated_at ? ` · ${formatTime(detail.updated_at)}` : ''}
                </p>
              </div>
              {statusChip(detail)}
            </div>
            {detail.stage && detail.status !== 'done' && (
              <p className="text-xs text-slate-500">{detail.stage}</p>
            )}
            {Array.isArray(detail.steps) && detail.steps.length > 0 && (
              <div className="flex flex-col gap-1">
                {detail.steps.slice(-5).map((step, i) => (
                  <p key={i} className="text-[11px] text-slate-400 truncate">
                    {step}
                  </p>
                ))}
              </div>
            )}
            <RunResult run={detail} />
          </div>
        )}
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-3 min-h-0 flex-1">
      <div className="flex items-start gap-2.5 shrink-0">
        <div className="w-9 h-9 rounded-xl bg-indigo-50 text-indigo-600 flex items-center justify-center shrink-0">
          <History className="w-5 h-5" />
        </div>
        <div className="min-w-0 flex-1">
          <h2 className="text-sm font-bold text-slate-900">History</h2>
          <p className="text-[11px] text-slate-500 leading-relaxed mt-0.5">
            Every agent run, saved — research, YouTube, CV and chats.
            Reopen any of them without re-running the agent.
          </p>
        </div>
        <button
          type="button"
          onClick={loadRuns}
          aria-label="Refresh history"
          title="Refresh"
          className="p-1.5 rounded-lg text-slate-400 hover:text-indigo-600 hover:bg-indigo-50 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 shrink-0"
        >
          <RefreshCw className="w-4 h-4" />
        </button>
      </div>

      <div className="flex gap-1 flex-wrap shrink-0">
        {AGENT_FILTERS.map((f) => (
          <button
            key={f.label}
            type="button"
            onClick={() => setFilter(f.id)}
            className={`px-2 py-1 rounded-full text-[11px] font-semibold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 ${
              filter === f.id
                ? 'bg-indigo-600 text-white'
                : 'bg-slate-100 text-slate-500 hover:bg-slate-200'
            }`}
          >
            {f.label}
          </button>
        ))}
      </div>

      {error && (
        <p className="text-xs text-rose-600 bg-rose-50 border border-rose-100 rounded-xl px-3 py-2 shrink-0">
          {error}
        </p>
      )}

      {loading ? (
        <p className="text-xs text-slate-400 text-center py-4">Loading history…</p>
      ) : runs.length === 0 ? (
        <div className="rounded-xl border border-dashed border-slate-300 p-4 text-center">
          <History className="w-5 h-5 text-slate-300 mx-auto mb-2" />
          <p className="text-xs text-slate-500 leading-relaxed">
            No runs yet. Research something, summarize a video, analyze
            a CV or ask the agent — each run will be saved here.
          </p>
        </div>
      ) : (
        <div className="flex flex-col gap-1.5 overflow-y-auto min-h-0 pr-0.5">
          {runs.map((run) => {
            const meta = agentMeta(run.agent);
            const Icon = meta.Icon;
            return (
              <div
                key={run.id}
                role="button"
                tabIndex={0}
                onClick={() => openRun(run.id)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') openRun(run.id);
                }}
                className="group flex items-start gap-2 px-3 py-2.5 rounded-xl border bg-white border-slate-200/80 hover:border-indigo-200 hover:bg-indigo-50/40 cursor-pointer transition-colors"
              >
                <div
                  className={`w-7 h-7 rounded-lg flex items-center justify-center shrink-0 ${meta.color}`}
                >
                  <Icon className="w-4 h-4" />
                </div>
                <div className="flex-1 min-w-0">
                  <p className="text-xs font-semibold text-slate-700 truncate">
                    {run.title || 'Untitled run'}
                  </p>
                  <p className="text-[11px] text-slate-400 mt-0.5 truncate">
                    {run.result_summary || run.stage || meta.label}
                  </p>
                  <p className="text-[11px] text-slate-400 mt-0.5 flex items-center gap-1.5">
                    {statusChip(run)}
                    {run.updated_at ? ` · ${formatTime(run.updated_at)}` : ''}
                  </p>
                </div>
                <button
                  type="button"
                  onClick={(e) => handleDelete(e, run.id)}
                  disabled={deletingId === run.id}
                  aria-label={`Delete run ${run.title || run.id}`}
                  title="Delete this run"
                  className="text-slate-300 hover:text-rose-600 transition-colors shrink-0 mt-0.5 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-rose-500 rounded p-0.5 disabled:opacity-40"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
            );
          })}
        </div>
      )}

      <p className="text-[11px] text-slate-400 leading-relaxed shrink-0">
        Runs are saved on the server. Without a database configured they
        live in memory and are lost when the server restarts.
      </p>
    </div>
  );
}
