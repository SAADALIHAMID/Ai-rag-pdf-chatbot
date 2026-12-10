import React, { useState } from 'react';
import {
  CheckCircle2,
  XCircle,
  Loader2,
  X,
  ListChecks,
  Globe,
  FileText,
  Search,
  ArrowRight,
} from 'lucide-react';
import { useTasks } from '../tasks';

/**
 * TaskCenter — toasts + the floating task list.
 *
 * Toasts: one per finished task ("Scrape ho gaya", "CV analysis ho
 * gaya"), bottom-right, auto-dismiss after ~9s, "View" jumps to the
 * tab that owns the result. The toast is how the app reports back
 * like Muse in chat — the user never has to go hunting for a
 * finished job.
 *
 * Floating button: bottom-left, always visible (desktop + mobile
 * slide-over), shows how many tasks are running. Clicking it opens
 * the task list — every task, its live status, one click to its tab.
 *
 * Geometry (320px phones): toasts are left-3/right-3 on small
 * screens (full width minus 24px) and a fixed 360px card from sm up;
 * the button is a compact pill that fits a 320px viewport.
 */

const KIND_ICON = {
  scraper: Globe,
  cv: FileText,
  research: Search,
};

function statusIcon(task) {
  if (task.status === 'done') return <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-500" />;
  if (task.status === 'error') return <XCircle className="h-4 w-4 shrink-0 text-rose-500" />;
  return <Loader2 className="h-4 w-4 shrink-0 animate-spin text-indigo-500" />;
}

export function TaskToasts() {
  const { toasts, dismissToast, navigateTab } = useTasks();
  if (toasts.length === 0) return null;
  return (
    <div
      aria-live="polite"
      className="fixed bottom-3 right-3 left-3 sm:left-auto sm:w-[360px] z-50 flex flex-col gap-2 pointer-events-none"
    >
      {toasts.map((toast) => {
        const Icon = KIND_ICON[toast.kind] || ListChecks;
        const ok = toast.title && /ho gaya/i.test(toast.title);
        return (
          <div
            key={toast.id}
            className="pointer-events-auto flex items-start gap-2.5 rounded-2xl border border-slate-200 bg-white/95 backdrop-blur px-3.5 py-3 shadow-xl shadow-slate-900/10"
          >
            <div
              className={`mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-full ${
                ok ? 'bg-emerald-100 text-emerald-600' : 'bg-rose-100 text-rose-600'
              }`}
            >
              {ok ? (
                <CheckCircle2 className="h-4 w-4" />
              ) : (
                <XCircle className="h-4 w-4" />
              )}
            </div>
            <div className="min-w-0 flex-1">
              <p className="flex items-center gap-1.5 text-[13px] font-bold text-slate-800">
                <Icon className="h-3.5 w-3.5 text-slate-400" />
                {toast.title}
              </p>
              <p className="mt-0.5 text-xs leading-relaxed text-slate-600 break-words">
                {toast.message}
              </p>
              {toast.tab && (
                <button
                  type="button"
                  onClick={() => {
                    navigateTab(toast.tab);
                    dismissToast(toast.id);
                  }}
                  className="mt-1.5 inline-flex items-center gap-1 text-xs font-bold text-indigo-600 hover:text-indigo-800"
                >
                  View result <ArrowRight className="h-3 w-3" />
                </button>
              )}
            </div>
            <button
              type="button"
              aria-label="Dismiss notification"
              onClick={() => dismissToast(toast.id)}
              className="shrink-0 rounded-lg p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-600"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        );
      })}
    </div>
  );
}

export function TaskCenterButton() {
  const { tasks, runningCount, navigateTab } = useTasks();
  const [open, setOpen] = useState(false);
  return (
    // bottom-20 below lg: on phones the sidebar is closed and the chat
    // input sits at the very bottom — the button must clear it. On
    // desktop the sidebar fills the left column, so bottom-3 is fine.
    <div className="fixed bottom-20 lg:bottom-3 left-3 z-40 flex flex-col gap-2 max-w-[calc(100vw-24px)]">
      {open && (
        <div className="w-[320px] max-w-[calc(100vw-24px)] rounded-2xl border border-slate-200 bg-white/95 backdrop-blur shadow-xl shadow-slate-900/10 overflow-hidden">
          <div className="flex items-center justify-between px-3.5 py-2.5 border-b border-slate-100">
            <p className="text-[13px] font-bold text-slate-800">Tasks</p>
            <button
              type="button"
              aria-label="Close tasks"
              onClick={() => setOpen(false)}
              className="rounded-lg p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-600"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
          <div className="max-h-[50vh] overflow-y-auto p-2">
            {tasks.length === 0 && (
              <p className="px-2 py-3 text-xs leading-relaxed text-slate-500">
                No tasks yet — start a scrape, a CV analysis or a research
                job and it will keep running here while you do other work.
              </p>
            )}
            {tasks.map((task) => (
              <div
                key={task.id}
                className="flex items-start gap-2.5 rounded-xl px-2 py-2 hover:bg-slate-50"
              >
                {statusIcon(task)}
                <div className="min-w-0 flex-1">
                  <p className="truncate text-xs font-semibold text-slate-800">
                    {task.label}
                  </p>
                  <p className="mt-0.5 text-[11px] leading-relaxed text-slate-500 break-words">
                    {task.status === 'running'
                      ? task.detail || 'Working…'
                      : task.status === 'done'
                        ? task.detail || 'Done.'
                        : task.error || 'Failed.'}
                  </p>
                  {task.status === 'running' && task.progress > 0 && (
                    <div className="ui-progress mt-1.5">
                      <div
                        className="ui-progress-fill bg-indigo-500"
                        style={{ width: `${Math.min(100, task.progress)}%` }}
                      />
                    </div>
                  )}
                </div>
                <button
                  type="button"
                  onClick={() => {
                    navigateTab(task.tab);
                    setOpen(false);
                  }}
                  className="shrink-0 text-[11px] font-bold text-indigo-600 hover:text-indigo-800"
                >
                  View
                </button>
              </div>
            ))}
          </div>
        </div>
      )}
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-label={runningCount > 0 ? `${runningCount} tasks running` : 'Tasks'}
        className="flex items-center gap-2 self-start rounded-full border border-slate-200 bg-white/95 backdrop-blur px-3.5 py-2 text-xs font-bold text-slate-700 shadow-lg shadow-slate-900/10 hover:bg-white"
      >
        {runningCount > 0 ? (
          <Loader2 className="h-4 w-4 animate-spin text-indigo-600" />
        ) : (
          <ListChecks className="h-4 w-4 text-slate-500" />
        )}
        {runningCount > 0
          ? `${runningCount} task${runningCount === 1 ? '' : 's'} running…`
          : 'Tasks'}
        {tasks.length > 0 && (
          <span className="rounded-full bg-slate-100 px-1.5 py-0.5 text-[10px] font-bold text-slate-500">
            {tasks.length}
          </span>
        )}
      </button>
    </div>
  );
}
