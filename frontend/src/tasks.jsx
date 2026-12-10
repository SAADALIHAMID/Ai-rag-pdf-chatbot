import React, {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import {
  analyzeCv,
  matchCvAgainstJob,
  startScraperBatch,
  fetchScraperBatch,
  startResearchJob,
  fetchJob,
  streamResearch,
} from './services/api';

/**
 * tasks.jsx — the app-level "main agent" task center.
 *
 * Problem (10 Dec 2026, Saad's screenshot + words): switching tabs
 * abandoned the previous task. ScraperPanel polled in its own
 * useEffect (cleared on unmount) and kept its batch list in local
 * state; CV analysis was a single fetch held in panel state; a
 * background research job only landed silently in History. There was
 * no notification when anything finished — unlike Muse in chat,
 * which reports back "ho gaya".
 *
 * Fix: task tracking lives HERE, in a provider that never unmounts
 * (App.jsx wraps the whole shell in it). Panels only START tasks and
 * READ their state; the provider polls running jobs, holds in-flight
 * promises, and fires exactly one toast per completion. When the user
 * returns to a tab, the panel re-attaches to the same task and shows
 * its current state — never a lost task, never a stuck spinner.
 *
 * Task shape:
 *   { id, kind: 'scraper' | 'cv' | 'research', label, detail,
 *     status: 'running' | 'done' | 'error', progress (0-100),
 *     tab: sidebar tab that owns the result,
 *     createdAt, completedAt, error,
 *     // kind-specific, filled as the job progresses:
 *     batchId, batch (scraper status snapshot),
 *     jobId, steps, report (research),
 *     fileName, report, match: {stage, report, error} (cv) }
 *
 * History entries need no extra work: the backend already records a
 * run for every scrape batch, research job and CV analysis, so each
 * completed task is reopenable from the History tab.
 */

const TasksContext = createContext(null);

export function useTasks() {
  const ctx = useContext(TasksContext);
  if (!ctx) throw new Error('useTasks must be used inside <TasksProvider>');
  return ctx;
}

let uidCounter = 0;
function nextId(prefix) {
  uidCounter += 1;
  return `${prefix}_${Date.now().toString(36)}_${uidCounter.toString(36)}`;
}

// Poll failures that are transient (a dropped request, a cold
// backend) must not kill a task — but a job that can never be polled
// again (404: backend restarted and forgot it) must end with a clear
// message instead of spinning forever.
const MAX_POLL_FAILURES = 5;
const POLL_INTERVAL_MS = 2000;
const TOAST_AUTO_DISMISS_MS = 9000;
const MAX_TASKS = 20;
const MAX_TOASTS = 4;

export function TasksProvider({ navigateTab, children }) {
  const [tasks, setTasks] = useState([]);
  const [toasts, setToasts] = useState([]);
  // Mirror of tasks for use inside the polling interval and stream
  // callbacks, so they never close over a stale list.
  const tasksRef = useRef(tasks);
  tasksRef.current = tasks;
  // Consecutive poll failures per task id (reset on any success).
  const pollFailuresRef = useRef({});

  const dismissToast = useCallback((toastId) => {
    setToasts((prev) => prev.filter((t) => t.id !== toastId));
  }, []);

  const pushToast = useCallback(
    (toast) => {
      const id = nextId('toast');
      setToasts((prev) => [...prev.slice(-(MAX_TOASTS - 1)), { ...toast, id }]);
      window.setTimeout(() => dismissToast(id), TOAST_AUTO_DISMISS_MS);
      return id;
    },
    [dismissToast]
  );

  const updateTask = useCallback((taskId, patch) => {
    setTasks((prev) =>
      prev.map((t) => (t.id === taskId ? { ...t, ...patch } : t))
    );
  }, []);

  // Finish a task and notify exactly once: the toast fires only on
  // the running -> done/error transition, so a second poll (or a
  // remounted panel) can never double-notify.
  const finishTask = useCallback(
    (taskId, patch) => {
      const prev = tasksRef.current.find((t) => t.id === taskId);
      if (!prev || prev.status !== 'running') return;
      const done = { ...prev, ...patch, status: patch.status, completedAt: Date.now() };
      setTasks((list) =>
        list.map((t) => (t.id === taskId ? done : t))
      );
      if (patch.status === 'done') {
        pushToast({
          kind: done.kind,
          title: done.doneTitle || 'Ho gaya',
          message: done.doneMessage || done.label,
          tab: done.tab,
          taskId,
        });
      } else {
        pushToast({
          kind: done.kind,
          title: done.errorTitle || 'Nahi hua',
          message: done.error || done.label,
          tab: done.tab,
          taskId,
        });
      }
    },
    [pushToast]
  );

  const registerTask = useCallback((task) => {
    const full = {
      ...task,
      id: nextId('task'),
      status: 'running',
      progress: 0,
      createdAt: Date.now(),
      completedAt: null,
      error: null,
    };
    setTasks((prev) => [full, ...prev].slice(0, MAX_TASKS));
    return full.id;
  }, []);

  // ---- Scraper batches -------------------------------------------
  const startScraper = useCallback(
    async (urls, workers) => {
      const started = await startScraperBatch(urls, workers);
      const label =
        urls.length === 1 ? urls[0] : `${urls.length} websites`;
      const taskId = registerTask({
        kind: 'scraper',
        label: `Scrape — ${label}`,
        detail: `Scraping ${urls.length} site${urls.length === 1 ? '' : 's'}…`,
        tab: 'scraper',
        batchId: started.batch_id,
        batch: {
          batch_id: started.batch_id,
          status: started.status,
          total: started.total,
          completed: 0,
          succeeded: 0,
          failed: 0,
          workers: started.workers,
          successRate: 0,
          elapsedSeconds: 0,
          avgSecondsPerUrl: 0,
          estimatedSecondsRemaining: 0,
          emailsFound: 0,
          phonesFound: 0,
          domainStats: [],
          results: [],
          error: null,
          queuePosition: started.position ?? null,
        },
        doneTitle: 'Scrape ho gaya',
        errorTitle: 'Scrape ruk gaya',
      });
      return { taskId, batchId: started.batch_id };
    },
    [registerTask]
  );

  // ---- Research ----------------------------------------------------
  const startResearch = useCallback(
    async (query, context, background) => {
      const taskId = registerTask({
        kind: 'research',
        label: `Research — ${query}`,
        detail: background
          ? 'Background me chal raha hai…'
          : 'Researching…',
        tab: 'research',
        jobId: null,
        steps: [],
        report: null,
        doneTitle: 'Research ho gaya',
        doneMessage: query,
        errorTitle: 'Research nahi hua',
      });
      const finishDone = (report) =>
        finishTask(taskId, {
          status: 'done',
          report: report || null,
          detail: 'Report tayyar hai — History me bhi mil jayega.',
          progress: 100,
        });
      const finishError = (message) =>
        finishTask(taskId, { status: 'error', error: message });

      if (background) {
        try {
          const { job_id } = await startResearchJob(query, context || null);
          updateTask(taskId, { jobId: job_id });
        } catch (err) {
          finishError(err.message || 'Research failed to start.');
        }
        return taskId;
      }

      // Foreground: the SSE stream keeps running even if the panel
      // unmounts mid-stream — these callbacks close over the provider
      // (which never unmounts), so the task still completes and the
      // toast still fires. No setState on an unmounted panel anywhere.
      await streamResearch(query, context || null, {
        onStep: (step) => {
          if (!step) return;
          const prev = tasksRef.current.find((t) => t.id === taskId);
          if (!prev || prev.status !== 'running') return;
          updateTask(taskId, {
            steps: [...(prev.steps || []).slice(-29), step],
            detail: step,
          });
        },
        onReport: (report) => {
          updateTask(taskId, { report });
        },
        onDone: () => finishDone(tasksRef.current.find((t) => t.id === taskId)?.report),
        onError: (err) => finishError(err.message || 'Research failed.'),
      });
      return taskId;
    },
    [registerTask, updateTask, finishTask]
  );

  // ---- CV analysis -------------------------------------------------
  const startCvAnalysis = useCallback(
    async (file) => {
      // One analysis at a time: a second click while one runs returns
      // the running task instead of starting a duplicate.
      const running = tasksRef.current.find(
        (t) => t.kind === 'cv' && t.status === 'running'
      );
      if (running) return running.id;
      const taskId = registerTask({
        kind: 'cv',
        label: `CV analysis — ${file.name}`,
        detail: 'CV analyze ho raha hai…',
        tab: 'cv',
        fileName: file.name,
        report: null,
        match: { stage: 'idle', report: null, error: null },
        doneTitle: 'CV analysis ho gaya',
        errorTitle: 'CV analysis nahi hua',
      });
      try {
        const report = await analyzeCv(file);
        const score = report?.overall_score;
        finishTask(taskId, {
          status: 'done',
          report,
          detail: `Score ${score ?? '—'}/100 — neeche report aur rebuilt CV dekho.`,
          doneMessage:
            score != null
              ? `Score ${score}/100 — ${file.name}`
              : file.name,
          progress: 100,
        });
      } catch (err) {
        finishTask(taskId, {
          status: 'error',
          error: err.message || 'CV analysis failed.',
        });
      }
      return taskId;
    },
    [registerTask, finishTask]
  );

  const startCvMatch = useCallback(
    async (docId, jobDescription) => {
      const task = tasksRef.current.find(
        (t) => t.kind === 'cv' && t.report?.doc_id === docId
      );
      if (!task) return;
      updateTask(task.id, {
        match: { stage: 'matching', report: null, error: null },
      });
      try {
        const result = await matchCvAgainstJob(docId, jobDescription);
        updateTask(task.id, {
          match: { stage: 'done', report: result, error: null },
        });
        pushToast({
          kind: 'cv',
          title: 'Job match ho gaya',
          message: `Match score ${result?.match_score ?? '—'} — ${task.fileName || ''}`.trim(),
          tab: 'cv',
          taskId: task.id,
        });
      } catch (err) {
        updateTask(task.id, {
          match: {
            stage: 'error',
            report: null,
            error: err.message || 'Job matching failed.',
          },
        });
      }
    },
    [updateTask, pushToast]
  );

  const clearCvTask = useCallback(() => {
    setTasks((prev) => prev.filter((t) => t.kind !== 'cv'));
  }, []);

  // ---- App-level polling ------------------------------------------
  // One interval for every live job (scraper batches + background
  // research). It lives in the provider, NOT in a panel, so tab
  // switches can never stop it. It only exists while at least one
  // pollable task is running.
  const pollKey = useMemo(
    () =>
      tasks
        .filter(
          (t) =>
            t.status === 'running' &&
            (t.kind === 'scraper' ||
              (t.kind === 'research' && t.jobId))
        )
        .map((t) => t.id)
        .sort()
        .join(','),
    [tasks]
  );

  useEffect(() => {
    if (!pollKey) return undefined;
    const id = window.setInterval(async () => {
      const live = tasksRef.current.filter(
        (t) =>
          t.status === 'running' &&
          (t.kind === 'scraper' || (t.kind === 'research' && t.jobId))
      );
      for (const task of live) {
        try {
          if (task.kind === 'scraper') {
            const next = await fetchScraperBatch(task.batchId);
            pollFailuresRef.current[task.id] = 0;
            updateTask(task.id, {
              batch: next,
              progress:
                next.total > 0
                  ? Math.round((100 * (next.completed || 0)) / next.total)
                  : 0,
              detail:
                next.status === 'done'
                  ? `${next.succeeded || 0}/${next.total || 0} sites scraped.`
                  : next.status === 'error'
                    ? next.error || 'Scraping failed.'
                    : next.status === 'queued'
                      ? `Queued${next.queuePosition ? ` — #${next.queuePosition} in line` : ''}`
                      : `Scraping ${next.completed || 0} / ${next.total || 0} sites…`,
            });
            if (next.status === 'done') {
              finishTask(task.id, {
                status: 'done',
                doneMessage: `${next.succeeded || 0}/${next.total || 0} sites scraped — results Scraper tab me hain.`,
                progress: 100,
              });
            } else if (next.status === 'error') {
              finishTask(task.id, {
                status: 'error',
                error: next.error || 'Scraping failed.',
              });
            }
          } else {
            const job = await fetchJob(task.jobId);
            pollFailuresRef.current[task.id] = 0;
            updateTask(task.id, {
              steps: job.steps || task.steps || [],
              detail: job.stage || task.detail,
              progress: job.progress || 0,
              report: job.result || task.report || null,
            });
            if (job.status === 'done') {
              finishTask(task.id, {
                status: 'done',
                report: job.result || task.report || null,
                progress: 100,
              });
            } else if (job.status === 'error') {
              finishTask(task.id, {
                status: 'error',
                error: job.error || 'Research failed.',
              });
            }
          }
        } catch (err) {
          // 404 = the backend forgot this job (restart wiped it):
          // end it with a plain message, don't spin forever.
          const gone =
            err && /404|not found/i.test(String(err.message || ''));
          const failures = (pollFailuresRef.current[task.id] || 0) + 1;
          pollFailuresRef.current[task.id] = failures;
          if (gone || failures >= MAX_POLL_FAILURES) {
            finishTask(task.id, {
              status: 'error',
              error: gone
                ? 'Backend ne ye job bhool gaya (restart?) — dobara start karo.'
                : 'Backend se connection nahi mil raha — dobara start karo.',
            });
          }
          // Otherwise transient: keep polling.
        }
      }
    }, POLL_INTERVAL_MS);
    return () => window.clearInterval(id);
  }, [pollKey, updateTask, finishTask]);

  const value = useMemo(
    () => ({
      tasks,
      toasts,
      dismissToast,
      navigateTab,
      startScraper,
      startResearch,
      startCvAnalysis,
      startCvMatch,
      clearCvTask,
      // Convenience selectors for the panels (re-attach on remount).
      scraperBatches: tasks
        .filter((t) => t.kind === 'scraper' && t.batch)
        .map((t) => t.batch),
      latestResearchTask:
        tasks.filter((t) => t.kind === 'research')[0] || null,
      cvTask: tasks.filter((t) => t.kind === 'cv')[0] || null,
      runningCount: tasks.filter((t) => t.status === 'running').length,
    }),
    [
      tasks,
      toasts,
      dismissToast,
      navigateTab,
      startScraper,
      startResearch,
      startCvAnalysis,
      startCvMatch,
      clearCvTask,
    ]
  );

  return (
    <TasksContext.Provider value={value}>{children}</TasksContext.Provider>
  );
}
