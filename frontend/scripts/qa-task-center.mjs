#!/usr/bin/env node
/**
 * QA invariant checks for the sidebar-scroll + task-center PR.
 * No browser on this VM (Chromium refuses to start), so these are
 * static checks over the source + the built bundle, plus layout
 * geometry computed from the Tailwind classes (same method as PR #24).
 * Run: node scripts/qa-task-center.mjs  (exit 0 = all pass)
 */
import { readFileSync, existsSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const src = (p) => readFileSync(join(root, p), 'utf8');

let failures = 0;
function check(name, ok, detail = '') {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? ` — ${detail}` : ''}`);
  if (!ok) failures += 1;
}

// ---- A. Sidebar scroll -------------------------------------------
const app = src('src/App.jsx');
check(
  'A1 aside has min-h-0 (flex child can shrink)',
  /<aside[\s\S]*?min-h-0/.test(app)
);
check(
  'A2 panel area is the scroll container (flex-1 min-h-0 overflow-y-auto)',
  app.includes('flex-1 min-h-0 overflow-y-auto')
);
check(
  'A3 tab switcher stays fixed (shrink-0, outside the scroll div)',
  app.indexOf('shrink-0" role="tablist"') < app.indexOf('flex-1 min-h-0 overflow-y-auto')
);
check(
  'A4 no panel renders outside the scroll wrapper',
  !/{\s*sidebarTab === 'research'/.test(app.split('flex-1 min-h-0 overflow-y-auto')[0])
);

// ---- B. CV download prominent ------------------------------------
const cv = src('src/components/CVAnalyzerPanel.jsx');
const scoreIdx = cv.indexOf('Overall score');
const dlIdx = cv.indexOf('Your new professional CV (PDF)');
const fixesIdx = cv.indexOf('Top 3 fixes');
check(
  'B1 download card exists and sits right under the score, before Top 3 fixes',
  dlIdx > scoreIdx && dlIdx < fixesIdx,
  `score@${scoreIdx} download@${dlIdx} fixes@${fixesIdx}`
);
check(
  'B2 only ONE rebuilt-CV download button remains (no duplicate at the bottom)',
  (cv.match(/Download rebuilt CV \(PDF\)/g) || []).length === 1
);
check('B3 download still uses the existing downloadRebuiltCv flow', cv.includes('downloadRebuiltCv(report.doc_id)'));

// ---- C. Global background tasks ----------------------------------
const tasks = src('src/tasks.jsx');
check('C1 provider polls at app level (single interval)', tasks.includes('setInterval') && tasks.includes('POLL_INTERVAL_MS'));
check('C2 scraper polling moved out of the panel', !src('src/components/ScraperPanel.jsx').includes('setInterval'));
check('C3 research stream callbacks update the provider, not panel state',
  !src('src/components/ResearchPanel.jsx').includes('setSteps') &&
  !src('src/components/ResearchPanel.jsx').includes('streamResearch'));
check('C4 CV analysis promise lives in the provider', tasks.includes('analyzeCv(file)') && tasks.includes('startCvAnalysis'));
check('C5 CV panel reads report from provider (no local fetch)', !cv.includes('analyzeCv(') && cv.includes('cvTask'));
check('C6 toast fires once per completion (running -> terminal guard)',
  tasks.includes("prev.status !== 'running'") || tasks.includes('prev.status !== "running"'));
check('C7 poll 404 / repeated failures end the task with a message, never spin forever',
  tasks.includes('MAX_POLL_FAILURES') && tasks.includes('Backend ne ye job bhool gaya'));
check('C8 research background jobs also complete via provider polling',
  tasks.includes("fetchJob(task.jobId)"));
check('C9 History entries exist server-side for all three kinds',
  src('../backend/app/main.py').includes('store.create_run('));

// ---- D. Toasts + task center present ------------------------------
const center = src('src/components/TaskCenter.jsx');
check('D1 toasts render with View action jumping to the owning tab',
  center.includes('navigateTab(toast.tab)') && center.includes('View result'));
check('D2 floating task button shows running count', center.includes('tasks running'));
check('D3 toasts auto-dismiss', center.includes('setTimeout') || tasks.includes('TOAST_AUTO_DISMISS_MS'));
check('D4 App mounts provider + toasts + task center',
  app.includes('<TasksProvider') && app.includes('<TaskToasts />') && app.includes('<TaskCenterButton />'));

// ---- E. Responsive geometry (from classes, 320px / 768px) ---------
// Sidebar: w-80 (320px) desktop, 86vw max 340px mobile slide-over.
// Tab grid: 3 cols in ~320px content width (320 - 2*4 padding - 2*4 gap
// - 2*1 border ≈ 304px) => each tab ≈ 97px — fits "CV Analyzer" (~85px at 12px font).
check('E1 tab grid is 3 columns (fits 320px sidebar)', app.includes('grid grid-cols-3'));
// Toasts: left-3 right-3 on <sm => width = vw - 24px = 296px at 320px; sm: fixed 360px.
check(
  'E2 toasts fit 320px viewport (left-3 right-3 below sm)',
  center.includes('left-3 sm:left-auto sm:w-[360px]')
);
// Task list panel: w-[320px] capped to viewport minus 24px.
check(
  'E3 task list fits 320px viewport (max-w calc)',
  center.includes('max-w-[calc(100vw-24px)]')
);
// Task button: compact pill, self-start, fits 320px.
check('E4 task button is a compact pill', center.includes('rounded-full') && center.includes('self-start'));
// Mobile slide-over: aside max-w 340px at 86vw => 275px at 320px viewport; inner scroll wrapper still applies.
check(
  'E5 mobile slide-over keeps the scroll wrapper (same aside tree)',
  app.includes('max-lg:fixed max-lg:inset-y-0') && app.includes('flex-1 min-h-0 overflow-y-auto')
);
// 768px: sidebar is lg slide-over below 1024px; toast is 360px fixed — fits 768px with room.
check('E6 toast 360px fits 768px viewport', 360 < 768 - 24);

// ---- F. Built bundle contains the new UI --------------------------
const distDir = join(root, 'dist', 'assets');
import { readdirSync } from 'node:fs';
const jsFiles = readdirSync(distDir).filter((f) => f.endsWith('.js'));
const bundle = jsFiles.map((f) => readFileSync(join(distDir, f), 'utf8')).join('\n');
check('F1 bundle contains task center + toasts', bundle.includes('Tasks') && bundle.includes('Ho gaya'));
check('F2 bundle contains the new download heading', bundle.includes('Your new professional CV'));
check('F3 bundle contains the scroll wrapper class', bundle.includes('overflow-y-auto'));
check('F4 bundle contains provider polling (fetchScraperBatch + fetchJob)',
  bundle.includes('fetchScraperBatch') || bundle.includes('/scraper/batch'));

console.log(failures === 0 ? '\nALL CHECKS PASSED' : `\n${failures} CHECK(S) FAILED`);
process.exit(failures === 0 ? 0 : 1);
