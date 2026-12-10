import React, { useState, useEffect, useRef } from 'react';
import {
  Globe,
  Play,
  Loader2,
  Download,
  FileJson,
  Table2,
  BarChart3,
  CheckCircle2,
  XCircle,
  AlertCircle,
  Mail,
  Phone,
  MapPin,
  Clock,
  Users,
  Link2,
  MessageSquare,
  FileSpreadsheet,
  ChevronDown,
  ChevronUp,
} from 'lucide-react';
import {
  startScraperBatch,
  fetchScraperBatch,
  downloadScraperBatch,
  fetchScraperSystemInfo,
} from '../services/api';

// Scraper Agents (batch website scraping, PR #20): replicates
// Saad's own scraper tool's UI inside DocuMind — the same four
// portions (Scrape URLs / View Results / Raw JSON / Statistics),
// the same fields per site, restyled to DocuMind's gradient UI
// (PR #15) instead of the tool's plain HTML. The tool's own
// /advanced-settings and /domain-report endpoints have no UI
// portion in the tool, so there is nothing of them to replicate
// here (the per-domain numbers do appear in Statistics, from the
// batch status — the same data /domain-report serves).

const SOCIAL_LABELS = {
  facebook: 'Facebook',
  twitter: 'Twitter',
  linkedin: 'LinkedIn',
  instagram: 'Instagram',
  youtube: 'YouTube',
  pinterest: 'Pinterest',
  whatsapp: 'WhatsApp',
  telegram: 'Telegram',
  tiktok: 'TikTok',
  snapchat: 'Snapchat',
  reddit: 'Reddit',
  medium: 'Medium',
  github: 'GitHub',
  tumblr: 'Tumblr',
  vimeo: 'Vimeo',
};

function formatDuration(seconds) {
  const s = Math.max(0, Math.round(seconds || 0));
  if (s < 60) return `${s}s`;
  const minutes = Math.floor(s / 60);
  const rest = s % 60;
  if (minutes < 60) return `${minutes}m ${rest}s`;
  const hours = Math.floor(minutes / 60);
  return `${hours}h ${minutes % 60}m ${rest}s`;
}

function formatMs(ms) {
  if (ms == null) return '';
  return `${ms}ms`;
}

export default function ScraperPanel({ onSelectDoc }) {
  const [urlsText, setUrlsText] = useState('');
  const [workerCount, setWorkerCount] = useState(2);
  const [maxWorkers, setMaxWorkers] = useState(16);
  const [cpuInfo, setCpuInfo] = useState('');
  const [subTab, setSubTab] = useState('scrape');
  const [batch, setBatch] = useState(null);
  const [error, setError] = useState(null);
  const [isStarting, setIsStarting] = useState(false);
  const [exporting, setExporting] = useState(null);
  const [expanded, setExpanded] = useState({});
  const subTabRef = useRef(subTab);
  subTabRef.current = subTab;

  // The tool sizes the worker input from /system-info (CPUs) —
  // same here, via the backend proxy.
  useEffect(() => {
    let cancelled = false;
    fetchScraperSystemInfo().then((info) => {
      if (cancelled || !info) return;
      const cpus = Number(info.cpuCount) || 0;
      if (cpus > 0) {
        setCpuInfo(`(Scraper service has ${cpus} CPUs)`);
        setMaxWorkers(Math.min(cpus * 2, 16));
        // Default 2 workers: the scraper service is on the free
        // tier (512 MB) — 3+ concurrent Chromes thrashed live.
        setWorkerCount(Math.min(cpus, 2));
      }
    });
    return () => {
      cancelled = true;
    };
  }, []);

  const isRunning = batch && (batch.status === 'running' || batch.status === 'queued');

  // Poll the batch every 2s while it runs — the tool's own UI
  // polls /status on the same interval.
  useEffect(() => {
    if (!isRunning) return undefined;
    const id = setInterval(async () => {
      try {
        const next = await fetchScraperBatch(batch.batch_id);
        setBatch(next);
        if (next.status === 'done' && subTabRef.current === 'scrape') {
          setSubTab('results');
        }
      } catch (e) {
        // A single failed poll is transient — keep polling.
        console.warn('Batch poll failed:', e);
      }
    }, 2000);
    return () => clearInterval(id);
  }, [batch?.batch_id, batch?.status]);

  const handleStart = async () => {
    const urls = urlsText
      .split('\n')
      .map((u) => u.trim())
      .filter(Boolean);
    if (urls.length === 0) {
      setError('Please enter at least one URL.');
      return;
    }
    const workers = parseInt(workerCount, 10);
    if (Number.isNaN(workers) || workers < 1) {
      setError('Please enter a valid number of workers.');
      return;
    }
    setError(null);
    setIsStarting(true);
    try {
      const started = await startScraperBatch(urls, workers);
      setBatch({
        batch_id: started.batch_id,
        status: 'queued',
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
      });
    } catch (err) {
      setError(err.message || 'Failed to start the batch scrape.');
    } finally {
      setIsStarting(false);
    }
  };

  const handleExport = async (format) => {
    if (!batch) return;
    setExporting(format);
    try {
      const { blob, filename } = await downloadScraperBatch(batch.batch_id, format);
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    } catch (err) {
      setError(err.message || 'Export failed.');
    } finally {
      setExporting(null);
    }
  };

  const toggleExpanded = (key) => {
    setExpanded((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  const results = batch?.results || [];
  const progressPct =
    batch && batch.total > 0
      ? Math.round((100 * (batch.completed || 0)) / batch.total)
      : 0;

  const exportButtons = (disabled) => (
    <div className="flex items-center gap-2 flex-wrap">
      <span className="text-[11px] font-bold text-slate-600">Export Results:</span>
      {[
        { format: 'json', label: 'JSON', Icon: FileJson },
        { format: 'csv', label: 'CSV', Icon: Table2 },
        { format: 'excel', label: 'Excel', Icon: FileSpreadsheet },
      ].map(({ format, label, Icon }) => (
        <button
          key={format}
          type="button"
          onClick={() => handleExport(format)}
          disabled={disabled || exporting === format}
          className="px-2.5 py-1.5 rounded-lg bg-gradient-to-r from-emerald-500 to-teal-500 text-white text-[11px] font-bold shadow-sm shadow-emerald-200 hover:from-emerald-600 hover:to-teal-600 transition-all disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-emerald-500 flex items-center gap-1"
        >
          {exporting === format ? (
            <Loader2 className="w-3 h-3 animate-spin" />
          ) : (
            <Icon className="w-3 h-3" />
          )}
          Export as {label}
        </button>
      ))}
    </div>
  );

  const statCards = batch
    ? [
        { label: 'Total URLs', value: batch.total },
        { label: 'Completed', value: batch.completed },
        { label: 'Success Rate', value: `${batch.successRate || 0}%` },
        { label: 'Workers', value: batch.workers },
        { label: 'Elapsed Time', value: formatDuration(batch.elapsedSeconds) },
        { label: 'Avg. Time Per URL', value: `${batch.avgSecondsPerUrl || 0}s` },
        { label: 'Est. Time Remaining', value: formatDuration(batch.estimatedSecondsRemaining) },
        { label: 'Emails Found', value: batch.emailsFound },
        { label: 'Phone Numbers Found', value: batch.phonesFound },
      ]
    : [];

  return (
    <div className="h-full flex flex-col gap-3.5 overflow-y-auto pr-0.5">
      {/* Header card — Scraper Agents */}
      <div className="bg-gradient-to-b from-rose-50/80 to-white rounded-2xl border border-rose-200/70 shadow-md shadow-rose-100/60 p-4 shrink-0">
        <div className="flex items-center justify-between mb-2">
          <div className="flex items-center space-x-2">
            <div className="w-7 h-7 rounded-lg bg-gradient-to-br from-rose-500 to-red-500 text-white flex items-center justify-center shadow-md shadow-rose-200">
              <Globe className="w-4 h-4" />
            </div>
            <h2 className="text-xs font-bold uppercase tracking-wider text-slate-800">
              Scraper Agents
            </h2>
          </div>
          <span className="text-[10px] font-mono font-bold px-2 py-0.5 rounded-full bg-rose-100 text-rose-700 border border-rose-200">
            Batch Scraper
          </span>
        </div>
        <p className="text-[11px] text-slate-500 leading-relaxed">
          Paste many website URLs — the scraper reads every site at
          once (name, description, emails, phones, people, social
          links) and each site becomes a document you can ask
          questions about.
        </p>

        {/* Sub-tabs — the tool's four portions, restyled */}
        <div
          className="flex rounded-xl bg-rose-50/80 border border-rose-200/60 p-1 mt-3"
          role="tablist"
          aria-label="Scraper sections"
        >
          {[
            { id: 'scrape', label: 'Scrape URLs' },
            { id: 'results', label: 'View Results' },
            { id: 'json', label: 'Raw JSON' },
            { id: 'stats', label: 'Statistics' },
          ].map((tab) => (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={subTab === tab.id}
              onClick={() => setSubTab(tab.id)}
              className={`min-w-0 flex-1 px-1 py-1.5 rounded-lg text-[11px] font-semibold whitespace-nowrap truncate transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-rose-500 ${
                subTab === tab.id
                  ? 'bg-gradient-to-r from-rose-500 to-red-500 text-white shadow-md shadow-rose-200'
                  : 'text-slate-500 hover:text-slate-800 hover:bg-white/70'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>
      </div>

      {/* Scrape URLs — the tool's input portion */}
      {subTab === 'scrape' && (
        <div className="bg-white rounded-2xl border border-slate-200/90 shadow-md shadow-rose-100/50 p-4 shrink-0">
          <label htmlFor="scraper-urls" className="block text-xs font-bold text-slate-800 mb-1.5">
            Enter URLs to scrape (one per line):
          </label>
          <textarea
            id="scraper-urls"
            value={urlsText}
            onChange={(e) => setUrlsText(e.target.value)}
            placeholder={'https://example.com\nhttps://another-site.com'}
            disabled={isRunning || isStarting}
            rows={6}
            className="w-full p-2.5 rounded-xl border border-slate-200 bg-white text-xs text-slate-800 placeholder:text-slate-400 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-rose-500 focus-visible:border-rose-500 disabled:opacity-60 resize-y"
          />

          <label htmlFor="scraper-workers" className="block text-xs font-bold text-slate-800 mt-3 mb-1.5">
            Number of concurrent workers:
          </label>
          <div className="flex items-center gap-2">
            <input
              id="scraper-workers"
              type="number"
              min={1}
              max={maxWorkers}
              value={workerCount}
              onChange={(e) => setWorkerCount(e.target.value)}
              disabled={isRunning || isStarting}
              className="w-20 px-2.5 py-2 rounded-xl border border-slate-200 bg-white text-xs text-slate-800 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-rose-500 focus-visible:border-rose-500 disabled:opacity-60"
            />
            {cpuInfo && <span className="text-[11px] text-slate-500">{cpuInfo}</span>}
          </div>

          <button
            type="button"
            onClick={handleStart}
            disabled={isRunning || isStarting}
            className="mt-3 w-full px-3.5 py-2.5 rounded-xl bg-gradient-to-r from-rose-500 to-red-500 text-white text-xs font-bold shadow-md shadow-rose-200 hover:from-rose-600 hover:to-red-600 transition-all disabled:opacity-60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-rose-500 flex items-center justify-center gap-1.5"
          >
            {isRunning || isStarting ? (
              <Loader2 className="w-4 h-4 animate-spin" />
            ) : (
              <Play className="w-4 h-4" />
            )}
            {isRunning ? 'Scraping…' : 'Start Scraping'}
          </button>

          {batch && (
            <div className="mt-3 p-3 rounded-xl bg-rose-50/70 border border-rose-200">
              <div className="flex items-center justify-between text-[11px] mb-1.5 font-medium">
                <span className="text-slate-700 truncate pr-2">
                  {batch.status === 'done'
                    ? 'Scraping finished.'
                    : batch.status === 'error'
                      ? 'Scraping failed.'
                      : `Scraping ${batch.completed || 0} / ${batch.total || 0} sites…`}
                </span>
                <span className="font-mono text-rose-600 font-bold shrink-0">
                  {progressPct}%
                </span>
              </div>
              <div className="w-full bg-slate-200 rounded-full h-1.5 overflow-hidden">
                <div
                  className="bg-gradient-to-r from-rose-500 via-red-500 to-orange-500 h-1.5 rounded-full transition-all duration-300"
                  style={{ width: `${Math.max(progressPct, batch.total ? 2 : 0)}%` }}
                />
              </div>
              <p className="text-[11px] text-slate-500 mt-1.5">
                {batch.completed || 0} / {batch.total || 0} URLs completed
                {batch.estimatedSecondsRemaining > 0 &&
                  ` · about ${formatDuration(batch.estimatedSecondsRemaining)} left`}
              </p>
            </div>
          )}

          {batch?.status === 'error' && batch?.error && (
            <div className="mt-3 p-2.5 rounded-xl bg-rose-50 border border-rose-200 text-rose-700 text-xs flex items-center space-x-2">
              <AlertCircle className="w-4 h-4 shrink-0" />
              <span className="font-medium">{batch.error}</span>
            </div>
          )}

          {error && (
            <div className="mt-3 p-2.5 rounded-xl bg-rose-50 border border-rose-200 text-rose-700 text-xs flex items-center space-x-2">
              <AlertCircle className="w-4 h-4 shrink-0" />
              <span className="font-medium">{error}</span>
            </div>
          )}
        </div>
      )}

      {/* View Results — one card per site, every field */}
      {subTab === 'results' && (
        <div className="flex flex-col gap-3">
          <div className="bg-white rounded-2xl border border-slate-200/90 shadow-md shadow-rose-100/50 p-4 shrink-0">
            {exportButtons(!batch || batch.status === 'running' || batch.status === 'queued' || results.length === 0)}
          </div>
          {results.length === 0 && (
            <div className="bg-white rounded-2xl border border-slate-200/90 p-4 text-xs text-slate-500">
              No results available yet. Start scraping first.
            </div>
          )}
          {results.map((result) => (
            <SiteResultCard
              key={result.url}
              result={result}
              expanded={!!expanded[result.url]}
              onToggleExpand={() => toggleExpanded(result.url)}
              onSelectDoc={onSelectDoc}
            />
          ))}
        </div>
      )}

      {/* Raw JSON */}
      {subTab === 'json' && (
        <div className="flex flex-col gap-3">
          <div className="bg-white rounded-2xl border border-slate-200/90 shadow-md shadow-rose-100/50 p-4 shrink-0">
            {exportButtons(!batch || results.length === 0)}
          </div>
          <pre className="bg-slate-900 text-emerald-200 text-[11px] leading-relaxed rounded-2xl border border-slate-800 p-4 overflow-auto whitespace-pre-wrap break-words">
            {results.length > 0
              ? JSON.stringify(results, null, 2)
              : '[]'}
          </pre>
        </div>
      )}

      {/* Statistics — the tool's nine stat cards + per-domain rows */}
      {subTab === 'stats' && (
        <div className="flex flex-col gap-3">
          {!batch && (
            <div className="bg-white rounded-2xl border border-slate-200/90 p-4 text-xs text-slate-500">
              No batch yet — statistics appear once a scrape runs.
            </div>
          )}
          {batch && (
            <>
              <div className="grid grid-cols-3 gap-2">
                {statCards.map((card) => (
                  <div
                    key={card.label}
                    className="bg-white rounded-xl border border-slate-200/90 shadow-sm p-2.5 text-center"
                  >
                    <div className="text-[10px] font-semibold uppercase tracking-wide text-slate-500">
                      {card.label}
                    </div>
                    <div className="text-sm font-bold text-slate-800 mt-0.5">{card.value}</div>
                  </div>
                ))}
              </div>
              {batch.domainStats && batch.domainStats.length > 0 && (
                <div className="bg-white rounded-2xl border border-slate-200/90 shadow-md shadow-rose-100/50 p-4">
                  <h3 className="text-xs font-bold text-slate-800 mb-2">Per-domain</h3>
                  <div className="space-y-1.5">
                    {batch.domainStats.map((d) => (
                      <div
                        key={d.domain}
                        className="flex items-center justify-between text-[11px] text-slate-600"
                      >
                        <span className="font-mono truncate pr-2">{d.domain}</span>
                        <span className="shrink-0 font-medium">
                          {d.success}/{d.count} · {d.successRate}% ·{' '}
                          {d.avgTime ? `${d.avgTime}ms avg` : '—'}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </>
          )}
        </div>
      )}
    </div>
  );
}

function SocialChips({ social }) {
  if (!social) return null;
  const links = [];
  if (Array.isArray(social.allSocial) && social.allSocial.length > 0) {
    social.allSocial.forEach((entry) => {
      if (entry && entry.platform && entry.url) {
        links.push({ platform: entry.platform, url: entry.url });
      }
    });
  } else {
    Object.entries(SOCIAL_LABELS).forEach(([platform]) => {
      const urls = social[platform] || [];
      urls.forEach((url) => links.push({ platform, url }));
    });
  }
  if (links.length === 0) return null;
  return (
    <div className="flex flex-wrap gap-1.5">
      {links.map((link, i) => (
        <a
          key={`${link.platform}-${i}`}
          href={link.url}
          target="_blank"
          rel="noopener noreferrer"
          className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-rose-50 border border-rose-200 text-rose-700 text-[10px] font-semibold hover:bg-rose-100"
        >
          <Link2 className="w-3 h-3" />
          {SOCIAL_LABELS[link.platform] || link.platform}
        </a>
      ))}
    </div>
  );
}

function SiteResultCard({ result, expanded, onToggleExpand, onSelectDoc }) {
  const details = result.details;
  const ok = result.success;
  return (
    <div className="bg-white rounded-2xl border border-slate-200/90 shadow-md shadow-rose-100/50 p-4">
      <div className="flex items-start justify-between gap-2">
        <p className="font-mono text-[11px] text-slate-700 break-all leading-relaxed">
          {result.url}
        </p>
        {ok ? (
          <CheckCircle2 className="w-4 h-4 text-emerald-500 shrink-0 mt-0.5" />
        ) : (
          <XCircle className="w-4 h-4 text-rose-500 shrink-0 mt-0.5" />
        )}
      </div>

      {!ok && result.error && (
        <div className="mt-2 p-2.5 rounded-xl bg-rose-50 border border-rose-200 text-rose-700 text-xs">
          Error: {result.error}
        </div>
      )}

      {ok && details && (
        <div className="mt-2 space-y-2 text-xs">
          <div className="flex items-start gap-2">
            {details.logoUrl && (
              <img
                src={details.logoUrl}
                alt=""
                className="w-8 h-8 rounded-lg object-contain bg-slate-50 border border-slate-200 shrink-0"
                onError={(e) => {
                  e.currentTarget.style.display = 'none';
                }}
              />
            )}
            <div className="min-w-0">
              <p className="font-bold text-slate-800 leading-snug">
                {details.name || details.url}
              </p>
              {details.description && (
                <p className="text-slate-600 leading-relaxed mt-0.5">{details.description}</p>
              )}
            </div>
          </div>

          {(details.primaryEmail || details.primaryPhone) && (
            <div className="rounded-xl bg-slate-50 border border-slate-200 p-2.5 space-y-1">
              <p className="font-bold text-slate-700 text-[11px] uppercase tracking-wide">
                Contact Information
              </p>
              {details.primaryEmail && (
                <p className="text-slate-700 flex items-center gap-1.5">
                  <Mail className="w-3.5 h-3.5 text-slate-400 shrink-0" />
                  <a href={`mailto:${details.primaryEmail}`} className="font-mono break-all text-rose-600 hover:underline">
                    {details.primaryEmail}
                  </a>
                </p>
              )}
              {details.primaryPhone && (
                <p className="text-slate-700 flex items-center gap-1.5">
                  <Phone className="w-3.5 h-3.5 text-slate-400 shrink-0" />
                  <a href={`tel:${details.primaryPhone}`} className="font-mono break-all text-rose-600 hover:underline">
                    {details.primaryPhone}
                  </a>
                </p>
              )}
            </div>
          )}

          {details.emails?.length > 0 && (
            <p className="text-slate-700">
              <span className="font-semibold">All emails: </span>
              <span className="font-mono break-all">{details.emails.join('; ')}</span>
            </p>
          )}
          {details.phones?.length > 0 && (
            <p className="text-slate-700">
              <span className="font-semibold">All phones: </span>
              <span className="font-mono break-all">{details.phones.join('; ')}</span>
            </p>
          )}
          {details.personalNumber && (
            <p className="text-slate-700">
              <span className="font-semibold">Personal number: </span>
              <span className="font-mono break-all">{details.personalNumber}</span>
            </p>
          )}
          {details.address && (
            <p className="text-slate-700 flex items-start gap-1.5">
              <MapPin className="w-3.5 h-3.5 text-slate-400 shrink-0 mt-0.5" />
              <span className="whitespace-pre-line">{details.address}</span>
            </p>
          )}
          {details.businessHours && (
            <p className="text-slate-700 flex items-start gap-1.5">
              <Clock className="w-3.5 h-3.5 text-slate-400 shrink-0 mt-0.5" />
              <span className="whitespace-pre-line">{details.businessHours}</span>
            </p>
          )}

          {details.websiteInfo && (
            <div>
              <p className="font-semibold text-slate-700 mb-0.5">About</p>
              <p className={`text-slate-600 leading-relaxed whitespace-pre-line ${expanded ? '' : 'line-clamp-4'}`}>
                {details.websiteInfo}
              </p>
              {details.websiteInfo.length > 300 && (
                <button
                  type="button"
                  onClick={onToggleExpand}
                  className="mt-1 text-[11px] font-bold text-rose-600 hover:text-rose-700 flex items-center gap-0.5"
                >
                  {expanded ? (
                    <>
                      Show less <ChevronUp className="w-3 h-3" />
                    </>
                  ) : (
                    <>
                      Show more <ChevronDown className="w-3 h-3" />
                    </>
                  )}
                </button>
              )}
            </div>
          )}

          {details.personNames?.length > 0 && (
            <div>
              <p className="font-semibold text-slate-700 mb-1 flex items-center gap-1.5">
                <Users className="w-3.5 h-3.5 text-slate-400" /> People
              </p>
              <div className="space-y-1">
                {details.personNames.map((person, i) => (
                  <div key={i} className="flex items-center gap-2">
                    {person.imageUrl && (
                      <img
                        src={person.imageUrl}
                        alt=""
                        className="w-6 h-6 rounded-full object-cover bg-slate-50 border border-slate-200 shrink-0"
                        onError={(e) => {
                          e.currentTarget.style.display = 'none';
                        }}
                      />
                    )}
                    <span className="text-slate-700">
                      <span className="font-semibold">{person.fullName}</span>
                      {person.title && <span className="text-slate-500"> — {person.title}</span>}
                      {person.source && (
                        <span className="text-slate-400"> ({person.source})</span>
                      )}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}

          <SocialChips social={details.socialMedia} />

          {details.selectorDescription && (
            <p className="text-slate-500">
              <span className="font-semibold">Description: </span>
              {details.selectorDescription}
            </p>
          )}
          {details.socialLinks && (
            <p className="text-slate-500">
              <span className="font-semibold">Social links: </span>
              {details.socialLinks}
            </p>
          )}
          {details.successfulUrl && details.successfulUrl !== result.url && (
            <p className="text-slate-500">
              <span className="font-semibold">Landed on: </span>
              <span className="font-mono break-all">{details.successfulUrl}</span>
            </p>
          )}

          <div className="flex items-center justify-between pt-1 border-t border-slate-100">
            <span className="text-[11px] text-slate-500">
              Timing: {formatMs(result.timingsMs)}
            </span>
            {result.indexed && result.doc_id && (
              <button
                type="button"
                onClick={() => onSelectDoc && onSelectDoc(result.doc_id)}
                className="inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-gradient-to-r from-indigo-500 to-violet-500 text-white text-[11px] font-bold shadow-sm hover:from-indigo-600 hover:to-violet-600"
              >
                <MessageSquare className="w-3 h-3" />
                Chat about this site
              </button>
            )}
            {result.indexed && !result.doc_id && (
              <span className="text-[11px] font-semibold text-emerald-600">Indexed</span>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
