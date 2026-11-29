import React, { useState, useEffect, useCallback, useRef } from 'react';
import {
  Youtube,
  Loader2,
  AlertCircle,
  Clock,
  ExternalLink,
  Sparkles,
  ListVideo,
} from 'lucide-react';
import {
  requestYoutubeSummary,
  fetchYoutubeJob,
  fetchYoutubeUsage,
} from '../services/api';

/**
 * YouTubeSummarizer — Phase 2 (transcript-only, v1).
 * Paste a YouTube link, get a full summary: the backend fetches the
 * transcript (free library -> cookies -> Supadata), indexes it as a
 * document (yt_<video_id>) and reuses the Phase 1 summarizer.
 * On done, the summary opens in the existing SummaryPanel and the video
 * becomes a chat document like any uploaded file.
 */
export default function YouTubeSummarizer({ onSummarize, onVideoReady }) {
  const [url, setUrl] = useState('');
  const [detail, setDetail] = useState('short');
  const [stage, setStage] = useState('idle'); // idle | working | done | error
  const [stageMessage, setStageMessage] = useState('');
  const [jobId, setJobId] = useState(null);
  const [result, setResult] = useState(null);
  const [errorMessage, setErrorMessage] = useState(null);
  const [usage, setUsage] = useState(null);
  const pollTimer = useRef(null);

  const loadUsage = useCallback(async () => {
    const data = await fetchYoutubeUsage();
    if (data) setUsage(data);
  }, []);

  useEffect(() => {
    loadUsage();
  }, [loadUsage]);

  // Poll the job while it runs.
  useEffect(() => {
    if (stage !== 'working' || !jobId) return undefined;
    const poll = async () => {
      try {
        const job = await fetchYoutubeJob(jobId);
        if (job.stage) setStageMessage(job.stage);
        if (job.status === 'done' && job.result) {
          setResult(job.result);
          setStage('done');
          setStageMessage('');
          loadUsage();
          if (onVideoReady) onVideoReady(job.result.doc_id);
        } else if (job.status === 'error') {
          setErrorMessage(job.error || 'YouTube summary failed.');
          setStage('error');
          setStageMessage('');
          loadUsage();
        }
      } catch (err) {
        setErrorMessage(err.message || 'Could not check the summary job.');
        setStage('error');
        setStageMessage('');
      }
    };
    poll();
    pollTimer.current = setInterval(poll, 2000);
    return () => {
      if (pollTimer.current) clearInterval(pollTimer.current);
    };
  }, [stage, jobId, loadUsage, onVideoReady]);

  const handleSubmit = async () => {
    const trimmed = url.trim();
    if (!trimmed || stage === 'working') return;
    setErrorMessage(null);
    setResult(null);
    setStage('working');
    setStageMessage('Starting summary…');
    try {
      const job = await requestYoutubeSummary(trimmed, detail);
      setJobId(job.job_id);
    } catch (err) {
      // Backend messages are plain English — show them verbatim.
      setErrorMessage(err.message || 'YouTube summary request failed.');
      setStage('error');
      setStageMessage('');
    }
  };

  const handleViewSummary = () => {
    if (result && onSummarize) {
      onSummarize({ doc_id: result.doc_id, filename: result.title });
    }
  };

  const formatDuration = (seconds) => {
    if (seconds === null || seconds === undefined) return 'Unknown length';
    const total = Math.round(seconds);
    const h = Math.floor(total / 3600);
    const m = Math.floor((total % 3600) / 60);
    const s = total % 60;
    if (h > 0) return `${h}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
    return `${m}:${String(s).padStart(2, '0')}`;
  };

  const watchUrl = (videoId, startSeconds) =>
    `https://www.youtube.com/watch?v=${videoId}&t=${Math.floor(startSeconds)}s`;

  return (
    <div className="bg-white rounded-2xl border border-slate-200/90 shadow-sm p-4 flex flex-col gap-3.5">
      {/* Header */}
      <div className="flex items-start gap-2.5">
        <div className="w-9 h-9 rounded-xl bg-red-50 text-red-600 flex items-center justify-center shrink-0">
          <Youtube className="w-5 h-5" />
        </div>
        <div className="min-w-0">
          <h2 className="text-sm font-bold text-slate-900">YouTube Summarizer</h2>
          <p className="text-[11px] text-slate-500 leading-relaxed mt-0.5">
            Paste a YouTube link — get a full summary with chapters. Videos
            up to 30 minutes.
          </p>
          {usage && (
            <p className="text-[11px] text-slate-400 mt-1">
              Monthly limit: {usage.limit} videos — {usage.remaining} remaining
            </p>
          )}
        </div>
      </div>

      {/* URL input */}
      <div className="flex flex-col gap-2">
        <label htmlFor="youtube-url" className="text-[11px] font-semibold text-slate-600">
          YouTube video link
        </label>
        <input
          id="youtube-url"
          type="url"
          value={url}
          onChange={(e) => setUrl(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter') handleSubmit();
          }}
          placeholder="https://www.youtube.com/watch?v=…"
          disabled={stage === 'working'}
          className="w-full px-3 py-2 rounded-xl border border-slate-200 text-sm text-slate-800 placeholder:text-slate-400 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-red-500 disabled:bg-slate-50"
        />
      </div>

      {/* Detail toggle + submit */}
      <div className="flex items-center justify-between gap-2">
        <div className="flex rounded-lg bg-slate-100 p-0.5" role="tablist" aria-label="Summary length">
          {['short', 'detailed'].map((level) => (
            <button
              key={level}
              type="button"
              role="tab"
              aria-selected={detail === level}
              disabled={stage === 'working'}
              onClick={() => setDetail(level)}
              className={`px-3 py-1 rounded-md text-[11px] font-semibold capitalize transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-red-500 disabled:opacity-50 ${
                detail === level ? 'bg-white text-red-700 shadow-sm' : 'text-slate-500 hover:text-slate-700'
              }`}
            >
              {level}
            </button>
          ))}
        </div>
        <button
          type="button"
          onClick={handleSubmit}
          disabled={!url.trim() || stage === 'working'}
          className="flex items-center gap-1.5 px-4 py-2 rounded-xl bg-red-600 hover:bg-red-700 disabled:bg-slate-300 text-white text-xs font-semibold shadow-sm transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-red-500"
        >
          {stage === 'working' ? (
            <>
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
              Working…
            </>
          ) : (
            <>
              <Sparkles className="w-3.5 h-3.5" />
              Summarize
            </>
          )}
        </button>
      </div>

      {/* Working state */}
      {stage === 'working' && (
        <div className="flex items-center gap-2 text-xs text-slate-500 p-3 rounded-xl bg-slate-50 border border-slate-100">
          <Loader2 className="w-4 h-4 animate-spin text-red-600 shrink-0" />
          <span>{stageMessage || 'Working on your video…'}</span>
        </div>
      )}

      {/* Error state */}
      {stage === 'error' && errorMessage && (
        <div className="p-3 rounded-xl bg-rose-50 border border-rose-200 text-rose-700 text-xs flex items-start gap-2">
          <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
          <span className="font-medium">{errorMessage}</span>
        </div>
      )}

      {/* Result: video card + chapters */}
      {stage === 'done' && result && (
        <div className="flex flex-col gap-3">
          <div className="flex gap-3">
            {result.thumbnail_url ? (
              <a
                href={`https://www.youtube.com/watch?v=${result.video_id}`}
                target="_blank"
                rel="noreferrer"
                aria-label="Watch on YouTube"
                className="shrink-0"
              >
                <img
                  src={result.thumbnail_url}
                  alt=""
                  className="w-28 h-auto rounded-lg border border-slate-200"
                />
              </a>
            ) : null}
            <div className="min-w-0">
              <p className="text-[13px] font-semibold text-slate-800 leading-snug line-clamp-3">
                {result.title}
              </p>
              {result.channel ? (
                <p className="text-[11px] text-slate-500 mt-1 truncate">{result.channel}</p>
              ) : null}
              <p className="text-[11px] text-slate-500 mt-0.5 flex items-center gap-1">
                <Clock className="w-3 h-3" />
                {formatDuration(result.duration_seconds)}
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={handleViewSummary}
            className="w-full px-4 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-700 text-white text-xs font-semibold shadow-sm transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
          >
            View Summary
          </button>

          {result.chapters && result.chapters.length > 0 && (
            <div>
              <h3 className="text-[11px] font-bold uppercase tracking-wider text-slate-500 mb-1.5 flex items-center gap-1.5">
                <ListVideo className="w-3.5 h-3.5 text-red-600" /> Chapters
              </h3>
              <ul className="space-y-1">
                {result.chapters.map((chapter, i) => (
                  <li key={i}>
                    <a
                      href={watchUrl(result.video_id, chapter.start_seconds)}
                      target="_blank"
                      rel="noreferrer"
                      className="flex items-center gap-2 text-[12px] text-slate-700 hover:text-red-700 hover:bg-red-50 rounded-lg px-2 py-1.5 transition-colors"
                    >
                      <span className="font-mono text-[11px] font-semibold text-red-600 shrink-0">
                        {formatDuration(chapter.start_seconds)}
                      </span>
                      <span className="truncate">{chapter.title}</span>
                      <ExternalLink className="w-3 h-3 ml-auto shrink-0 text-slate-400" />
                    </a>
                  </li>
                ))}
              </ul>
            </div>
          )}

          <p className="text-[11px] text-slate-400">
            Saved as a document — you can also ask questions about this video
            in the chat.
          </p>
        </div>
      )}
    </div>
  );
}
