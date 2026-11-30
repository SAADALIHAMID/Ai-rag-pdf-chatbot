import React, { useState, useRef } from 'react';
import {
  FileText,
  Upload,
  Loader2,
  AlertCircle,
  CheckCircle2,
  AlertTriangle,
  Target,
  TrendingUp,
  Award,
  Info,
} from 'lucide-react';
import { analyzeCv } from '../services/api';

/**
 * CVAnalyzerPanel — Phase 5a (analysis report only).
 *
 * Upload a CV PDF, get a professional report: an overall score ring,
 * category bars, the top 3 fixes up front, strengths with verbatim
 * evidence, and issues as cards with severity, quoted evidence and a
 * specific suggestion. Job-description matching is 5b; a rebuilt CV
 * document is 5c — neither is shown here.
 */

const CATEGORY_LABELS = {
  ats_readability: 'ATS readability',
  content_strength: 'Content strength',
  structure: 'Structure',
  keywords: 'Keywords',
  grammar: 'Grammar & language',
};

const SEVERITY_STYLE = {
  high: {
    chip: 'bg-red-100 text-red-700 border-red-200',
    label: 'High priority',
    icon: AlertTriangle,
  },
  medium: {
    chip: 'bg-amber-100 text-amber-800 border-amber-200',
    label: 'Medium priority',
    icon: AlertCircle,
  },
  low: {
    chip: 'bg-blue-100 text-blue-700 border-blue-200',
    label: 'Low priority',
    icon: Info,
  },
};

function scoreBand(score) {
  if (score >= 85) return { label: 'Excellent', color: '#059669' };
  if (score >= 70) return { label: 'Strong', color: '#4f46e5' };
  if (score >= 55) return { label: 'Good', color: '#d97706' };
  if (score >= 40) return { label: 'Needs work', color: '#ea580c' };
  return { label: 'Needs major work', color: '#e11d48' };
}

function ScoreRing({ score }) {
  const band = scoreBand(score);
  const radius = 52;
  const circumference = 2 * Math.PI * radius;
  const offset = circumference * (1 - score / 100);
  return (
    <div className="relative w-36 h-36 shrink-0">
      <svg viewBox="0 0 120 120" className="w-36 h-36 -rotate-90">
        <circle cx="60" cy="60" r={radius} fill="none" stroke="#e2e8f0" strokeWidth="10" />
        <circle
          cx="60"
          cy="60"
          r={radius}
          fill="none"
          stroke={band.color}
          strokeWidth="10"
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={offset}
        />
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center">
        <span className="text-4xl font-bold text-slate-800">{score}</span>
        <span className="text-[11px] font-medium text-slate-500">out of 100</span>
      </div>
    </div>
  );
}

function CategoryBar({ label, value }) {
  const color =
    value >= 75 ? 'bg-emerald-500' : value >= 55 ? 'bg-indigo-500' : value >= 40 ? 'bg-amber-500' : 'bg-rose-500';
  return (
    <div className="flex items-center gap-3">
      <span className="w-36 text-xs font-medium text-slate-600 shrink-0">{label}</span>
      <div className="flex-1 h-2 rounded-full bg-slate-200 overflow-hidden">
        <div className={`h-full rounded-full ${color}`} style={{ width: `${value}%` }} />
      </div>
      <span className="w-8 text-right text-xs font-semibold text-slate-700">{value}</span>
    </div>
  );
}

export default function CVAnalyzerPanel() {
  const [file, setFile] = useState(null);
  const [stage, setStage] = useState('idle'); // idle | analyzing | done | error
  const [report, setReport] = useState(null);
  const [errorMessage, setErrorMessage] = useState(null);
  const [dragOver, setDragOver] = useState(false);
  const inputRef = useRef(null);

  const pickFile = (picked) => {
    if (!picked) return;
    if (!picked.name.toLowerCase().endsWith('.pdf')) {
      setErrorMessage('Please choose a PDF file.');
      setStage('error');
      return;
    }
    if (picked.size > 5 * 1024 * 1024) {
      setErrorMessage('File too large. Maximum CV upload size is 5 MB.');
      setStage('error');
      return;
    }
    setFile(picked);
    setErrorMessage(null);
    setStage('idle');
  };

  const handleAnalyze = async () => {
    if (!file || stage === 'analyzing') return;
    setStage('analyzing');
    setErrorMessage(null);
    try {
      const result = await analyzeCv(file);
      setReport(result);
      setStage('done');
    } catch (err) {
      setErrorMessage(err.message || 'CV analysis failed. Please try again.');
      setStage('error');
    }
  };

  const handleReset = () => {
    setFile(null);
    setReport(null);
    setStage('idle');
    setErrorMessage(null);
    if (inputRef.current) inputRef.current.value = '';
  };

  const checks = report?.checks;
  const band = report?.overall_score != null ? scoreBand(report.overall_score) : null;

  return (
    <div className="flex flex-col gap-4">
      <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
        <div className="flex items-start gap-2.5">
          <div className="mt-0.5 rounded-lg bg-indigo-50 p-2 text-indigo-600">
            <FileText className="h-5 w-5" />
          </div>
          <div>
            <h3 className="text-sm font-semibold text-slate-800">CV Analyzer</h3>
            <p className="mt-0.5 text-xs leading-relaxed text-slate-500">
              Upload your CV and get a professional review: an overall score, what is
              already strong, what needs fixing, and the three most important
              improvements — each backed by a quote from your own CV.
            </p>
          </div>
        </div>

        <div
          role="button"
          tabIndex={0}
          onClick={() => inputRef.current?.click()}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') inputRef.current?.click();
          }}
          onDragOver={(e) => {
            e.preventDefault();
            setDragOver(true);
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragOver(false);
            pickFile(e.dataTransfer.files?.[0]);
          }}
          className={`mt-3 flex cursor-pointer flex-col items-center justify-center gap-1.5 rounded-xl border-2 border-dashed px-4 py-6 text-center transition-colors ${
            dragOver ? 'border-indigo-400 bg-indigo-50/60' : 'border-slate-300 bg-slate-50 hover:border-indigo-300'
          }`}
        >
          <Upload className="h-6 w-6 text-slate-400" />
          <p className="text-xs font-medium text-slate-600">
            {file ? file.name : 'Drop your CV here, or click to choose a PDF'}
          </p>
          <p className="text-[11px] text-slate-400">PDF only, up to 5 MB. Your CV is analyzed, not stored anywhere else.</p>
          <input
            ref={inputRef}
            type="file"
            accept="application/pdf,.pdf"
            className="hidden"
            onChange={(e) => pickFile(e.target.files?.[0])}
          />
        </div>

        <div className="mt-3 flex gap-2">
          <button
            type="button"
            onClick={handleAnalyze}
            disabled={!file || stage === 'analyzing'}
            className="flex-1 rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white shadow-sm transition-colors hover:bg-indigo-700 disabled:cursor-not-allowed disabled:bg-slate-300"
          >
            {stage === 'analyzing' ? (
              <span className="inline-flex items-center gap-2">
                <Loader2 className="h-4 w-4 animate-spin" />
                Analyzing your CV…
              </span>
            ) : (
              'Analyze my CV'
            )}
          </button>
          {(file || report) && stage !== 'analyzing' && (
            <button
              type="button"
              onClick={handleReset}
              className="rounded-xl border border-slate-300 bg-white px-4 py-2 text-xs font-semibold text-slate-600 hover:bg-slate-50"
            >
              New CV
            </button>
          )}
        </div>

        {stage === 'error' && errorMessage && (
          <div className="mt-3 flex items-start gap-2 rounded-xl border border-red-200 bg-red-50 px-3 py-2.5 text-xs text-red-700">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
            <span>{errorMessage}</span>
          </div>
        )}
      </div>

      {stage === 'done' && report && (
        <div className="flex flex-col gap-4">
          {/* Overall score */}
          <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
            {report.overall_score != null ? (
              <div className="flex items-center gap-4">
                <ScoreRing score={report.overall_score} />
                <div className="min-w-0">
                  <p className="text-base font-bold" style={{ color: band.color }}>
                    {band.label}
                  </p>
                  <p className="mt-1 text-xs leading-relaxed text-slate-500">
                    Your CV scores {report.overall_score} out of 100. Measured checks
                    contribute {report.deterministic_score} and the AI review{' '}
                    {report.llm_score} — blended 40% measured, 60% AI judgement.
                  </p>
                  <p className="mt-1 text-[11px] text-slate-400">
                    {report.filename} · {checks?.word_count} words · {checks?.page_count}{' '}
                    {checks?.page_count === 1 ? 'page' : 'pages'}
                  </p>
                </div>
              </div>
            ) : (
              <div className="flex items-start gap-2 rounded-xl border border-amber-200 bg-amber-50 px-3 py-2.5 text-xs text-amber-800">
                <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
                <span>
                  {report.note || 'AI review is unavailable right now.'} Your measured
                  score is {report.deterministic_score} out of 100 — the checks below
                  are still valid.
                </span>
              </div>
            )}
          </div>

          {/* Top 3 fixes */}
          {report.top_fixes?.length > 0 && (
            <div className="rounded-2xl border border-indigo-200 bg-indigo-50/60 p-4 shadow-sm">
              <div className="flex items-center gap-2">
                <Target className="h-4 w-4 text-indigo-600" />
                <h4 className="text-sm font-semibold text-slate-800">Top 3 fixes — start here</h4>
              </div>
              <ol className="mt-2.5 flex flex-col gap-2">
                {report.top_fixes.map((fix, i) => (
                  <li key={i} className="flex items-start gap-2.5 text-xs leading-relaxed text-slate-700">
                    <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-indigo-600 text-[11px] font-bold text-white">
                      {i + 1}
                    </span>
                    <span>{fix}</span>
                  </li>
                ))}
              </ol>
            </div>
          )}

          {/* Category scores */}
          {report.category_scores && (
            <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
              <h4 className="text-sm font-semibold text-slate-800">Category scores</h4>
              <div className="mt-3 flex flex-col gap-2.5">
                {Object.entries(CATEGORY_LABELS).map(([key, label]) => (
                  <CategoryBar key={key} label={label} value={report.category_scores[key]} />
                ))}
              </div>
            </div>
          )}

          {/* Strengths */}
          {report.strengths?.length > 0 && (
            <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
              <div className="flex items-center gap-2">
                <Award className="h-4 w-4 text-emerald-600" />
                <h4 className="text-sm font-semibold text-slate-800">What is already strong</h4>
              </div>
              <div className="mt-3 flex flex-col gap-2.5">
                {report.strengths.map((item, i) => (
                  <div key={i} className="rounded-xl border border-emerald-200 bg-emerald-50/60 px-3 py-2.5">
                    <p className="flex items-start gap-2 text-xs font-semibold text-emerald-800">
                      <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0" />
                      {item.title}
                    </p>
                    <p className="mt-1.5 pl-6 text-xs italic leading-relaxed text-slate-600">
                      “{item.evidence}”
                    </p>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Issues */}
          {report.issues?.length > 0 && (
            <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
              <div className="flex items-center gap-2">
                <TrendingUp className="h-4 w-4 text-slate-600" />
                <h4 className="text-sm font-semibold text-slate-800">
                  What to improve ({report.issues.length})
                </h4>
              </div>
              <div className="mt-3 flex flex-col gap-3">
                {report.issues.map((issue, i) => {
                  const sev = SEVERITY_STYLE[issue.severity] || SEVERITY_STYLE.low;
                  const SevIcon = sev.icon;
                  return (
                    <div key={i} className="rounded-xl border border-slate-200 bg-white px-3 py-3">
                      <div className="flex flex-wrap items-center gap-2">
                        <span
                          className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-semibold ${sev.chip}`}
                        >
                          <SevIcon className="h-3 w-3" />
                          {sev.label}
                        </span>
                        <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[11px] font-medium capitalize text-slate-600">
                          {issue.section}
                        </span>
                      </div>
                      {issue.evidence && (
                        <p className="mt-2 border-l-2 border-slate-300 pl-2.5 text-xs italic leading-relaxed text-slate-600">
                          “{issue.evidence}”
                        </p>
                      )}
                      <p className="mt-2 text-xs leading-relaxed text-slate-700">
                        <span className="font-semibold">How to fix: </span>
                        {issue.suggestion}
                      </p>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* Measured checks */}
          {checks && (
            <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
              <h4 className="text-sm font-semibold text-slate-800">Measured checks</h4>
              <div className="mt-3 grid grid-cols-2 gap-2 text-xs">
                <div className="rounded-lg bg-slate-50 px-3 py-2">
                  <p className="text-slate-400">Contact</p>
                  <p className="mt-0.5 font-semibold text-slate-700">
                    {[
                      checks.contact.email ? 'Email' : null,
                      checks.contact.phone ? 'Phone' : null,
                      checks.contact.linkedin ? 'LinkedIn' : null,
                    ]
                      .filter(Boolean)
                      .join(' · ') || 'Missing — add email and phone'}
                  </p>
                </div>
                <div className="rounded-lg bg-slate-50 px-3 py-2">
                  <p className="text-slate-400">Sections</p>
                  <p className="mt-0.5 font-semibold text-slate-700">
                    {checks.sections_present.length} of 7 present
                    {checks.sections_missing.length > 0
                      ? ` — missing: ${checks.sections_missing.join(', ')}`
                      : ''}
                  </p>
                </div>
                <div className="rounded-lg bg-slate-50 px-3 py-2">
                  <p className="text-slate-400">Bullets with numbers</p>
                  <p className="mt-0.5 font-semibold text-slate-700">
                    {checks.quantified_bullets_pct}% of {checks.bullet_count} bullets
                  </p>
                </div>
                <div className="rounded-lg bg-slate-50 px-3 py-2">
                  <p className="text-slate-400">Action verbs</p>
                  <p className="mt-0.5 font-semibold text-slate-700">
                    {checks.action_verb_pct}% of bullets start with one
                  </p>
                </div>
                <div className="rounded-lg bg-slate-50 px-3 py-2">
                  <p className="text-slate-400">Skills listed</p>
                  <p className="mt-0.5 font-semibold text-slate-700">{checks.skills_count}</p>
                </div>
                <div className="rounded-lg bg-slate-50 px-3 py-2">
                  <p className="text-slate-400">Employment gaps</p>
                  <p className="mt-0.5 font-semibold text-slate-700">
                    {checks.date_gaps.length === 0
                      ? 'None found'
                      : checks.date_gaps.map((g) => `${g.months} months`).join(', ')}
                    {checks.date_overlaps.length > 0 ? ' · overlapping dates found' : ''}
                  </p>
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
