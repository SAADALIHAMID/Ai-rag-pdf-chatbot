import React from 'react';
import {
  ShieldCheck,
  ChevronDown,
  BookOpen,
  PanelLeftClose,
  PanelLeft,
  Github,
  Menu,
  X,
} from 'lucide-react';

export default function Header({
  backendHealth,
  activeDoc,
  documents,
  documentsLoading,
  onSelectDoc,
  isSidebarOpen,
  onToggleSidebar
}) {
  const isHealthy = backendHealth?.status === 'healthy';
  const healthLabel =
    backendHealth == null ? 'Connecting…' : isHealthy ? 'Backend online' : 'Backend offline';
  const healthDot =
    backendHealth == null
      ? 'bg-slate-400 animate-pulse'
      : isHealthy
        ? 'bg-emerald-500'
        : 'bg-rose-500';

  // Header uses min-h, not a fixed h-14, and the row may wrap: on a
  // 320px phone it must grow to a second row rather than clip the
  // document selector off the right edge.
  return (
    <header className="header-gradient min-h-14 border-b border-slate-200/80 bg-white/90 backdrop-blur-md px-3 sm:px-6 py-1 flex flex-wrap items-center justify-between gap-x-2 select-none relative z-30 shadow-sm">
      
      {/* Left: Brand & Sidebar Toggle */}
      <div className="flex items-center space-x-2 sm:space-x-3.5 min-w-0">
        <button
          type="button"
          onClick={onToggleSidebar}
          aria-label={isSidebarOpen ? 'Collapse documents panel' : 'Expand documents panel'}
          aria-expanded={isSidebarOpen}
          className="btn-icon border border-transparent hover:border-slate-200"
        >
          {/* Phones get a real hamburger (menu / close); desktop keeps
              the panel icon. The old panel-only icon was not recognised
              as a menu on mobile. */}
          <span className="lg:hidden">
            {isSidebarOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
          </span>
          <span className="hidden lg:block">
            {isSidebarOpen ? <PanelLeftClose className="w-4 h-4" /> : <PanelLeft className="w-4 h-4" />}
          </span>
        </button>

        <div className="flex items-center space-x-2.5 min-w-0">
          <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-indigo-600 via-violet-600 to-fuchsia-500 flex items-center justify-center shadow-md shadow-fuchsia-200 text-white font-bold shrink-0">
            <ShieldCheck className="w-5 h-5" />
          </div>

          <div className="min-w-0">
            <div className="flex items-center space-x-2 min-w-0">
              {/* Wordmark hidden below 400px: logo mark + document
                  selector alone already fill a 320–390px row. */}
              <span className="hidden min-[400px]:inline font-extrabold text-[13px] sm:text-sm tracking-tight text-slate-900 truncate">
                DocuMind<span className="text-gradient">.ai</span>
              </span>
              <span className="hidden md:inline-flex shrink-0 text-[10px] font-mono font-bold uppercase tracking-wider px-2 py-0.5 rounded-full bg-gradient-to-r from-indigo-600 to-violet-600 text-white border border-transparent shadow-sm shadow-indigo-200">
                Enterprise RAG
              </span>
              <span className="hidden md:inline-flex text-[10px] font-semibold px-2 py-0.5 rounded-full bg-emerald-50 text-emerald-700 border border-emerald-200/80 items-center gap-1">
                <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 animate-pulse" />
                Zero-Hallucination
              </span>
            </div>
            <p className="text-[11px] text-slate-500 hidden sm:block font-normal">
              Verified Document Intelligence & Instant Fact Extraction
            </p>
          </div>
        </div>
      </div>

      {/* Right: Backend Health, Document Quick Selector & Actions */}
      <div className="flex items-center space-x-2.5 min-w-0">

        {/* Backend health — was computed but never displayed */}
        <span
          aria-live="polite"
          className="hidden sm:inline-flex items-center gap-1.5 text-[11px] font-semibold text-slate-600 px-2.5 py-1 rounded-full bg-slate-50 border border-slate-200/80"
        >
          <span className={`w-1.5 h-1.5 rounded-full ${healthDot}`} />
          {healthLabel}
        </span>

        {/* Document Switcher Dropdown */}
        <div className="relative">
          <label htmlFor="active-document-select" className="sr-only">
            Select active document
          </label>
          <select
            id="active-document-select"
            value={activeDoc || ''}
            onChange={(e) => onSelectDoc(e.target.value)}
            disabled={documentsLoading}
            aria-label="Select active document"
            className="appearance-none bg-slate-50 hover:bg-slate-100/80 border border-slate-200/90 text-slate-800 text-xs font-semibold rounded-xl pl-8 pr-8 py-2 shadow-sm transition-all focus:border-indigo-400 focus:outline-none focus:ring-4 focus:ring-indigo-500/10 cursor-pointer disabled:cursor-wait disabled:opacity-60 max-w-[104px] min-[400px]:max-w-[120px] sm:max-w-[260px] truncate"
          >
            {documentsLoading ? (
              <option value="">Loading documents…</option>
            ) : documents && documents.length > 0 ? (
              documents.map((doc) => (
                <option key={doc.doc_id} value={doc.doc_id}>
                  {doc.filename} ({doc.chunk_count || 0} chunks)
                </option>
              ))
            ) : (
              <option value="">No documents loaded</option>
            )}
          </select>
          <BookOpen className="w-3.5 h-3.5 text-indigo-600 absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none" />
          <ChevronDown className="w-3.5 h-3.5 text-slate-400 absolute right-2.5 top-1/2 -translate-y-1/2 pointer-events-none" />
        </div>

        {/* GitHub Project Pill */}
        <a
          href="https://github.com"
          target="_blank"
          rel="noreferrer"
          className="hidden sm:inline-flex items-center gap-1.5 px-3 py-2 rounded-xl bg-slate-900 hover:bg-slate-800 text-white text-xs font-semibold shadow-sm transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 active:scale-[0.98]"
        >
          <Github className="w-3.5 h-3.5" />
          <span>GitHub</span>
        </a>
      </div>
    </header>
  );
}
