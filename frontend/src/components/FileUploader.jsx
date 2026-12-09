import React, { useState, useRef } from 'react';
import {
  UploadCloud,
  FileText,
  AlertCircle,
  Loader2,
  Database,
  Trash2,
  Sparkles,
  Globe,
  Link2,
} from 'lucide-react';
import { uploadDocument, deleteDocument, scrapeWebsite } from '../services/api';

export default function FileUploader({ onUploadComplete, activeDoc, onSelectDoc, documents, documentsLoading, onSummarize }) {
  const [isDragging, setIsDragging] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [progressState, setProgressState] = useState(null);
  const [errorMessage, setErrorMessage] = useState(null);
  // Add from URL (website scraper): paste a site URL, the scraper
  // service extracts name / description / emails / phones and the
  // result is indexed as a document you can chat about.
  const [urlInput, setUrlInput] = useState('');
  const [isScraping, setIsScraping] = useState(false);
  const [scrapeProgress, setScrapeProgress] = useState(null);
  const [scrapeError, setScrapeError] = useState(null);
  const [scrapeDetails, setScrapeDetails] = useState(null);
  // Two-step delete: first click arms the confirm, second click deletes.
  // Resets automatically so a stale armed state can't delete by accident.
  const [pendingDeleteId, setPendingDeleteId] = useState(null);
  const pendingDeleteTimer = useRef(null);
  const fileInputRef = useRef(null);

  const handleDragOver = (e) => {
    e.preventDefault();
    setIsDragging(true);
  };

  const handleDragLeave = () => {
    setIsDragging(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      processFile(e.dataTransfer.files[0]);
    }
  };

  const handleFileSelect = (e) => {
    if (e.target.files && e.target.files.length > 0) {
      processFile(e.target.files[0]);
    }
  };

  const processFile = async (file) => {
    const allowed = ['.pdf', '.txt', '.md'];
    const ext = '.' + file.name.split('.').pop().toLowerCase();
    if (!allowed.includes(ext)) {
      setErrorMessage(`Format '${ext}' unsupported. Upload PDF, TXT, or MD.`);
      return;
    }

    setErrorMessage(null);
    setIsUploading(true);
    setProgressState({
      progress: 5,
      status: 'starting',
      message: 'Hashing MD5 & dispatching parser...',
    });

    try {
      const result = await uploadDocument(file, (update) => {
        setProgressState(update);
      });

      // Show 100% completed state clearly, then auto-dismiss
      setProgressState({
        progress: 100,
        status: 'completed',
        message: 'Successfully indexed into ChromaDB!',
      });

      if (onUploadComplete) {
        await onUploadComplete(result);
      }

      setTimeout(() => {
        setProgressState(null);
      }, 3000);
    } catch (err) {
      console.error('Upload processing error:', err);
      setErrorMessage(err.message || 'Failed to ingest file');
      setProgressState(null);
    } finally {
      setIsUploading(false);
    }
  };

  const handleScrapeUrl = async () => {
    const url = urlInput.trim();
    if (!url) {
      setScrapeError('Please paste a website URL first.');
      return;
    }
    setScrapeError(null);
    setScrapeDetails(null);
    setIsScraping(true);
    setScrapeProgress({ progress: 5, status: 'starting', message: 'Asking the scraper service to read the website...' });
    try {
      const result = await scrapeWebsite(url, (update) => {
        setScrapeProgress(update);
      });
      setScrapeProgress({
        progress: 100,
        status: 'completed',
        message: 'Website indexed — you can chat about it now.',
      });
      if (result?.details) {
        setScrapeDetails(result.details);
      }
      if (onUploadComplete) {
        await onUploadComplete(result);
      }
      setTimeout(() => {
        setScrapeProgress(null);
      }, 3000);
    } catch (err) {
      console.error('Website scrape error:', err);
      setScrapeError(err.message || 'Failed to scrape that website');
      setScrapeProgress(null);
    } finally {
      setIsScraping(false);
    }
  };

  const handleDelete = async (e, docId) => {
    e.stopPropagation();
    // First click only arms the confirmation; the document is deleted
    // only on the second click while armed.
    if (pendingDeleteId !== docId) {
      if (pendingDeleteTimer.current) clearTimeout(pendingDeleteTimer.current);
      setPendingDeleteId(docId);
      pendingDeleteTimer.current = setTimeout(() => setPendingDeleteId(null), 4000);
      return;
    }
    if (pendingDeleteTimer.current) clearTimeout(pendingDeleteTimer.current);
    setPendingDeleteId(null);
    try {
      await deleteDocument(docId);
      if (onUploadComplete) {
        onUploadComplete({});
      }
    } catch (err) {
      console.error('Delete error:', err);
    }
  };

  const handleCancelDelete = (e) => {
    e.stopPropagation();
    if (pendingDeleteTimer.current) clearTimeout(pendingDeleteTimer.current);
    setPendingDeleteId(null);
  };

  const getFileBadge = (filename) => {
    const ext = filename?.split('.').pop()?.toLowerCase();
    if (ext === 'pdf') {
      return <span className="text-[9px] font-mono font-bold px-1.5 py-0.5 rounded bg-rose-50 text-rose-700 border border-rose-200">PDF</span>;
    }
    if (ext === 'txt') {
      return <span className="text-[9px] font-mono font-bold px-1.5 py-0.5 rounded bg-blue-50 text-blue-700 border border-blue-200">TXT</span>;
    }
    return <span className="text-[9px] font-mono font-bold px-1.5 py-0.5 rounded bg-amber-50 text-amber-700 border border-amber-200">DOC</span>;
  };

  return (
    <div className="h-full flex flex-col gap-3.5">
      
      {/* 1. Drag & Drop Card */}
      <div className="bg-gradient-to-b from-indigo-50/80 to-white rounded-2xl border border-indigo-200/70 shadow-md shadow-indigo-100/60 p-4 flex flex-col shrink-0">
        <div className="flex items-center justify-between mb-3">
          <div className="flex items-center space-x-2">
            <div className="w-7 h-7 rounded-lg bg-gradient-to-br from-indigo-500 to-violet-500 text-white flex items-center justify-center shadow-md shadow-indigo-200">
              <UploadCloud className="w-4 h-4" />
            </div>
            <h2 className="text-xs font-bold uppercase tracking-wider text-slate-800">
              Document Ingestion
            </h2>
          </div>
          <span className="text-[10px] font-mono font-bold px-2 py-0.5 rounded-full bg-slate-100 text-slate-600 border border-slate-200">
            Fast Ingestion
          </span>
        </div>

        {/* Drop Target */}
        <div
          role="button"
          tabIndex={0}
          aria-label="Upload a document (PDF, TXT, or MD)"
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          onClick={() => fileInputRef.current?.click()}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') {
              e.preventDefault();
              fileInputRef.current?.click();
            }
          }}
          className={`border-2 border-dashed rounded-xl p-5 text-center cursor-pointer transition-all duration-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:border-indigo-500 ${
            isDragging
              ? 'border-indigo-500 bg-indigo-50/60 scale-[0.99]'
              : 'border-slate-200/90 hover:border-indigo-400 bg-slate-50/60 hover:bg-indigo-50/30'
          }`}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,.txt,.md"
            className="hidden"
            onChange={handleFileSelect}
            disabled={isUploading}
          />

          <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-indigo-50 to-violet-50 border border-indigo-200 text-indigo-600 flex items-center justify-center mx-auto mb-2.5 shadow-sm">
            {isUploading ? (
              <Loader2 className="w-5 h-5 animate-spin text-indigo-600" />
            ) : (
              <UploadCloud className="w-5 h-5 text-indigo-600" />
            )}
          </div>

          <p className="text-xs font-bold text-slate-800">
            {isUploading ? 'Vectorizing Document...' : 'Upload Document'}
          </p>
          <p className="text-[11px] text-slate-500 mt-1">
            Drag & drop PDF / TXT up to 1000+ pages
          </p>

          <div className="flex items-center justify-center gap-1.5 mt-2.5">
            <span className="text-[9px] font-mono font-medium px-1.5 py-0.5 rounded bg-slate-200/70 text-slate-600">.PDF</span>
            <span className="text-[9px] font-mono font-medium px-1.5 py-0.5 rounded bg-slate-200/70 text-slate-600">.TXT</span>
            <span className="text-[9px] font-mono font-medium px-1.5 py-0.5 rounded bg-slate-200/70 text-slate-600">.MD</span>
          </div>
        </div>

        {/* Live Ingestion Progress */}
        {progressState && (
          <div className="mt-3.5 p-3 rounded-xl bg-slate-50 border border-slate-200">
            <div className="flex items-center justify-between text-[11px] mb-1.5 font-medium">
              <span className="text-slate-700 truncate pr-2 font-medium">
                {progressState.message || 'Processing chunks...'}
              </span>
              <span className="font-mono text-indigo-600 font-bold shrink-0">
                {progressState.progress || 0}%
              </span>
            </div>
            <div className="w-full bg-slate-200 rounded-full h-1.5 overflow-hidden">
              <div
                className="bg-gradient-to-r from-indigo-500 via-violet-500 to-fuchsia-500 h-1.5 rounded-full transition-all duration-300"
                style={{ width: `${progressState.progress || 5}%` }}
              />
            </div>
          </div>
        )}

        {/* Error Alert */}
        {errorMessage && (
          <div className="mt-3 p-2.5 rounded-xl bg-rose-50 border border-rose-200 text-rose-700 text-xs flex items-center space-x-2">
            <AlertCircle className="w-4 h-4 shrink-0" />
            <span className="font-medium">{errorMessage}</span>
          </div>
        )}
      </div>

      {/* 1b. Add from URL — website scraper */}
      <div className="bg-gradient-to-b from-sky-50/80 to-white rounded-2xl border border-sky-200/70 shadow-md shadow-sky-100/60 p-4 flex flex-col shrink-0">
        <div className="flex items-center justify-between mb-3">
          <div className="flex items-center space-x-2">
            <div className="w-7 h-7 rounded-lg bg-gradient-to-br from-sky-500 to-cyan-500 text-white flex items-center justify-center shadow-md shadow-sky-200">
              <Globe className="w-4 h-4" />
            </div>
            <h2 className="text-xs font-bold uppercase tracking-wider text-slate-800">
              Add from URL
            </h2>
          </div>
          <span className="text-[10px] font-mono font-bold px-2 py-0.5 rounded-full bg-sky-100 text-sky-700 border border-sky-200">
            Website Scraper
          </span>
        </div>

        <div className="flex gap-2">
          <div className="relative flex-1 min-w-0">
            <Link2 className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none" />
            <input
              type="text"
              inputMode="url"
              value={urlInput}
              onChange={(e) => setUrlInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') {
                  e.preventDefault();
                  if (!isScraping) handleScrapeUrl();
                }
              }}
              placeholder="https://example.com"
              aria-label="Website URL to scrape"
              disabled={isScraping}
              className="w-full pl-8 pr-2.5 py-2 rounded-xl border border-slate-200 bg-white text-xs text-slate-800 placeholder:text-slate-400 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500 focus-visible:border-sky-500 disabled:opacity-60"
            />
          </div>
          <button
            type="button"
            onClick={handleScrapeUrl}
            disabled={isScraping}
            className="shrink-0 px-3.5 py-2 rounded-xl bg-gradient-to-r from-sky-500 to-cyan-500 text-white text-xs font-bold shadow-md shadow-sky-200 hover:from-sky-600 hover:to-cyan-600 transition-all disabled:opacity-60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500 flex items-center gap-1.5"
          >
            {isScraping ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <Globe className="w-3.5 h-3.5" />
            )}
            {isScraping ? 'Scraping...' : 'Scrape'}
          </button>
        </div>
        <p className="text-[11px] text-slate-500 mt-2">
          The scraper reads the site&apos;s name, description, emails and phone numbers — then it becomes a document you can ask questions about.
        </p>

        {scrapeProgress && (
          <div className="mt-3 p-3 rounded-xl bg-slate-50 border border-slate-200">
            <div className="flex items-center justify-between text-[11px] mb-1.5 font-medium">
              <span className="text-slate-700 truncate pr-2 font-medium">
                {scrapeProgress.message || 'Scraping website...'}
              </span>
              <span className="font-mono text-sky-600 font-bold shrink-0">
                {scrapeProgress.progress || 0}%
              </span>
            </div>
            <div className="w-full bg-slate-200 rounded-full h-1.5 overflow-hidden">
              <div
                className="bg-gradient-to-r from-sky-500 via-cyan-500 to-teal-500 h-1.5 rounded-full transition-all duration-300"
                style={{ width: `${scrapeProgress.progress || 5}%` }}
              />
            </div>
          </div>
        )}

        {scrapeError && (
          <div className="mt-3 p-2.5 rounded-xl bg-rose-50 border border-rose-200 text-rose-700 text-xs flex items-center space-x-2">
            <AlertCircle className="w-4 h-4 shrink-0" />
            <span className="font-medium">{scrapeError}</span>
          </div>
        )}

        {scrapeDetails && (
          <div className="mt-3 p-3 rounded-xl bg-sky-50/70 border border-sky-200 text-xs space-y-1.5">
            <p className="font-bold text-slate-800 truncate" title={scrapeDetails.name}>
              {scrapeDetails.name || scrapeDetails.url}
            </p>
            {scrapeDetails.description && (
              <p className="text-slate-600 leading-relaxed line-clamp-3">{scrapeDetails.description}</p>
            )}
            {scrapeDetails.emails?.length > 0 && (
              <p className="text-slate-700">
                <span className="font-semibold">Email: </span>
                <span className="font-mono break-all">{scrapeDetails.emails.join(', ')}</span>
              </p>
            )}
            {scrapeDetails.phones?.length > 0 && (
              <p className="text-slate-700">
                <span className="font-semibold">Phone: </span>
                <span className="font-mono break-all">{scrapeDetails.phones.join(', ')}</span>
              </p>
            )}
            {(!scrapeDetails.emails?.length && !scrapeDetails.phones?.length) && (
              <p className="text-slate-500">No email or phone number found on this site.</p>
            )}
          </div>
        )}
      </div>

      {/* 2. Documents Registry List */}
      <div className="bg-gradient-to-b from-indigo-50/60 to-white rounded-2xl border border-indigo-200/70 shadow-md shadow-indigo-100/60 p-4 flex-1 flex flex-col min-h-0 overflow-hidden">
        <div className="flex items-center justify-between mb-3 shrink-0">
          <div className="flex items-center space-x-2">
            <div className="w-7 h-7 rounded-lg bg-gradient-to-br from-emerald-500 to-teal-500 text-white flex items-center justify-center shadow-md shadow-emerald-200">
              <Database className="w-4 h-4" />
            </div>
            <h2 className="text-xs font-bold uppercase tracking-wider text-slate-800">
              Active Documents
            </h2>
          </div>
          <span className="text-[10px] font-mono px-2 py-0.5 rounded-full bg-emerald-50 text-emerald-700 border border-emerald-200 font-bold">
            {documents?.length || 0} Indexed
          </span>
        </div>

        {/* Documents Cards */}
        <div className="flex-1 overflow-y-auto space-y-2 pr-1">
          {documentsLoading ? (
            // Skeleton rows while the first fetch is in flight — the empty
            // state only renders after a completed empty fetch.
            <div className="space-y-2" aria-label="Loading documents">
              {[0, 1].map((i) => (
                <div key={i} className="p-3 rounded-xl border border-slate-200/70 bg-slate-50/50 animate-pulse">
                  <div className="flex items-start space-x-2.5">
                    <div className="w-8 h-8 rounded-lg bg-slate-200 shrink-0" />
                    <div className="flex-1 space-y-2 py-1">
                      <div className="h-3 w-3/4 rounded bg-slate-200" />
                      <div className="h-2 w-1/2 rounded bg-slate-200" />
                    </div>
                  </div>
                </div>
              ))}
            </div>
          ) : documents && documents.length > 0 ? (
            documents.map((doc) => {
              const isActive = doc.doc_id === activeDoc;
              const isConfirmingDelete = pendingDeleteId === doc.doc_id;
              return (
                <div
                  key={doc.doc_id}
                  onClick={() => onSelectDoc && onSelectDoc(doc.doc_id)}
                  className={`p-3 rounded-xl border text-left cursor-pointer transition-all duration-150 relative group ${
                    isActive
                      ? 'bg-gradient-to-r from-indigo-50 to-violet-50 border-indigo-300 shadow-sm ring-1 ring-indigo-400/30'
                      : 'bg-slate-50/50 hover:bg-slate-100/70 border-slate-200/70'
                  }`}
                >
                  <div className="flex items-start justify-between">
                    <div className="flex items-start space-x-2.5 min-w-0 pr-2">
                      <div className={`p-2 rounded-lg mt-0.5 shrink-0 shadow-sm ${
                        isActive ? 'bg-gradient-to-br from-indigo-500 to-violet-500 text-white' : 'bg-white text-slate-600 border border-slate-200'
                      }`}>
                        <FileText className="w-3.5 h-3.5" />
                      </div>
                      <div className="min-w-0">
                        <div className="flex items-center space-x-1.5">
                          <p className={`text-xs truncate ${
                            isActive ? 'text-indigo-950 font-bold' : 'text-slate-800 font-semibold'
                          }`}>
                            {doc.filename}
                          </p>
                          {getFileBadge(doc.filename)}
                          {doc.source_type === 'website' && (
                            <span className="text-[9px] font-mono font-bold px-1.5 py-0.5 rounded bg-sky-50 text-sky-700 border border-sky-200" title={doc.source_url || 'Scraped website'}>
                              WEB
                            </span>
                          )}
                        </div>
                        <div className="flex items-center space-x-2 mt-1 text-[10px] text-slate-500 font-mono">
                          <span>{doc.total_pages || 1} Pages</span>
                          <span>•</span>
                          <span className="text-indigo-600 font-semibold">{doc.chunk_count || 0} Chunks</span>
                        </div>
                      </div>
                    </div>

                    <div className="flex items-center space-x-1 shrink-0">
                      {isActive && (
                        <span className="w-2 h-2 rounded-full bg-indigo-600" />
                      )}
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          if (onSummarize) onSummarize(doc);
                        }}
                        aria-label={`Summarize ${doc.filename}`}
                        title="Summarize this document"
                        className="max-sm:opacity-100 sm:opacity-0 sm:group-hover:opacity-100 focus-visible:opacity-100 p-1.5 rounded-lg text-slate-400 hover:text-indigo-600 hover:bg-indigo-50 transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
                      >
                        <Sparkles className="w-3.5 h-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={(e) => handleDelete(e, doc.doc_id)}
                        aria-label={isConfirmingDelete ? `Confirm delete ${doc.filename}` : `Delete ${doc.filename}`}
                        className="max-sm:opacity-100 sm:opacity-0 sm:group-hover:opacity-100 focus-visible:opacity-100 p-1.5 rounded-lg text-slate-400 hover:text-rose-600 hover:bg-rose-50 transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-rose-500"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </div>

                  {/* Inline delete confirmation — no accidental deletes */}
                  {isConfirmingDelete && (
                    <div className="mt-2.5 pt-2.5 border-t border-rose-100 flex items-center justify-between gap-2">
                      <span className="text-[11px] font-medium text-rose-700">
                        Delete this document?
                      </span>
                      <span className="flex items-center gap-1.5 shrink-0">
                        <button
                          type="button"
                          onClick={(e) => handleDelete(e, doc.doc_id)}
                          className="px-2.5 py-1 rounded-lg bg-rose-600 hover:bg-rose-700 text-white text-[11px] font-semibold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-rose-500"
                        >
                          Delete
                        </button>
                        <button
                          type="button"
                          onClick={handleCancelDelete}
                          className="px-2.5 py-1 rounded-lg bg-white border border-slate-200 hover:bg-slate-100 text-slate-700 text-[11px] font-semibold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
                        >
                          Cancel
                        </button>
                      </span>
                    </div>
                  )}
                </div>
              );
            })
          ) : (
            <div className="text-center py-10 text-slate-400">
              <FileText className="w-8 h-8 mx-auto mb-2 opacity-30 text-slate-400" />
              <p className="text-xs font-medium">No documents indexed</p>
              <p className="text-[11px] text-slate-400 mt-0.5">Upload a PDF above to begin querying.</p>
            </div>
          )}
        </div>

        {/* Footer Status */}
        <div className="mt-3 pt-3 border-t border-slate-100 shrink-0 text-[11px] text-slate-500 flex items-center justify-between font-medium">
          <span>Local Document Store</span>
          <span className="text-emerald-600 font-semibold flex items-center gap-1">
            <span className="w-1.5 h-1.5 rounded-full bg-emerald-500" />
            Instant Caching Active
          </span>
        </div>
      </div>
    </div>
  );
}
