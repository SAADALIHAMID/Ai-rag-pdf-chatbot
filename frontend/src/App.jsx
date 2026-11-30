import React, { useState, useEffect } from 'react';
import Header from './components/Header';
import FileUploader from './components/FileUploader';
import YouTubeSummarizer from './components/YouTubeSummarizer';
import ResearchPanel from './components/ResearchPanel';
import CVAnalyzerPanel from './components/CVAnalyzerPanel';
import ChatSessionsPanel from './components/ChatSessionsPanel';
import HistoryPanel from './components/HistoryPanel';
import ChatWindow from './components/ChatWindow';
import CitationDrawer from './components/CitationDrawer';
import SummaryPanel from './components/SummaryPanel';
import { initSession, checkHealth, fetchDocuments, listChatSessions, deleteChatSession } from './services/api';

export default function App() {
  const [backendHealth, setBackendHealth] = useState(null);
  const [documents, setDocuments] = useState([]);
  // True until the first fetchDocuments() resolves, so the UI can tell
  // "still loading" apart from "loaded and empty" (no flicker).
  const [documentsLoading, setDocumentsLoading] = useState(true);
  const [activeDoc, setActiveDoc] = useState(null);
  // On small screens the sidebar starts closed so the chat is visible;
  // on desktop it starts open.
  const [isSidebarOpen, setIsSidebarOpen] = useState(
    () => typeof window !== 'undefined' && window.innerWidth >= 1024
  );
  const [citationModal, setCitationModal] = useState({
    isOpen: false,
    sources: [],
    retrievalTime: null,
  });
  // Document whose summary panel is open (null = closed).
  const [summaryDoc, setSummaryDoc] = useState(null);
  // Sidebar tab: uploaded documents, the YouTube summarizer (Phase 2),
  // the web research agent (Phase 3), the CV Analyzer (Phase 5a), saved
  // chat sessions (general chat + sessions), or the saved history of
  // every agent run (multi-agent parallel sessions).
  const [sidebarTab, setSidebarTab] = useState('documents');
  // Saved chat sessions: the list, which one is open, and whether the
  // list is still loading. ChatWindow owns the open session's messages;
  // App only tracks the selection so the panel can highlight it.
  const [chatSessions, setChatSessions] = useState([]);
  const [chatSessionsLoading, setChatSessionsLoading] = useState(true);
  const [activeSessionId, setActiveSessionId] = useState(null);

  const loadChatSessions = async () => {
    try {
      const sessions = await listChatSessions();
      setChatSessions(Array.isArray(sessions) ? sessions : []);
    } catch {
      setChatSessions([]);
    } finally {
      setChatSessionsLoading(false);
    }
  };

  const handleSelectSession = (sessionId) => {
    setActiveSessionId(sessionId || null);
  };

  // A message was sent in a session (possibly a brand-new one created
  // by ChatWindow): refresh the list and mark it active. The detail
  // (history) is NOT refetched here — ChatWindow already holds the
  // messages, and a mid-stream refetch would wipe the live answer.
  const handleSessionActivity = async (sessionId) => {
    await loadChatSessions();
    if (sessionId) {
      setActiveSessionId(sessionId);
    }
  };

  const handleDeleteSession = async (sessionId) => {
    try {
      await deleteChatSession(sessionId);
    } catch (e) {
      console.error('Delete chat session failed:', e);
    }
    if (sessionId === activeSessionId) {
      setActiveSessionId(null);
    }
    await loadChatSessions();
  };

  const loadInitialData = async () => {
    await initSession();
    const health = await checkHealth();
    setBackendHealth(health);

    try {
      const docsResp = await fetchDocuments();
      setDocuments(docsResp.documents || []);
      if (docsResp.documents && docsResp.documents.length > 0) {
        setActiveDoc((prev) => prev || docsResp.documents[0].doc_id);
      }
    } finally {
      setDocumentsLoading(false);
    }
  };

  useEffect(() => {
    loadInitialData();
    loadChatSessions();
    const interval = setInterval(async () => {
      const health = await checkHealth();
      setBackendHealth(health);
    }, 15000);
    return () => clearInterval(interval);
  }, []);

  const handleUploadComplete = async (uploadResult) => {
    const docsResp = await fetchDocuments();
    setDocuments(docsResp.documents || []);
    if (uploadResult.doc_id) {
      setActiveDoc(uploadResult.doc_id);
    }
  };

  // A YouTube video finished indexing — refresh the list and make it the
  // active document so the chat can answer questions about the video.
  const handleYoutubeReady = async (docId) => {
    const docsResp = await fetchDocuments();
    setDocuments(docsResp.documents || []);
    if (docId) {
      setActiveDoc(docId);
    }
  };

  const handleOpenCitations = (sources, retrievalTime) => {
    setCitationModal({
      isOpen: true,
      sources: sources || [],
      retrievalTime,
    });
  };

  const handleCloseCitations = () => {
    setCitationModal({
      isOpen: false,
      sources: [],
      retrievalTime: null,
    });
  };

  const activeDocObj = Array.isArray(documents)
    ? documents.find((d) => d && d.doc_id === activeDoc)
    : null;

  return (
    <div className="h-screen w-screen bg-slate-50 text-slate-900 flex flex-col overflow-hidden relative font-sans bg-grid-pattern selection:bg-indigo-500 selection:text-white">
      
      {/* Ambient Top Glow Atmosphere */}
      <div className="ambient-glow" />

      {/* Top Telemetry Header */}
      <Header
        backendHealth={backendHealth}
        activeDoc={activeDoc}
        documents={documents}
        documentsLoading={documentsLoading}
        onSelectDoc={setActiveDoc}
        isSidebarOpen={isSidebarOpen}
        onToggleSidebar={() => setIsSidebarOpen(!isSidebarOpen)}
      />

      {/* Main Full-Viewport Workstation Area */}
      <div className="flex-1 flex overflow-hidden p-3 sm:p-4 gap-3.5 relative z-10">

        {/* Mobile sidebar backdrop — closes the overlay panel */}
        {isSidebarOpen && (
          <button
            type="button"
            aria-label="Close documents panel"
            onClick={() => setIsSidebarOpen(false)}
            className="fixed inset-0 z-30 bg-slate-900/40 lg:hidden"
          />
        )}

        {/* Left Column: Document Ingestion, State & Vector Store Indexes.
            Desktop: inline column that collapses to zero width.
            Mobile: slide-over panel above the chat (chat stays usable). */}
        <aside
          aria-label="Documents panel"
          className={`transition-all duration-300 ease-in-out flex flex-col gap-3.5 ${
            isSidebarOpen
              ? 'w-80 lg:w-[350px] shrink-0 max-lg:fixed max-lg:inset-y-0 max-lg:left-0 max-lg:z-40 max-lg:w-[86vw] max-lg:max-w-[340px] max-lg:bg-slate-50 max-lg:p-3 max-lg:shadow-2xl'
              : 'w-0 -ml-4 opacity-0 pointer-events-none max-lg:hidden'
          }`}
        >
          {/* Sidebar tab switcher: Documents | YouTube | Research | CV Analyzer | Chats | History */}
          <div className="flex rounded-xl bg-slate-200/70 p-1 shrink-0" role="tablist" aria-label="Sidebar">
            {[
              { id: 'documents', label: 'Documents' },
              { id: 'youtube', label: 'YouTube' },
              { id: 'research', label: 'Research' },
              { id: 'cv', label: 'CV Analyzer' },
              { id: 'chats', label: 'Chats' },
              { id: 'history', label: 'History' },
            ].map((tab) => (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={sidebarTab === tab.id}
                onClick={() => setSidebarTab(tab.id)}
                className={`flex-1 px-2 py-1.5 rounded-lg text-xs font-semibold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 ${
                  sidebarTab === tab.id
                    ? 'bg-white text-indigo-700 shadow-sm'
                    : 'text-slate-500 hover:text-slate-700'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>

          {sidebarTab === 'youtube' ? (
            <YouTubeSummarizer
              onSummarize={setSummaryDoc}
              onVideoReady={handleYoutubeReady}
            />
          ) : sidebarTab === 'research' ? (
            <ResearchPanel />
          ) : sidebarTab === 'cv' ? (
            <CVAnalyzerPanel />
          ) : sidebarTab === 'chats' ? (
            <ChatSessionsPanel
              sessions={chatSessions}
              sessionsLoading={chatSessionsLoading}
              activeSessionId={activeSessionId}
              onSelectSession={handleSelectSession}
              onNewSession={() => handleSelectSession(null)}
              onDeleteSession={handleDeleteSession}
            />
          ) : sidebarTab === 'history' ? (
            <HistoryPanel />
          ) : (
            <FileUploader
              onUploadComplete={handleUploadComplete}
              activeDoc={activeDoc}
              onSelectDoc={setActiveDoc}
              documents={documents}
              documentsLoading={documentsLoading}
              onSummarize={setSummaryDoc}
            />
          )}
        </aside>

        {/* Center/Right Column: Fact-Grounding Chat Interface */}
        <main className="flex-1 flex flex-col min-w-0 bg-white rounded-2xl border border-slate-200/90 shadow-sm overflow-hidden relative">
          <ChatWindow
            activeDoc={activeDoc}
            activeDocName={activeDocObj?.filename || 'Uploaded Document'}
            onOpenCitations={handleOpenCitations}
            isSidebarOpen={isSidebarOpen}
            onToggleSidebar={() => setIsSidebarOpen(!isSidebarOpen)}
            onSummarize={setSummaryDoc}
            activeSessionId={activeSessionId}
            onSessionActivity={handleSessionActivity}
            onNewSession={() => handleSelectSession(null)}
          />
        </main>
      </div>

      {/* Slide-over Inspection Citation Drawer */}
      <CitationDrawer
        isOpen={citationModal.isOpen}
        onClose={handleCloseCitations}
        sources={citationModal.sources}
        retrievalTime={citationModal.retrievalTime}
      />

      {/* Document Summary slide-over panel */}
      {summaryDoc && (
        <SummaryPanel doc={summaryDoc} onClose={() => setSummaryDoc(null)} />
      )}
    </div>
  );
}
