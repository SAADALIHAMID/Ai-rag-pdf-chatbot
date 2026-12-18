import React, { useState, useEffect } from 'react';
import { X, FileText, UploadCloud } from 'lucide-react';
import Header from './components/Header';
import FileUploader from './components/FileUploader';
import ResearchPanel from './components/ResearchPanel';
import CVAnalyzerPanel from './components/CVAnalyzerPanel';
import ScraperPanel from './components/ScraperPanel';
import ChatSessionsPanel from './components/ChatSessionsPanel';
import HistoryPanel from './components/HistoryPanel';
import ChatWindow from './components/ChatWindow';
import CitationDrawer from './components/CitationDrawer';
import SummaryPanel from './components/SummaryPanel';
import { TasksProvider } from './tasks';
import { TaskToasts, TaskCenterButton } from './components/TaskCenter';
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
  // Sidebar tab: uploaded documents, the web research agent (Phase 3),
  // the CV Analyzer (Phase 5a), the batch website scraper (Scraper
  // Agents), saved chat sessions (general chat + sessions), or the
  // saved history of every agent run (multi-agent parallel sessions).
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
    <TasksProvider navigateTab={setSidebarTab}>
    {/* Height comes from .app-shell in index.css (100vh fallback,
        100dvh where supported) — h-screen/100vh cut the chat input
        off behind the mobile browser chrome. w-full, not w-screen:
        100vw includes the scrollbar width on mobile and shifted the
        whole layout right. */}
    <div className="w-full app-shell text-slate-900 flex flex-col overflow-hidden relative font-sans bg-grid-pattern selection:bg-indigo-500 selection:text-white">
      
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

      {/* Main Full-Viewport Workstation Area.
          Stacking (bug 11 Dec 2026, Saad's phone screenshot): this
          container is relative + z-index, so it forms a stacking
          context — the mobile slide-over (z-40) and backdrop (z-30)
          inside it can never paint above the Header (relative z-30,
          a root-level sibling). The header covered the top ~56px of
          the open slide-over, hiding the whole first tab row
          (Documents / Research / CV Analyzer), and stayed undimmed.
          Fix: while the sidebar is open on phones, raise THIS
          container above the header (max-lg:z-40). Safe because the
          chat area sits geometrically below the header and never
          overlaps it; the root-level citation drawer, summary panel
          and task toasts are z-50, so they still paint above. When
          the sidebar is closed the original z-10 stacking is kept,
          so desktop and the closed mobile state are unchanged. */}
      <div className={`flex-1 flex overflow-hidden p-2 sm:p-4 gap-2 sm:gap-3.5 relative z-10 ${isSidebarOpen ? 'max-lg:z-40' : ''}`}>

        {/* Mobile sidebar backdrop — closes the overlay panel.
            Paints above the header too (see stacking note above), so
            the whole screen dims and tapping anywhere outside the
            panel — header included — closes it. */}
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
            Mobile: slide-over panel above the chat (chat stays usable).
            The slide-over is 100dvh tall, anchored at the top — inset-y-0
            (100vh) ran under the mobile browser chrome, so the sidebar
            footer sat below the visible area. */}
        <aside
          aria-label="Documents panel"
          className={`transition-all duration-300 ease-in-out flex flex-col gap-3.5 min-h-0 ${
            isSidebarOpen
              ? 'w-80 lg:w-[350px] shrink-0 max-lg:fixed max-lg:top-0 max-lg:h-dvh max-lg:left-0 max-lg:z-40 max-lg:w-[86vw] max-lg:max-w-[340px] max-lg:bg-slate-50 max-lg:p-3 max-lg:pt-[max(0.75rem,env(safe-area-inset-top,0px))] max-lg:shadow-2xl'
              : 'w-0 -ml-4 opacity-0 pointer-events-none max-lg:hidden'
          }`}
        >
          {/* Mobile-only close row. Once the slide-over paints above
              the header, the header's X is under the dimmed backdrop,
              so the panel needs its own explicit close button. Hidden
              on desktop, where the sidebar is an inline column and the
              header toggle stays reachable. */}
          <div className="lg:hidden flex items-center justify-between shrink-0 -mb-1">
            <span className="text-[11px] font-bold uppercase tracking-wider text-slate-400">
              Menu
            </span>
            <button
              type="button"
              onClick={() => setIsSidebarOpen(false)}
              aria-label="Close menu"
              className="btn-icon border border-slate-200 bg-white shadow-sm"
            >
              <X className="w-5 h-5" />
            </button>
          </div>

          {/* Sidebar tab switcher: Documents | Research | CV Analyzer | Scraper | Chats | History
              — each tab has its own accent gradient when active.
              Two rows of three: six text tabs in one flex row cannot
              fit a 320–350px sidebar (flex items refuse to shrink below
              their min-content width, so the row overflowed right and
              the last tab — History — was clipped behind the chat card,
              while "CV Analyzer" wrapped onto two lines). A 3-column
              grid keeps every tab visible on one line at any width. */}
          <div className="grid grid-cols-3 gap-1 rounded-xl bg-white/85 backdrop-blur border border-slate-200/70 shadow-sm p-1 shrink-0" role="tablist" aria-label="Sidebar">
            {[
              { id: 'documents', label: 'Documents', active: 'bg-gradient-to-r from-indigo-500 to-violet-500 text-white shadow-md shadow-indigo-200' },
              { id: 'research', label: 'Research', active: 'bg-gradient-to-r from-sky-500 to-cyan-500 text-white shadow-md shadow-sky-200' },
              { id: 'cv', label: 'CV Analyzer', active: 'bg-gradient-to-r from-fuchsia-500 to-pink-500 text-white shadow-md shadow-fuchsia-200' },
              { id: 'scraper', label: 'Scraper', active: 'bg-gradient-to-r from-rose-500 to-red-500 text-white shadow-md shadow-rose-200' },
              { id: 'chats', label: 'Chats', active: 'bg-gradient-to-r from-emerald-500 to-teal-500 text-white shadow-md shadow-emerald-200' },
              { id: 'history', label: 'History', active: 'bg-gradient-to-r from-amber-500 to-orange-500 text-white shadow-md shadow-amber-200' },
            ].map((tab) => (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={sidebarTab === tab.id}
                onClick={() => {
                  setSidebarTab(tab.id);
                  // On phones the agent workspace is the centre pane:
                  // close the slide-over so Research / CV / Scraper /
                  // History actually show instead of hiding behind it.
                  // Documents/Chats keep it open (upload + sessions
                  // live in the sidebar).
                  if (
                    typeof window !== 'undefined' &&
                    window.innerWidth < 1024 &&
                    !['documents', 'chats'].includes(tab.id)
                  ) {
                    setIsSidebarOpen(false);
                  }
                }}
                className={`min-w-0 px-1 py-2 rounded-lg text-xs font-semibold whitespace-nowrap truncate transition-all duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 active:scale-[0.98] ${
                  sidebarTab === tab.id
                    ? tab.active
                    : 'text-slate-500 hover:text-slate-800 hover:bg-slate-100/80'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>

          {/* Panel area — the ONE scroll container for the sidebar.
              Bug (10 Dec 2026, Saad's screenshot): the aside had no
              overflow and no min-h-0, so tall panel content (CV score
              + fixes + rebuilt-CV button) was cut off below the fold
              with no way to reach it. The tab switcher above stays
              fixed (shrink-0); this area scrolls by wheel, touch and
              drag on desktop and in the mobile slide-over. Panels that
              already scroll internally (Scraper, History) keep their
              own scroller inside this one — no content is clipped.
              Bottom padding (56px + iPhone safe area) is scrollable
              space, so the last content — e.g. the Documents footer —
              can scroll up clear of the floating Tasks button, which
              sits fixed over the sidebar's bottom-left corner. */}
          <div className="flex-1 min-h-0 overflow-y-auto pr-0.5 pb-[calc(3.5rem_+_env(safe-area-inset-bottom,0px))]">
          {/* Sidebar always shows the upload area + uploaded files
              (except Chats sessions), so the file is never hidden
              when an agent tab is open. The agent workspace itself
              renders in the CENTRE pane (below) — before 18 Dec the
              centre always showed the old Documents answer while
              Research/CV/Scraper forms sat in the sidebar, which
              looked broken in Saad's demo recording. */}
          {sidebarTab === 'chats' ? (
            <ChatSessionsPanel
              sessions={chatSessions}
              sessionsLoading={chatSessionsLoading}
              activeSessionId={activeSessionId}
              onSelectSession={handleSelectSession}
              onNewSession={() => handleSelectSession(null)}
              onDeleteSession={handleDeleteSession}
            />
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
          </div>
        </aside>

        {/* Center/Right Column: the active agent's workspace.
            Documents/Chats = chat; Research/CV/Scraper/History get
            their own full centre pane that scrolls top to bottom,
            so switching tabs never leaves a stale Documents answer
            on screen. ChatWindow stays mounted (hidden) so chat
            state survives tab switches. */}
        <main className="main-card flex-1 flex flex-col min-w-0 min-h-0 bg-white rounded-2xl border border-slate-200/90 shadow-lg shadow-indigo-100/70 overflow-hidden relative">
          {/* Uploaded-file bar: always visible above the chat, so
              the active file (or the lack of one) is obvious even
              when the sidebar is closed on a phone. */}
          {['documents', 'chats'].includes(sidebarTab) && (
            <div className="shrink-0 flex items-center gap-2 px-3 sm:px-4 py-2 border-b border-slate-100 bg-indigo-50/60">
              <FileText className="w-4 h-4 text-indigo-600 shrink-0" />
              <span className="text-xs font-semibold text-slate-700 truncate min-w-0 flex-1">
                {activeDocObj
                  ? `Uploaded file: ${activeDocObj.filename}`
                  : 'No file uploaded yet — upload a PDF to ask questions about it'}
              </span>
              <button
                type="button"
                onClick={() => {
                  setSidebarTab('documents');
                  setIsSidebarOpen(true);
                }}
                className="shrink-0 inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-700 text-white text-xs font-semibold shadow-sm transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
              >
                <UploadCloud className="w-3.5 h-3.5" />
                {activeDocObj ? 'Change file' : 'Upload file'}
              </button>
            </div>
          )}

          <div
            className={
              ['documents', 'chats'].includes(sidebarTab)
                ? 'flex-1 min-h-0 flex flex-col'
                : 'hidden'
            }
          >
            <ChatWindow
              activeDoc={activeDoc}
              activeDocName={activeDocObj?.filename || 'No document uploaded yet'}
              onOpenCitations={handleOpenCitations}
              isSidebarOpen={isSidebarOpen}
              onToggleSidebar={() => setIsSidebarOpen(!isSidebarOpen)}
              onSummarize={setSummaryDoc}
              activeSessionId={activeSessionId}
              onSessionActivity={handleSessionActivity}
              onNewSession={() => handleSelectSession(null)}
            />
          </div>

          {!['documents', 'chats'].includes(sidebarTab) && (
            <div className="flex-1 min-h-0 overflow-y-auto">
              <div className="w-full max-w-3xl mx-auto p-3 sm:p-5 pb-[calc(4rem_+_env(safe-area-inset-bottom,0px))]">
                {sidebarTab === 'research' && <ResearchPanel />}
                {sidebarTab === 'cv' && <CVAnalyzerPanel />}
                {sidebarTab === 'scraper' && (
                  <ScraperPanel onSelectDoc={setActiveDoc} />
                )}
                {sidebarTab === 'history' && <HistoryPanel />}
              </div>
            </div>
          )}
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

      {/* Global task center: completion toasts + floating task list.
          Mounted once at app level so a toast can fire while the user
          is on any tab — this is the "reports back when done" part.
          On phones the floating Tasks button is hidden while the
          sidebar slide-over is open: the button sits fixed at the
          bottom-left, i.e. on top of the slide-over, covering the
          sidebar footer and the last History entry. The user closes
          the panel to reach Tasks again. */}
      <TaskToasts />
      <div className={isSidebarOpen ? 'max-lg:hidden' : ''}>
        <TaskCenterButton />
      </div>
    </div>
    </TasksProvider>
  );
}
