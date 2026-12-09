import React, { useState } from 'react';
import { MessageSquare, Plus, Trash2 } from 'lucide-react';

/**
 * Saved chat sessions (general chat + sessions).
 *
 * Lists every agent-mode conversation: click one to reopen its
 * history, "New chat" to start fresh, trash to delete it. The panel
 * itself holds no data — App owns the list and reloads it after any
 * change.
 */
export default function ChatSessionsPanel({
  sessions,
  sessionsLoading,
  activeSessionId,
  onSelectSession,
  onNewSession,
  onDeleteSession,
}) {
  const [deletingId, setDeletingId] = useState(null);

  const handleDelete = async (e, sessionId) => {
    e.stopPropagation();
    setDeletingId(sessionId);
    try {
      await onDeleteSession(sessionId);
    } finally {
      setDeletingId(null);
    }
  };

  const formatTime = (iso) => {
    if (!iso) return '';
    try {
      return new Date(iso).toLocaleDateString([], {
        day: 'numeric',
        month: 'short',
        hour: '2-digit',
        minute: '2-digit',
      });
    } catch {
      return '';
    }
  };

  return (
    <div className="flex flex-col gap-3 min-h-0 flex-1">
      <button
        type="button"
        onClick={onNewSession}
        className="flex items-center justify-center gap-2 w-full px-3 py-2 rounded-xl bg-gradient-to-r from-emerald-500 to-teal-500 text-white text-sm font-semibold shadow-md shadow-emerald-200 hover:from-emerald-600 hover:to-teal-600 transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-emerald-500 shrink-0"
      >
        <Plus className="w-4 h-4" />
        New chat
      </button>

      {sessionsLoading ? (
        <p className="text-xs text-slate-400 text-center py-4">Loading chats…</p>
      ) : sessions.length === 0 ? (
        <div className="rounded-xl border border-dashed border-slate-300 p-4 text-center">
          <MessageSquare className="w-5 h-5 text-slate-300 mx-auto mb-2" />
          <p className="text-xs text-slate-500 leading-relaxed">
            No saved chats yet. Turn on Agent mode and ask something — the
            conversation will be saved here and you can reopen it anytime.
          </p>
        </div>
      ) : (
        <div className="flex flex-col gap-1.5 overflow-y-auto min-h-0 pr-0.5">
          {sessions.map((session) => {
            const isActive = session.id === activeSessionId;
            return (
              <div
                key={session.id}
                role="button"
                tabIndex={0}
                onClick={() => onSelectSession(session.id)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') onSelectSession(session.id);
                }}
                className={`group flex items-start gap-2 px-3 py-2.5 rounded-xl border cursor-pointer transition-colors ${
                  isActive
                    ? 'bg-gradient-to-r from-emerald-50 to-teal-50 border-emerald-200'
                    : 'bg-white border-slate-200/80 hover:border-emerald-200 hover:bg-emerald-50/40'
                }`}
              >
                <MessageSquare
                  className={`w-4 h-4 mt-0.5 shrink-0 ${
                    isActive ? 'text-emerald-600' : 'text-slate-400'
                  }`}
                />
                <div className="flex-1 min-w-0">
                  <p
                    className={`text-xs font-semibold truncate ${
                      isActive ? 'text-emerald-800' : 'text-slate-700'
                    }`}
                  >
                    {session.title || 'New chat'}
                  </p>
                  <p className="text-[11px] text-slate-400 mt-0.5">
                    {session.message_count || 0} messages
                    {session.updated_at ? ` · ${formatTime(session.updated_at)}` : ''}
                  </p>
                </div>
                <button
                  type="button"
                  onClick={(e) => handleDelete(e, session.id)}
                  disabled={deletingId === session.id}
                  aria-label={`Delete chat ${session.title || session.id}`}
                  title="Delete this chat"
                  className="text-slate-300 hover:text-rose-600 transition-colors shrink-0 mt-0.5 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-rose-500 rounded p-0.5 disabled:opacity-40"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
            );
          })}
        </div>
      )}

      <p className="text-[11px] text-slate-400 leading-relaxed shrink-0">
        Chats are saved on the server. Without a database configured they
        live in memory and are lost when the server restarts.
      </p>
    </div>
  );
}
