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
        className="btn btn-emerald w-full shrink-0"
      >
        <Plus className="w-4 h-4" />
        New chat
      </button>

      {sessionsLoading ? (
        <p className="text-xs text-slate-500 text-center py-4">Loading chats…</p>
      ) : sessions.length === 0 ? (
        <div className="ui-empty">
          <MessageSquare className="ui-empty-icon" />
          <p className="ui-empty-title">No saved chats yet</p>
          <p className="ui-empty-hint">
            Turn on Agent mode and ask something — the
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
                className={`ui-row ui-row-emerald group ${
                  isActive ? 'ui-row-active-emerald' : ''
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
                  <p className="text-[11px] text-slate-500 mt-0.5">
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
                  className="text-slate-300 hover:text-rose-600 transition-colors shrink-0 mt-0.5 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-rose-500 rounded-lg p-1.5 disabled:opacity-40"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
            );
          })}
        </div>
      )}

      <p className="text-[11px] text-slate-500 leading-relaxed shrink-0">
        Chats are saved on the server. Without a database configured they
        live in memory and are lost when the server restarts.
      </p>
    </div>
  );
}
