import { formatTimestamp } from "../lib/date";

export default function Sidebar({
  currentUserId,
  sessions,
  activeSessionId,
  onNewChat,
  onSelectSession,
  onLogout,
}) {
  return (
    <aside className="sidebar">
      <div className="sidebar-header">
        <div>
          <div className="sidebar-label">Logged in as</div>
          <div className="sidebar-user">{currentUserId}</div>
        </div>
        <button className="secondary-button" onClick={onLogout}>
          Logout
        </button>
      </div>

      <button className="new-chat-button" onClick={onNewChat}>
        New Chat
      </button>

      <div className="session-list">
        {sessions.length === 0 ? (
          <div className="empty-state">No sessions yet for this user.</div>
        ) : (
          sessions.map((session) => (
            <button
              key={session.session_id}
              className={`session-item ${
                activeSessionId === session.session_id ? "active" : ""
              }`}
              onClick={() => onSelectSession(session.session_id)}
            >
              <div className="session-title">{session.title}</div>
              <div className="session-meta">
                {formatTimestamp(session.created_at)}
              </div>
            </button>
          ))
        )}
      </div>
    </aside>
  );
}
