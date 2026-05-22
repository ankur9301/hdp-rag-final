import { formatTimestamp } from "../lib/date";

export default function MessageList({ messages, isLoading }) {
  if (messages.length === 0) {
    return (
      <div className="message-list empty-state">
        Select a session or click <strong>New Chat</strong> to begin.
      </div>
    );
  }

  return (
    <div className="message-list">
      {messages.map((message) => (
        <div key={message.message_id} className={`message ${message.role}`}>
          <div className="message-role">{message.role}</div>
          <div className="message-content">{message.content}</div>
          <div className="message-time">{formatTimestamp(message.created_at)}</div>
        </div>
      ))}
      {isLoading && <div className="message assistant">Assistant is thinking...</div>}
    </div>
  );
}
