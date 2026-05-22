import Composer from "./Composer";
import MessageList from "./MessageList";

export default function ChatWindow({
  activeSession,
  messages,
  isLoading,
  useContext,
  onUseContextChange,
  onSend,
}) {
  return (
    <section className="chat-window">
      <div className="chat-header">
        <h2>{activeSession ? activeSession.title : "No active chat"}</h2>
        <div className="chat-subtitle">
          {activeSession
            ? `session_id: ${activeSession.session_id}`
            : "Click New Chat to create a session before sending a message."}
        </div>
      </div>

      <MessageList messages={messages} isLoading={isLoading} />
      <Composer
        disabled={!activeSession || isLoading}
        useContext={useContext}
        onUseContextChange={onUseContextChange}
        onSend={onSend}
      />
    </section>
  );
}
