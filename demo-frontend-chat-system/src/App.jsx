import { useEffect, useMemo, useState } from "react";
import { askBackend } from "./api/chatApi";
import ChatWindow from "./components/ChatWindow";
import LoginScreen from "./components/LoginScreen";
import Sidebar from "./components/Sidebar";
import {
  createUser,
  createSession,
  initializeStorage,
  listMessages,
  listSessions,
  listUsers,
  maybeUpdateSessionTitle,
} from "./storage/storageAdapter";

export default function App() {
  const [demoUsers, setDemoUsers] = useState([]);
  const [currentUserId, setCurrentUserId] = useState("");
  const [sessions, setSessions] = useState([]);
  const [activeSessionId, setActiveSessionId] = useState("");
  const [messages, setMessages] = useState([]);
  const [isLoading, setIsLoading] = useState(false);
  const [useContext, setUseContext] = useState(true);

  useEffect(() => {
    initializeStorage();
    listUsers().then(setDemoUsers);
  }, []);

  useEffect(() => {
    if (!currentUserId) {
      setSessions([]);
      setActiveSessionId("");
      setMessages([]);
      return;
    }

    refreshSessions(currentUserId);
  }, [currentUserId]);

  useEffect(() => {
    if (!activeSessionId) {
      setMessages([]);
      return;
    }

    listMessages(activeSessionId, currentUserId).then(setMessages);
  }, [activeSessionId, currentUserId]);

  const activeSession = useMemo(
    () => sessions.find((session) => session.session_id === activeSessionId) || null,
    [sessions, activeSessionId],
  );

  async function refreshSessions(userId, preferredSessionId = "") {
    const nextSessions = await listSessions(userId);
    setSessions(nextSessions);

    if (preferredSessionId) {
      setActiveSessionId(preferredSessionId);
      return;
    }

    if (!nextSessions.some((session) => session.session_id === activeSessionId)) {
      setActiveSessionId(nextSessions[0]?.session_id || "");
    }
  }

  async function handleLogin(userId) {
    setCurrentUserId(userId);
  }

  async function handleCreateUser(fullName) {
    const user = await createUser(fullName);
    if (!user?.user_id) return;

    const nextUsers = await listUsers();
    setDemoUsers(nextUsers);
    setCurrentUserId(user.user_id);
  }

  function handleLogout() {
    setCurrentUserId("");
  }

  async function handleNewChat() {
    if (!currentUserId) return;
    const session = await createSession({ userId: currentUserId });
    await refreshSessions(currentUserId, session.session_id);
    setMessages([]);
  }

  async function handleSend(question) {
    if (!currentUserId || !activeSessionId) return;

    const existingMessages = await listMessages(activeSessionId, currentUserId);
    const isFirstUserMessage = existingMessages.length === 0;

    if (isFirstUserMessage) {
      await maybeUpdateSessionTitle(activeSessionId, question);
    }

    setMessages([
      ...existingMessages,
      {
        message_id: `pending-${Date.now()}`,
        session_id: activeSessionId,
        role: "user",
        content: question,
        created_at: new Date().toISOString(),
      },
    ]);
    await refreshSessions(currentUserId, activeSessionId);
    setIsLoading(true);

    let requestSucceeded = false;
    try {
      await askBackend({
        userId: currentUserId,
        sessionId: activeSessionId,
        question,
        useContext,
      });

      requestSucceeded = true;
      setMessages(await listMessages(activeSessionId, currentUserId));
    } catch (error) {
      setMessages((current) => [
        ...current,
        {
          message_id: `error-${Date.now()}`,
          session_id: activeSessionId,
          role: "assistant",
          content: `Request failed: ${error.message}`,
          created_at: new Date().toISOString(),
        },
      ]);
    } finally {
      if (requestSucceeded) {
        setMessages(await listMessages(activeSessionId, currentUserId));
      }
      await refreshSessions(currentUserId, activeSessionId);
      setIsLoading(false);
    }
  }

  if (!currentUserId) {
    return (
      <LoginScreen
        demoUsers={demoUsers}
        onLogin={handleLogin}
        onCreateUser={handleCreateUser}
      />
    );
  }

  return (
    <div className="app-shell">
      <Sidebar
        currentUserId={currentUserId}
        sessions={sessions}
        activeSessionId={activeSessionId}
        onNewChat={handleNewChat}
        onSelectSession={setActiveSessionId}
        onLogout={handleLogout}
      />
      <ChatWindow
        activeSession={activeSession}
        messages={messages}
        isLoading={isLoading}
        useContext={useContext}
        onUseContextChange={setUseContext}
        onSend={handleSend}
      />
    </div>
  );
}
