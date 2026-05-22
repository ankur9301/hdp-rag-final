import { API_BASE_URL } from "../config";

async function request(path, options = {}) {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
    ...options,
  });

  if (!response.ok) {
    const message = await response.text();
    throw new Error(message || `Request failed: ${path}`);
  }

  return response.json();
}

export function initializeStorage() {
  return Promise.resolve();
}

export async function listUsers() {
  const data = await request("/demo/users");
  return data.users || [];
}

export async function createUser(fullName) {
  const data = await request("/demo/users", {
    method: "POST",
    body: JSON.stringify({ full_name: fullName }),
  });
  return data.user;
}

export async function listSessions(userId) {
  const data = await request(`/demo/sessions/${encodeURIComponent(userId)}`);
  return data.sessions || [];
}

export async function listMessages(sessionId, userId = "") {
  const query = userId ? `?user_id=${encodeURIComponent(userId)}` : "";
  const data = await request(`/demo/messages/${encodeURIComponent(sessionId)}${query}`);
  return (data.messages || []).map((message, index) => ({
    message_id: `${sessionId}-${index}`,
    session_id: sessionId,
    role: message.role,
    content: message.content,
    created_at: message.created_at || new Date().toISOString(),
  }));
}

export async function createSession({ userId }) {
  const data = await request("/demo/sessions", {
    method: "POST",
    body: JSON.stringify({ user_id: userId }),
  });
  return data.session;
}

export async function saveMessage() {
  // The backend persists the user/assistant pair after /ask.
  return null;
}

export async function maybeUpdateSessionTitle() {
  return null;
}
