import { DEMO_USERS, SEEDED_MESSAGES, SEEDED_SESSIONS } from "../data/seedData";

const STORAGE_KEYS = {
  users: "demo_users",
  sessions: "chat_sessions",
  messages: "chat_messages",
  seeded: "demo_chat_seeded_v1",
};

function readJson(key, fallback) {
  const raw = window.localStorage.getItem(key);
  return raw ? JSON.parse(raw) : fallback;
}

function writeJson(key, value) {
  window.localStorage.setItem(key, JSON.stringify(value));
}

export function seedMockDatabase() {
  const hasSeeded = window.localStorage.getItem(STORAGE_KEYS.seeded);
  if (hasSeeded) return;

  writeJson(STORAGE_KEYS.users, DEMO_USERS);
  writeJson(STORAGE_KEYS.sessions, SEEDED_SESSIONS);
  writeJson(STORAGE_KEYS.messages, SEEDED_MESSAGES);
  window.localStorage.setItem(STORAGE_KEYS.seeded, "true");
}

export function getDemoUsers() {
  return readJson(STORAGE_KEYS.users, []);
}

export function getSessionsByUser(userId) {
  return readJson(STORAGE_KEYS.sessions, [])
    .filter((session) => session.user_id === userId)
    .sort((a, b) => new Date(b.created_at) - new Date(a.created_at));
}

export function getMessagesBySession(sessionId) {
  return readJson(STORAGE_KEYS.messages, [])
    .filter((message) => message.session_id === sessionId)
    .sort((a, b) => new Date(a.created_at) - new Date(b.created_at));
}

export function insertSession(session) {
  const sessions = readJson(STORAGE_KEYS.sessions, []);
  sessions.push(session);
  writeJson(STORAGE_KEYS.sessions, sessions);
  return session;
}

export function updateSession(sessionId, updates) {
  const sessions = readJson(STORAGE_KEYS.sessions, []).map((session) =>
    session.session_id === sessionId ? { ...session, ...updates } : session,
  );
  writeJson(STORAGE_KEYS.sessions, sessions);
}

export function insertMessage(message) {
  const messages = readJson(STORAGE_KEYS.messages, []);
  messages.push(message);
  writeJson(STORAGE_KEYS.messages, messages);
  return message;
}
