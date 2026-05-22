import { API_BASE_URL } from "../config";

export async function askBackend({ userId, sessionId, question, useContext = false }) {
  const response = await fetch(`${API_BASE_URL}/ask`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      user_id: userId,
      session_id: sessionId,
      question,
      use_context: useContext,
    }),
  });

  if (!response.ok) {
    const message = await response.text();
    throw new Error(message || "Backend request failed");
  }

  return response.json();
}
