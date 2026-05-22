import { useState } from "react";

export default function LoginScreen({ demoUsers, onLogin, onCreateUser }) {
  const [username, setUsername] = useState("");

  function submit(event) {
    event.preventDefault();
    const trimmed = username.trim();
    if (!trimmed) return;
    onLogin(trimmed);
  }

  async function createUser() {
    const trimmed = username.trim();
    if (!trimmed) return;
    await onCreateUser(trimmed);
  }

  return (
    <div className="login-screen">
      <form className="login-card" onSubmit={submit}>
        <h1>Medical RAG Demo Chat</h1>
        <p>Choose a Supabase test user or create a new test profile.</p>
        <input
          value={username}
          onChange={(event) => setUsername(event.target.value)}
          placeholder="Enter username"
        />
        <button type="submit">Enter Chat</button>
        <button type="button" className="secondary-button create-user-button" onClick={createUser}>
          Create Test User
        </button>
        <div className="demo-users">
          <strong>Seeded demo users:</strong>
          {demoUsers.map((user) => (
            <button
              key={user.user_id}
              type="button"
              className="secondary-button"
              onClick={() => onLogin(user.user_id)}
            >
              {user.user_id}
            </button>
          ))}
        </div>
      </form>
    </div>
  );
}
