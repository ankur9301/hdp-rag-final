create table if not exists chat_sessions (
  session_id uuid primary key,
  user_id text not null,
  title text not null default 'New Chat',
  created_at timestamptz not null default now()
);

create table if not exists chat_messages (
  message_id uuid primary key,
  session_id uuid not null references chat_sessions(session_id) on delete cascade,
  role text not null check (role in ('user', 'assistant')),
  content text not null,
  created_at timestamptz not null default now()
);

create index if not exists idx_chat_sessions_user_id_created_at
  on chat_sessions (user_id, created_at desc);

create index if not exists idx_chat_messages_session_id_created_at
  on chat_messages (session_id, created_at asc);
