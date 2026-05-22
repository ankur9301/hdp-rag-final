create extension if not exists pgcrypto;

create table if not exists user_profiles (
  user_id text primary key,
  full_name text not null,
  date_of_birth date,
  pregnancy_due_date date,
  gestational_week integer,
  trimester text check (trimester in ('first', 'second', 'third')),
  days_until_due integer,
  bp_systolic integer,
  bp_diastolic integer,
  has_hypertension boolean,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create table if not exists chat_sessions (
  session_id uuid primary key,
  user_id text not null references user_profiles(user_id) on delete cascade,
  title text not null default 'New Chat',
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create table if not exists chat_messages (
  message_id uuid primary key default gen_random_uuid(),
  session_id uuid not null references chat_sessions(session_id) on delete cascade,
  user_id text not null references user_profiles(user_id) on delete cascade,
  role text not null check (role in ('user', 'assistant')),
  content text not null,
  created_at timestamptz not null default now()
);

create index if not exists idx_chat_sessions_user_id_created_at
  on chat_sessions (user_id, created_at desc);

create index if not exists idx_chat_messages_session_id_created_at
  on chat_messages (session_id, created_at asc);

insert into user_profiles (
  user_id, full_name, date_of_birth, pregnancy_due_date,
  gestational_week, trimester, days_until_due,
  bp_systolic, bp_diastolic, has_hypertension
) values
  ('aryan', 'Aryan Demo', '1994-06-10', '2026-06-25', 32, 'third', 56, 146, 94, true),
  ('alice_demo', 'Alice Demo', '1998-02-15', '2026-08-20', 24, 'second', 112, 118, 76, false),
  ('bob_demo', 'Bob Demo', '1996-11-05', '2026-04-20', null, null, -10, 152, 96, true),
  ('user_pregnant_36wk_severe_bp', 'Severe BP Demo', '1997-09-01', '2026-05-28', 36, 'third', 28, 165, 112, true)
on conflict (user_id) do update set
  full_name = excluded.full_name,
  date_of_birth = excluded.date_of_birth,
  pregnancy_due_date = excluded.pregnancy_due_date,
  gestational_week = excluded.gestational_week,
  trimester = excluded.trimester,
  days_until_due = excluded.days_until_due,
  bp_systolic = excluded.bp_systolic,
  bp_diastolic = excluded.bp_diastolic,
  has_hypertension = excluded.has_hypertension,
  updated_at = now();

insert into chat_sessions (session_id, user_id, title, created_at) values
  ('11111111-1111-4111-8111-111111111111', 'aryan', 'Vision changes and vomiting', '2026-04-30T12:00:00Z'),
  ('4ba8a504-6e53-4af0-aed8-1e2a445ff103', 'alice_demo', 'Blood pressure follow-up', '2026-04-16T13:00:00Z'),
  ('7cb2d44f-e2ec-4f2d-b02d-d56c58fca201', 'bob_demo', 'Postpartum headache', '2026-04-14T18:15:00Z')
on conflict (session_id) do update set
  user_id = excluded.user_id,
  title = excluded.title,
  updated_at = now();

insert into chat_messages (message_id, session_id, user_id, role, content, created_at) values
  ('21111111-1111-4111-8111-111111111111', '11111111-1111-4111-8111-111111111111', 'aryan', 'user',
   'I am 32 weeks pregnant and my blood pressure was 146 over 94 yesterday.', '2026-04-30T12:01:00Z'),
  ('21111111-1111-4111-8111-111111111112', '11111111-1111-4111-8111-111111111111', 'aryan', 'assistant',
   'Blood pressure at or above 140 over 90 during pregnancy should be discussed with your clinician, especially with symptoms like headache, vision changes, swelling, nausea, or vomiting.', '2026-04-30T12:01:15Z'),
  ('21111111-1111-4111-8111-111111111113', '11111111-1111-4111-8111-111111111111', 'aryan', 'user',
   'Now I have vomiting and vision issues.', '2026-04-30T12:05:00Z'),
  ('21111111-1111-4111-8111-111111111114', '11111111-1111-4111-8111-111111111111', 'aryan', 'assistant',
   'Vomiting with vision changes can be warning signs in pregnancy. You should contact your care team right away or seek urgent care if symptoms are severe or worsening.', '2026-04-30T12:05:15Z'),
  ('79a1e616-f6c7-453e-b102-110000000005', '4ba8a504-6e53-4af0-aed8-1e2a445ff103', 'alice_demo', 'user',
   'My blood pressure was 142 over 92 yesterday. Should I worry?', '2026-04-16T13:01:00Z'),
  ('79a1e616-f6c7-453e-b102-110000000006', '4ba8a504-6e53-4af0-aed8-1e2a445ff103', 'alice_demo', 'assistant',
   'Elevated blood pressure in pregnancy can be important to assess, especially with headache, vision changes, or swelling, so contacting your care team is a good idea.', '2026-04-16T13:01:14Z'),
  ('79a1e616-f6c7-453e-b102-110000000007', '7cb2d44f-e2ec-4f2d-b02d-d56c58fca201', 'bob_demo', 'user',
   'I have a headache 5 days after delivery. Is that normal?', '2026-04-14T18:16:00Z'),
  ('79a1e616-f6c7-453e-b102-110000000008', '7cb2d44f-e2ec-4f2d-b02d-d56c58fca201', 'bob_demo', 'assistant',
   'Postpartum headaches can happen for many reasons, but severe headache, high blood pressure, neurologic symptoms, or worsening pain should prompt urgent medical evaluation.', '2026-04-14T18:16:17Z')
on conflict (message_id) do nothing;
