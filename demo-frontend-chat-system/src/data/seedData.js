export const DEMO_USERS = [
  { user_id: "alice_demo", label: "Alice Demo" },
  { user_id: "bob_demo", label: "Bob Demo" },
];

export const SEEDED_SESSIONS = [
  {
    session_id: "4ba8a504-6e53-4af0-aed8-1e2a445ff101",
    user_id: "alice_demo",
    title: "Morning nausea",
    created_at: "2026-04-15T09:00:00.000Z",
  },
  {
    session_id: "4ba8a504-6e53-4af0-aed8-1e2a445ff102",
    user_id: "alice_demo",
    title: "Prenatal vitamins",
    created_at: "2026-04-15T15:30:00.000Z",
  },
  {
    session_id: "4ba8a504-6e53-4af0-aed8-1e2a445ff103",
    user_id: "alice_demo",
    title: "Blood pressure follow-up",
    created_at: "2026-04-16T13:00:00.000Z",
  },
  {
    session_id: "7cb2d44f-e2ec-4f2d-b02d-d56c58fca201",
    user_id: "bob_demo",
    title: "Postpartum headache",
    created_at: "2026-04-14T18:15:00.000Z",
  },
  {
    session_id: "7cb2d44f-e2ec-4f2d-b02d-d56c58fca202",
    user_id: "bob_demo",
    title: "C-section recovery",
    created_at: "2026-04-16T08:45:00.000Z",
  },
];

export const SEEDED_MESSAGES = [
  {
    message_id: "79a1e616-f6c7-453e-b102-110000000001",
    session_id: "4ba8a504-6e53-4af0-aed8-1e2a445ff101",
    role: "user",
    content: "I feel nauseous in the morning. Is that common in early pregnancy?",
    created_at: "2026-04-15T09:01:00.000Z",
  },
  {
    message_id: "79a1e616-f6c7-453e-b102-110000000002",
    session_id: "4ba8a504-6e53-4af0-aed8-1e2a445ff101",
    role: "assistant",
    content:
      "Morning nausea can be common in early pregnancy, but persistent vomiting, dehydration, or inability to keep fluids down should be checked by a clinician.",
    created_at: "2026-04-15T09:01:10.000Z",
  },
  {
    message_id: "79a1e616-f6c7-453e-b102-110000000003",
    session_id: "4ba8a504-6e53-4af0-aed8-1e2a445ff102",
    role: "user",
    content: "Can I take prenatal vitamins at night instead of in the morning?",
    created_at: "2026-04-15T15:31:00.000Z",
  },
  {
    message_id: "79a1e616-f6c7-453e-b102-110000000004",
    session_id: "4ba8a504-6e53-4af0-aed8-1e2a445ff102",
    role: "assistant",
    content:
      "Many people tolerate prenatal vitamins better at night or with food, but you should confirm specific supplement plans with your clinician.",
    created_at: "2026-04-15T15:31:12.000Z",
  },
  {
    message_id: "79a1e616-f6c7-453e-b102-110000000005",
    session_id: "4ba8a504-6e53-4af0-aed8-1e2a445ff103",
    role: "user",
    content: "My blood pressure was 142 over 92 yesterday. Should I worry?",
    created_at: "2026-04-16T13:01:00.000Z",
  },
  {
    message_id: "79a1e616-f6c7-453e-b102-110000000006",
    session_id: "4ba8a504-6e53-4af0-aed8-1e2a445ff103",
    role: "assistant",
    content:
      "Elevated blood pressure in pregnancy can be important to assess, especially with headache, vision changes, or swelling, so contacting your care team is a good idea.",
    created_at: "2026-04-16T13:01:14.000Z",
  },
  {
    message_id: "79a1e616-f6c7-453e-b102-110000000007",
    session_id: "7cb2d44f-e2ec-4f2d-b02d-d56c58fca201",
    role: "user",
    content: "I have a headache 5 days after delivery. Is that normal?",
    created_at: "2026-04-14T18:16:00.000Z",
  },
  {
    message_id: "79a1e616-f6c7-453e-b102-110000000008",
    session_id: "7cb2d44f-e2ec-4f2d-b02d-d56c58fca201",
    role: "assistant",
    content:
      "Postpartum headaches can happen for many reasons, but severe headache, high blood pressure, neurologic symptoms, or worsening pain should prompt urgent medical evaluation.",
    created_at: "2026-04-14T18:16:17.000Z",
  },
  {
    message_id: "79a1e616-f6c7-453e-b102-110000000009",
    session_id: "7cb2d44f-e2ec-4f2d-b02d-d56c58fca202",
    role: "user",
    content: "What are warning signs after a C-section that need urgent care?",
    created_at: "2026-04-16T08:46:00.000Z",
  },
  {
    message_id: "79a1e616-f6c7-453e-b102-110000000010",
    session_id: "7cb2d44f-e2ec-4f2d-b02d-d56c58fca202",
    role: "assistant",
    content:
      "Urgent warning signs can include fever, worsening incision redness or drainage, heavy bleeding, chest pain, trouble breathing, or severe pain, and those symptoms should be evaluated promptly.",
    created_at: "2026-04-16T08:46:15.000Z",
  },
];
