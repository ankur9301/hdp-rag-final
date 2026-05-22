import { useState } from "react";

export default function Composer({
  disabled,
  useContext,
  onUseContextChange,
  onSend,
}) {
  const [draft, setDraft] = useState("");

  async function submit(event) {
    event.preventDefault();
    const question = draft.trim();
    if (!question || disabled) return;

    setDraft("");
    await onSend(question);
  }

  return (
    <form className="composer" onSubmit={submit}>
      <input
        value={draft}
        onChange={(event) => setDraft(event.target.value)}
        placeholder={
          disabled
            ? "Create or choose a chat session first"
            : "Type your question"
        }
        disabled={disabled}
      />
      <label className="context-toggle" title="Include profile context such as pregnancy timing and blood pressure">
        <input
          type="checkbox"
          checked={useContext}
          onChange={(event) => onUseContextChange(event.target.checked)}
          disabled={disabled}
        />
        <span>Context</span>
      </label>
      <button type="submit" disabled={disabled || !draft.trim()}>
        Send
      </button>
    </form>
  );
}
