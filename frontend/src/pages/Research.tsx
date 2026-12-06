import { useState } from "react";
import { api, ResearchResponse } from "../services/api";

export default function Research() {
  const [question, setQuestion] = useState("");
  const [result, setResult] = useState<ResearchResponse | null>(null);
  const [loading, setLoading] = useState(false);

  const onAsk = async () => {
    if (!question.trim()) return;
    setLoading(true);
    try {
      const res = await api.research({ question });
      setResult(res);
    } finally {
      setLoading(false);
    }
  };

  return (
    <section>
      <h1>Investor Research (RAG)</h1>
      <textarea
        value={question}
        onChange={(e) => setQuestion(e.target.value)}
        placeholder="What was Apple's gross margin trajectory over 2023-2024?"
      />
      <button onClick={onAsk} disabled={loading}>
        {loading ? "Searching…" : "Ask"}
      </button>

      {result && (
        <article>
          <h2>Answer</h2>
          <p>{result.answer}</p>
          <h3>Citations</h3>
          <ul>
            {result.citations.map((c, i) => (
              <li key={i}>
                <strong>{c.source}</strong> (score {c.score.toFixed(2)}): {c.text}
              </li>
            ))}
          </ul>
        </article>
      )}
    </section>
  );
}
