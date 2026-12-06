import { useState } from "react";
import { api, ComparisonRow } from "../services/api";

export default function Comparison() {
  const [tickers, setTickers] = useState("");
  const [rows, setRows] = useState<ComparisonRow[]>([]);
  const [loading, setLoading] = useState(false);

  const onCompare = async () => {
    setLoading(true);
    try {
      const list = tickers.split(",").map((t) => t.trim()).filter(Boolean);
      const res = await api.compare({ tickers: list });
      setRows(res.rows);
    } finally {
      setLoading(false);
    }
  };

  return (
    <section>
      <h1>Cross-Company Comparison</h1>
      <input
        value={tickers}
        onChange={(e) => setTickers(e.target.value)}
        placeholder="AAPL, MSFT"
      />
      <button onClick={onCompare} disabled={loading}>
        {loading ? "Comparing…" : "Compare"}
      </button>

      <table>
        <thead>
          <tr>
            <th>Ticker</th>
            <th>Metric</th>
            <th>Value</th>
            <th>Period</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              <td>{r.ticker}</td>
              <td>{r.metric}</td>
              <td>{r.value}</td>
              <td>{r.period ?? "-"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}
