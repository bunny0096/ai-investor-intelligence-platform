import { useEffect, useState } from "react";
import { api, DashboardSummary } from "../services/api";

export default function Dashboard() {
  const [data, setData] = useState<DashboardSummary | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.dashboard().then(setData).catch((e) => setError(String(e)));
  }, []);

  if (error) return <p role="alert">{error}</p>;
  if (!data) return <p>Loading dashboard…</p>;

  return (
    <section>
      <h1>Dashboard</h1>
      <ul>
        <li>Companies: {data.companies}</li>
        <li>Documents: {data.documents}</li>
        <li>KPIs: {data.kpis}</li>
      </ul>
    </section>
  );
}
