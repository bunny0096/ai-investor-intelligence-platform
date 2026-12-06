import React, { useState } from "react";
import ReactDOM from "react-dom/client";
import Dashboard from "./pages/Dashboard";
import Comparison from "./pages/Comparison";
import Research from "./pages/Research";

type Tab = "dashboard" | "comparison" | "research";

function App() {
  const [tab, setTab] = useState<Tab>("dashboard");
  return (
    <main style={{ fontFamily: "sans-serif", padding: "1rem" }}>
      <nav style={{ display: "flex", gap: "1rem", marginBottom: "1rem" }}>
        <button onClick={() => setTab("dashboard")}>Dashboard</button>
        <button onClick={() => setTab("comparison")}>Comparison</button>
        <button onClick={() => setTab("research")}>Research</button>
      </nav>
      {tab === "dashboard" && <Dashboard />}
      {tab === "comparison" && <Comparison />}
      {tab === "research" && <Research />}
    </main>
  );
}

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
