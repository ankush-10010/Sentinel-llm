import { useCallback, useEffect, useState } from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { api } from './api';
import Layout from './components/Layout';
import { useLiveFeed } from './hooks/useLiveFeed';
import ABTestPage from './pages/ABTestPage';
import AnomaliesPage from './pages/AnomaliesPage';
import DashboardPage from './pages/DashboardPage';
import GuardrailsPage from './pages/GuardrailsPage';
import HealingPage from './pages/HealingPage';
import IncidentsPage from './pages/IncidentsPage';
import LogsPage from './pages/LogsPage';
import ServicesPage from './pages/ServicesPage';

export default function App() {
  const { events, connected, clearEvents } = useLiveFeed();
  const [healingState, setHealingState] = useState({ mode: 'shadow', circuit_breaker_open: false });

  const handleStatusChange = useCallback((status) => {
    setHealingState({
      mode: status?.mode || 'shadow',
      circuit_breaker_open: Boolean(status?.circuit_breaker_open),
    });
  }, []);

  useEffect(() => {
    let mounted = true;
    api
      .getHealingStatus()
      .then((s) => {
        if (mounted) handleStatusChange(s);
      })
      .catch(() => {});
    return () => {
      mounted = false;
    };
  }, [handleStatusChange]);

  return (
    <BrowserRouter>
      <Layout
        connected={connected}
        healingMode={healingState.mode}
        cbOpen={healingState.circuit_breaker_open}
      >
        <Routes>
          <Route path="/" element={<Navigate to="/dashboard" replace />} />
          <Route
            path="/dashboard"
            element={<DashboardPage events={events} onClearEvents={clearEvents} />}
          />
          <Route path="/services" element={<ServicesPage />} />
          <Route path="/anomalies" element={<AnomaliesPage />} />
          <Route path="/guardrails" element={<GuardrailsPage />} />
          <Route path="/incidents" element={<IncidentsPage />} />
          <Route
            path="/healing"
            element={<HealingPage onStatusChange={handleStatusChange} />}
          />
          <Route path="/ab-test" element={<ABTestPage />} />
          <Route path="/logs" element={<LogsPage />} />
          <Route path="*" element={<Navigate to="/dashboard" replace />} />
        </Routes>
      </Layout>
    </BrowserRouter>
  );
}
