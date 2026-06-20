import React, { useState, useEffect } from 'react';
import './index.css';

function App() {
  const [events, setEvents] = useState([]);
  const [connected, setConnected] = useState(false);

  useEffect(() => {
    // Connect to the FastAPI WebSocket running on port 8000
    const wsUrl = `ws://localhost:8000/ws/live-feed`;
    const ws = new WebSocket(wsUrl);

    ws.onopen = () => {
      console.log('Connected to SentinelAI Live Feed');
      setConnected(true);
    };

    ws.onmessage = (event) => {
      const data = JSON.parse(event.data);
      // Keep only the 50 most recent events to prevent browser lag
      setEvents((prev) => [data, ...prev].slice(0, 50));
    };

    ws.onclose = () => {
      setConnected(false);
      console.log('Disconnected from Live Feed');
    };

    return () => ws.close();
  }, []);

  const handleCopyJSON = (evt) => {
    navigator.clipboard.writeText(JSON.stringify(evt, null, 2));
    // Optional: could show a brief toast message here
  };

  const handleDownloadJSON = (evt) => {
    const dataStr = "data:text/json;charset=utf-8," + encodeURIComponent(JSON.stringify(evt, null, 2));
    const downloadAnchorNode = document.createElement('a');
    downloadAnchorNode.setAttribute("href", dataStr);
    downloadAnchorNode.setAttribute("download", `anomaly_${evt.service_id}_${new Date(evt.timestamp).getTime()}.json`);
    document.body.appendChild(downloadAnchorNode);
    downloadAnchorNode.click();
    downloadAnchorNode.remove();
  };

  return (
    <div className="dashboard-container">
      <header className="header">
        <h1 className="title">SentinelAI 🛡️</h1>
        <div className="status-badge">
          <div className={connected ? "pulse" : ""} style={{ backgroundColor: connected ? 'var(--accent-green)' : 'var(--accent-red)' }}></div>
          {connected ? 'Live Stream Active' : 'Connecting to Core...'}
        </div>
      </header>

      <div className="grid">
        {events.length === 0 ? (
          <div className="empty-state">
            <span className="empty-icon">📡</span>
            <p>Awaiting telemetry signals from the Kafka pipeline...</p>
            <p style={{fontSize: '0.9rem', opacity: 0.6}}>Try running the Python anomaly injection command!</p>
          </div>
        ) : (
          events.map((evt, idx) => {
            // Determine if it's an anomaly based on score or explicit flags
            const isAnomaly = evt.anomaly_score > 0.5 || evt.event_type === 'cpu_spike' || evt.event_type === 'anomaly';
            
            return (
              <div key={idx} className={`card ${isAnomaly ? 'anomaly' : ''}`} style={{animationDelay: `${Math.min(idx * 0.05, 0.5)}s`}}>
                <div className="card-header">
                  <div className="service-name">{evt.service_id || 'Unknown Service'}</div>
                  <div className="timestamp">{new Date(evt.timestamp).toLocaleTimeString()}</div>
                </div>

                <div className="metric-row">
                  <span className="metric-label">Event Type</span>
                  <span className="metric-value">{evt.event_type || 'system_log'}</span>
                </div>
                
                <div className="metric-row">
                  <span className="metric-label">Anomaly Score</span>
                  <span className={`metric-value ${isAnomaly ? 'value-high' : ''}`}>
                    {evt.anomaly_score !== undefined ? `${(evt.anomaly_score * 100).toFixed(1)}%` : 'N/A'}
                  </span>
                </div>

                {evt.details && (
                  <div className="log-box">
                    {typeof evt.details === 'string' ? evt.details : JSON.stringify(evt.details, null, 2)}
                  </div>
                )}

                {evt.model_version && (
                  <div className="model-tag">🧠 Evaluated by: {evt.model_version}</div>
                )}

                {/* Export Options */}
                <div className="card-actions">
                  <button className="action-btn" onClick={() => handleCopyJSON(evt)}>
                    📋 Copy JSON
                  </button>
                  <button className="action-btn" onClick={() => handleDownloadJSON(evt)}>
                    📥 Download JSON
                  </button>
                </div>
              </div>
            );
          })
        )}
      </div>
    </div>
  );
}

export default App;
