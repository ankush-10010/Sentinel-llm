import { useCallback, useEffect, useRef, useState } from 'react';
import { WS_LIVE_FEED_URL } from '../api';

const MAX_EVENTS = 80;

export function useLiveFeed() {
  const [events, setEvents] = useState([]);
  const [connected, setConnected] = useState(false);
  const retryRef = useRef(0);
  const timerRef = useRef(null);
  const activeRef = useRef(true);

  const clearEvents = useCallback(() => setEvents([]), []);

  useEffect(() => {
    activeRef.current = true;
    let ws = null;

    const connect = () => {
      if (!activeRef.current) return;
      ws = new WebSocket(WS_LIVE_FEED_URL);

      ws.onopen = () => {
        retryRef.current = 0;
        setConnected(true);
      };

      ws.onmessage = (message) => {
        try {
          const parsed = JSON.parse(message.data);
          setEvents((prev) => [parsed, ...prev].slice(0, MAX_EVENTS));
        } catch {
          // Ignore malformed WS payloads
        }
      };

      ws.onclose = () => {
        setConnected(false);
        if (!activeRef.current) return;
        const delayMs = Math.min(1000 * 2 ** retryRef.current, 15000);
        retryRef.current += 1;
        timerRef.current = window.setTimeout(connect, delayMs);
      };

      ws.onerror = () => {
        ws.close();
      };
    };

    connect();
    return () => {
      activeRef.current = false;
      if (timerRef.current) window.clearTimeout(timerRef.current);
      if (ws) ws.close();
    };
  }, []);

  return { events, connected, clearEvents };
}
