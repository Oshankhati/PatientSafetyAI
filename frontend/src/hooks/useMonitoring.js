import { useCallback, useEffect, useRef, useState } from 'react';
import { loadMonitoringData } from '../services/api';
import { POLL_MS, WS_URL } from '../config';
import {
  playAlertSound,
  isAlertSoundUnlocked,
  readAlertSoundPreference,
  unlockAlertSound,
  writeAlertSoundPreference,
} from '../utils/alertSound';

const EMPTY = { health: null, latency: null, state: null, events: [], patients: [], rooms: [], alerts: [], errors: [] };
const KEY = 'psai.risk-history.v1';
const KEEP_MS = 7 * 86400000, MAX_POINTS = 5000;

const riskPct = s => {
  const v = Number((s?.risk || s?.risk_assessment)?.risk_score);
  return Number.isFinite(v) ? Math.round(v <= 1 ? v * 100 : v) : null;
};
const hasPose = s => Boolean(
  s?.skeleton?.keypoints_normalized?.length
  || s?.skeleton?.keypoints?.length
  || s?.people?.some(person => person?.skeleton?.keypoints_normalized?.length),
);

function loadHistory() {
  try {
    const h = JSON.parse(localStorage.getItem(KEY)) || {}, cut = Date.now() - KEEP_MS;
    return Object.fromEntries(Object.entries(h).map(([k, v]) => [k, v.filter(([t]) => t >= cut)]));
  } catch { return {}; }
}

/**
 * Talks to the FastAPI backend:
 *  - polls /health, /monitor/state, /events/latest, /patients, /rooms
 *  - listens on /ws/monitor so a new frame / fall shows up immediately
 *  - records every live risk score (per patient) for the risk-history charts
 */
export default function useMonitoring(token, onUnauthorized) {
  const [data, setData] = useState(EMPTY);
  const [updated, setUpdated] = useState(null);
  const [ws, setWs] = useState('connecting');
  const [poseAt, setPoseAt] = useState(null);
  const [history, setHistory] = useState(loadHistory);
  const [soundEnabled, setSoundEnabled] = useState(readAlertSoundPreference);
  const [soundUnlocked, setSoundUnlocked] = useState(isAlertSoundUnlocked);
  const [wsNotice, setWsNotice] = useState('');
  const histRef = useRef(history);
  const lastWrite = useRef(0);
  const soundEnabledRef = useRef(soundEnabled);
  const seenAlertIds = useRef(new Set());
  const hadConnection = useRef(false);

  useEffect(() => { soundEnabledRef.current = soundEnabled; }, [soundEnabled]);

  const enableAlertSound = useCallback(async () => {
    try {
      const available = await unlockAlertSound();
      if (!available) {
        setWsNotice('This browser does not support alert audio.');
        return;
      }
      setSoundEnabled(true);
      setSoundUnlocked(true);
      soundEnabledRef.current = true;
      writeAlertSoundPreference(true);
    } catch (error) {
      setWsNotice(`Could not enable alert sound: ${error.message}`);
    }
  }, []);

  const disableAlertSound = useCallback(() => {
    setSoundEnabled(false);
    soundEnabledRef.current = false;
    writeAlertSoundPreference(false);
  }, []);

  const mergeAlert = useCallback(alert => {
    if (!alert?.alert_id) return;
    setData(current => ({
      ...current,
      alerts: [
        alert,
        ...(current.alerts || []).filter(item => item.alert_id !== alert.alert_id),
      ],
    }));
  }, []);

  const record = useCallback(state => {
    if (hasPose(state)) setPoseAt(Date.now());
    const v = riskPct(state), id = state?.patient_id;
    if (v == null || !id) return;
    const h = { ...histRef.current, [id]: [...(histRef.current[id] || []).slice(-(MAX_POINTS - 1)), [Date.now(), v]] };
    histRef.current = h; setHistory(h);
    if (Date.now() - lastWrite.current > 10000) {
      lastWrite.current = Date.now();
      try { localStorage.setItem(KEY, JSON.stringify(h)); } catch { /* storage unavailable */ }
    }
  }, []);

  const refresh = useCallback(async () => {
    try {
      const d = await loadMonitoringData(token);
      if (d.unauthorized) onUnauthorized?.();
      setData(d); setUpdated(new Date()); record(d.state);
    } catch (e) { setData({ ...EMPTY, errors: [e.message || 'Backend unavailable'] }); setUpdated(new Date()); }
  }, [record, token, onUnauthorized]);

  useEffect(() => { refresh(); const id = setInterval(refresh, POLL_MS); return () => clearInterval(id); }, [refresh]);

  useEffect(() => {
    let closed = false, socket, retry, debounce;
    const open = () => {
      try {
        const url = new URL(WS_URL);
        url.searchParams.set('token', token);
        socket = new WebSocket(url);
      } catch { setWs('disconnected'); retry = setTimeout(open, 3000); return; }
      setWs('connecting');
      socket.onopen = () => {
        setWs('connected');
        if (hadConnection.current) {
          setWsNotice('Real-time connection restored.');
          window.setTimeout(() => setWsNotice(''), 5000);
        }
        hadConnection.current = true;
      };
      socket.onmessage = ev => {
        let msg; try { msg = JSON.parse(ev.data); } catch { return; }
        if (msg.type === 'alert_created' && msg.alert) {
          const id = msg.alert.alert_id;
          const isNew = id && !seenAlertIds.current.has(id);
          if (id) seenAlertIds.current.add(id);
          mergeAlert(msg.alert);
          if (isNew && soundEnabledRef.current) {
            try { playAlertSound(msg.alert.event_type); } catch { /* Audio is optional. */ }
          }
        } else if (
          (
            msg.type === 'alert_acknowledged'
            || msg.type === 'alert_resolved'
            || msg.type === 'alert_escalated'
          )
          && msg.alert
        ) {
          mergeAlert(msg.alert);
        } else if (msg.type === 'update' && msg.result) {
          setData(d => ({ ...d, state: msg.result })); record(msg.result);
          clearTimeout(debounce); debounce = setTimeout(refresh, 400); // pick up the newly stored event
        } else if (msg.type === 'snapshot') {
          if (Array.isArray(msg.alerts)) {
            setData(d => ({ ...d, alerts: msg.alerts }));
            msg.alerts.forEach(alert => {
              if (alert.alert_id) seenAlertIds.current.add(alert.alert_id);
            });
          }
          if (msg.result) {
            setData(d => ({ ...d, state: msg.result }));
            record(msg.result);
          }
          refresh();
        }
      };
      socket.onclose = () => {
        if (!closed) {
          setWs('disconnected');
          if (hadConnection.current) {
            setWsNotice('Real-time connection lost. Reconnecting…');
          }
          retry = setTimeout(open, 3000);
        }
      };
      socket.onerror = () => socket.close();
    };
    open();
    return () => { closed = true; clearTimeout(retry); clearTimeout(debounce); socket?.close(); };
  }, [mergeAlert, record, refresh, token]);

  return {
    ...data,
    online: Boolean(data.health),
    updated,
    refresh,
    ws,
    wsNotice,
    poseAt,
    history,
    soundEnabled,
    soundUnlocked,
    enableAlertSound,
    disableAlertSound,
  };
}
