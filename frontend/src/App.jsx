import { useCallback, useEffect, useMemo, useState } from 'react';
import Layout from './components/Layout';
import Icon from './components/Icon';
import useMonitoring from './hooks/useMonitoring';
import { buildServices, buildViewModel } from './data/model';
import { DEFAULT_SETTINGS } from './data/defaults';
import Dashboard from './pages/Dashboard';
import Patients from './pages/Patients';
import PatientDetail from './pages/PatientDetail';
import LiveMonitoring from './pages/LiveMonitoring';
import Alerts from './pages/Alerts';
import Events from './pages/Events';
import EventDetail from './pages/EventDetail';
import RoomMonitoring from './pages/RoomMonitoring';
import Analytics from './pages/Analytics';
import Settings from './pages/Settings';
import SystemStatus from './pages/SystemStatus';
import Login from './pages/Login';
import Signup from './pages/Signup';
import {
  apiRequest,
  acknowledgeAlert,
  acknowledgeEvent,
  escalateAlert,
  createTestAlert,
  createTestEscalation,
  loadNotificationSettings,
  loadSettings,
  resolveAlert,
  saveNotificationSettings,
  saveSettings,
  sendTestNotification,
} from './services/api';

function readSession(key) {
  try { return JSON.parse(sessionStorage.getItem(key)); } catch { return null; }
}

function DashboardApp({ staff, accessToken, onLogout }) {
  const raw = useMonitoring(accessToken, onLogout);
  const [settings, setSettings] = useState(DEFAULT_SETTINGS);
  const [notificationSettings, setNotificationSettings] = useState(null);
  const [settingsError, setSettingsError] = useState('');
  const [notificationSettingsError, setNotificationSettingsError] = useState('');
  const [testControlMessage, setTestControlMessage] = useState('');
  const [testControlBusy, setTestControlBusy] = useState(false);
  const [alertError, setAlertError] = useState('');
  const [acks, setAcks] = useState({});
  const [view, setView] = useState(() => ({
    page: new URLSearchParams(window.location.search).get('page') === 'alerts'
      ? 'alerts'
      : 'dashboard',
  }));

  useEffect(() => {
    let active = true;
    loadSettings(accessToken).then(value => {
      if (active) setSettings({ ...DEFAULT_SETTINGS, ...value });
    }).catch(error => {
      if (error.status === 401) onLogout();
      else if (active) setSettingsError(error.message);
    });
    return () => { active = false; };
  }, [accessToken, onLogout]);

  const isAdmin = String(staff?.role || '').toLowerCase() === 'admin';
  useEffect(() => {
    if (!isAdmin) {
      setNotificationSettings(null);
      return undefined;
    }
    let active = true;
    loadNotificationSettings(accessToken).then(value => {
      if (active) setNotificationSettings(value);
    }).catch(error => {
      if (error.status === 401) onLogout();
      else if (active) setNotificationSettingsError(error.message);
    });
    return () => { active = false; };
  }, [accessToken, isAdmin, onLogout]);

  const th = useMemo(() => {
    const n = (v, d) => (Number.isFinite(parseFloat(v)) ? parseFloat(v) : d);
    return { medium: n(settings.ai.medium, 0.4), high: n(settings.ai.high, 0.7), fall: n(settings.ai.fall, 0.9) };
  }, [settings]);

  const vm = useMemo(() => buildViewModel(raw, th), [raw.state, raw.events, raw.patients, raw.rooms, th]); // eslint-disable-line react-hooks/exhaustive-deps
  const services = useMemo(() => buildServices({
    health: raw.health,
    systemHealth: raw.systemHealth,
    online: raw.online,
    latency: raw.latency,
    ws: raw.ws,
    poseAt: raw.poseAt,
  }), [raw.health, raw.systemHealth, raw.online, raw.latency, raw.ws, raw.poseAt, raw.updated]); // eslint-disable-line react-hooks/exhaustive-deps
  const healthy = services.filter(s => s.tone === 'ok').length;

  const statusOf = useCallback(
    x => (acks[x.id] || raw.acknowledgements?.[x.id] ? 'Acknowledged' : x.status),
    [acks, raw.acknowledgements],
  );
  const onAck = async id => {
    try {
      const acknowledgement = await acknowledgeEvent(accessToken, id);
      setAcks(current => ({ ...current, [id]: acknowledgement }));
    } catch (error) {
      if (error.status === 401) onLogout();
      else setSettingsError(`Could not acknowledge alert: ${error.message}`);
    }
  };
  const onAlertAcknowledge = async id => {
    try {
      await acknowledgeAlert(accessToken, id);
      setAlertError('');
      await raw.refresh();
    } catch (error) {
      if (error.status === 401) onLogout();
      else setAlertError(`Could not acknowledge alert: ${error.message}`);
    }
  };
  const onAlertResolve = async id => {
    try {
      await resolveAlert(accessToken, id);
      setAlertError('');
      await raw.refresh();
    } catch (error) {
      if (error.status === 401) onLogout();
      else setAlertError(`Could not resolve alert: ${error.message}`);
    }
  };
  const onAlertEscalate = async id => {
    try {
      await escalateAlert(accessToken, id);
      setAlertError('');
      await raw.refresh();
    } catch (error) {
      if (error.status === 401) onLogout();
      else setAlertError(`Could not escalate alert: ${error.message}`);
    }
  };
  const onSaveSettings = async nextSettings => {
    try {
      const saved = await saveSettings(accessToken, nextSettings);
      setSettings(saved);
      setSettingsError('');
      return true;
    } catch (error) {
      if (error.status === 401) onLogout();
      else setSettingsError(`Could not save settings: ${error.message}`);
      return false;
    }
  };
  const onSaveNotificationSettings = async nextSettings => {
    try {
      const saved = await saveNotificationSettings(accessToken, nextSettings);
      setNotificationSettings(saved);
      setNotificationSettingsError('');
      setTestControlMessage('Notification settings saved.');
      return true;
    } catch (error) {
      if (error.status === 401) onLogout();
      else setNotificationSettingsError(error.message);
      return false;
    }
  };
  const runTestControl = async action => {
    setTestControlBusy(true);
    setTestControlMessage('');
    try {
      const message = await action();
      setTestControlMessage(message);
      await raw.refresh();
    } catch (error) {
      if (error.status === 401) onLogout();
      setTestControlMessage(`Test failed: ${error.message}`);
    } finally {
      setTestControlBusy(false);
    }
  };
  const go = (page, extra = {}) => { setView({ page, ...extra }); window.scrollTo(0, 0); };
  const openPatient = id => go('patients', { patient: id });
  const openEvent = id => go('events', { event: id });

  const openAlerts = (raw.alerts || []).filter(a => a.status !== 'RESOLVED');
  const notifications = openAlerts.slice(0, 6).map(a => ({
    id: a.alert_id,
    tag: a.risk_level,
    title: `${a.event_type.replaceAll('_', ' ')} — ${a.patient_id || `Person ${a.person_id ?? '—'}`}`,
    ago: a.timestamp,
    go: 'alerts',
  }));
  const emergencyAlert = openAlerts.find(a => a.event_type === 'FALL_CONFIRMED');
  const { page } = view;

  const pages = {
    dashboard: <Dashboard vm={vm} online={raw.online} healthy={healthy} total={services.length} go={go} statusOf={statusOf} updatedAt={raw.poseAt ? new Date(raw.poseAt) : null} />,
    patients: view.patient
      ? <PatientDetail vm={vm} id={view.patient} back={() => go('patients')} history={raw.history} th={th} statusOf={statusOf} />
      : <Patients vm={vm} openPatient={openPatient} />,
    live: <LiveMonitoring vm={vm} th={th} updatedAt={raw.poseAt ? new Date(raw.poseAt) : null} accessToken={accessToken} onLogout={onLogout} />,
    alerts: (
      <Alerts
        alerts={raw.alerts || []}
        onAcknowledge={onAlertAcknowledge}
        onResolve={onAlertResolve}
        onEscalate={onAlertEscalate}
        soundEnabled={raw.soundEnabled}
        soundUnlocked={raw.soundUnlocked}
        onEnableSound={raw.enableAlertSound}
        onDisableSound={raw.disableAlertSound}
        accessToken={accessToken}
        onUnauthorized={onLogout}
        error={alertError}
      />
    ),
    events: view.event
    ? <EventDetail vm={vm} id={view.event} back={() => go('events')} statusOf={statusOf} acks={{ ...raw.acknowledgements, ...acks }} />
      : <Events vm={vm} statusOf={statusOf} openEvent={openEvent} />,
    rooms: <RoomMonitoring vm={vm} openPatient={openPatient} />,
    analytics: <Analytics vm={vm} history={raw.history} th={th} />,
    settings: (
      <Settings
        vm={vm}
        settings={settings}
        onSave={onSaveSettings}
        error={settingsError}
        staff={staff}
        notificationSettings={notificationSettings}
        onSaveNotificationSettings={onSaveNotificationSettings}
        notificationSettingsError={notificationSettingsError}
        onTestNotification={channel => runTestControl(async () => {
          const result = await sendTestNotification(accessToken, channel);
          if (!result.success) throw new Error(result.error || `${channel} test failed.`);
          return `${channel.toUpperCase()} test notification sent.`;
        })}
        onTestAlert={eventType => runTestControl(async () => {
          const alert = await createTestAlert(accessToken, eventType);
          return `Created test ${eventType.replaceAll('_', ' ')} alert ${alert.alert_id}.`;
        })}
        onTestEscalation={() => runTestControl(async () => {
          const alert = await createTestEscalation(accessToken);
          return `Created test alert ${alert.alert_id} and emitted escalation levels 2 and 3.`;
        })}
        testControlBusy={testControlBusy}
        testControlMessage={testControlMessage}
        soundEnabled={raw.soundEnabled}
        soundUnlocked={raw.soundUnlocked}
        onEnableSound={raw.enableAlertSound}
        onDisableSound={raw.disableAlertSound}
      />
    ),
    status: <SystemStatus services={services} online={raw.online} updatedAt={raw.updated} health={raw.systemHealth} ws={raw.ws} />,
  };

  const banner = (
    <>
      {!raw.online && raw.updated && (
        <div className="conn-banner">Cannot reach the backend (GET /health failed). Start it with <code>uvicorn backend.main:app --port 8000</code>; the page reconnects automatically.</div>
      )}
      {raw.wsNotice && (
        <div className="conn-banner" role="status">{raw.wsNotice}</div>
      )}
      {settingsError && (
        <div className="conn-banner" role="alert">{settingsError}</div>
      )}
      {alertError && <div className="conn-banner" role="alert">{alertError}</div>}
      {emergencyAlert && page !== 'alerts' && (
        <div className="banner fall-banner" role="alert">
          <Icon name="alert" size={18} />
          <div>
            <b>FALL DETECTED — Person {emergencyAlert.person_id ?? '—'}</b>
            <span>
              Risk {emergencyAlert.risk_level} · Score {emergencyAlert.risk_score == null ? '—' : `${Math.round(emergencyAlert.risk_score * 100)}%`}
              {' · '}{emergencyAlert.room_id || 'Room unavailable'} · {emergencyAlert.zone || 'Zone unavailable'}
              {' · '}{emergencyAlert.status}
            </span>
          </div>
          {emergencyAlert.status === 'ACTIVE' && (
            <button className="btn white" onClick={() => onAlertAcknowledge(emergencyAlert.alert_id)}>Acknowledge</button>
          )}
          <button className="btn danger" onClick={() => onAlertResolve(emergencyAlert.alert_id)}>Resolve</button>
          <button className="btn white" onClick={() => go('alerts')}>View alert</button>
        </div>
      )}
    </>
  );

  return (
    // <Layout active={page} onNavigate={go} alertCount={openAlerts.length} online={raw.online} healthy={healthy} total={services.length} notifications={notifications} banner={banner}>
    <Layout
  active={page}
  onNavigate={go}
  alertCount={openAlerts.length}
  online={raw.online}
  healthy={healthy}
  total={services.length}
  notifications={notifications}
  banner={banner}
  staff={staff}
  onLogout={onLogout}
>
      {pages[page]}
    </Layout>
  );
}

export default function App() {
  const [staff, setStaff] = useState(() => readSession('psai.staff'));
  const [accessToken, setAccessToken] = useState(() => readSession('psai.accessToken'));
  const [showSignup, setShowSignup] = useState(false);
  const [authReady, setAuthReady] = useState(false);

  useEffect(() => {
    if (!staff || !accessToken) {
      setStaff(null);
      setAccessToken(null);
      setAuthReady(true);
      return;
    }
    let active = true;
    apiRequest('/auth/me', { token: accessToken })
      .then(({ data }) => {
        if (active) {
          setStaff(data.staff);
          sessionStorage.setItem('psai.staff', JSON.stringify(data.staff));
        }
      })
      .catch(() => {
        if (active) {
          setStaff(null);
          setAccessToken(null);
          sessionStorage.removeItem('psai.staff');
          sessionStorage.removeItem('psai.accessToken');
        }
      })
      .finally(() => { if (active) setAuthReady(true); });
    return () => { active = false; };
  }, []);

  const handleLogin = (staffData, token) => {
    setStaff(staffData);
    setAccessToken(token);
    sessionStorage.setItem('psai.staff', JSON.stringify(staffData));
    sessionStorage.setItem('psai.accessToken', JSON.stringify(token));
    setAuthReady(true);
    setShowSignup(false);
  };

  const handleLogout = useCallback(() => {
    setStaff(null);
    setAccessToken(null);
    sessionStorage.removeItem('psai.staff');
    sessionStorage.removeItem('psai.accessToken');
    setAuthReady(true);
  }, []);

  if (!authReady) return <main className="login-page">Checking your session…</main>;

  if (!staff) {
    if (showSignup) {
      return (
        <Signup
          onSignup={() => setShowSignup(false)}
          onBackToLogin={() => setShowSignup(false)}
        />
      );
    }

    return (
      <Login
        onLogin={handleLogin}
        onSignup={() => setShowSignup(true)}
      />
    );
  }

  return <DashboardApp staff={staff} accessToken={accessToken} onLogout={handleLogout} />;
}
