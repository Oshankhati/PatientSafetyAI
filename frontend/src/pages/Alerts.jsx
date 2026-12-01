import { useMemo, useState } from 'react';
import { Empty, PageHeading, Panel, Pill } from '../components/ui';
import NotificationDevices from '../components/NotificationDevices';

const severity = {
  FALL_CONFIRMED: 5,
  CAMERA_OFFLINE: 4,
  HIGH_RISK: 4,
  SYSTEM_HEALTH_WARNING: 3,
  MEDIUM_RISK: 2,
  RECOVERY: 1,
  CAMERA_RECOVERED: 1,
};

const titleOf = type => String(type || 'ALERT').replaceAll('_', ' ');
const percent = score => {
  const value = Number(score);
  return Number.isFinite(value) ? `${Math.round(value <= 1 ? value * 100 : value)}%` : '—';
};
const timeOf = timestamp => {
  const date = timestamp ? new Date(timestamp) : null;
  return date && !Number.isNaN(date.getTime()) ? date.toLocaleString() : '—';
};

function ordered(alerts) {
  return [...alerts].sort((a, b) => (
    (severity[b.event_type] || 0) - (severity[a.event_type] || 0)
    || String(b.created_at).localeCompare(String(a.created_at))
  ));
}

export default function Alerts({
  alerts = [],
  onAcknowledge,
  onResolve,
  onEscalate,
  soundEnabled,
  soundUnlocked,
  onEnableSound,
  onDisableSound,
  accessToken,
  onUnauthorized,
  error,
}) {
  const [filters, setFilters] = useState({
    date: '',
    eventType: '',
    severity: '',
    personId: '',
    zone: '',
    status: '',
  });
  const active = useMemo(
    () => ordered(alerts.filter(alert => alert.status !== 'RESOLVED')),
    [alerts],
  );
  const fallAlerts = active.filter(alert => alert.event_type === 'FALL_CONFIRMED');
  const eventTypes = [...new Set(alerts.map(alert => alert.event_type).filter(Boolean))].sort();
  const riskLevels = [...new Set(alerts.map(alert => alert.risk_level).filter(Boolean))].sort();
  const people = [...new Set(alerts.map(alert => alert.person_id).filter(id => id != null))].sort((a, b) => a - b);
  const zones = [...new Set(alerts.map(alert => alert.zone).filter(Boolean))].sort();
  const filtered = ordered(alerts.filter(alert => {
    const dateMatches = !filters.date
      || String(alert.created_at || '').slice(0, 10) === filters.date;
    return dateMatches
      && (!filters.eventType || alert.event_type === filters.eventType)
      && (!filters.severity || alert.risk_level === filters.severity)
      && (!filters.personId || String(alert.person_id) === filters.personId)
      && (!filters.zone || alert.zone === filters.zone)
      && (!filters.status || alert.status === filters.status);
  }));
  const setFilter = (key, value) => setFilters(current => ({ ...current, [key]: value }));

  const renderActions = alert => (
    <div className="alert-actions">
      {alert.status === 'ACTIVE' && (
        <button className="btn primary" onClick={() => onAcknowledge(alert.alert_id)}>
          Acknowledge
        </button>
      )}
      {alert.status !== 'RESOLVED' && (
        <button className="btn danger" onClick={() => onResolve(alert.alert_id)}>
          Resolve
        </button>
      )}
      {alert.status !== 'RESOLVED' && (
        <button className="btn outline" onClick={() => onEscalate(alert.alert_id)}>
          Escalate · L{alert.escalation_level}
        </button>
      )}
    </div>
  );

  return (
    <>
      <PageHeading
        title="Alerts"
        sub="Active safety alerts and persisted alert history"
        right={(
          <button
            className={`btn ${soundEnabled && soundUnlocked ? 'primary' : 'outline'}`}
            onClick={soundEnabled && soundUnlocked ? onDisableSound : onEnableSound}
          >
            {soundEnabled && soundUnlocked ? 'Disable alert sound' : 'Enable alert sound'}
          </button>
        )}
      />
      {error && <div className="conn-banner" role="alert">{error}</div>}
      {(!soundEnabled || !soundUnlocked) && (
        <p className="note">Browser sound is off until enabled here. New confirmed alerts will sound once per alert.</p>
      )}
      <NotificationDevices token={accessToken} onUnauthorized={onUnauthorized} />

      {fallAlerts.map(alert => (
        <article className="alert-card fall alert-emergency" key={alert.alert_id} role="alert">
          <span className="alert-icon" aria-hidden="true">!</span>
          <div className="alert-body">
            <small>EMERGENCY · {alert.event_type}</small>
            <h3>FALL DETECTED — Person {alert.person_id ?? '—'}</h3>
            <p>
              Risk {alert.risk_level} · Score {percent(alert.risk_score)} · Zone {alert.zone || '—'}
              {' · '}{alert.room_id || 'Room unavailable'} · {timeOf(alert.timestamp)}
            </p>
            <p>Alert ID: {alert.alert_id} · Status: {alert.status}</p>
          </div>
          {renderActions(alert)}
        </article>
      ))}

      <Panel title="Active alerts" sub="Newly received alerts, sorted by severity and time" action={<span className="count-pill">{active.length} active</span>}>
        {active.length ? (
          <ul className="alert-list">
            {active.map(alert => (
              <li className="persistent-alert-row" key={alert.alert_id}>
                <div className="persistent-alert-main">
                  <Pill level={alert.risk_level}>{alert.risk_level}</Pill>
                  <div className="al-main">
                    <b>{titleOf(alert.event_type)} · Person {alert.person_id ?? '—'}</b>
                    <small>{alert.patient_id || alert.room_id || 'System'} · {alert.zone || 'No zone'} · Score {percent(alert.risk_score)}</small>
                    <small>Alert {alert.alert_id} · {timeOf(alert.timestamp)}</small>
                  </div>
                  <span className="al-status">{alert.status}</span>
                </div>
                {renderActions(alert)}
              </li>
            ))}
          </ul>
        ) : <Empty>No active alerts.</Empty>}
      </Panel>

      <Panel title="Alert history" sub="Filter persisted alerts by date, type, severity, person, zone, or status">
        <div className="alert-filters">
          <label className="field">Date<input type="date" value={filters.date} onChange={event => setFilter('date', event.target.value)} /></label>
          <label className="field">Event type
            <select value={filters.eventType} onChange={event => setFilter('eventType', event.target.value)}>
              <option value="">All types</option>
              {eventTypes.map(type => <option key={type} value={type}>{titleOf(type)}</option>)}
            </select>
          </label>
          <label className="field">Severity
            <select value={filters.severity} onChange={event => setFilter('severity', event.target.value)}>
              <option value="">All severities</option>
              {riskLevels.map(level => <option key={level} value={level}>{level}</option>)}
            </select>
          </label>
          <label className="field">Person
            <select value={filters.personId} onChange={event => setFilter('personId', event.target.value)}>
              <option value="">All people</option>
              {people.map(id => <option key={id} value={id}>Person {id}</option>)}
            </select>
          </label>
          <label className="field">Zone
            <select value={filters.zone} onChange={event => setFilter('zone', event.target.value)}>
              <option value="">All zones</option>
              {zones.map(zone => <option key={zone} value={zone}>{zone}</option>)}
            </select>
          </label>
          <label className="field">Status
            <select value={filters.status} onChange={event => setFilter('status', event.target.value)}>
              <option value="">All statuses</option>
              {['ACTIVE', 'ACKNOWLEDGED', 'RESOLVED'].map(status => <option key={status}>{status}</option>)}
            </select>
          </label>
        </div>
        <div className="alert-history">
          {filtered.map(alert => (
            <div className="alert-history-row" key={alert.alert_id}>
              <Pill level={alert.risk_level}>{alert.risk_level}</Pill>
              <span><b>{titleOf(alert.event_type)}</b><small>Person {alert.person_id ?? '—'} · {alert.room_id || '—'} · {alert.zone || '—'}</small></span>
              <span>{percent(alert.risk_score)}</span>
              <span>{timeOf(alert.timestamp)}</span>
              <span>{alert.status}</span>
            </div>
          ))}
          {!filtered.length && <Empty>No alerts match the selected filters.</Empty>}
        </div>
      </Panel>
    </>
  );
}
