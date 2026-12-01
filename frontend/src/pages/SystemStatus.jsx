import Icon from '../components/Icon';
import { Panel, PageHeading, Eyebrow } from '../components/ui';
import { timeLabel } from '../utils';

function tone(status) {
  if (['healthy', 'online', 'running', 'connected'].includes(status)) return 'ok';
  if (['offline', 'unavailable', 'degraded', 'warning', 'disconnected'].includes(status)) return 'bad';
  return 'warn';
}

export default function SystemStatus({ services, online, updatedAt, health, ws }) {
  const bad = services.filter(s => s.tone === 'bad').length;
  const warn = services.filter(s => s.tone === 'warn').length;
  const title = !online ? 'Backend not reachable' : bad ? 'Some services are down' : warn ? 'Operational, some services waiting' : 'All systems operational';
  const actual = [
    ['Database', health?.database || 'not reported'],
    ['Camera', health?.camera || 'not reported'],
    ['AI inference', health?.ai || 'not reported'],
    ['Notification worker', health?.notifications || 'not reported'],
    ['WebSocket clients', `${health?.websocket?.connected_clients ?? 0} connected`],
  ];
  return (
    <>
      <PageHeading title="System Status" sub="Live health of the monitoring pipeline" />
      <div className={`ok-banner ${!online || bad ? 'bad' : warn ? 'warn' : ''}`}><span className="ok-icon"><Icon name={online && !bad ? 'check' : 'alert'} size={24} stroke={2.4} /></span>
        <div><b>{title}</b><small>Last checked {timeLabel(updatedAt)} · Auto-refresh every 2 seconds</small></div></div>
      <div className="svc-grid">
        {services.map(s => (
          <article key={s.id} className="svc-card">
            <div className="row-between"><span className="svc-icon"><Icon name={s.icon} size={18} /></span><span className={`badge-ok ${s.tone}`}><i />{s.badge}</span></div>
            <h3>{s.name}</h3><small>{s.sub}</small>
            <div className="svc-foot"><span>Last check</span><b>{timeLabel(updatedAt)}</b></div>
          </article>
        ))}
      </div>
      <Panel title="Backend health" sub="Live health checks and recent system metrics">
        <div className="health-detail-grid">
          {actual.map(([name, value]) => {
            const status = name === 'WebSocket clients' ? ws || 'disconnected' : value;
            return (
              <div className="health-detail" key={name}>
                <span>{name}</span>
                <b className={tone(status)}>{value}</b>
              </div>
            );
          })}
          <div className="health-detail"><span>Frames processed</span><b>{health?.camera_frames_processed ?? '—'}</b></div>
          <div className="health-detail"><span>Current FPS</span><b>{health?.fps ?? '—'}</b></div>
          <div className="health-detail"><span>Notification queue</span><b>{health?.notification_queue_size ?? '—'}</b></div>
          <div className="health-detail"><span>Failed notifications</span><b className={health?.notification_failures ? 'bad' : 'ok'}>{health?.notification_failures ?? '—'}</b></div>
        </div>
        {health?.demo_mode && <div className="demo-mode-note safe"><b>Demo mode is active.</b><span>External notifications are suppressed unless explicitly allowed by the backend environment.</span></div>}
        {health?.camera_last_error && <p className="validity bad" role="status">Camera: {health.camera_last_error}</p>}
        {health?.last_notification_failure && (
          <p className="muted">Last delivery failure: {health.last_notification_failure.channel} at {timeLabel(health.last_notification_failure.attempted_at)}. Provider details are not shown here.</p>
        )}
        {health?.last_alert && <p className="muted">Latest production alert: {health.last_alert.event_type} · Person {health.last_alert.person_id ?? '—'} · {timeLabel(health.last_alert.created_at)}</p>}
      </Panel>
      <div className="state-grid">
        <Panel><Eyebrow>LOADING STATE</Eyebrow><div className="skel w100" /><div className="skel-row"><div className="skel" /><div className="skel" /></div><div className="skel w40" /></Panel>
        <Panel><Eyebrow>EMPTY STATE</Eyebrow><div className="empty-state"><Icon name="events" size={22} stroke={1.4} /><b>No events found</b><small>Try changing the selected filters.</small></div></Panel>
        <Panel><Eyebrow>FAILED SAVE</Eyebrow><b className="fail">Configuration not saved</b><small className="muted">Check the connection and try again.</small><div><button className="btn outline sm">Try again</button></div></Panel>
      </div>
    </>
  );
}
