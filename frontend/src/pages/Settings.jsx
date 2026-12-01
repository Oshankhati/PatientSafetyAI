import { useEffect, useMemo, useState } from 'react';
import Icon from '../components/Icon';
import PoseCanvas from '../components/PoseCanvas';
import { Panel, PageHeading } from '../components/ui';

// rooms[].zones from the backend: {name: [x1, y1, x2, y2]} (0-1 of the frame; pixel values are scaled by 1280x720)
function toZones(zones) {
  if (!zones) return [];
  return Object.entries(zones).filter(([, a]) => Array.isArray(a) && a.length === 4 && a.every(Number.isFinite)).map(([name, a]) => {
    const [x1, y1, x2, y2] = a.some(v => v > 1.5) ? [a[0] / 1280, a[1] / 720, a[2] / 1280, a[3] / 720] : a;
    const kind = /bed/i.test(name) ? 'bed' : /floor/i.test(name) ? 'floor' : /unsafe|danger/i.test(name) ? 'unsafe' : 'safe';
    return { label: name.replace(/[_-]+/g, ' ').toUpperCase(), kind, box: [x1, y1, x2 - x1, y2 - y1] };
  });
}

function Num({ label, hint, value, onChange, disabled, placeholder }) {
  return (
    <label className="num"><span>{label}</span>
      <input value={value} placeholder={placeholder} disabled={disabled} onChange={e => onChange(e.target.value)} inputMode="decimal" />
      {hint && <small>{hint}</small>}</label>
  );
}

function Toggle({ label, checked, onChange, disabled = false }) {
  return (
    <label className="setting-toggle">
      <input type="checkbox" checked={Boolean(checked)} onChange={e => onChange(e.target.checked)} disabled={disabled} />
      <span>{label}</span>
    </label>
  );
}

export default function Settings({
  vm,
  settings,
  onSave,
  error,
  staff,
  notificationSettings,
  onSaveNotificationSettings,
  notificationSettingsError,
  onTestNotification,
  onTestAlert,
  onTestEscalation,
  testControlBusy,
  testControlMessage,
  soundEnabled,
  soundUnlocked,
  onEnableSound,
  onDisableSound,
}) {
  const [roomId, setRoomId] = useState('');
  const [saved, setSaved] = useState(false);
  const [saving, setSaving] = useState(false);
  const [draft, setDraft] = useState(settings);
  const [notificationDraft, setNotificationDraft] = useState(notificationSettings);
  const [notificationSaving, setNotificationSaving] = useState(false);
  const [notificationSaved, setNotificationSaved] = useState(false);
  useEffect(() => setDraft(settings), [settings]);
  useEffect(() => {
    setNotificationDraft(notificationSettings);
    setNotificationSaved(false);
  }, [notificationSettings]);
  const { ai, camera: cam } = draft;
  const setAi = k => v => { setSaved(false); setDraft(d => ({ ...d, ai: { ...d.ai, [k]: v } })); };
  const setCam = k => v => { setSaved(false); setDraft(d => ({ ...d, camera: { ...d.camera, [k]: v } })); };
  const m = parseFloat(ai.medium), h = parseFloat(ai.high), f = parseFloat(ai.fall);
  const valid = [m, h, f].every(n => !Number.isNaN(n)) && m < h && h < f;
  const room = vm.rooms.find(r => r.id === roomId) || vm.rooms[0];
  const zones = useMemo(() => toZones(room?.zones), [room]);
  const pose = vm.pose && room && vm.pose.room === room.id ? vm.pose : null;
  const isAdmin = String(staff?.role || '').toLowerCase() === 'admin';
  const updateNotification = (key, value) => {
    setNotificationSaved(false);
    setNotificationDraft(current => ({ ...current, [key]: value }));
  };
  const updateRecipientList = (key, value) => updateNotification(
    key,
    value.split(',').map(item => item.trim()).filter(Boolean),
  );

  return (
    <>
      <PageHeading title="Settings" sub="AI thresholds, cameras and monitored zones" />
      <div className="settings-grid">
        <div className="stack">
          <Panel title="AI settings" sub="Model and risk engine configuration">
            <div className="form-grid">
              <Num label="YOLO confidence" hint="Configured as 0–1" value={ai.yolo} onChange={setAi('yolo')} />
              <Num label="Medium threshold" hint="Configured as 0–1" value={ai.medium} onChange={setAi('medium')} />
              <Num label="High-risk threshold" hint="Configured as 0–1" value={ai.high} onChange={setAi('high')} />
              <Num label="Fall threshold" hint="Configured as 0–1" value={ai.fall} onChange={setAi('fall')} />
              <Num label="Sequence length" hint="Frames" value={ai.seqLen} onChange={setAi('seqLen')} />
              <Num label="Sequence stride" hint="Frames" value={ai.stride} onChange={setAi('stride')} />
              <Num label="Minimum consecutive frames" hint="Frames" value={ai.minFrames} onChange={setAi('minFrames')} />
            </div>
            <div className={`validity ${valid ? 'ok' : 'bad'}`}>
              <Icon name={valid ? 'check' : 'alert'} size={16} />
              {valid ? 'Threshold order is valid: Medium < High risk < Fall' : 'Thresholds must satisfy Medium < High risk < Fall'}
            </div>
          </Panel>
          <Panel title="Camera settings" sub="Primary source configuration">
            <div className="form-grid">
              <label className="num"><span>Source</span><select value={cam.source} onChange={e => setCam('source')(e.target.value)}>
                <option>RTSP stream</option><option>USB webcam</option><option>Video file</option></select></label>
              <Num label="Camera ID" placeholder="CAM-01" value={cam.cameraId} onChange={setCam('cameraId')} />
              <label className="num"><span>Resolution</span><select value={cam.resolution} onChange={e => setCam('resolution')(e.target.value)}>
                <option>1920 × 1080</option><option>1280 × 720</option><option>640 × 480</option></select></label>
              <Num label="FPS" placeholder="24" value={cam.fps} onChange={setCam('fps')} />
            </div>
          </Panel>
          {isAdmin && (
            <Panel title="Notifications and escalation" sub="Provider settings, routing rules and escalation timing">
              {!notificationDraft ? (
                <p className="muted">Loading administrator notification settings…</p>
              ) : (
                <>
                  <div className={`demo-mode-note ${notificationDraft.demo_mode ? (notificationDraft.demo_external_notifications_allowed ? 'warn' : 'safe') : 'warn'}`}>
                    <b>{notificationDraft.demo_mode ? 'Demo mode is ON' : 'Demo mode is OFF'}</b>
                    <span>
                      {notificationDraft.demo_mode && !notificationDraft.demo_external_notifications_allowed
                        ? 'External provider notifications are blocked.'
                        : 'External provider notifications may be sent when enabled. Use test controls carefully.'}
                    </span>
                  </div>
                  <div className="settings-check-grid">
                    <Toggle label="Enable email delivery" checked={notificationDraft.email_enabled} onChange={v => updateNotification('email_enabled', v)} />
                    <Toggle label="Enable SMS delivery" checked={notificationDraft.sms_enabled} onChange={v => updateNotification('sms_enabled', v)} />
                    <Toggle label="Enable browser/phone push" checked={notificationDraft.push_enabled} onChange={v => updateNotification('push_enabled', v)} />
                    <Toggle label="Enable automatic escalation" checked={notificationDraft.escalation_enabled} onChange={v => updateNotification('escalation_enabled', v)} />
                    <Toggle label="Email: medium risk" checked={notificationDraft.email_on_medium_risk} onChange={v => updateNotification('email_on_medium_risk', v)} />
                    <Toggle label="Email: high risk" checked={notificationDraft.email_on_high_risk} onChange={v => updateNotification('email_on_high_risk', v)} />
                    <Toggle label="Email: confirmed fall" checked={notificationDraft.email_on_fall} onChange={v => updateNotification('email_on_fall', v)} />
                    <Toggle label="SMS: medium risk" checked={notificationDraft.sms_on_medium_risk} onChange={v => updateNotification('sms_on_medium_risk', v)} />
                    <Toggle label="SMS: high risk" checked={notificationDraft.sms_on_high_risk} onChange={v => updateNotification('sms_on_high_risk', v)} />
                    <Toggle label="SMS: confirmed fall" checked={notificationDraft.sms_on_fall} onChange={v => updateNotification('sms_on_fall', v)} />
                    <Toggle label="Push: medium risk" checked={notificationDraft.push_on_medium_risk} onChange={v => updateNotification('push_on_medium_risk', v)} />
                    <Toggle label="Push: high risk" checked={notificationDraft.push_on_high_risk} onChange={v => updateNotification('push_on_high_risk', v)} />
                    <Toggle label="Push: confirmed fall" checked={notificationDraft.push_on_fall} onChange={v => updateNotification('push_on_fall', v)} />
                    <Toggle label="Push: recovery" checked={notificationDraft.push_on_recovery} onChange={v => updateNotification('push_on_recovery', v)} />
                  </div>
                  <div className="form-grid">
                    <label className="num"><span>Email recipients</span>
                      <input value={(notificationDraft.email_recipients || []).join(', ')} onChange={e => updateRecipientList('email_recipients', e.target.value)} placeholder="staff@example.com" /></label>
                    <label className="num"><span>SMS recipients</span>
                      <input value={(notificationDraft.sms_recipients || []).join(', ')} onChange={e => updateRecipientList('sms_recipients', e.target.value)} placeholder="+919876543210" /></label>
                    <Num label="Level 2 after alert (seconds)" value={notificationDraft.escalation_level_2_seconds} onChange={v => updateNotification('escalation_level_2_seconds', Number(v))} />
                    <Num label="Level 3 after level 2 (seconds)" value={notificationDraft.escalation_level_3_seconds} onChange={v => updateNotification('escalation_level_3_seconds', Number(v))} />
                    <Num label="Camera frame timeout (seconds)" value={notificationDraft.camera_frame_timeout_seconds} onChange={v => updateNotification('camera_frame_timeout_seconds', Number(v))} />
                    <Num label="AI inference timeout (seconds)" value={notificationDraft.ai_inference_timeout_seconds} onChange={v => updateNotification('ai_inference_timeout_seconds', Number(v))} />
                  </div>
                  <div className="settings-actions">
                    <button className="btn primary" disabled={notificationSaving} onClick={async () => {
                      setNotificationSaving(true);
                      setNotificationSaved(await onSaveNotificationSettings(notificationDraft));
                      setNotificationSaving(false);
                    }}>{notificationSaving ? 'Saving…' : 'Save notification settings'}</button>
                    {notificationSaved && <span className="validity ok"><Icon name="check" size={16} />Saved</span>}
                  </div>
                  {notificationSettingsError && <div className="validity bad" role="alert">{notificationSettingsError}</div>}
                  <div className="settings-test-controls">
                    <b>Administrator test controls</b>
                    <div className="settings-actions">
                      {['email', 'sms', 'push'].map(channel => (
                        <button key={channel} className="btn outline" disabled={testControlBusy} onClick={() => onTestNotification(channel)}>
                          Test {channel.toUpperCase()}
                        </button>
                      ))}
                    </div>
                    <div className="settings-actions">
                      {['MEDIUM_RISK', 'HIGH_RISK', 'FALL_CONFIRMED', 'RECOVERY', 'CAMERA_OFFLINE'].map(type => (
                        <button key={type} className="btn outline" disabled={testControlBusy} onClick={() => onTestAlert(type)}>
                          Create test {type.replaceAll('_', ' ').toLowerCase()}
                        </button>
                      ))}
                      <button className="btn danger" disabled={testControlBusy} onClick={onTestEscalation}>Test escalation levels 2 and 3</button>
                    </div>
                    {testControlMessage && <p className="muted" role="status">{testControlMessage}</p>}
                  </div>
                </>
              )}
            </Panel>
          )}
        </div>
        <div className="stack">
          <Panel title="Browser alert sound" sub="Sound plays once per new confirmed alert">
            <div className="settings-actions">
              {soundEnabled ? (
                <button className="btn outline" onClick={onDisableSound}>Disable alert sound</button>
              ) : (
                <button className="btn primary" onClick={onEnableSound}>Enable alert sound</button>
              )}
              <span className="muted">{soundEnabled ? (soundUnlocked ? 'Enabled in this browser' : 'Enabled; browser interaction may be required') : 'Disabled'}</span>
            </div>
          </Panel>
          <Panel title="Zone configuration" sub="Define room safety zones">
            <label className="num"><span>Room</span>
              <select value={room?.id || ''} onChange={e => setRoomId(e.target.value)} disabled={!vm.rooms.length}>
                {vm.rooms.length ? vm.rooms.map(r => <option key={r.id}>{r.id}</option>) : <option>No rooms</option>}</select></label>
            <div className="zone-canvas"><PoseCanvas keypoints={pose?.keypoints} zones={zones} height={230} aspect={pose?.aspect || 16 / 9}
              tag={pose?.keypoints ? `${(pose.patient || 'PERSON').toUpperCase()}${pose.detConf != null ? ` · ${pose.detConf}%` : ''}` : null}
              emptyText={room ? 'No live pose for this room' : 'No rooms configured'} /></div>
            <div className="zone-legend"><span><i className="bed" />Bed zone</span><span><i className="safe" />Safe zone</span><span><i className="floor" />Floor zone</span></div>
            {room && !zones.length && <p className="muted tiny">This room has no zones in the backend (GET /rooms → zones).</p>}
            <button className="btn primary" disabled={saving || !valid} onClick={async () => {
              setSaving(true);
              setSaved(await onSave(draft));
              setSaving(false);
            }}>{saving ? 'Saving…' : 'Save configuration'}</button>
            {saved && <div className="validity ok"><Icon name="check" size={16} />Configuration saved to the backend</div>}
            {error && <div className="validity bad" role="alert">{error}</div>}
            <p className="muted tiny">Settings are saved by the backend. Risk thresholds also update the dashboard’s displayed risk bands; model and camera runtime settings require a restart or direct pipeline configuration.</p>
          </Panel>
        </div>
      </div>
    </>
  );
}
