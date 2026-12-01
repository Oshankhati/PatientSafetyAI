import { useCallback, useEffect, useState } from 'react';
import { apiRequest } from '../services/api';
import { registerBrowserPush } from '../services/push';
import { Empty, Panel } from './ui';

export default function NotificationDevices({ token, onUnauthorized }) {
  const [devices, setDevices] = useState([]);
  const [publicKey, setPublicKey] = useState('');
  const [pushConfigured, setPushConfigured] = useState(false);
  const [serviceWorker, setServiceWorker] = useState(null);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState('');
  const [error, setError] = useState('');

  const load = useCallback(async () => {
    const [deviceResponse, keyResponse] = await Promise.all([
      apiRequest('/api/notifications/devices', { token }),
      apiRequest('/api/notifications/push/public-key', { token }),
    ]);
    setDevices(deviceResponse.data.devices || []);
    setPublicKey(keyResponse.data.public_key || '');
    setPushConfigured(Boolean(keyResponse.data.enabled && keyResponse.data.public_key));
  }, [token]);

  useEffect(() => {
    let active = true;
    if ('serviceWorker' in navigator) {
      navigator.serviceWorker.register('/notification-sw.js')
        .then(registration => {
          if (active) setServiceWorker(registration);
        })
        .catch(registerError => {
          if (active) setError(registerError.message || 'Could not install the push service worker.');
        });
    }
    Promise.all([
      apiRequest('/api/notifications/devices', { token }),
      apiRequest('/api/notifications/push/public-key', { token }),
    ]).then(([deviceResponse, keyResponse]) => {
      if (!active) return;
      setDevices(deviceResponse.data.devices || []);
      setPublicKey(keyResponse.data.public_key || '');
      setPushConfigured(Boolean(keyResponse.data.enabled && keyResponse.data.public_key));
    }).catch(loadError => {
      if (!active) return;
      if (loadError.status === 401) onUnauthorized?.();
      else setError(loadError.message || 'Could not load browser notification settings.');
    });
    return () => { active = false; };
  }, [onUnauthorized, token]);

  const enable = async () => {
    setBusy(true);
    setError('');
    setMessage('');
    try {
      await registerBrowserPush(token, publicKey, serviceWorker);
      await load();
      setMessage('This browser is registered for push notifications.');
    } catch (enableError) {
      if (enableError.status === 401) onUnauthorized?.();
      setError(enableError.message || 'Could not register this browser.');
    } finally {
      setBusy(false);
    }
  };

  const disable = async deviceId => {
    setBusy(true);
    setError('');
    setMessage('');
    try {
      await apiRequest(`/api/notifications/devices/${deviceId}`, {
        token,
        method: 'DELETE',
      });
      await load();
      setMessage('Browser push notifications disabled for this device.');
    } catch (disableError) {
      if (disableError.status === 401) onUnauthorized?.();
      else setError(disableError.message || 'Could not disable this device.');
    } finally {
      setBusy(false);
    }
  };

  const supported = (
    'serviceWorker' in navigator
    && 'PushManager' in window
    && 'Notification' in window
  );

  return (
    <Panel
      title="Phone and browser notifications"
      sub="Register this browser for secure Web Push alerts. Android Chrome is supported."
    >
      <div className="notification-device-controls">
        <button className="btn outline" onClick={enable} disabled={busy || !supported || !pushConfigured || !serviceWorker}>
          {busy ? 'Please wait…' : 'Enable push on this device'}
        </button>
        {!supported && <p className="note">This browser does not support Web Push.</p>}
        {supported && !pushConfigured && <p className="note">Browser push is not configured on the backend.</p>}
        {error && <p className="conn-banner" role="alert">{error}</p>}
        {message && <p className="note" role="status">{message}</p>}
      </div>
      {devices.length ? (
        <ul className="notification-device-list">
          {devices.map(device => (
            <li key={device.id}>
              <span>
                <b>{device.device_name || `${device.platform} device`}</b>
                <small>{device.platform} · {device.enabled ? 'Enabled' : 'Disabled'}</small>
              </span>
              {device.enabled && (
                <button className="btn outline" onClick={() => disable(device.id)} disabled={busy}>
                  Disable
                </button>
              )}
            </li>
          ))}
        </ul>
      ) : <Empty>No browser devices registered.</Empty>}
    </Panel>
  );
}
