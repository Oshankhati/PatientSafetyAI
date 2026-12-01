import { apiRequest } from './api';

function decodeApplicationServerKey(value) {
  const padding = '='.repeat((4 - (value.length % 4)) % 4);
  const base64 = `${value}${padding}`.replace(/-/g, '+').replace(/_/g, '/');
  const raw = window.atob(base64);
  return Uint8Array.from(raw, character => character.charCodeAt(0));
}

export async function registerBrowserPush(token, publicKey, registration) {
  if (!('serviceWorker' in navigator) || !('PushManager' in window) || !('Notification' in window)) {
    throw new Error('This browser does not support web push notifications.');
  }
  if (!publicKey) throw new Error('Browser push is not configured on the backend.');
  if (!registration) throw new Error('The browser push service worker is not ready.');

  const permission = await Notification.requestPermission();
  if (permission !== 'granted') throw new Error('Notification permission was not granted.');

  let subscription = await registration.pushManager.getSubscription();
  if (!subscription) {
    subscription = await registration.pushManager.subscribe({
      userVisibleOnly: true,
      applicationServerKey: decodeApplicationServerKey(publicKey),
    });
  }

  const platform = /Android/i.test(navigator.userAgent) ? 'android' : 'web';
  const deviceName = navigator.userAgent.slice(0, 120);
  const { data } = await apiRequest('/api/notifications/devices/register', {
    token,
    method: 'POST',
    body: JSON.stringify({
      device_token: JSON.stringify(subscription.toJSON()),
      platform,
      device_name: deviceName,
    }),
  });
  return data.device;
}
