self.addEventListener('push', event => {
  if (!event.data) return;
  let payload;
  try {
    payload = event.data.json();
  } catch {
    payload = { title: 'PatientSafetyAI alert', body: event.data.text() };
  }

  event.waitUntil(self.registration.showNotification(payload.title || 'PatientSafetyAI alert', {
    body: payload.body || 'Open the dashboard to review this notification.',
    icon: '/notification-icon.svg',
    badge: '/notification-icon.svg',
    tag: payload.data?.alert_id || 'patientsafetyai-test',
    data: payload.data || { url: '/?page=alerts' },
    renotify: false,
  }));
});

self.addEventListener('notificationclick', event => {
  event.notification.close();
  const target = new URL(event.notification.data?.url || '/?page=alerts', self.location.origin);
  event.waitUntil(self.clients.matchAll({ type: 'window', includeUncontrolled: true }).then(clients => {
    const client = clients.find(candidate => new URL(candidate.url).origin === self.location.origin);
    if (client) {
      return client.navigate(target.href).then(navigated => (navigated || client).focus());
    }
    return self.clients.openWindow(target.href);
  }));
});
