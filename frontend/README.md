# PatientSafetyAI – frontend (live data only)

React 18 + Vite. No sample data: every screen is filled from the FastAPI backend.

From `D:\Doing`, follow the setup and three-terminal run commands in
[`run_commands.txt`](../run_commands.txt).

Vite proxies the backend API routes (`/health`, `/monitor`, `/risk`, `/events`,
`/api`, `/patients`, `/rooms`, `/auth`, `/predict`, and `/camera`) and the WebSocket
`/ws/monitor` to `127.0.0.1:8000`
(change TARGET in vite.config.js; or set VITE_API_URL / VITE_WS_URL in a .env file).

## Where each screen gets its data
| Screen | Source |
|---|---|
| Live skeleton, risk score, prediction, fall banner | GET /monitor/state + WebSocket /ws/monitor (instant on every processed frame) |
| Events, Analytics | GET /events/latest?n=100 |
| Active alerts and alert history | GET /api/alerts and GET /api/alerts/history |
| Patients, Rooms, zone overlay in Settings | GET /patients, GET /rooms (rooms[].zones) |
| System Status | GET /health + WebSocket state + age of the last pose frame |
| Risk-history charts | live risk scores recorded in the browser while the page is open |

## Alert lifecycle
- Acknowledge, resolve, and escalation actions use authenticated `/api/alerts`
  routes and are persisted in SQLite; lifecycle updates are broadcast over `/ws/monitor`.
- Alert sound is browser-local, opt-in, and only plays once when a new supported
  high-severity alert is received.
- Browser/Android Chrome Web Push can be enabled from the Alerts page after the
  backend is configured with VAPID keys. Device registration is authenticated,
  device tokens are not returned by the API, and each user can disable their
  own registered browser. Email, SMS, and push provider credentials remain
  backend-only.
- Database health is shown as "Not reported" (/health does not return it).

## Notes
- Event / risk field names are read tolerantly in src/data/model.js; adjust there if your pipeline uses other names.
- Staff sign-up and login use the same proxied API base as the monitoring views.
- Monitoring, patient, room, settings, and acknowledgement APIs require the
  bearer token issued at login; expired sessions return to the sign-in screen.
- Settings and alert acknowledgements are persisted in the backend SQLite database.
- Start the backend camera from Live Monitoring, or publish pose frames with `demo.py`; use only one camera input at a time.
