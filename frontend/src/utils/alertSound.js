const SOUND_KEY = 'psai.alert-sound-enabled';
let audioContext;

export function isAlertSoundUnlocked() {
  return audioContext?.state === 'running';
}

export function readAlertSoundPreference() {
  try {
    return window.localStorage.getItem(SOUND_KEY) === 'true';
  } catch {
    return false;
  }
}

export function writeAlertSoundPreference(enabled) {
  try {
    window.localStorage.setItem(SOUND_KEY, String(enabled));
  } catch {
    // Keep the in-memory preference even when browser storage is unavailable.
  }
}

export async function unlockAlertSound() {
  const AudioContext = window.AudioContext || window.webkitAudioContext;
  if (!AudioContext) return false;
  if (!audioContext || audioContext.state === 'closed') {
    audioContext = new AudioContext();
  }
  await audioContext.resume();
  return true;
}

export function playAlertSound(eventType) {
  if (!['MEDIUM_RISK', 'HIGH_RISK', 'FALL_CONFIRMED'].includes(eventType)) return;
  if (!isAlertSoundUnlocked()) return;
  const context = audioContext;
  const notes = eventType === 'FALL_CONFIRMED'
    ? [880, 660, 880, 660]
    : eventType === 'HIGH_RISK'
      ? [740, 520]
      : [520];
  const duration = eventType === 'FALL_CONFIRMED' ? 0.18 : 0.16;

  notes.forEach((frequency, index) => {
    const start = context.currentTime + index * (duration + 0.08);
    const oscillator = context.createOscillator();
    const gain = context.createGain();
    oscillator.type = 'sine';
    oscillator.frequency.value = frequency;
    gain.gain.setValueAtTime(0.0001, start);
    gain.gain.exponentialRampToValueAtTime(0.18, start + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.0001, start + duration);
    oscillator.connect(gain);
    gain.connect(context.destination);
    oscillator.start(start);
    oscillator.stop(start + duration);
  });
}
