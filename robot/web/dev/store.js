// The developer console's data: the robot's state (from ../core.js: the same /api/events stream and actions as the
// main page), a rolling history for the plots, the faults (derived from the state), and the console log.
import {R, battery, call, connect, connected, has, onState} from '../core.js';

export {R, battery, connected, has};
export const HISTORY_S = 120;               // seconds of history kept for the plots (10 samples a second)

const subscribers = new Set();
export function subscribe(fn) { subscribers.add(fn); return () => subscribers.delete(fn); }
function notify() { for (const fn of subscribers) fn(); }

// ---- the console log ----
export const log = [];                       // {t, level: info | ok | warn | error, text}
export function note(text, level = 'info') {
  log.push({t: new Date(), level, text});
  if (log.length > 400) log.splice(0, log.length - 400);
  notify();
}

// Every action from this page goes through here: logged with its result.
export async function act(name, params = {}, opts = {}) {
  const shown = Object.keys(params).length ? ` ${JSON.stringify(params)}` : '';
  const quiet = opts.quiet || name === 'policy/cmd' || name === 'move';
  const r = await call(name, params, {...opts, quiet: true});
  if (r.error === 'cancelled') return r;
  if (r.error) note(`${name}${shown}: ${r.error}`, 'error');
  else if (!quiet) note(`${name}${shown}`, 'ok');
  return r;
}

// ---- history for the plots ----
export const history = {t: [], series: {}};  // series name -> array aligned with t
export const SIGNALS = {                     // name -> [label, unit, (state) -> value]
  'tilt fwd': ['lean forward', '°', S => S.imu && S.imu.lean_forward],
  'tilt right': ['lean right', '°', S => S.imu && S.imu.lean_right],
  'gyro x': ['gyro x (roll rate)', 'rad/s', S => S.imu && S.imu.gyro[0]],
  'gyro y': ['gyro y (pitch rate)', 'rad/s', S => S.imu && S.imu.gyro[1]],
  'gyro z': ['gyro z (turn rate)', 'rad/s', S => S.imu && S.imu.gyro[2]],
  'cmd fwd': ['command forward', 'm/s', S => S.walker.running && S.walker.command ? S.walker.command[0] : 0],
  'cmd side': ['command sideways', 'm/s', S => S.walker.running && S.walker.command ? S.walker.command[1] : 0],
  'cmd turn': ['command turn', 'rad/s', S => S.walker.running && S.walker.command ? S.walker.command[2] : 0],
  'step ms': ['policy step', 'ms', S => S.walker.tick_ms],
  'link s': ['link age', 's', S => S.walker.link_s],
  'battery V': ['battery', 'V', S => { const b = battery(S); return b && b.volts; }],
  'Pi °C': ['Pi temperature', '°C', S => S.pi && S.pi.temp],
  'Pi CPU %': ['Pi CPU', '%', S => S.pi && S.pi.cpu],
  'bus ms': ['slowest bus pass', 'ms', S => S.buses && S.buses.length ? Math.max(...S.buses.map(b => b.pass_ms || 0)) : null],
};
const JOINTS = ['left_hip_roll', 'left_hip_pitch', 'left_knee', 'left_ankle', 'right_hip_roll', 'right_hip_pitch', 'right_knee', 'right_ankle'];
const short = n => (n.startsWith('left') ? 'L ' : 'R ') + n.replace(/^(left|right)_/, '').replace('_', ' ');
for (const j of JOINTS) {
  SIGNALS[`${short(j)} angle`] = [`${short(j)} angle`, '°', S => S.joints[j] && S.joints[j].deg];
  SIGNALS[`${short(j)} target`] = [`${short(j)} target`, '°', S => S.joints[j] && S.joints[j].torque ? S.joints[j].target_deg : null];
  SIGNALS[`${short(j)} °C`] = [`${short(j)} temperature`, '°C', S => S.joints[j] && S.joints[j].temp];
}
function record(S) {
  const now = Date.now() / 1000;
  history.t.push(now);
  for (const [name, [, , get]] of Object.entries(SIGNALS)) {
    let v = null;
    try { v = get(S); } catch (e) { v = null; }
    (history.series[name] ||= []).push(has(v) && Number.isFinite(+v) ? +v : null);
  }
  const cut = history.t.findIndex(t => t > now - HISTORY_S);
  if (cut > 0) {
    history.t.splice(0, cut);
    for (const s of Object.values(history.series)) s.splice(0, cut);
  }
}

// ---- faults: derived from the state, with when they started and ended ----
export const faults = new Map();            // key -> {level, text, since, until (null while active)}
function check(S) {
  const found = [], lim = S.limits || {servo_temp: 60, pi_temp: 75};
  const add = (key, level, text) => found.push([key, level, text]);
  if (S.pi_hot) add('pi_hot', 'error', `Pi at ${lim.pi_temp}°C: every servo relaxed until it cools`);
  for (const [id, t] of Object.entries(S.hot || {})) add('hot' + id, 'error', `servo ${id} at ${t}°C: relaxed and locked`);
  for (const [n, j] of Object.entries(S.joints)) {
    if (!j.found) add('missing' + j.id, 'error', `servo ${j.id} (${short(n)}) not found: power, cable, then Rescan`);
    else if (has(j.temp) && j.temp >= lim.servo_temp - 8) add('warm' + j.id, 'warn', `servo ${j.id} (${short(n)}) at ${j.temp}°C`);
  }
  if (!S.zero_set) add('zero', 'warn', 'not calibrated: set zero (Setup) before trusting any angle');
  if (!S.imu) add('imu', 'error', `IMU: ${S.imu_error || 'no reading'}`);
  else if (S.imu.age > 0.5) add('imu_stale', 'error', `IMU reading ${S.imu.age.toFixed(1)} s old`);
  const st = S.imu_stats;
  if (st && st.fail_pct > 1) add('imu_reads', 'warn', `IMU: ${st.fail_pct.toFixed(1)}% bad reads`);
  const b = battery(S);
  if (b && b.level !== 'ok') add('battery', b.level === 'bad' ? 'error' : 'warn', `battery ${b.volts.toFixed(2)} V (~${b.pct}%)`);
  const p = S.pi || {};
  if (p.undervolt || p.throttled) add('pi_power', 'error', 'Pi power too low / throttled');
  else if (has(p.temp) && p.temp >= lim.pi_temp - 8) add('pi_warm', 'warn', `Pi at ${p.temp.toFixed(0)}°C`);
  for (const bus of S.buses || []) {
    if (bus.fail_pct > 1) add('bus_fail' + bus.port, 'warn', `bus ${bus.port}: ${bus.fail_pct.toFixed(1)}% failed reads`);
    if (bus.pass_ms > 18) add('bus_slow' + bus.port, 'warn', `bus ${bus.port}: ${bus.pass_ms.toFixed(1)} ms per pass`);
  }
  const w = S.walker;
  if (w.running && w.link_s > (w.link_limits ? w.link_limits[0] : 2)) add('link', 'error', `no page/client for ${w.link_s.toFixed(1)} s: standing still`);
  if (w.running && w.tick_max > 20) add('late', 'warn', `policy step took ${w.tick_max.toFixed(1)} ms (budget 20)`);
  const P = S.personality || {}, V = P.voice || {};
  if (!V.backend) add('audio', 'warn', 'no audio output');
  else if (V.error) add('audio_err', 'warn', `voice: ${V.error}`);
  for (const [k, label] of [['faces_error', 'faces'], ['follow_error', 'follow'], ['listener_error', 'voice commands']])
    if (P[k]) add(k, 'warn', `${label}: ${P[k]}`);
  if (S.camera && S.camera.available === false) add('camera', 'warn', `camera unavailable: ${S.camera.error || ''}`);
  for (const j of Object.values(S.joints)) {
    const v = j.info && j.info.vin_limits;
    if (v && v[1] < 12.6) { add('vin_limit', 'warn', `servo ${j.id}'s voltage limit ${v[1]} V: a full pack (12.6 V) can make it go limp`); break; }
  }
  return found;
}
function updateFaults(S) {
  const now = new Date(), active = new Set();
  for (const [key, level, text] of check(S)) {
    active.add(key);
    const f = faults.get(key);
    if (!f || f.until) {
      faults.set(key, {level, text, since: now, until: null});
      note(text, level === 'error' ? 'error' : 'warn');
    } else { f.text = text; f.level = level; }
  }
  for (const [key, f] of faults) if (!f.until && !active.has(key)) { f.until = now; note('cleared: ' + f.text, 'ok'); }
  const old = [...faults].filter(([, f]) => f.until && now - f.until > 10 * 60 * 1000);
  for (const [key] of old) faults.delete(key);
}
export const activeFaults = () => [...faults.values()].filter(f => !f.until);

// ---- state changes worth a console line ----
let last = {mode: null, message: null, status: null, source: null, online: null};
function changes(S) {
  const w = S.walker;
  if (S.mode !== last.mode) note(`mode: ${S.mode}${S.mode === 'gesture' && S.gesture ? ' (' + S.gesture + ')' : ''}`);
  if (S.message && S.message !== last.message) note(S.message, /stopped|fall|tilt|error|fail/i.test(S.message) ? 'warn' : 'info');
  if (w.status !== last.status && w.status && w.status !== 'off')
    note(`walker: ${w.status}${w.policy ? ' · ' + w.policy : ''}`, /stopped|fell|tilt|lost|error/i.test(w.status) ? 'warn' : 'info');
  if (w.command_source !== last.source && w.running && w.command_source) note(`steering: ${w.command_source}`);
  last = {mode: S.mode, message: S.message, status: w.status, source: w.command_source, online: last.online};
}

let lastFaultCheck = 0;
onState((S, full) => {
  record(S);
  changes(S);
  if (full || Date.now() - lastFaultCheck > 1000) { updateFaults(S); lastFaultCheck = Date.now(); }
  notify();
});
setInterval(() => {
  const on = connected();
  if (on !== last.online) { note(on ? 'connected' : 'lost connection to the robot', on ? 'ok' : 'error'); last.online = on; }
  notify();
}, 500);

export function start() { connect(); }
