// The developer console's panels, one per system. Every control of the main page (robot/web/) is here, regrouped:
// servos and joints (move, hold, limits, flip), calibration, IMU, power and the Pi, buses, behaviours (gestures, modes,
// following), voice, camera, the walk's timing, the simulator (with --sim) and the system (shut down).
import {html, useEffect, useRef, useState} from '../vendor/preact-htm.module.js';
import {Select} from './select.js';
import {R, act, battery, has} from './store.js';

export const n1 = (v, d = 1) => (v === null || v === undefined || Number.isNaN(v)) ? '?' : Number(v).toFixed(d);
const lvl = (v, warn, bad) => !has(v) ? '' : v >= bad ? 'bad' : v >= warn ? 'warn' : '';
const LABEL = {hip_roll: 'hip roll', hip_pitch: 'hip pitch', knee: 'knee', ankle: 'ankle'};
export const jlabel = name => `${name.startsWith('left') ? 'L' : 'R'} ${LABEL[name.replace(/^(left|right)_/, '')]}`;

function KV({items}) {
  return html`<div class="kv">${items.filter(Boolean).map(([k, v, cls, sub]) =>
    html`<div><span>${k}</span><b class=${cls || ''}>${v}</b>${sub ? html`<i>${sub}</i>` : ''}</div>`)}</div>`;
}

// ---- servos and joints ----
let moving = null, busy = false;
function sendMove(joint, deg, ms) {              // one move at a time: a dragged slider sends its latest value
  moving = {joint, deg, ms};
  if (busy) return;
  busy = true;
  (async () => { while (moving) { const m = moving; moving = null; await act('move', m); } busy = false; })();
}

function rangeSvg(j, W = 300) {
  const lo = Math.min(j.sim[0], j.limits[0]) - 5, hi = Math.max(j.sim[1], j.limits[1]) + 5;
  const x = d => 6 + (d - lo) / (hi - lo) * (W - 12);
  return html`<svg class="range" viewBox="0 0 ${W} 40" preserveAspectRatio="none">
    <rect x=${x(j.sim[0])} y="14" width=${x(j.sim[1]) - x(j.sim[0])} height="12" rx="3" class="band"><title>simulator range</title></rect>
    ${j.limits_set && html`<rect x=${x(j.limits[0])} y="12" width=${x(j.limits[1]) - x(j.limits[0])} height="16" rx="3" class="limits"/>`}
    <line x1=${x(0)} x2=${x(0)} y1="8" y2="32" class="zero"/>
    <text x=${x(j.home)} y="38" class="home">H</text>
    ${j.torque && has(j.target_deg) && html`<line x1=${x(j.target_deg)} x2=${x(j.target_deg)} y1="10" y2="30" class="target"/>`}
    ${has(j.deg) && html`<circle cx=${x(j.deg)} cy="20" r="5" class="now"/>`}</svg>`;
}

function JointDetail({S, name, unlocked}) {
  const j = S.joints[name];
  const [ms, setMs] = useState(300);
  const [slider, setSlider] = useState(null), lastInput = useRef(0);
  const live = j.torque && has(j.target_deg) ? j.target_deg : j.deg;
  const value = Date.now() - lastInput.current < 1500 && slider !== null ? slider : live;
  const move = deg => { lastInput.current = Date.now(); setSlider(deg); sendMove(name, deg, ms); };
  const nudge = d => { const from = j.torque && has(j.target_deg) ? j.target_deg : j.deg; if (has(from)) move(Math.max(j.limits[0], Math.min(j.limits[1], from + d))); };
  const narrow = j.limits_set && (j.limits[0] > j.sim[0] + 1 || j.limits[1] < j.sim[1] - 1);
  return html`<div class="jointdetail">
    <div class="row"><b>${jlabel(name)}</b><span class="sub">servo ${j.id} · + = ${j.meaning}</span>
      <button class=${'small ' + (j.torque ? 'on' : '')} onClick=${() => act(j.torque ? 'relax' : 'hold', {joint: name})}>
        torque ${j.torque ? 'on' : j.torque === false ? 'off' : '?'}</button>
      <label class="sub">move time <input type="number" min="0" max="5000" step="50" value=${ms} style="width:64px" onChange=${e => setMs(+e.target.value)}/> ms</label></div>
    ${rangeSvg(j)}
    <input type="range" step="0.5" min=${j.limits[0]} max=${j.limits[1]} value=${has(value) ? value : 0} style="width:100%"
      disabled=${!j.found || j.locked || S.mode !== 'idle'} onInput=${e => move(+e.target.value)}/>
    <div class="row">${[-5, -1, 1, 5].map(d => html`<button class="small" onClick=${() => nudge(d)}>${d > 0 ? '+' : '−'}${Math.abs(d)}°</button>`)}
      <button class="small" onClick=${() => act('relax', {joint: name})}>Relax</button>
      <span class="sep"></span>
      <button class="small" disabled=${!unlocked} onClick=${() => act('cal/limit', {joint: name, end: 'lo'})}>Lower here</button>
      <button class="small" disabled=${!unlocked} onClick=${() => act('cal/limit', {joint: name, end: 'hi'})}>Upper here</button>
      <button class="small" disabled=${!unlocked} onClick=${() => act('cal/clear_limits', {joint: name})}>Clear limits</button>
      <button class="small" disabled=${!unlocked} onClick=${() => act('cal/flip', {joint: name})}>Flip</button></div>
    <div class="sub">range ${n1(j.limits[0])}° to ${n1(j.limits[1])}° ${j.limits_set ? '(set on the robot)' : '(simulator range: limits not set)'}
      ${j.info && j.info.angle_limits ? ` · in servo memory ${j.info.angle_limits[0]}–${j.info.angle_limits[1]} counts` : ''} · counts ${has(j.pos) ? j.pos : '-'}
      ${narrow ? html`<div class="warn">Narrower than the simulator's ${j.sim[0]}° to ${j.sim[1]}°: the policy will be clipped here.</div>` : ''}
      ${!unlocked ? ' · limits and flip: unlock calibration (Setup)' : ''}</div>
  </div>`;
}

export function ServosPanel({S, ui}) {
  const lim = S.limits || {servo_temp: 60};
  const sel = ui.joint;
  return html`<div>
    <table class="servos"><thead><tr><th>joint</th><th>id</th><th>angle</th><th>target</th><th>error</th><th>torque</th>
      <th>range</th><th>°C</th><th>V</th></tr></thead><tbody>
      ${Object.entries(S.joints).map(([n, j]) => html`<tr class=${(n === sel ? 'sel ' : '') + (!j.found ? 'off ' : '') + (j.locked ? 'locked' : '')}
        onClick=${() => ui.set({joint: sel === n ? null : n})}>
        <td>${jlabel(n)}</td><td>${j.id}</td><td class="mono">${j.found ? n1(j.deg) + '°' : 'not found'}</td>
        <td class="mono">${j.torque && has(j.target_deg) ? n1(j.target_deg) + '°' : '-'}</td>
        <td class="mono">${j.torque && has(j.target_deg) && has(j.deg) ? n1(j.deg - j.target_deg) + '°' : ''}</td>
        <td>${j.torque ? 'on' : j.torque === false ? 'off' : '?'}${j.locked ? ' (locked)' : ''}</td>
        <td>${n1(j.limits[0], 0)}…${n1(j.limits[1], 0)}°${j.limits_set ? '' : ' sim'}</td>
        <td class=${lvl(j.temp, lim.servo_temp - 10, lim.servo_temp)}>${has(j.temp) ? j.temp : '?'}</td>
        <td>${j.vin ? j.vin.toFixed(2) : '?'}</td></tr>`)}</tbody></table>
    ${sel ? html`<${JointDetail} S=${S} name=${sel} unlocked=${ui.unlocked}/>` : html`<div class="sub">Click a joint to move it, hold it, set its limits or flip it.</div>`}
  </div>`;
}

export function CalibrationPanel({S, ui}) {
  const u = ui.unlocked;
  return html`<div>
    <div class="row"><b>${S.zero_set ? 'zero set' : 'NOT calibrated'}</b>
      <label class="right"><input type="checkbox" checked=${u} onChange=${e => ui.set({unlocked: e.target.checked})}/> Unlock calibration</label></div>
    <div class="row"><span class="sub">Poses</span>
      <button disabled=${S.mode !== 'idle'} title="straight legs over 2 s, then the home crouch over 2.5 s" onClick=${() => act('boot')}>Boot: straight → home</button>
      <button disabled=${S.mode !== 'idle'} onClick=${() => act('pose', {name: 'straight'})}>Straight</button>
      <button disabled=${S.mode !== 'idle'} onClick=${() => act('pose', {name: 'home'})}>Home</button>
      <button onClick=${() => act('relax')}>Relax all</button>
      <button onClick=${() => act('scan')}>Rescan servos</button></div>
    <ol class="steps">
      <li><b>Zero.</b> Relax all, hold both legs perfectly straight, then
        <button class="small" disabled=${!u} onClick=${() => act('cal/zero')}>Set zero: legs straight</button>
        <span class="sub">every angle is the simulator's: legs straight = 0°</span></li>
      <li><b>Directions.</b> Per joint (Servos), torque on and +5°: it must move the way its "+ =" says, else Flip.</li>
      <li><b>Limits.</b> Relax a joint, move it by hand to where it touches, back off a few degrees, Lower / Upper here.</li>
      <li><b>Store in the servos.</b>
        <button class="small" disabled=${!u} onClick=${() => act('cal/write_limits')}>Write limits to servos</button>
        <button class="small" disabled=${!u} onClick=${() => { if (confirm("Reset every servo's stored limits to the full 0-1000?")) act('cal/write_limits', {reset: true}, {confirm: false}); }}>Reset servo limits</button></li>
      <li><b>IMU.</b> Axes, bus, zero gyro and level: the IMU panel.</li></ol>
  </div>`;
}

// ---- IMU ----
export function Horizon({m, w = 220, h = 100}) {
  if (!m) return html`<svg class="horizon" viewBox="0 0 ${w} ${h}"></svg>`;
  const roll = Math.max(-60, Math.min(60, m.lean_right)), pitch = Math.max(-45, Math.min(45, m.lean_forward));
  return html`<svg class="horizon" viewBox="0 0 ${w} ${h}">
    <g transform="translate(${w / 2} ${h / 2}) rotate(${-roll}) translate(0 ${-pitch * h / 85})">
      <rect x=${-2 * w} y="0" width=${4 * w} height=${2 * h} class="ground"/><line x1=${-2 * w} x2=${2 * w} y1="0" y2="0" class="line"/>
      <line x1=${-2 * w} x2=${2 * w} y1=${-40 * h / 85} y2=${-40 * h / 85} class="limit"/><line x1=${-2 * w} x2=${2 * w} y1=${40 * h / 85} y2=${40 * h / 85} class="limit"/></g>
    <line x1=${w / 2 - 30} x2=${w / 2 + 30} y1=${h / 2} y2=${h / 2} class="plane"/><circle cx=${w / 2} cy=${h / 2} r="3" class="dot"/></svg>`;
}

export function ImuPanel({S}) {
  const m = S.imu, st = S.imu_stats || {};
  const [axes, setAxes] = useState(null), [bus, setBus] = useState(null);
  const ax = axes || st.axes || ['x', 'y', 'z'];
  if (!m) return html`<div class="bad">${S.imu_error || 'No reading'}</div>`;
  const tilt = Math.hypot(m.lean_forward, m.lean_right);
  return html`<div>
    <div class="row"><b class=${'big ' + (tilt > 30 ? 'bad' : tilt > 10 ? 'warn' : '')}>${n1(m.lean_forward)}° fwd · ${n1(m.lean_right)}° right</b></div>
    <${Horizon} m=${m}/>
    <${KV} items=${[['gyro x', n1(m.gyro[0], 2), '', 'rad/s'], ['gyro y', n1(m.gyro[1], 2), '', 'rad/s'], ['gyro z', n1(m.gyro[2], 2), '', 'rad/s'],
      ['accel', n1(m.accel_g, 2) + ' g', '', m.biasing ? 'zeroing gyro…' : ''], ['reads', n1(st.fail_pct) + '% bad', st.fail_pct > 1 ? 'bad' : '', n1(st.read_ms) + ' ms each'],
      ['vibration', n1(m.gyro_raw_rms, 2), m.gyro_raw_rms > 0.3 ? 'warn' : '', 'rad/s raw'], ['heading', n1(m.yaw * 180 / Math.PI, 0) + '°'],
      ['age', n1(m.age, 2) + ' s', m.age > 0.5 ? 'bad' : '']]}/>
    <div class="sub">${m.device}, I2C bus ${st.bus}, axes ${(st.axes || []).join(', ')}</div>
    <div class="row"><button class="small" title="measure the gyro's bias over 2 s (also done at start-up)" onClick=${() => act('cal/zero_gyro')}>Zero gyro (still, 2 s)</button>
      <button class="small" title="the lean shown becomes relative to now; the policy always gets the raw tilt" onClick=${() => act('cal/imu_level')}>Level here (display only)</button></div>
    <details><summary class="sub">Axes and bus (set once, when mounting the IMU)</summary>
      <div class="row">torso x, y, z from sensor ${[0, 1, 2].map(k => html`<${Select} value=${ax[k]} onChange=${e => { const a = [...ax]; a[k] = e.target.value; setAxes(a); }}>
        ${['x', '-x', 'y', '-y', 'z', '-z'].map(o => html`<option>${o}</option>`)}</${Select}>`)}
        <button class="small" onClick=${() => act('cal/imu', {axes: ax.join(',')})}>Apply</button></div>
      <div class="row">I2C bus <input type="number" min="0" max="20" style="width:60px" value=${bus ?? st.bus} onChange=${e => setBus(+e.target.value)}/>
        <button class="small" onClick=${() => act('cal/imu', {bus: bus ?? st.bus})}>Apply</button></div>
      <div class="sub">Tip it forward: "fwd" goes up; to its right: "right" goes up. Gyro: rolling right x &gt; 0, nose down y &gt; 0, turning left z &gt; 0.</div></details>
  </div>`;
}

// ---- power, Pi, buses ----
export function PowerPanel({S}) {
  const b = battery(S), p = S.pi || {}, lim = S.limits || {pi_temp: 75};
  const pct = v => has(v) ? v.toFixed(0) + '%' : '?';
  const power = !has(p.undervolt) ? ['?', ''] : p.undervolt ? ['too low!', 'bad'] : p.throttled ? ['throttled', 'bad'] : p.undervolt_before ? ['dipped earlier', 'warn'] : ['ok', 'ok'];
  return html`<div>
    <${KV} items=${[
      ['battery', b ? b.volts.toFixed(2) + ' V' : '?', b ? b.level : '', b ? `~${b.pct}% · ${(b.volts / 3).toFixed(2)} V/cell` : 'read from the servos'],
      ['Pi', has(p.temp) ? p.temp.toFixed(1) + '°C' : '?', lvl(p.temp, lim.pi_temp - 10, lim.pi_temp), `servos relax at ${lim.pi_temp}°C`],
      ['Pi power', power[0], power[1]], ['CPU', pct(p.cpu), lvl(p.cpu, 70, 90), 'load ' + n1(p.load, 2)],
      ['dashboard', pct(p.self_cpu), '', 'of one core'], ['memory', p.mem_used_mb ? (p.mem_used_mb / 1024).toFixed(1) + ' GB' : '?', '', p.mem_total_mb ? 'of ' + (p.mem_total_mb / 1024).toFixed(1) + ' GB' : ''],
      ['clocks', p.arm_mhz ? p.arm_mhz.toFixed(0) + ' MHz' : '?', '', p.gpu_mhz ? 'GPU ' + p.gpu_mhz.toFixed(0) + ' MHz' : ''],
      ['Wi-Fi', has(p.wifi_dbm) ? p.wifi_dbm.toFixed(0) + ' dBm' : '?', !has(p.wifi_dbm) ? '' : p.wifi_dbm < -75 ? 'bad' : p.wifi_dbm < -65 ? 'warn' : '']]}/>
    ${b && html`<div class="meter"><div class=${b.level} style=${`width:${b.pct}%`}></div></div>`}
    <div class="cores">${(p.cores || []).map((c, i) => html`<div title=${`core ${i}: ${c.toFixed(0)}%`}><i style=${`height:${Math.max(2, c).toFixed(0)}%`}></i></div>`)}</div>
    <div class="sub">addresses (ssh &lt;user&gt;@…): ${(p.addresses || []).join(' · ') || '?'}</div>
  </div>`;
}

export function BusesPanel({S}) {
  return html`<div>
    <${KV} items=${(S.buses || []).map(b => [`${b.port} (servos ${b.ids.join(', ')})`, n1(b.pass_ms) + ' ms', b.pass_ms > 18 ? 'bad' : b.pass_ms > 15 ? 'warn' : '',
      `max ${n1(b.pass_max)} · fail ${n1(b.fail_pct)}%`])}/>
    ${!(S.buses || []).length && html`<div class="bad">No servo bus found</div>`}
    <div class="row"><button class="small" onClick=${() => act('scan')}>Rescan servos</button></div>
  </div>`;
}

// ---- the walk: timing and link ----
export function WalkPanel({S}) {
  const w = S.walker;
  const linkCls = !has(w.link_max) ? '' : w.link_max > (w.link_limits || [2])[0] ? 'bad' : w.link_max > 0.8 ? 'warn' : '';
  return html`<${KV} items=${[
    ['status', w.status || 'off'], ['policy', w.policy || '-'], ['phase', w.phase || '-'],
    ['steering', w.command_source || '-', '', w.steer_owner ? w.steer_owner + ' owns it' : ''],
    ['link age', n1(w.link_s, 2) + ' s', '', `stands at ${(w.link_limits || [2, 6])[0]} s, stops at ${(w.link_limits || [2, 6])[1]} s`],
    ['step', has(w.tick_ms) ? n1(w.tick_ms) + ' ms' : '-', lvl(w.tick_max, 15, 20), `max ${n1(w.tick_max)} of 20 · late ${has(w.overruns) ? w.overruns : '-'}×`],
    ['link gap max', has(w.link_max) ? n1(w.link_max) + ' s' : '-', linkCls], ['walked', has(w.seconds) ? n1(w.seconds, 0) + ' s' : '-'],
    ['log', w.log || '-']]}/>`;
}

// ---- behaviours: gestures, modes, following ----
export function BehavioursPanel({S}) {
  const P = S.personality, idle = S.mode === 'idle';
  const [bpm, setBpm] = useState(100);
  const tog = (name, label, on, disabled) => html`<button class=${on ? 'on' : ''} disabled=${disabled} onClick=${() => act(name, {on: !on})}>${label}: ${on ? 'on' : 'off'}</button>`;
  const F = P.follow, rx = P.reaction;
  const notes = [P.faces && P.faces.faces ? `sees ${P.faces.faces} face(s)` : '', P.expression ? 'expression: ' + P.expression : '',
    rx && Date.now() / 1000 - rx[2] < 10 ? `${rx[0]} → ${rx[1]}` : '',
    F ? `follow: ${F.state}` + (F.bearing_deg !== null ? ` ${F.bearing_deg}°` : '') + (F.distance_m !== null ? ` ${F.distance_m} m` : '') : '',
    P.spinning ? 'spinning' : ''].filter(Boolean);
  const shown = new Set(['gesture', 'gesture/stop', 'playful', 'faces', 'emotions', 'follow', 'listen', 'voice', 'mic_test', 'sound', 'say', 'volume', 'spin', 'boot', 'pose']);
  const more = Object.values(R.catalog).filter(a => ['poses', 'personality', 'voice'].includes(a.group) && !shown.has(a.name)
    && Object.values(a.params).every(p => 'default' in p));
  return html`<div>
    <div class="row"><b>Gestures</b><span class="sub">${S.gesture ? 'playing ' + S.gesture : 'from Home, standing still'}</span></div>
    <div class="chips">${P.gestures.map(g => html`<button class="small" disabled=${!idle} title=${g.description}
      onClick=${() => act('gesture', g.name === 'dance' ? {name: g.name, bpm} : {name: g.name})}>${g.label}</button>`)}</div>
    <div class="row"><label class="sub">dance BPM <input type="number" min="70" max="120" step="5" value=${bpm} style="width:56px" onChange=${e => setBpm(+e.target.value)}/></label>
      <button class="small danger" onClick=${() => act('gesture/stop')}>Stop gesture</button>
      <button class="small" disabled=${!S.walker.running || P.spinning} title="a full turn in place while walking" onClick=${() => act('spin')}>Victory spin</button></div>
    <div class="row"><b>Modes</b></div>
    <div class="chips">
      ${tog('playful', 'Playful', P.playful)}${tog('faces', 'Greet faces', P.greet_faces)}${tog('emotions', 'Expressions', P.emotions)}
      ${tog('follow', 'Follow a person', P.following, !P.following && !S.walker.running)}${tog('listen', 'Voice commands', P.listening)}</div>
    <div class="sub">${notes.join(' · ')}</div>
    ${[P.faces_error && 'camera/faces: ' + P.faces_error, P.follow_error && 'follow: ' + P.follow_error, P.listener_error && 'voice: ' + P.listener_error]
      .filter(Boolean).map(t => html`<div class="warn">${t}</div>`)}
    ${more.length ? html`<div class="row"><b>More</b></div><div class="chips">${more.map(a => html`<button class="small" title=${a.doc} onClick=${() => act(a.name)}>${a.label}</button>`)}</div>` : ''}
  </div>`;
}

export function VoicePanel({S}) {
  const P = S.personality, V = P.voice, M = P.mic, MR = M && M.result;
  const [text, setText] = useState('');
  const say = () => { if (text.trim()) act('say', {text: text.trim()}); };
  return html`<div>
    <div class="row sub">${!V.backend ? html`<span class="bad">no audio output found</span>` : V.error ? html`<span class="warn">${V.error}</span>`
      : V.playing ? 'playing ' + V.playing : V.backend + (V.tts ? ' + ' + V.tts : '')}</div>
    <div class="chips">${V.emotions.map(e => html`<button class="small" onClick=${() => act('sound', {emotion: e})}>${e}</button>`)}</div>
    ${V.files.length ? html`<div class="chips">${V.files.map(f => html`<button class="small" onClick=${() => act('sound', {file: f})}>${f.replace('.wav', '')}</button>`)}</div>` : ''}
    <div class="row"><input type="text" placeholder="Say something" style="flex:1" value=${text} onInput=${e => setText(e.target.value)}
      onKeyDown=${e => { if (e.key === 'Enter') say(); }}/><button class="small" onClick=${say}>Say</button></div>
    <div class="row"><label class="sub">volume <input type="range" min="0" max="1" step="0.05" value=${V.volume} onChange=${e => act('volume', {v: +e.target.value})}/></label>
      <span class="sub">${n1(V.volume * 100, 0)}%</span></div>
    ${M && html`<div class="row"><button class="small" disabled=${M.running || P.listening} title="record 3 s, show the level, play it back"
      onClick=${() => act('mic_test', {seconds: 3})}>Test microphone</button>
      <span class="sub">${M.running ? `recording… talk now${M.live_db !== null ? ` · ${M.live_db} dB` : ''}` : P.listening ? 'voice commands are using the mic'
        : MR ? `${MR.verdict}${MR.rms_db !== undefined ? ` · level ${MR.rms_db} dB, peak ${MR.peak_db} dB${MR.clipped ? `, ${(MR.clipped * 100).toFixed(1)}% clipped` : ''} · ${MR.device}` : ''}`
        : 'records 3 s, then plays it back'}</span></div>`}
  </div>`;
}

// ---- camera, with what the detectors see ----
// Boxes come from the robot's own detectors (robot/follow.py people while following; robot/faces.py faces while
// greeting or reading expressions), 10 times a second in the state's "detections", as fractions of the frame. With the
// video hidden they are drawn on a blank frame: the detections without the stream's cost.
function Overlay({d}) {
  if (!d) return null;
  const people = d.people || [], faces = d.faces || [], t = d.target;
  return html`<svg class="detboxes" viewBox="0 0 1 1" preserveAspectRatio="none">
    ${people.map((b, k) => html`<g class=${'box person' + (k === 0 ? ' target' : '')}>
      <rect x=${b[0]} y=${b[1]} width=${b[2] - b[0]} height=${b[3] - b[1]} vector-effect="non-scaling-stroke"/></g>`)}
    ${faces.map(b => html`<rect class="box face" x=${b[0]} y=${b[1]} width=${b[2] - b[0]} height=${b[3] - b[1]} vector-effect="non-scaling-stroke"/>`)}
    ${t && t.bearing_deg !== null && html`<line class="bearing" x1="0.5" y1="1" x2=${0.5 - Math.tan(t.bearing_deg * Math.PI / 180) / (2 * Math.tan(31.1 * Math.PI / 180))} y2="0.55"
      vector-effect="non-scaling-stroke"/>`}
  </svg>
  <div class="labels">${people.map((b, k) => html`<span class="tag person" style=${`left:${b[0] * 100}%;top:${b[1] * 100}%`}>
      ${k === 0 && t ? `target · ${t.distance_m !== null ? t.distance_m + ' m' : 'near'}` : 'person'} ${b[4]}</span>`)}
    ${faces.map((b, k) => html`<span class="tag face" style=${`left:${b[0] * 100}%;top:${b[3] * 100}%`}>
      face${k === 0 && d.expression ? ' · ' + d.expression : ''} ${b[4]}</span>`)}</div>`;
}

function CameraInfo({S, compact}) {
  const d = S.detections, P = S.personality || {}, t = d && d.target;
  const people = d && d.people, faces = d && d.faces, rx = P.reaction;
  if (compact) return html`<div class="camchips">
    <span class=${people ? 'on' : ''}>people <b>${people ? people.length : '–'}</b></span>
    <span class=${faces ? 'on' : ''}>faces <b>${faces ? faces.length : '–'}</b></span>
    <span class=${d && d.expression ? 'on' : ''}>expression <b>${d && d.expression ? d.expression : '–'}</b></span>
    <span class=${t ? 'on' : ''}>follow <b>${t ? `${t.state}${t.distance_m !== null ? ' ' + t.distance_m + ' m' : ''}${t.bearing_deg !== null ? ' ' + t.bearing_deg + '°' : ''}` : 'off'}</b></span></div>`;
  const card = (title, big, rows, on = true) => html`<div class=${'infocard' + (on ? '' : ' off')}><span>${title}</span>
    ${big !== null && html`<b>${big}</b>`}${rows.filter(Boolean).map(r => html`<i>${r}</i>`)}</div>`;
  return html`<div class="caminfo">
    ${card('People', people ? people.length : '–', people ? people.map((b, k) => k === 0 && t
      ? `#1 target · ${t.distance_m !== null ? t.distance_m + ' m' : 'near'}${t.bearing_deg !== null ? ' · ' + t.bearing_deg + '°' : ''} · ${b[4]}`
      : `#${k + 1} · score ${b[4]}`) : ['counted while following'], !!people)}
    ${card('Faces', faces ? faces.length : '–', faces ? faces.map((b, k) => `#${k + 1} · score ${b[4]}`) : ['counted while greeting or reading expressions'], !!faces)}
    ${card('Expression', d && d.expression ? d.expression : '–', [P.emotions ? 'reading expressions' : 'expressions off',
      rx && Date.now() / 1000 - rx[2] < 30 ? `reacted: ${rx[0]} → ${rx[1]}` : ''], !!(d && d.expression))}
    ${card('Following', t ? t.state : 'off', t ? [t.bearing_deg !== null ? `bearing ${t.bearing_deg}°` : 'no bearing', t.distance_m !== null ? `distance ${t.distance_m} m` : 'too near to measure'] : [], !!t)}
    ${card('Detectors', null, [`follow ${P.following ? 'on' : 'off'}`, `greet faces ${P.greet_faces ? 'on' : 'off'}`, `expressions ${P.emotions ? 'on' : 'off'}`,
      P.faces && P.faces.seen_s_ago !== null && P.faces.seen_s_ago !== undefined ? `face last seen ${n1(P.faces.seen_s_ago, 0)} s ago` : ''])}
  </div>`;
}

export function CameraView({S, big}) {
  const [on, setOn] = useState(false), [stab, setStab] = useState(false);
  const c = S.camera || {}, d = S.detections, P = S.personality || {};
  const src = on ? (stab ? '/camera-stabilized.mjpg' : '/camera.mjpg') + '?' + (stab ? 's' : 'r') : '';
  return html`<div class=${'camera' + (big ? ' big' : '')}>
    <div class="row"><button class="small" onClick=${() => setOn(!on)}>${on ? 'Hide video' : 'Show video'}</button>
      <label class="sub"><input type="checkbox" disabled=${!c.stabilization_configured} checked=${stab && c.stabilization_configured}
        onChange=${e => setStab(e.target.checked)}/> stabilized</label>
      <span class="sub">${!c.available ? 'unavailable: ' + (c.error || '') : c.error && on ? 'error: ' + c.error : on ? '' : 'video off (costs CPU); boxes still drawn'}</span></div>
    ${!d && html`<div class="sub">No detector running: turn on Follow, Greet faces or Expressions (Behaviours) to see people and faces.</div>`}
    ${!big && html`<${CameraInfo} S=${S} compact/>`}
    <div class="camgrid">
      <div class=${'frame' + (on ? '' : ' blankframe')}>
        ${on ? html`<img class="cam" src=${src} alt=""/>` : ''}
        <${Overlay} d=${d}/></div>
      ${big && html`<${CameraInfo} S=${S}/>`}</div>
    ${(P.faces_error || P.follow_error) && html`<div class="warn">${P.follow_error ? 'follow: ' + P.follow_error : ''} ${P.faces_error ? 'faces: ' + P.faces_error : ''}</div>`}
  </div>`;
}

// ---- simulator (python -m robot.dashboard --sim) ----
export function SimPanel({S}) {
  const sim = S.sim;
  const [physics, setPhysics] = useState(sim.physics), [seed, setSeed] = useState(sim.seed || 0), [shove, setShove] = useState(0.4), [speed, setSpeed] = useState(1);
  return html`<div>
    <div class="sub">${sim.physics}${sim.physics === 'randomized' ? ' #' + sim.seed : ''} · ${n1(sim.t, 1)} s${sim.paused ? ' · paused' : ''}${sim.fallen ? ' · fallen' : ''}</div>
    <div class="row"><span class="sub">reset to</span>${['home', 'straight', 'face_down'].map(p => html`<button class="small" onClick=${() => act('sim/reset', {pose: p})}>${p.replace('_', ' ')}</button>`)}</div>
    <div class="row"><${Select} value=${physics} onChange=${e => setPhysics(e.target.value)}><option value="nominal">nominal</option>
      <option value="measured">measured servos</option><option value="randomized">randomized</option></${Select}>
      <label class="sub">seed <input type="number" min="0" style="width:56px" value=${seed} onChange=${e => setSeed(+e.target.value)}/></label>
      <button class="small" onClick=${() => act('sim/physics', {physics, seed})}>Apply</button></div>
    <div class="row"><span class="sub">shove</span><${Select} value=${shove} onChange=${e => setShove(+e.target.value)}>${[0.2, 0.4, 0.6, 0.8].map(v => html`<option value=${v}>${v} m/s</option>`)}</${Select}>
      ${[['fwd', 1, 0], ['back', -1, 0], ['left', 0, 1], ['right', 0, -1]].map(([l, f, s]) => html`<button class="small" onClick=${() => act('sim/shove', {forward: f * shove, left: s * shove})}>${l}</button>`)}</div>
    <div class="row"><span class="sub">time</span><${Select} value=${speed} onChange=${e => { setSpeed(+e.target.value); act('sim/pause', {on: !!sim.paused, speed: +e.target.value}); }}>
      ${[[1, 'real time'], [0.5, '0.5×'], [0.25, '0.25×'], [0.1, '0.1×']].map(([v, l]) => html`<option value=${v}>${l}</option>`)}</${Select}>
      <button class="small" onClick=${() => act('sim/pause', {on: !sim.paused, speed})}>${sim.paused ? 'Resume' : 'Pause'}</button>
      <span class="sub">camera</span><${Select} value=${sim.view} onChange=${e => act('sim/view', {view: e.target.value})}><option value="chase">chase</option><option value="head">Juan's head</option></${Select}></div>
  </div>`;
}

// ---- system ----
export function SystemPanel({S}) {
  const [note, setNote] = useState('');
  const shutdown = async () => { setNote('Squatting, then relaxing…'); const r = await act('shutdown'); if (!r.error) setNote('Dashboard shut down' + (r.log ? `; walk log saved: ${r.log}` : '') + '.'); };
  return html`<div>
    <div class="row"><button class="danger" onClick=${() => act('stop')}>Stop all</button><button onClick=${() => act('relax')}>Relax all</button>
      <button onClick=${() => act('scan')}>Rescan servos</button><button class="danger" onClick=${shutdown}>Shut down dashboard</button></div>
    <div class="sub">Shut down stops the walking policy and saves its log, stops gestures, faces and voice, squats (~4 s) and relaxes every
      servo, then exits. Relaxed, it can still tip over: hold it or keep the harness on. Start again on the Pi: python3 -m robot.dashboard.</div>
    <div class="sub">${note}</div>
    <div class="sub">The previous pages: <a href="/">/</a> (main) and <a href="/classic">/classic</a>.</div>
  </div>`;
}

// ---- 3D (robot/web/view3d.js, unchanged) ----
export function View3DPanel({S}) {
  const box = useRef(), view = useRef(null);
  const [detail, setDetail] = useState(null), [follow, setFollow] = useState(true), [error, setError] = useState('');
  useEffect(() => {
    let alive = true;
    import('../view3d.js').then(({View3D}) => {
      if (!alive) return;
      try { view.current = new View3D(box.current); setDetail(view.current.detail); view.current.ready.catch(e => setError(String(e.message || e))); }
      catch (e) { setError(String(e.message || e)); }
    });
    return () => { alive = false; };
  }, []);
  useEffect(() => { if (view.current) view.current.update(S); });
  return html`<div class="view3d">
    <div class="row"><${Select} value=${detail || 'low'} onChange=${e => { setDetail(e.target.value); view.current && view.current.setDetail(e.target.value); }}>
      ${['off', 'boxes', 'low', 'high'].map(d => html`<option value=${d}>${d}</option>`)}</${Select}>
      <label class="sub"><input type="checkbox" checked=${follow} onChange=${e => { setFollow(e.target.checked); if (view.current) view.current.follow = e.target.checked; }}/> follow</label>
      <button class="small" onClick=${() => view.current && view.current.home()}>Reset view</button>
      <span class=${error ? 'warn' : 'sub'}>${error ? '3D unavailable in this browser: ' + error : S.sim ? 'simulated' : 'tilt and heading from the IMU'}</span></div>
    <div class="view3dbox" ref=${box}></div>
  </div>`;
}
