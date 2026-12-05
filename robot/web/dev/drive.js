// Driving, as on the main page (robot/web/drive.js, whose rules this keeps exactly): one command (forward m/s, sideways
// m/s, turn rad/s) sent 10 times a second while it changes and every 0.25 s otherwise. Forward speed is a set speed
// (keys 0-6, Shift+1/2 backward, up/down ±0.05, presets, slider); turning and side-stepping last while held (arrows,
// , and ., buttons, a gamepad); the joystick drives directly while held. Slowing down eases at 0.5 m/s per second:
// stopping dead from a fast walk tipped the robot over (robot logs, 2026-11-03). The robot caps the command to what
// the policy was trained for.
import {html, useEffect, useRef, useState} from '../vendor/preact-htm.module.js';
import {Select} from './select.js';
import {R, act} from './store.js';

const STEP = 0.05, DECEL = 0.5, DEAD = 0.15;
export const PRESETS = [-0.15, -0.1, 0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
const DEFAULT_RANGES = {forward_range: [-0.15, 0.6], lateral_range: [-0.15, 0.15], yaw_rate_range: [-0.6, 0.6]};

export const st = {
  cruise: 0, hold: {turnL: 0, turnR: 0, sideL: 0, sideR: 0}, stick: null, pad: null, padName: '',
  turnRate: 0.4, sideSpeed: 0.1, stickHold: false, sent: null, sentAt: 0, last: performance.now(), vxOut: 0, cmd: [0, 0, 0],
};
const ranges = () => (R.S && R.S.walker.ranges) || DEFAULT_RANGES;
const clamp = (v, r) => Math.min(r[1], Math.max(r[0], v));
export const round = v => Math.round(v * 100) / 100 || 0;
const running = () => R.S && R.S.walker.running;

export function setCruise(v) { st.cruise = clamp(v, ranges().forward_range); }
export function releaseAll() { for (const k in st.hold) st.hold[k] = 0; st.stick = null; }
export function standStill() { st.cruise = 0; releaseAll(); }
export const fmt = c => c.every(v => v === 0) ? 'stand still' : `fwd ${c[0].toFixed(2)} · side ${c[1].toFixed(2)} m/s · turn ${c[2].toFixed(2)} rad/s`;

// ---- keys (work from anywhere on the page, except while typing) ----
const KEYS = {ArrowLeft: 'turnL', ArrowRight: 'turnR', Comma: 'sideL', Period: 'sideR'};
const typing = e => ['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName) && e.target.type !== 'range' && e.target.type !== 'checkbox';
function keydown(e) {
  if (typing(e) || e.metaKey || e.ctrlKey || e.altKey) return;
  const hold = KEYS[e.code] || KEYS[e.key];
  if (hold) { e.preventDefault(); st.hold[hold] = 1; return; }
  if (e.code === 'ArrowUp' || e.code === 'ArrowDown') {
    e.preventDefault();
    if (!e.repeat) setCruise(Math.round((st.cruise + (e.code === 'ArrowUp' ? STEP : -STEP)) / STEP) * STEP);
    return;
  }
  const digit = /^Digit([0-6])$/.exec(e.code);
  if (digit && !e.repeat) { e.preventDefault(); const d = +digit[1]; setCruise(e.shiftKey ? -0.05 - 0.05 * d : d / 10); return; }
  if (e.code === 'Space') { e.preventDefault(); standStill(); }
  else if (e.code === 'Escape') act('policy/stop');
  else if (e.code === 'KeyP') act('policy/stop', {why: 'pickup'});
}
function keyup(e) { const hold = KEYS[e.code] || KEYS[e.key]; if (hold) st.hold[hold] = 0; }

let padButtons = [];
function gamepad() {
  const gp = [...(navigator.getGamepads ? navigator.getGamepads() : [])].find(g => g && g.connected);
  if (!gp) { st.pad = null; st.padName = ''; return; }
  const ax = k => (Math.abs(gp.axes[k] || 0) > DEAD ? gp.axes[k] : 0);
  const pressed = gp.buttons.map(b => b.pressed);
  if (pressed[0] && !padButtons[0]) standStill();
  if (pressed[1] && !padButtons[1]) act('policy/stop');
  padButtons = pressed;
  st.pad = {x: ax(0), y: ax(1), side: ax(2)};
  st.padName = gp.id;
}

function command(dt) {
  const r = ranges(), h = st.hold;
  let vx = st.cruise, vy = (h.sideL - h.sideR) * st.sideSpeed, wz = (h.turnL - h.turnR) * st.turnRate;
  const drive = st.stick || (st.pad && (st.pad.x || st.pad.y) ? st.pad : null);
  if (drive) {
    vx = -drive.y * (drive.y < 0 ? r.forward_range[1] : -r.forward_range[0]);
    wz = -drive.x * r.yaw_rate_range[1];
  }
  if (st.pad && st.pad.side) vy = -st.pad.side * r.lateral_range[1];
  vx = clamp(vx, r.forward_range);
  if (Math.abs(vx) < Math.abs(st.vxOut) && Math.sign(vx) !== -Math.sign(st.vxOut))
    vx = st.vxOut - Math.sign(st.vxOut) * Math.min(Math.abs(st.vxOut - vx), DECEL * dt);
  st.vxOut = vx;
  return [round(vx), round(clamp(vy, r.lateral_range)), round(clamp(wz, r.yaw_rate_range))];
}

function tick(now) {
  const dt = Math.min(0.1, (now - st.last) / 1000);
  st.last = now;
  gamepad();
  if (!running()) st.vxOut = 0;
  const c = st.cmd = command(dt);
  const changed = !st.sent || c.some((v, k) => v !== st.sent[k]);
  if (running() && (changed ? now - st.sentAt > 100 : now - st.sentAt > 250)) {
    st.sent = c; st.sentAt = now;
    act('policy/cmd', {vx: c[0], vy: c[1], wz: c[2]}, {confirm: false});
  }
  requestAnimationFrame(tick);
}

let started = false;
export function startDriving() {
  if (started) return;
  started = true;
  document.addEventListener('keydown', keydown);
  document.addEventListener('keyup', keyup);
  window.addEventListener('blur', releaseAll);
  requestAnimationFrame(tick);
}

// ---- the on-screen controls ----
function Joystick() {
  const el = useRef(), knob = useRef();
  useEffect(() => {
    const e0 = el.current, k = knob.current;
    const move = e => {
      const r = e0.getBoundingClientRect(), R0 = r.width / 2, span = R0 - 22;
      let x = (e.clientX - r.left - R0) / span, y = (e.clientY - r.top - R0) / span;
      const len = Math.hypot(x, y);
      if (len > 1) { x /= len; y /= len; }
      st.stick = {x, y};
      k.style.transform = `translate(${x * span}px, ${y * span}px)`;
    };
    const release = () => {
      if (st.stick && st.stickHold) setCruise(-st.stick.y * ranges().forward_range[1]);
      else if (st.stick) st.cruise = 0;
      st.stick = null;
      k.style.transform = '';
    };
    const down = e => { e.preventDefault(); e0.setPointerCapture(e.pointerId); move(e); };
    const mv = e => { if (st.stick) move(e); };
    e0.addEventListener('pointerdown', down);
    e0.addEventListener('pointermove', mv);
    for (const ev of ['pointerup', 'pointercancel']) e0.addEventListener(ev, release);
  }, []);
  return html`<div class="stick" ref=${el} title="drag: forward/back and turn"><div class="knob" ref=${knob}></div>
    <span class="lbl n">fwd</span><span class="lbl s">back</span><span class="lbl w">⟲</span><span class="lbl e">⟳</span></div>`;
}

function Hold({k, children, title}) {
  const [on, setOn] = useState(false);
  const down = e => { e.preventDefault(); st.hold[k] = 1; setOn(true); e.currentTarget.setPointerCapture?.(e.pointerId); };
  const up = () => { st.hold[k] = 0; setOn(false); };
  return html`<button class=${on ? 'sel' : ''} title=${title} onPointerDown=${down} onPointerUp=${up} onPointerCancel=${up}
    onLostPointerCapture=${up}>${children}</button>`;
}

export function DrivePanel({S}) {
  const w = S.walker;
  const [policy, setPolicy] = useState('');
  const [getup, setGetup] = useState('');
  const [thenWalk, setThenWalk] = useState(false);
  const pol = w.running ? w.policy : policy || w.default || w.policies[w.policies.length - 1] || '';
  const gp = w.getup_policies || [];
  const gsel = getup || gp[0] || '';
  const label = p => (w.labels || {})[p] ? `${w.labels[p]} · ${p}` : p;
  const idle = S.mode === 'idle';
  const r = w.ranges, fr = ranges().forward_range;
  const start = () => {
    if (!pol) return;
    if (!window.confirm(`Start ${pol}? The robot must be at Home, hanging or standing on the floor (harness on). It starts standing still.`)) return;
    standStill();
    act('policy/start', {name: pol}, {confirm: false});
  };
  const got = w.running && w.command ? w.command.map(round) : null;
  const capped = got && st.sent && w.command_source === 'page' && st.sent.some((v, k) => Math.abs(v - got[k]) > 0.005);
  return html`<div class="drivepanel">
    <div class="row">
      <${Select} value=${pol} disabled=${w.running} onChange=${e => setPolicy(e.target.value)} style="flex:1">
        ${w.policies.map(p => html`<option value=${p}>${label(p)}</option>`)}</${Select}>
      <button class="go" disabled=${w.running || !w.policies.length || !idle} onClick=${start}>Start</button>
      <button class="danger" title="Esc" onClick=${() => act('policy/stop')}>Stop (hold)</button>
      <button title="P: stop, logged as a pickup, not a fall" onClick=${() => act('policy/stop', {why: 'pickup'})}>Pick up</button>
    </div>
    <div class="row">
      <span class="sub">Face down:</span>
      <${Select} value=${gsel} onChange=${e => setGetup(e.target.value)} style="flex:1">
        ${gp.length ? gp.map(p => html`<option value=${p}>${label(p)}</option>`) : html`<option value="">no getup policy</option>`}</${Select}>
      <label class="sub" title="once up, the walking policy takes over"><input type="checkbox" checked=${thenWalk}
        onChange=${e => setThenWalk(e.target.checked)}/> then walker</label>
      <button class="go" disabled=${w.running || !gp.length || !idle}
        onClick=${() => { standStill(); act('policy/getup', {getup: gsel, walker: thenWalk ? pol : null}); }}>Get up</button>
    </div>
    <div class="row">
      <button disabled=${!idle} title="straight legs, then the home crouch" onClick=${() => act('boot')}>Boot</button>
      <button disabled=${!idle} onClick=${() => act('pose', {name: 'home'})}>Home</button>
      <button onClick=${() => act('relax')}>Relax all</button>
      <label class="sub">servo move <${Select} value=${w.move_ms} onChange=${e => act('policy/move_ms', {ms: +e.target.value})}>
        <option value="0">0 ms (as trained)</option><option value="20">20 ms</option></${Select}></label>
      <span class="sub">${r ? `policy range ${r.forward_range[0]}…${r.forward_range[1]} m/s · side ±${r.lateral_range[1]} · turn ±${r.yaw_rate_range[1]}` : ''}</span>
    </div>
    <div class="cmd"><b>${fmt(st.cmd)}</b>
      <span class="sub">${got ? `robot: ${fmt(got)}${w.command_source && w.command_source !== 'page' ? ` (from ${w.command_source})` : ''}`
        : w.status && w.status !== 'off' ? w.status : 'not walking'}${capped ? ' · capped to the policy\'s range' : ''}${w.steer_owner ? ` · ${w.steer_owner} is steering` : ''}</span></div>
    <div class="drivegrid">
      <${Joystick}/>
      <div>
        <div class="presets">${PRESETS.map(v => html`<button class=${v === round(st.cruise) ? 'sel' : ''}
          disabled=${v < fr[0] - 1e-9 || v > fr[1] + 1e-9} onClick=${() => setCruise(v)}>${v < 0 ? 'back ' + -v : v}</button>`)}</div>
        <div class="row"><input type="range" min=${fr[0]} max=${fr[1]} step="0.01" value=${st.cruise} style="flex:1"
          onInput=${e => setCruise(+e.target.value)}/><b class="mono">${st.cruise.toFixed(2)} m/s</b></div>
        <div class="holds">
          <${Hold} k="turnL" title="← held">⟲ turn<//><${Hold} k="turnR" title="→ held">turn ⟳<//>
          <${Hold} k="sideL" title=", held">← side<//><${Hold} k="sideR" title=". held">side →<//>
          <button style="grid-column:1/-1" title="Space" onClick=${standStill}>Stand still</button></div>
        <div class="row sub">
          <label>turn <${Select} onChange=${e => { st.turnRate = +e.target.value; }}><option>0.2</option><option selected>0.4</option><option>0.6</option></${Select}> rad/s</label>
          <label>side <${Select} onChange=${e => { st.sideSpeed = +e.target.value; }}><option>0.05</option><option selected>0.1</option><option>0.15</option></${Select}> m/s</label>
          <label><input type="checkbox" onChange=${e => { st.stickHold = e.target.checked; }}/> joystick keeps its speed</label>
        </div>
        <div class="sub">${st.padName ? 'gamepad: ' + st.padName.slice(0, 40) : 'keys: 0–6 speed · ↑↓ ±0.05 · ←→ turn · , . side · Space stand · Esc stop · P pick up'}</div>
      </div>
    </div>
  </div>`;
}
