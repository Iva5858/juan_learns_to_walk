// Juan's developer console (/dev): one screen, laptop first, no page scrolling.
//   top bar    state, policy, who is steering, battery, hottest servo, Pi, faults, the command palette, STOP
//   left       every system with a health dot and its key number; click one to open it in the centre
//   centre     workspaces (Drive, Test, Setup), each a fixed set of panels; any panel expands to the whole centre
//   right      the 3D model and the camera
//   bottom     faults (active and recent) and the console (every action, its result, every state change)
// It reads the same API as the main page (/api/events, /api/actions, /api/<action>), so it works with
// `python3 -m robot.dashboard` (real, --fake, --sim) and under ROS 2 (ros2/: juan_control serves the same API).
import {html, render, useEffect, useMemo, useRef, useState} from '../vendor/preact-htm.module.js';
import {DrivePanel, startDriving, standStill} from './drive.js';
import {BehavioursPanel, BusesPanel, CalibrationPanel, CameraView, ImuPanel, PowerPanel, ServosPanel, SimPanel, SystemPanel,
  View3DPanel, VoicePanel, WalkPanel, n1} from './panels.js';
import {Plot} from './plots.js';
import {R, act, activeFaults, battery, connected, faults, has, log, start, subscribe} from './store.js';

const PANELS = {                       // id -> [title, component]
  drive: ['Drive', DrivePanel], walk: ['Walk: timing and link', WalkPanel], servos: ['Servos and joints', ServosPanel],
  imu: ['IMU', ImuPanel], power: ['Power and Pi', PowerPanel], buses: ['Servo buses', BusesPanel],
  behaviours: ['Behaviours', BehavioursPanel], voice: ['Voice', VoicePanel], camera: ['Camera', ({S}) => html`<${CameraView} S=${S} big/>`],
  calibration: ['Calibration', CalibrationPanel], sim: ['Simulator', SimPanel], system: ['System', SystemPanel],
  plotTilt: ['Plot', () => html`<${Plot} initial="Tilt"/>`], plotCmd: ['Plot', () => html`<${Plot} initial="Command"/>`],
  plotLegL: ['Plot', () => html`<${Plot} initial="Left leg"/>`], plotLegR: ['Plot', () => html`<${Plot} initial="Right leg"/>`],
  plotTiming: ['Plot', () => html`<${Plot} initial="Timing"/>`], plotTemps: ['Plot', () => html`<${Plot} initial="Temperatures"/>`],
};
const WORKSPACES = {                   // name -> grid areas of panels (CSS grid, 2 columns)
  Drive: {cols: '1.15fr 1fr', rows: '1fr 1fr', cells: [['drive', '1 / 1 / 3 / 2'], ['behaviours', '1 / 2 / 2 / 3'], ['plotTilt', '2 / 2 / 3 / 3']]},
  Test: {cols: '1fr 1fr', rows: '1fr 1fr', cells: [['plotTilt', '1 / 1 / 2 / 2'], ['plotCmd', '1 / 2 / 2 / 3'], ['plotLegL', '2 / 1 / 3 / 2'], ['plotTiming', '2 / 2 / 3 / 3']]},
  Setup: {cols: '1.3fr 1fr', rows: '1fr 1fr', cells: [['servos', '1 / 1 / 3 / 2'], ['calibration', '1 / 2 / 2 / 3'], ['imu', '2 / 2 / 3 / 3']]},
};

function useRobot() {
  const [, setTick] = useState(0);
  useEffect(() => subscribe(() => setTick(t => t + 1)), []);
  return R.S;
}

function Panel({id, S, ui, expanded, onExpand}) {
  const [title, Comp] = PANELS[id];
  return html`<section class=${'panel' + (expanded ? ' expanded' : '')}>
    <header><b>${title}</b><span class="grow"></span>
      <button class="icon" title=${expanded ? 'back to the workspace' : 'expand'} onClick=${onExpand}>${expanded ? '✕' : '⤢'}</button></header>
    <div class="body"><${Comp} S=${S} ui=${ui}/></div></section>`;
}

// ---- systems list ----
function systems(S) {
  const w = S.walker, P = S.personality, b = battery(S), lim = S.limits || {servo_temp: 60, pi_temp: 75};
  const temps = Object.values(S.joints).filter(j => has(j.temp)).map(j => j.temp);
  const found = Object.values(S.joints).filter(j => j.found).length;
  const faultLevel = pred => { const f = [...faults.entries()].filter(([k, v]) => !v.until && pred(k)); return f.some(([, v]) => v.level === 'error') ? 'bad' : f.length ? 'warn' : 'ok'; };
  const tilt = S.imu ? Math.hypot(S.imu.lean_forward, S.imu.lean_right) : null;
  const busMax = (S.buses || []).map(x => x.pass_ms || 0);
  return [
    ['drive', 'Drive', w.running ? `${w.policy}` : S.mode, w.running ? 'ok' : ''],
    ['walk', 'Walk timing', has(w.tick_ms) ? `${n1(w.tick_ms)} ms · link ${n1(w.link_s, 1)} s` : `link ${n1(w.link_s, 1)} s`, faultLevel(k => k === 'link' || k === 'late')],
    ['servos', 'Servos', `${found}/8 · ${temps.length ? Math.max(...temps) + '°C max' : '?'}`, faultLevel(k => /^(hot|missing|warm|vin)/.test(k))],
    ['imu', 'IMU', tilt !== null ? `${n1(tilt)}° tilt` : 'no reading', faultLevel(k => k.startsWith('imu'))],
    ['power', 'Power and Pi', `${b ? b.volts.toFixed(1) + ' V' : '?'} · Pi ${S.pi && has(S.pi.temp) ? S.pi.temp.toFixed(0) + '°' : '?'}`, faultLevel(k => /^(battery|pi_)/.test(k))],
    ['buses', 'Buses', busMax.length ? `${n1(Math.max(...busMax))} ms/pass` : 'none', faultLevel(k => k.startsWith('bus'))],
    ['behaviours', 'Behaviours', S.gesture ? 'gesture ' + S.gesture : [P.following && 'follow', P.playful && 'playful', P.listening && 'listening'].filter(Boolean).join(', ') || 'idle',
      faultLevel(k => /^(faces|follow|listener)_error/.test(k))],
    ['voice', 'Voice', P.voice.playing ? 'playing' : P.voice.backend || 'no audio', faultLevel(k => k.startsWith('audio'))],
    ['camera', 'Camera', !(S.camera && S.camera.available) ? 'unavailable' : S.detections
      ? [S.detections.people !== null && `${S.detections.people.length} people`, S.detections.faces !== null && `${S.detections.faces.length} faces`].filter(Boolean).join(' · ')
      : 'no detector on', faultLevel(k => k === 'camera')],
    ['calibration', 'Calibration', S.zero_set ? 'zero set' : 'not calibrated', S.zero_set ? 'ok' : 'warn'],
    ...(S.sim ? [['sim', 'Simulator', `${S.sim.physics}${S.sim.paused ? ' · paused' : ''}`, S.sim.fallen ? 'warn' : 'ok']] : []),
    ['system', 'System', '', ''],
  ];
}

// ---- command palette: every action the robot offers, by typing ----
function Palette({onClose}) {
  const [q, setQ] = useState(''), [sel, setSel] = useState(0), [pick, setPick] = useState(null), [params, setParams] = useState({});
  const input = useRef();
  useEffect(() => { input.current && input.current.focus(); }, [pick]);
  const items = useMemo(() => Object.values(R.catalog).filter(a => !q || (a.name + ' ' + a.label + ' ' + a.group).toLowerCase().includes(q.toLowerCase())), [q]);
  const choose = a => {
    if (!a) return;
    if (!Object.keys(a.params).length) { act(a.name); onClose(); return; }
    setPick(a); setParams(Object.fromEntries(Object.entries(a.params).map(([k, p]) => [k, 'default' in p && p.default !== null ? p.default : ''])));
  };
  const run = () => {
    const typed = Object.fromEntries(Object.entries(params).filter(([, v]) => v !== '').map(([k, v]) => {
      const t = pick.params[k].type;
      return [k, t === 'float' || t === 'int' ? +v : t === 'bool' ? v === true || v === 'true' : v];
    }));
    act(pick.name, typed); onClose();
  };
  const key = e => {
    if (e.key === 'Escape') onClose();
    else if (!pick && e.key === 'ArrowDown') { e.preventDefault(); setSel(Math.min(sel + 1, items.length - 1)); }
    else if (!pick && e.key === 'ArrowUp') { e.preventDefault(); setSel(Math.max(sel - 1, 0)); }
    else if (e.key === 'Enter') { e.preventDefault(); pick ? run() : choose(items[sel]); }
  };
  return html`<div class="overlay" onClick=${onClose}><div class="palette" onClick=${e => e.stopPropagation()} onKeyDown=${key}>
    ${!pick ? html`
      <input ref=${input} placeholder="Type an action: bow, get up, volume, zero gyro…" value=${q} onInput=${e => { setQ(e.target.value); setSel(0); }}/>
      <div class="items">${items.slice(0, 14).map((a, k) => html`<div class=${'item' + (k === sel ? ' sel' : '')} onMouseEnter=${() => setSel(k)} onClick=${() => choose(a)}>
        <b>${a.label}</b><span class="sub">${a.group} · ${a.name}${Object.keys(a.params).length ? ' · ' + Object.keys(a.params).join(', ') : ''}</span>
        ${a.danger ? html`<span class="bad">!</span>` : ''}</div>`)}</div>`
    : html`<div class="item"><b>${pick.label}</b><span class="sub">${pick.doc}</span></div>
      ${Object.entries(pick.params).map(([k, p], i) => html`<div class="row"><label style="width:90px">${k}</label>
        ${p.type === 'bool' ? html`<input type="checkbox" checked=${params[k] === true} onChange=${e => setParams({...params, [k]: e.target.checked})}/>`
          : html`<input ref=${i === 0 ? input : null} type=${p.type === 'float' || p.type === 'int' ? 'number' : 'text'} step="any" value=${params[k]}
              placeholder=${'default' in p ? `default ${p.default}` : 'required'} onInput=${e => setParams({...params, [k]: e.target.value})} style="flex:1"/>`}
        <span class="sub">${p.type}</span></div>`)}
      <div class="row"><button class="go" onClick=${run}>Run</button><button onClick=${() => setPick(null)}>Back</button></div>`}
  </div></div>`;
}

// ---- bottom strip ----
function Faults() {
  const all = [...faults.values()].sort((a, b) => (a.until ? 1 : 0) - (b.until ? 1 : 0) || b.since - a.since);
  const t = d => d.toTimeString().slice(0, 8);
  return html`<div class="faults">
    ${!all.length ? html`<div class="sub">No faults.</div>` : all.map(f => html`<div class=${'fault ' + f.level + (f.until ? ' cleared' : '')}>
      <span class="mono">${t(f.since)}${f.until ? '–' + t(f.until) : ''}</span> ${f.text}</div>`)}</div>`;
}

function Console() {
  const [filter, setFilter] = useState('all');
  const box = useRef();
  const shown = log.filter(e => filter === 'all' || (filter === 'problems' ? e.level === 'error' || e.level === 'warn' : e.level === 'ok'));
  useEffect(() => { if (box.current) box.current.scrollTop = box.current.scrollHeight; });
  return html`<div class="console">
    <div class="row">${['all', 'problems', 'actions'].map(f => html`<button class=${'small ' + (filter === f ? 'sel' : '')} onClick=${() => setFilter(f)}>${f}</button>`)}
      <button class="small" onClick=${() => { log.length = 0; }}>clear</button></div>
    <div class="lines" ref=${box}>${shown.slice(-200).map(e => html`<div class=${'line ' + e.level}><span class="mono">${e.t.toTimeString().slice(0, 8)}</span> ${e.text}</div>`)}</div>
  </div>`;
}

// ---- the page ----
function TopBar({S, onPalette, onFaults}) {
  const w = S.walker, b = battery(S), lim = S.limits || {servo_temp: 60, pi_temp: 75};
  const temps = Object.values(S.joints).filter(j => has(j.temp)).map(j => j.temp), hot = temps.length ? Math.max(...temps) : null;
  const af = activeFaults(), errs = af.filter(f => f.level === 'error').length;
  const state = S.mode === 'walking' ? `walking${w.phase ? ' · ' + w.phase : ''}` : S.mode === 'gesture' ? `gesture · ${S.gesture}` : S.mode;
  const linkCls = w.link_s > (w.link_limits || [2])[0] ? 'bad' : w.link_s > 0.8 ? 'warn' : '';
  return html`<header class="top">
    <span class=${'dot ' + (connected() ? 'on' : 'off')} title=${connected() ? 'connected' : 'no connection'}></span><b class="name">JUAN</b>
    <span class="cell"><i>state</i><b class=${S.mode === 'walking' ? 'ok' : S.mode === 'idle' ? '' : 'warn'}>${state}</b></span>
    <span class="cell"><i>policy</i><b>${w.running ? w.policy : w.default || '-'}</b></span>
    <span class="cell"><i>steering</i><b class=${linkCls}>${w.running ? (w.steer_owner || w.command_source || 'page') : '-'}</b><em>link ${n1(w.link_s, 1)} s</em></span>
    <span class="cell"><i>battery</i><b class=${b ? b.level : ''}>${b ? b.volts.toFixed(2) + ' V' : '?'}</b><em>${b ? '~' + b.pct + '%' : ''}</em></span>
    <span class="cell"><i>servos</i><b class=${hot === null ? '' : hot >= lim.servo_temp ? 'bad' : hot >= lim.servo_temp - 10 ? 'warn' : ''}>${hot === null ? '?' : hot + '°C'}</b><em>hottest</em></span>
    <span class="cell"><i>Pi</i><b>${S.pi && has(S.pi.temp) ? S.pi.temp.toFixed(0) + '°C' : '?'}</b><em>${S.pi && has(S.pi.cpu) ? S.pi.cpu.toFixed(0) + '% CPU' : ''}</em></span>
    <button class=${'cell faultsbtn ' + (errs ? 'bad' : af.length ? 'warn' : 'ok')} onClick=${onFaults}><i>faults</i><b>${af.length ? af.length + ' active' : 'none'}</b></button>
    <span class="msg">${connected() ? S.message || '' : 'Lost connection to the robot'}</span>
    <button class="palettebtn" title="every action, by typing (Ctrl/⌘-K)" onClick=${onPalette}>⌘K actions</button>
    <button class="stop" title="stop the policy and any gesture; servos hold (Esc stops the policy)" onClick=${() => { standStill(); act('stop'); }}>STOP</button>
  </header>`;
}

function App() {
  const S = useRobot();
  const [space, setSpace] = useState(() => localStorage.getItem('juan.dev.space') || 'Drive');
  const [focus, setFocus] = useState(null);          // a panel expanded to the whole centre
  const [palette, setPalette] = useState(false);
  const [ui, setUi] = useState({joint: null, unlocked: false});
  ui.set = patch => setUi(u => ({...u, ...patch}));
  useEffect(() => { try { localStorage.setItem('juan.dev.space', space); } catch (e) { /* private mode */ } }, [space]);
  useEffect(() => {
    const k = e => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); setPalette(p => !p); }
    };
    document.addEventListener('keydown', k);
    return () => document.removeEventListener('keydown', k);
  }, []);
  if (!S) return html`<div class="loading">Connecting to the robot…</div>`;
  const ws = WORKSPACES[space];
  return html`<div class="app">
    <${TopBar} S=${S} onPalette=${() => setPalette(true)} onFaults=${() => setFocus(null)}/>
    <nav class="systems">
      ${systems(S).map(([id, label, value, level]) => html`<button class=${'sys' + (focus === id ? ' sel' : '')} onClick=${() => setFocus(focus === id ? null : id)}>
        <span class=${'dot ' + (level || '')}></span><b>${label}</b><i>${value}</i></button>`)}
    </nav>
    <main class="centre">
      <div class="spaces">${Object.keys(WORKSPACES).map(n => html`<button class=${n === space && !focus ? 'sel' : ''}
        onClick=${() => { setSpace(n); setFocus(null); }}>${n}</button>`)}
        ${focus ? html`<span class="sub">· ${PANELS[focus][0]} (✕: back; Esc stops the policy, as on the main page)</span>` : ''}</div>
      ${focus ? html`<div class="grid one"><${Panel} id=${focus} S=${S} ui=${ui} expanded onExpand=${() => setFocus(null)}/></div>`
        : html`<div class="grid" style=${`grid-template-columns:${ws.cols};grid-template-rows:${ws.rows}`}>
          ${ws.cells.map(([id, area]) => html`<div style=${`grid-area:${area};min-height:0;min-width:0;display:flex`}>
            <${Panel} id=${id} S=${S} ui=${ui} onExpand=${() => setFocus(id)}/></div>`)}</div>`}
    </main>
    <aside class="side">
      <section class="panel"><header><b>3D</b></header><div class="body"><${View3DPanel} S=${S}/></div></section>
      <section class="panel"><header><b>Camera</b><span class="grow"></span><button class="icon" title="expand" onClick=${() => setFocus('camera')}>⤢</button></header>
        <div class="body"><${CameraView} S=${S}/></div></section>
    </aside>
    <footer class="bottom">
      <section class="panel"><header><b>Faults</b></header><div class="body"><${Faults}/></div></section>
      <section class="panel"><header><b>Console</b></header><div class="body"><${Console}/></div></section>
    </footer>
    ${palette && html`<${Palette} onClose=${() => setPalette(false)}/>`}
  </div>`;
}

start();
startDriving();
render(html`<${App}/>`, document.getElementById('root'));
document.addEventListener('visibilitychange', () => {
  document.title = document.hidden && R.S && R.S.walker.running ? 'Juan: keep this tab open!' : 'Juan · dev';
});
