// Live plots: any signals from the state (store.SIGNALS: tilt, gyro, commands, joint angles and targets, temperatures,
// timing), the last 10-120 s, 10 samples a second. Drawn on a canvas, so a full screen of them costs the robot nothing:
// the data comes from the same state stream the page already reads.
import {html, useEffect, useRef, useState} from '../vendor/preact-htm.module.js';
import {Select} from './select.js';
import {SIGNALS, history} from './store.js';

const COLORS = ['#4fc3f7', '#ffb74d', '#81c784', '#e57373', '#ba68c8', '#fff176', '#4db6ac', '#f06292'];
const PRESETS = {
  'Tilt': ['tilt fwd', 'tilt right'],
  'Command': ['cmd fwd', 'cmd side', 'cmd turn'],
  'Left leg': ['L hip pitch angle', 'L hip pitch target', 'L knee angle', 'L knee target', 'L ankle angle', 'L ankle target'],
  'Right leg': ['R hip pitch angle', 'R hip pitch target', 'R knee angle', 'R knee target', 'R ankle angle', 'R ankle target'],
  'Temperatures': ['L hip roll °C', 'L hip pitch °C', 'L knee °C', 'L ankle °C', 'R hip roll °C', 'R hip pitch °C', 'R knee °C', 'R ankle °C'],
  'Timing': ['step ms', 'bus ms', 'link s'],
  'Gyro': ['gyro x', 'gyro y', 'gyro z'],
};

function draw(canvas, names, seconds) {
  const dpr = window.devicePixelRatio || 1, W = canvas.clientWidth, H = canvas.clientHeight;
  if (!W || !H) return;
  if (canvas.width !== W * dpr) { canvas.width = W * dpr; canvas.height = H * dpr; }
  const g = canvas.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, W, H);
  const t = history.t, now = Date.now() / 1000, t0 = now - seconds;
  let lo = Infinity, hi = -Infinity;
  for (const n of names) for (let i = 0; i < t.length; i++) {
    const v = (history.series[n] || [])[i];
    if (t[i] >= t0 && v !== null && v !== undefined) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  }
  if (!Number.isFinite(lo)) { g.fillStyle = '#7a8591'; g.fillText('no data yet', 8, 16); return; }
  if (hi - lo < 1e-6) { hi += 0.5; lo -= 0.5; }
  const pad = (hi - lo) * 0.08; lo -= pad; hi += pad;
  const L = 44, B = 16, x = tt => L + (tt - t0) / seconds * (W - L - 4), y = v => (H - B) - (v - lo) / (hi - lo) * (H - B - 4);
  g.strokeStyle = '#2a3038'; g.fillStyle = '#7a8591'; g.font = '10px ui-monospace, monospace'; g.lineWidth = 1;
  for (let k = 0; k <= 4; k++) {
    const v = lo + (hi - lo) * k / 4, yy = y(v);
    g.beginPath(); g.moveTo(L, yy); g.lineTo(W, yy); g.stroke();
    g.fillText(Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(2), 2, yy + 3);
  }
  for (let s = 0; s <= seconds; s += seconds <= 30 ? 5 : 20) { const xx = x(now - s); g.fillText(`-${s}s`, xx - 10, H - 3); }
  if (lo < 0 && hi > 0) { g.strokeStyle = '#4a525c'; g.beginPath(); g.moveTo(L, y(0)); g.lineTo(W, y(0)); g.stroke(); }
  names.forEach((n, k) => {
    const s = history.series[n] || [];
    g.strokeStyle = COLORS[k % COLORS.length]; g.lineWidth = n.endsWith('target') ? 1 : 1.6;
    g.setLineDash(n.endsWith('target') ? [4, 3] : []);
    g.beginPath();
    let pen = false;
    for (let i = 0; i < t.length; i++) {
      if (t[i] < t0 || s[i] === null || s[i] === undefined) { pen = false; continue; }
      if (pen) g.lineTo(x(t[i]), y(s[i])); else { g.moveTo(x(t[i]), y(s[i])); pen = true; }
    }
    g.stroke();
  });
  g.setLineDash([]);
}

export function Plot({initial = 'Tilt', compact = false}) {
  const canvas = useRef();
  const [names, setNames] = useState(PRESETS[initial] || [initial]);
  const [seconds, setSeconds] = useState(30);
  const [adding, setAdding] = useState('');
  useEffect(() => {
    let id;
    const loop = () => { if (canvas.current) draw(canvas.current, names, seconds); id = requestAnimationFrame(loop); };
    id = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(id);
  }, [names, seconds]);
  const last = n => { const s = history.series[n] || []; const v = s[s.length - 1]; return v === null || v === undefined ? '?' : v.toFixed(2); };
  return html`<div class=${'plot' + (compact ? ' compact' : '')}>
    <div class="row">
      <${Select} onChange=${e => { if (e.target.value) setNames(PRESETS[e.target.value]); }}>
        <option value="">preset…</option>${Object.keys(PRESETS).map(p => html`<option value=${p}>${p}</option>`)}</${Select}>
      <${Select} value=${adding} onChange=${e => { const v = e.target.value; if (v && !names.includes(v)) setNames([...names, v]); setAdding(''); }}>
        <option value="">+ signal…</option>${Object.keys(SIGNALS).map(s => html`<option value=${s}>${s} (${SIGNALS[s][1]})</option>`)}</${Select}>
      <${Select} value=${seconds} onChange=${e => setSeconds(+e.target.value)}>${[10, 30, 60, 120].map(s => html`<option value=${s}>${s} s</option>`)}</${Select}>
    </div>
    <div class="legend">${names.map((n, k) => html`<span style=${`color:${COLORS[k % COLORS.length]}`} title="click to remove"
      onClick=${() => setNames(names.filter(x => x !== n))}>■ ${n} <b>${last(n)}</b> ${SIGNALS[n] ? SIGNALS[n][1] : ''} ×</span>`)}</div>
    <canvas ref=${canvas}></canvas>
  </div>`;
}
