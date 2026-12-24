import {$, get, num, pct, line, stats, group, range} from './kit.js';

const data = await get('data.json'), R = data.rows, n = R.length, hits = [0];
R.forEach(r => hits.push(hits.at(-1) + r[2]));
const curve = Array.from({length:101}, (_, i) => Math.round(n * i / 100)), cv = $('#field');
let calls = 300, geo;

function field() {
  const W = cv.clientWidth, H = cv.clientHeight, d = devicePixelRatio, s = Math.sqrt(W * H / n), cols = Math.ceil(W / s), rows = Math.ceil(n / cols), sy = Math.min(W / cols, H / rows);
  cv.width = W * d; cv.height = H * d; geo = {cols, sx:W / cols, sy};
  const c = cv.getContext('2d'), show = $('#show').checked; c.scale(d, d);
  R.forEach((r, i) => {
    const on = i < calls, left = show && r[2];
    c.fillStyle = left ? (on ? '#f5a3ff' : '#eb6263') : on ? '#8a8578' : '#33322d';
    c.beginPath(); c.arc((i % cols + .5) * geo.sx, (Math.floor(i / cols) + .5) * sy, sy * (left ? .42 : .3), 0, 7); c.fill();
  });
}
function draw() {
  const c = hits[calls], p = calls ? c / calls : 0;
  stats($('#stats'), [[num(calls), 'calls'], [num(c), `of ${data.departures} departures reached`], [calls ? pct(p) : '–', 'of calls reach someone leaving'], [calls ? num(p / (data.departures / n), 2) + '×' : '–', 'better than calling at random']]);
  group($('#quick'), [['30','Top 1%'],['150','5%'],['300','10%'],['600','20%']], String(calls), v => { $('#calls').value = v; $('#calls').oninput(); });
  field();
  line($('#gain'), {x:[0, n], y:[0, data.departures], xTitle:'Calls', label:'Departures reached by number of calls', rules:[{x:calls, label:num(calls) + ' calls', end:calls > n / 2}],
    onX:v => { $('#calls').value = v; $('#calls').oninput(); }, tipX:v => num(v) + ' calls', tipY:v => num(v),
    series:[{name:'Model', color:'var(--s1)', pts:curve.map(k => [k, hits[k]]), width:2.5}, {name:'Random', color:'#99958c', dash:true, pts:curve.map(k => [k, k * data.departures / n])}]});
}
cv.onpointermove = e => {
  const b = cv.getBoundingClientRect(), i = Math.floor((e.clientY - b.top) / geo.sy) * geo.cols + Math.floor((e.clientX - b.left) / geo.sx), r = R[i];
  if (!r) return;
  $('#one').innerHTML = `<b>Rank ${num(i + 1)}</b> <span class="dim">· estimated risk ${pct(r[1])}</span><br><small>${r[6]} complaint${r[6] === 1 ? '' : 's'} · contract ends in ${r[4]} month${r[4] === 1 ? '' : 's'}<br>price ${r[8] >= 0 ? 'up' : 'down'} ${pct(Math.abs(r[8]), 1)} this year · customer for ${r[3]} months${$('#show').checked ? `<br><b>${r[2] ? 'Leaves' : 'Stays'}</b>` : ''}</small>`;
};
$('#show').onchange = field;
new ResizeObserver(field).observe(cv);
range('#calls', v => { calls = v; draw(); }); draw();
