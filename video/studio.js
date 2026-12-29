import * as T from 'three';
import { car, components, cockpit } from './car.js';
const q = new URLSearchParams(location.search),
  film = document.querySelector('canvas'),
  ctx = film.getContext('2d');
const W = (film.width = Number(q.get('w') || 960)),
  H = (film.height = (W * 9) / 16);
const renderer = new T.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
const intro=q.has('intro');
renderer.setSize(intro?Math.min(W,960):W,intro?Math.min(H,540):H);
const scene = new T.Scene(),
  camera = new T.PerspectiveCamera(28, 16 / 9, 0.05, 80);
const gradient = ctx.createLinearGradient(0, 0, 0, H);
gradient.addColorStop(0, '#f3f0e9');
gradient.addColorStop(0.58, '#faf8f3');
gradient.addColorStop(1, '#e6e1d7');
const canvas = document.createElement('canvas');
canvas.width = 512;
canvas.height = 256;
const b = canvas.getContext('2d');
b.fillStyle = '#343338';
b.fillRect(0, 0, 512, 256);
b.fillStyle = '#bcbaba';
b.fillRect(0, 0, 512, 95);
b.fillStyle = '#747372';
b.fillRect(0, 170, 512, 86);
for (const x of [0, 168, 308, 426]) {
  b.fillStyle = 'white';
  b.fillRect(x, 65, 82, 46);
  b.fillStyle = '#d4dde3';
  b.fillRect(x, 123, 100, 6);
}
const env = new T.CanvasTexture(canvas);
env.mapping = T.EquirectangularReflectionMapping;
env.colorSpace = T.SRGBColorSpace;
scene.environment = env;
scene.add(new T.HemisphereLight(0xfffefa, 0xe4d9c5, 1.03));
for (const [x, y, z, p] of [
  [3, 5, 3, 1.43],
  [-3, 3, -4, 1.24],
  [-4, 2, 3, 0.69],
]) {
  const l = new T.DirectionalLight(0xfff9ee, p);
  l.position.set(x, y, z);
  scene.add(l);
}
const { body, wheels, canopyGroup } = car(scene),
  parts = components(body);
const shadow = document.createElement('canvas');
shadow.width = shadow.height = 256;
const sc = shadow.getContext('2d'),
  gr = sc.createRadialGradient(128, 128, 0, 128, 128, 128);
for (const [k, a] of [
  [0, 0.83],
  [0.36, 0.63],
  [0.69, 0.22],
  [1, 0],
])
  gr.addColorStop(k, 'rgba(39,30,19,' + a + ')');
sc.fillStyle = gr;
sc.fillRect(0, 0, 256, 256);
const tex = new T.CanvasTexture(shadow);
function shade(x, z, w, h, opacity) {
  const m = new T.Mesh(
    new T.PlaneGeometry(w, h),
    new T.MeshBasicMaterial({ map: tex, transparent: true, opacity, depthWrite: false }),
  );
  m.rotation.x = -Math.PI / 2;
  m.position.set(x, 0, z);
  body.add(m);
}
shade(-0.34, -0.29, 7.4, 4.6, 0.28);
shade(0, 0, 5.86, 3.12, 0.85);
for (const w of wheels) shade(w.position.x, w.position.z, 1.08, 0.62, 1);
const clamp = (x) => Math.max(0, Math.min(1, x));
function ease(a, b, t) {
  const x = clamp((t - a) / (b - a));
  return x * x * (3 - 2 * x);
}
function point(p) {
  const v = p.g.getWorldPosition(new T.Vector3()).project(camera);
  return [(v.x + 1) * 960, (1 - v.y) * 540];
}
function draw(seconds) {
  const t = !intro ? seconds : seconds < 7 ? seconds*2.05/7 : Math.min(7,2.05+(seconds-7)*.45);
  const r = ease(0, 7, t),
    angle = 0.44 + 0.69 * r;
  camera.position.set(
    8.05 * Math.sin(angle),
    3.28 + 0.76 * Math.sin(Math.PI * r) - 0.46 * r,
    8.05 * Math.cos(angle),
  );
  camera.lookAt(0, 0.84, 0);
  body.position.x = -0.77 * (1 - clamp(t / 1.24)) ** 3;
  if(intro)body.position.x=-7.3*(1-clamp(seconds/5.45))**2.6;
  for (const w of wheels) w.rotation.z = -body.position.x / 0.381;
  parts.forEach((p, i) => {
    const x = (t - p.start) / p.duration,
      k = ease(0, 0.7, x) * 0.88 + ease(0.69, 0.965, x) * 0.12;
    const { g } = p;
    if(intro) g.visible=seconds>=3;
    g.position.lerpVectors(p.from, p.to, k);
    g.position.y += 0.33 * Math.sin(k * Math.PI) + 0.014 * Math.sin(ease(0.965, 1.04, x) * Math.PI);
    g.position.z += 0.24 * Math.sin(k * Math.PI);
    g.rotation.set((1 - k) * 0.6, p.twist * (1 - ease(0.08, 0.84, x)), (1 - k) * -0.43);
  });
  if(intro) direct(seconds);
  renderer.render(scene, camera);
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, W, H);
  ctx.drawImage(renderer.domElement, 0, 0,W,H);
  ctx.save();
  ctx.scale(W / 1920, W / 1920);
  const ink = '#202124',
    accent = '#267c7c',
    orange = '#edac69';
  function type(str, x, y, sz, weight = 500, col = ink) {
    ctx.fillStyle = col;
    ctx.font = weight + ' ' + sz + 'px "Open Sans",Arial,sans-serif';
    ctx.fillText(str, x, y);
  }
  if(intro && seconds>18){
    const paper=ctx.createLinearGradient(0,0,0,328)
    paper.addColorStop(0,'#f3f0e9');paper.addColorStop(.57,'rgba(243,240,233,.98)');paper.addColorStop(1,'rgba(243,240,233,0)')
    ctx.globalAlpha=ease(18,19.35,seconds)*(1-ease(35.8,37.1,seconds))
    ctx.fillStyle=paper;ctx.fillRect(0,0,1920,328);ctx.globalAlpha=1
  }
  for (let j = 0; j < 3; j++) {
    ctx.fillStyle = j === 2 ? orange : accent;
    ctx.beginPath();
    ctx.moveTo(104 + j * 16, 98);
    ctx.lineTo(115 + j * 16, 72);
    ctx.lineTo(126 + j * 16, 72);
    ctx.lineTo(115 + j * 16, 98);
    ctx.fill();
  }
  type('D R I V E A R M', 178, 96, 24, 700);
  ctx.textAlign = 'right';
  type(intro?chapter(seconds):'CONCEPT   /   SENSOR INTEGRATION', 1810, 95, 21, 600, '#506060');
  ctx.textAlign = 'left';
  for (const [a, b, title] of intro?headlines:[
    [-1, 1.46, 'The car you own.'],
    [1.46, 5.44, 'Perception.'],
    [5.44, 9, 'One integrated system.'],
  ]) {
    const clock = intro?seconds:t, up = ease(a, a + 0.46, clock),
      down = ease(b - 0.32, b, clock);
    ctx.globalAlpha = up * (1 - down);
    type(title, 102, 204 + 27 * (1 - up) - 20 * down, 76, 600);
  }
  ctx.globalAlpha = 1;
  const sites = {
    'Onboard computer': [110, 792],
    LiDAR: [1190, 234],
    Cameras: [1610, 454],
    Radar: [1500, 1000],
  };
  for (const p of parts) {
    if (!p.label) continue;
    const fade = ease(p.start + 0.67, p.start + 1.23, t) * (1 - ease(5.1, 5.69, t));
    if (!fade) continue;
    const [x, y] = point(p),
      [tx, ty] = sites[p.label];
    if (x < 10 || x > 1910 || y < 10 || y > 1070) continue;
    ctx.globalAlpha = fade * ease(12, 128, Math.min(x, 1920 - x, y, 1080 - y));
    const ax = x,
      ay = y;
    ctx.strokeStyle = '#52746f';
    ctx.lineWidth = 2.3;
    const bar = ty > 700 ? ty - 39 : ty + 18;
    ctx.beginPath();
    ctx.moveTo(ax, ay);
    ctx.lineTo(tx, bar);
    ctx.lineTo(tx + 70, bar);
    ctx.stroke();
    ctx.fillStyle = orange;
    ctx.beginPath();
    ctx.arc(ax, ay, 7, 0, 7);
    ctx.fill();
    type(p.label, tx, ty, 29, 600);
  }
  ctx.globalAlpha = 1;
  type('0' + (intro?[7,18,27,35,46].filter(e=>seconds>=e).length+1:t < 1.46 ? 1 : t < 5.44 ? 2 : 3), 108, 1001, 26, 700, accent);
  ctx.fillStyle = '#c7c7bd';
  ctx.fillRect(170, 991, 240, 3);
  ctx.fillStyle = accent;
  ctx.fillRect(170, 991, (intro?seconds/45:t/7) * 240, 3);
  if(intro) reveal(seconds,ctx,type);
  ctx.restore();
}
window.draw = draw;
const sound=new Audio();
sound.preload='none';
if(!intro) sound.src='preview/assembly.mp3';
let time = 0,
  last = 0,
  id = 0;
const button = document.querySelector('button'),
  slider = document.querySelector('input');
function show(t) {
  time = t;
  slider.value = t;
  document.querySelector('output').value = t.toFixed(2) + ' s';
  draw(t);
}
function stop() {
  sound.pause();
  cancelAnimationFrame(id);
  id = 0;
  button.textContent = 'Play';
}
function frame(now) {
  show(Math.min(7, sound.paused ? Math.max(0,(now-last)/1000) : sound.currentTime));
  if (time >= 7) stop();
  else id = requestAnimationFrame(frame);
}
button.onclick = () => {
  if (id) return stop();
  last = performance.now() - (time === 7 ? 0 : time * 1000);
  sound.currentTime=time===7?0:time;
  sound.play().catch(()=>{document.querySelector('a').textContent='Open video with audio';});
  button.textContent = 'Pause';
  id = requestAnimationFrame(frame);
};
slider.oninput = () => {
  stop();
  show(+slider.value);
};
const headlines=[
 [0.25,7,'The car you own.'],[7,14.8,'Perception.'],[14.8,18,'One integrated system.'],
 [18,21.6,'What about existing cars?'],[21.6,24.45,'The cost of modification.'],[24.45,27,'Or replacement.'],
 [27,30.8,'What if we taught…'],[30.8,35,'…a robot to drive?']
];
function chapter(s){return s<7?'CONCEPT   /   THE EVERYDAY CAR':s<18?'CONCEPT   /   SENSOR INTEGRATION':s<27?'CONCEPT   /   ADOPTION':s<35?'CONCEPT   /   ROBOTIC DRIVER':'CONCEPT   /   INSTALLATION'}
let extras
function createExtras(){
  // Each background car shares the same meshes. Clone before fitting the cockpit.
  const fleet=[]
  for(const side of [-1,1])for(const row of [-1,1]){
    const other=body.clone()
    for(const p of [...parts].reverse())other.remove(other.children[body.children.indexOf(p.g)])
    const hub=wheels.map(w=>other.children[body.children.indexOf(w)])
    other.traverse(o=>{
      if(o.material?.color?.getHex()===0x267c7c){
        o.material=o.material.clone()
        o.material.color.setHex(row*side===1?0xb9b2a2:0x89999d)
      }
    })
    scene.add(other)
    fleet.push({other,side,row,hub})
  }
  return {fleet,pose:cockpit(body)}
}
function direct(s){
 if(s<18&&!extras)return
 if(!extras)extras=createExtras()
 const pull=ease(18,22.8,s)*(1-ease(25.3,29.7,s))
 const turn=ease(18,26,s)
 const close=ease(29.1,34,s)
 const orbit=1.13-.78*turn-.94*ease(27,34.9,s)-.3*ease(34.9,39,s)
 const range=8.05+4.9*pull-6.36*close-.27*ease(34.3,39,s)
 const cx=-.16*close, cz=.31*close
 camera.position.set(cx+range*Math.sin(orbit),2.82+13.7*pull-.72*close,cz+range*Math.cos(orbit))
 camera.lookAt(cx,.84+.528*close+1.11*pull,cz)
 for(const {other,side,row,hub} of extras.fleet){
   other.visible=s>18&&s<29.6
   const x=side*(5.37+(1-ease(18,22+row*.6,s))*8+ease(25+side*.45,28.8,s)*9)
   other.position.set(x,0,row*1.92)
   other.rotation.y=side===1?Math.PI:0
   hub.forEach(h=>h.rotation.z=side*x/.381)
 }
 if(s>27)parts.forEach((p,i)=>{
   const k=ease(27.23+i*.23,29.35+i*.23,s)
   p.g.position.lerpVectors(p.to,p.from,k*1.6)
   p.g.rotation.set(k*.41,p.twist*k,-k*.5)
   p.g.visible=k<1
 })
 else parts.forEach(p=>p.g.visible=true)
 canopyGroup.position.y=ease(29.76,32.35,s)*4.7
 canopyGroup.visible=s<32.35
 extras.pose(s,ease)
}
function reveal(s,ctx,type){
 if(s<35)return
 const a=ease(35,35.8,s),b=ease(37.1,38.15,s)
 if(b){
   ctx.globalAlpha=b;ctx.fillStyle='#f3f0e9';ctx.fillRect(0,0,1920,1080)
 }
 ctx.globalAlpha=a
 type('DRIVEARM',100,218-18*a+265*b,86+39*b,700,'#202124')
 ctx.globalAlpha=b
 type('Embodied Autonomous Driving',106,538,43,500,'#267c7c')
 ctx.fillStyle='#edac69';ctx.fillRect(108,320,92*b,9)
 type('MUJOCO   /   RECORDED SIMULATION',110,758,26,700,'#267c7c')
 type('SO-101     ·     V2-7500     ·     2× playback',110,811,27,500,'#434d4d')
}
show(0);
