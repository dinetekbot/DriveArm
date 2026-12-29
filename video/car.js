import * as T from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
const paint = (color, metalness = 0.22, roughness = 0.33) =>
  new T.MeshStandardMaterial({ color, metalness, roughness });
const teal = paint(0x267c7c, 0.49, 0.29),
  rubber = paint(0x202127, 0, 0.75),
  trim = paint(0x111c22, 0.35, 0.32),
  glass = paint(0x1c303a, 0.56, 0.15),
  silver = paint(0xc5c7c2, 0.72, 0.26),
  alloy = paint(0x657275, 0.68),
  ivory = paint(0xe2e1d8, 0.32),
  orange = paint(0xed9d51, 0.25),
  black = paint(0x080b0f, 0.12),
  led = new T.MeshBasicMaterial({ color: 0xfff9dd }),
  red = new T.MeshBasicMaterial({ color: 0xef523c });
const Z = Math.PI / 2,
  V = (...v) => new T.Vector3(...v);
export function group(parent, x = 0, y = 0, z = 0) {
  const g = new T.Group();
  g.position.set(x, y, z);
  parent.add(g);
  return g;
}
function obj(parent, geo, mat, x = 0, y = 0, z = 0) {
  const m = new T.Mesh(geo, mat);
  parent.add(m);
  m.position.set(x, y, z);
  return m;
}
function box(g, m, x, y, z, a, b, c, r = 0.025) {
  return obj(g, new RoundedBoxGeometry(a, b, c, 2, r), m, x, y, z);
}
function cyl(g, m, x, y, z, r, h) {
  return obj(g, new T.CylinderGeometry(r, r, h, 48), m, x, y, z);
}
function line(g, mat, r, points) {
  return obj(g, new T.TubeGeometry(new T.CatmullRomCurve3(points.map((p) => V(...p))), 32, r, 8), mat);
}
function surface(g, mat, n, k, point) {
  const a = [],
    f = [];
  for (let i = 0; i <= n; i++)
    for (let j = 0; j <= k; j++) {
      a.push(...point(i / n, j / k));
      const q = i * (k + 1) + j;
      if (i * j) f.push(q - k - 2, q - 1, q, q - k - 2, q, q - k - 1);
    }
  const geo = new T.BufferGeometry();
  geo.setAttribute('position', new T.Float32BufferAttribute(a, 3));
  geo.setIndex(f);
  geo.computeVertexNormals();
  const m = mat.clone();
  m.side = T.DoubleSide;
  return obj(g, geo, m);
}
function wheel(parent, x, s) {
  const g = group(parent, x, 0.381, s * 0.882);
  obj(g, new T.TorusGeometry(0.302, 0.081, 14, 56), rubber).scale.z = 1.52;
  const disc = (mat, r, z, d) => {
    cyl(g, mat, 0, 0, z * s, r, d).rotation.x = Z;
  };
  disc(rubber, 0.335, 0, 0.196);
  disc(trim, 0.267, 0.095, 0.025);
  disc(alloy, 0.207, 0.106, 0.008);
  obj(g, new T.TorusGeometry(0.255, 0.012, 8, 56), silver, 0, 0, s * 0.114);
  for (let j = 0; j < 10; j++) {
    const spoke = group(g);
    spoke.rotation.z = (j * Math.PI) / 5;
    box(spoke, silver, 0.15, 0, s * 0.119, 0.197, 0.034, 0.021, 0.007).rotation.z = 0.16;
  }
  disc(trim, 0.073, 0.123, 0.024);
  disc(silver, 0.044, 0.139, 0.01);
  return g;
}
export function car(scene) {
  const body = group(scene),
    wheels = [];
  // Continuous bonnet and shoulder sections. Cut the lower skin around each axle.
  const half = (x) => 0.981 - 0.12 * (Math.abs(x) / 2.22) ** 6;
  const deck = (x) => 1.006 - 0.142 * (Math.abs(x) / 2.22) ** 4 + 0.016 * Math.cos(x * 2);
  const arch = (x) => {
    const d = Math.abs(Math.abs(x) - 1.403);
    return d < 0.427 ? 0.382 + Math.sqrt(0.427 ** 2 - d * d) : 0.203;
  };
  for (const s of [-1, 1]) {
    surface(body, teal, 270, 32, (u, v) => {
      const x = 4.44 * u - 2.22,
        h = deck(x),
        a = arch(x);
      v = 1 - (1 - v) ** 2.7;

      return [
        x,
        a + (h - a) * v,
        s *
          half(x) *
          Math.pow(Math.max(0, 1 - ((a + (h - a) * v) / h) ** 14), 0.36) *
          (1 - 0.065 * Math.exp(-v * 10)),
      ];
    });
    for (const x of [-1.403, 1.403]) {
      wheels.push(wheel(body, x, s));
      cyl(body, trim, x, 0.381, 0.76 * s, 0.425, 0.29).rotation.x = Z;
      const points = [];
      for (let i = 0; i <= 32; i++) {
        let a = (Math.PI * i) / 32,
          X = x + 0.425 * Math.cos(a);
        points.push([X, 0.378 + 0.425 * Math.sin(a), s * (half(X) - 0.022)]);
      }
      line(body, trim, 0.026, points);
    }
    box(body, trim, 0, 0.209, s * 0.909, 1.98, 0.084, 0.096);
    box(body, silver, 0, 0.244, s * 0.956, 1.93, 0.012, 0.01);
    for (const x of [-0.71, 0.18]) {
      line(body, trim, 0.0045, [
        [x, 0.944, s * 0.736],
        [x - 0.026, 0.815, s * 0.965],
        [x - 0.025, 0.56, s * 0.983],
        [x, 0.296, s * 0.965],
      ]);
      box(body, alloy, x + 0.148, 0.78, s * 0.98, 0.173, 0.028, 0.025, 0.011);
    }
    box(body, trim, 0.8, 0.98, s * 0.922, 0.136, 0.067, 0.23).rotation.y = s * 0.25;
    box(body, teal, 0.77, 1.03, s * 1.072, 0.242, 0.108, 0.151, 0.05);
    box(body, led, 0.86, 1.032, s * 1.115, 0.041, 0.012, 0.053);
  }
  box(body, teal, 0, 0.488, 0, 4.434, 0.561, 1.59, 0.126);
  for (const s of [-1, 1]) {
    box(body, teal, 2.119 * s, 0.5, 0, 0.203, 0.614, 1.684, 0.09);
    box(body, trim, 2.042 * s, 0.213, 0, 0.379, 0.09, 1.72, 0.037);
  }
  box(body, trim, 0, 0.215, 0, 4.32, 0.114, 1.568, 0.05);
  const roofStart=body.children.length;
  // Smoked canopy, roof skin, pillars and beltline share the same contours.
  const profile = new T.CatmullRomCurve3([
    V(-1.72, 0.936, 0.807),
    V(-1.33, 1.156, 0.773),
    V(-0.866, 1.405, 0.712),
    V(-0.55, 1.459, 0.68),
    V(0.237, 1.444, 0.669),
    V(0.496, 1.365, 0.689),
    V(1.216, 0.959, 0.811),
  ]);
  function canopy(u, v, lift = 0) {
    const { x, y, z } = profile.getPoint(u);
    return [x, y - 0.05 * v * v + lift, z * v];
  }
  surface(body, glass, 72, 16, (u, v) => canopy(u, 2 * v - 1));
  surface(body, teal, 36, 14, (u, v) => canopy(0.298 + u * 0.397, 2 * v - 1, 0.012));
  for (const s of [-1, 1]) {
    const edge = (u) => canopy(u, s);
    surface(body, glass, 76, 6, (u, v) => {
      let [x, y, z] = edge(u);
      return [x, T.MathUtils.lerp(y, 0.89, v), T.MathUtils.lerp(z, 0.907 * s, v)];
    });
    line(
      body,
      silver,
      0.012,
      Array.from({ length: 25 }, (_, i) => edge(i / 24)),
    );
    line(body, trim, 0.018, [
      [-1.72, 0.9, s * 0.908],
      [-0.38, 0.9, s * 0.943],
      [1.216, 0.9, s * 0.908],
    ]);
    for (const [u, w, dx, m] of [
      [0.28, 0.166, -0.48, teal],
      [0.47, 0.039, -0.06, trim],
      [0.7, 0.032, 0.671, teal],
    ]) {
      const [x, y, z] = edge(u);
      surface(body, m, 6, 8, (a, b) => [
        x + dx * b + (a - 0.5) * w * 2,
        y + (0.894 - y) * b,
        s * (0.015 + Math.abs(z) * (1 - b) + 0.91 * b),
      ]);
    }
  }
  const canopyGroup=group(body);
  canopyGroup.add(...body.children.slice(roofStart,-1));
  // Lamp housings, floating running lights, recessed air intake.
  for (const s of [-1, 1]) {
    box(body, trim, 2.192, 0.699, 0.524 * s, 0.093, 0.155, 0.576, 0.046);
    box(body, led, 2.241, 0.734, 0.518 * s, 0.012, 0.025, 0.49, 0.006);
    for (let i = 0; i < 3; i++)
      box(body, led, 2.241, 0.678, s * (0.548 + i * 0.068), 0.012, 0.042, 0.037, 0.005);
    box(body, orange, 2.222, 0.693, s * 0.797, 0.024, 0.086, 0.034);
    box(body, red, -2.189, 0.682, s * 0.558, 0.09, 0.095, 0.511);
  }
  box(body, trim, 2.197, 0.384, 0, 0.099, 0.204, 1.43, 0.045);
  for (let i = -2; i <= 2; i++) box(body, alloy, 2.25, 0.383 + i * 0.031, 0, 0.009, 0.007, 1.298);
  box(body, silver, 2.225, 0.715, 0, 0.024, 0.049, 0.106);
  box(body, trim, 2.115, 0.217, 0, 0.204, 0.066, 1.654);
  return { body, wheels, canopyGroup };
}
export function components(body) {
  const parts = [];
  function part(label, to, from, start, duration, twist) {
    const g = group(body);
    parts.push({ g, label, to: V(...to), from: V(...from), start, duration, twist });
    return g;
  }
  const lidar = part('LiDAR', [-0.24, 1.467, 0], [0.25, 4.16, -0.25], 0.64, 3.44, 1.7);
  for (const [y, r, h, m] of [
    [0.033, 0.251, 0.064, trim],
    [0.075, 0.235, 0.042, silver],
    [0.162, 0.218, 0.14, glass],
    [0.216, 0.221, 0.014, orange],
    [0.257, 0.222, 0.06, ivory],
    [0.294, 0.154, 0.014, alloy],
  ])
    cyl(lidar, m, 0, y, 0, r, h);
  for (let j = 0; j < 12; j++) {
    const p = group(lidar);
    p.rotation.y = (j * Math.PI) / 6;
    box(p, black, 0.219, 0.153, 0, 0.014, 0.059, 0.042);
  }
  for (const s of [1, -1]) {
    let camera = part(
      s === -1 ? 'Cameras' : '',
      [0.707, 1.094, 0.986 * s],
      [2.41, 4.55, s * 4.5],
      1.23 + (s === 1 ? 0.32 : 0),
      3.24,
      -1.45 * s,
    );
    box(camera, trim, 0, 0, 0, 0.221, 0.149, 0.179, 0.037);
    box(camera, ivory, -0.041, 0.009, 0, 0.168, 0.161, 0.197, 0.04);
    for (const [x, r, m] of [
      [0.097, 0.072, trim],
      [0.124, 0.059, silver],
      [0.14, 0.046, glass],
    ])
      cyl(camera, m, x, 0, 0, r, 0.04).rotation.z = Z;
  }
  const radar = part('Radar', [2.262, 0.39, 0], [6.19, 0.79, 0.55], 1.28, 3.83, 1.33);
  box(radar, alloy, 0, 0, 0, 0.065, 0.183, 0.391, 0.03);
  box(radar, black, 0.042, 0, 0, 0.041, 0.157, 0.352);
  for (let i = -2; i <= 2; i++) box(radar, orange, 0.064, 0, i * 0.059, 0.01, 0.078, 0.011);
  const cpu = part('Onboard computer', [-1.897, 0.953, 0], [-6.5, 0.16, 2.74], 1.45, 4.13, -1.14);
  box(cpu, trim, 0, 0.033, 0, 0.39, 0.086, 0.704);
  box(cpu, silver, 0, 0.09, 0, 0.383, 0.081, 0.666);
  for (let i = -6; i <= 6; i++) box(cpu, alloy, 0, 0.142, i * 0.046, 0.342, 0.043, 0.023, 0.006);
  box(cpu, orange, 0, 0.082, 0.342, 0.19, 0.032, 0.018);
  return parts;
}

// Concept cutaway rig. Local X is the direction of travel, Y points up.
export function cockpit(body){
 const g=group(body)
 box(g,trim,0,.994,0,1.69,.072,1.39,.035)
 for(const s of [-1,1]){
  box(g,alloy,-.24,1.046,s*.344,.47,.074,.467,.03)
  box(g,trim,-.5,1.21,s*.344,.13,.425,.46,.055).rotation.z=.21
  box(g,alloy,-.55,1.441,s*.344,.124,.16,.224,.053)
 }
 box(g,trim,.698,1.083,0,.44,.237,1.5,.09)
 box(g,teal,.47,1.136,0,.045,.05,1.4,.02)
 for(const z of [-.6,-.24,.04,.605]) box(g,alloy,.474,1.075,z,.02,.045,.13,.008)
 box(g,black,.45,1.261,.36,.104,.19,.388,.035)
 box(g,teal,.394,1.278,.36,.004,.086,.298,.001)
 for(let i=0;i<7;i++)box(g,ivory,.389,1.271,.249+i*.034,.006,.023+i*.004,.014)
 const w=group(g,.242,1.26,.36)
 w.rotation.y=-Z
 const ring=obj(w,new T.TorusGeometry(.185,.021,12,72),trim)
 obj(w,new T.TorusGeometry(.186,.007,8,64),orange,0,0,.018)
 for(const a of [0,Math.PI,-Z]){
  const spoke=group(w);spoke.rotation.z=a
  box(spoke,alloy,.102,0,0,.162,.029,.026,.009)
 }
 for(const [z,r,m] of [[-.1,.046,trim],[0,.068,trim],[.031,.037,silver]]){
  cyl(w,m,0,0,z,r,z===-.1?.198:.04).rotation.x=Z
 }
 cyl(w,orange,0,.185,.045,.019,.098).rotation.x=Z
 const arm=group(g,-.326,1.092,.36)
 cyl(arm,trim,0,0,0,.135,.049)
 cyl(arm,ivory,0,.042,0,.109,.068)
 cyl(arm,orange,0,.083,0,.105,.015)
 const shoulder=group(arm,0,.165,0)
 function joint(p,r){
  for(const [radius,h,m] of [[r,r*1.92,ivory],[r*.68,r*2.01,trim],[r*.3,r*2.06,orange]])
    cyl(p,m,0,0,0,radius,h).rotation.x=Z
 }
 function link(p,l){
  box(p,ivory,l/2,0,0,l,.085,.115,.022)
  box(p,alloy,l/2,.042,0,l*.61,.009,.057,.004)
  line(p,trim,.009,[[0,.04,-.044],[l*.5,.065,-.04],[l,.055,-.04]])
  return group(p,l,0,0)
 }
 joint(shoulder,.076)
 const elbow=link(shoulder,.326);joint(elbow,.067)
 const wrist=link(elbow,.292);joint(wrist,.054)
 box(wrist,trim,.061,0,0,.079,.07,.094,.012)
 const jaws=[]
 for(const s of [-1,1]){
  const jaw=group(wrist,.1,0,0)
  box(jaw,ivory,.028,0,0,.103,.019,.058,.007)
  box(jaw,trim,.04,-s*.01,0,.044,.007,.042,.003)
  jaws.push(jaw)
 }
 return (s,ease)=>{
  g.visible=s>=30
  const lower=ease(32.25,35.1,s), reach=ease(34.35,36.79,s),close=ease(36.72,36.98,s)
  arm.position.y=1.092+2.18*(1-lower)
  const x=.235+.134*reach,y=.279-.091*reach
  const b=-Math.acos((x*x+y*y-.326**2-.292**2)/(2*.326*.292))
  const a=Math.atan2(y,x)-Math.atan2(.292*Math.sin(b),.326+.292*Math.cos(b))
  shoulder.rotation.z=a;elbow.rotation.z=b;wrist.rotation.z=-a-b
  jaws.forEach((j,i)=>j.position.y=(i?1:-1)*(.065-.032*close))
 }
}
