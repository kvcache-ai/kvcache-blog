import { formatDate } from './recap.js';

const tau = 2 * Math.PI;
const gold = '#ffda98';
const ice = '#a1cfff';
const white = '#fff7e8';
const palette = [gold, ice, '#c1afff', '#8cddcc', '#f19c85'];
const dnaColors = [...palette, '#ffb6df', '#c4eb88', '#68dfee', '#adb9cc'];
const monthLabels = 'Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split(' ');
const reduce = matchMedia('(prefers-reduced-motion: reduce)');

function image(path) {
  const bitmap = new Image();
  bitmap.src = './media/' + path;
  return bitmap;
}
const backdrop = image('moon.webp');
const pastry = image('pastry.webp');
export const ready = Promise.all([backdrop.decode(), pastry.decode(), document.fonts.ready]);

function point(radius, angle) {
  return [radius * Math.cos(angle), radius * Math.sin(angle)];
}

function circle(g, x, y, r, fill, stroke, width = 1) {
  g.beginPath();
  g.arc(x, y, r, 0, tau);
  if (fill) {
    g.fillStyle = fill;
    g.fill();
  }
  if (stroke) {
    g.lineWidth = width;
    g.strokeStyle = stroke;
    g.stroke();
  }
}

function line(g, a, b, color, width = 1) {
  g.beginPath();
  g.moveTo(...a);
  g.lineTo(...b);
  g.lineWidth = width;
  g.strokeStyle = color;
  g.stroke();
}

function glow(g, x, y, r, color) {
  const light = g.createRadialGradient(x, y, 0, x, y, r);
  light.addColorStop(0, color);
  light.addColorStop(1, color.slice(0, 7) + '00');
  circle(g, x, y, r, light);
}

function star(g, x, y, size, color = gold) {
  glow(g, x, y, size * 1.7, color + '4d');
  g.beginPath();
  for (let i = 0; i < 8; i++) {
    const [dx, dy] = point(i % 2 ? size * .19 : size, i * tau / 8);
    g.lineTo(x + dx, y + dy);
  }
  g.closePath();
  g.fillStyle = color;
  g.fill();
}

function text(g, value, x, y, size, color = white, family = '"DM Sans", sans-serif', width = 900) {
  g.fillStyle = color;
  g.font = size + 'px ' + family;
  g.textBaseline = 'middle';
  g.textAlign = 'center';
  g.fillText(value, x, y, width);
}

function moon(g, r) {
  glow(g, 0, 0, r * 1.38, '#ffc78064');
  g.save();
  circle(g, 0, 0, r);
  g.clip();
  g.drawImage(backdrop, 829, 35, 658, 636, -r, -r, r * 2, r * 2);
  g.restore();
  circle(g, 0, 0, r, null, '#ffdfaa77', 1.5);
}

function clamp(n) {
  return Math.min(1, Math.max(0, n));
}

function ease(n) {
  return 1 - Math.pow(1 - clamp(n), 3);
}

// Generate a transparent, high-resolution keepsake once per profile.
export function bake(data) {
  const cake = document.createElement('canvas');
  cake.width = cake.height = 1200;
  const g = cake.getContext('2d');
  g.drawImage(pastry, 0, 0, 1200, 1200);
  g.translate(600, 600);
  g.lineCap = 'round';
  const initials = data.community ? 'MC' : data.login.slice(0, 2).toUpperCase();
  function emboss(color, offset) {
    g.save();
    g.translate(offset, offset);
    g.strokeStyle = color;
    circle(g, 0, 0, 285, null, color, 6);
    circle(g, 0, 0, 118, null, color, 10);
    for (let i = 0; i < 12; i++) {
      g.lineWidth = 8;
      g.beginPath();
      g.moveTo(0, -137);
      g.bezierCurveTo(-30, -151, -47, -205, 0, -240);
      g.bezierCurveTo(47, -205, 30, -151, 0, -137);
      g.stroke();
      line(g, [0, -157], [0, -214], color, 6);
      circle(g, 0, -266, 7, color);
      g.rotate(tau / 12);
    }
    const beads = 24 + data.reviewed % 29;
    for (let i = 0; i < beads; i++) circle(g, ...point(129, tau * i / beads), 3.5, color);
    // Fine accents on the outer band mark the releases and the user's seed.
    for (let i = 0; i < data.releases; i++) {
      const angle = (i + .5) * tau / 12 + (data.seed % 12) * tau / 12;
      circle(g, ...point(259, angle), 7, null, color, 4);
    }
    text(g, initials, 0, 4, 133, color, 'Instrument, serif', 182);
    text(g, '✦', 0, -75, 36, color);
    g.restore();
  }
  emboss('#7c3105', 5);
  emboss('#ffdf8a', -4);
  emboss('#d47a17', 0);
  text(g, '2026', 0, 78, 34, '#622503');
  return cake;
}

function communityFlag(g, x, base, time) {
  g.save();
  g.translate(x, base);
  const ripple = 9 * Math.sin(time * 2.7) * Math.exp(-Math.max(0, time - 1.5));
  const cloth = g.createLinearGradient(0, 0, 210, 0);
  cloth.addColorStop(0, '#0c1c37');
  cloth.addColorStop(.28, '#274876');
  cloth.addColorStop(.72, '#0a1832');
  cloth.addColorStop(1, '#20406a');
  g.beginPath();
  g.moveTo(0, -226);
  g.bezierCurveTo(65, -256, 148, -196, 210, -232 + ripple);
  g.lineTo(210, -96 + ripple);
  g.bezierCurveTo(148, -60, 65, -120, 0, -90);
  g.closePath();
  g.fillStyle = cloth;
  g.fill();
  g.strokeStyle = gold;
  g.lineWidth = 3;
  g.stroke();
  line(g, [0, 0], [0, -243], '#172640', 10);
  line(g, [-2, 0], [-2, -243], gold, 4);
  circle(g, 0, -243, 8, gold, '#172640', 2);

  // Roundel from Mooncake/image/mooncake-icon.png, without the horizontal wordmark.
  g.translate(104, -159 + ripple / 8);
  g.lineCap = 'round';
  circle(g, 0, 0, 24.5, null, gold, 4.5);
  for (let i = 0; i < 8; i++) {
    g.rotate(tau / 8);
    circle(g, 44, 0, 6.8, null, gold, 4.5);
    g.beginPath();
    g.arc(0, 0, 44, .29, tau / 8 - .29);
    g.stroke();
  }
  g.restore();
}

function landing(g, data, time) {
  const r = 276;
  moon(g, r);
  for (let i = 0; i < 3; i++) {
    g.save();
    g.rotate(-.4 + i * .62);
    g.beginPath();
    g.ellipse(0, 0, 436, 144, 0, -.9, Math.PI + .9);
    g.strokeStyle = i === 1 ? '#fdd7a0aa' : '#98cfff78';
    g.lineWidth = 1.6;
    g.stroke();
    const a = (time * .5 + i * 2) % (tau - 1.34) - .9;
    star(g, 436 * Math.cos(a), 144 * Math.sin(a), 20, i === 1 ? gold : white);
    g.restore();
  }
  const y = -135 - 400 * (1 - ease(time / 1.5));
  const x = -100;
  glow(g, x, y + 78, 72, '#ffffffcc');
  if (data.community) return communityFlag(g, x, y + 78, time);
  line(g, [x,y - 65], [x,y + 78], '#283351', 6);
  g.fillStyle = '#122543';
  g.fillRect(x, y - 64, 115, 74);
  text(g, data.login[0].toUpperCase(), x + 57, y - 24, 54, gold, 'Instrument, serif');
}

function firstPR(g, data, time) {
  glow(g, 0, 0, 475, '#5787ce48');
  circle(g, 0, 0, 402, '#08162b77', '#ffda9877', 2);
  circle(g, 0, 0, 427, null, '#a1cfff55', 1.5);
  for (let i = 0; i < 12; i++) {
    const angle = i * tau / 12 + time * .055;
    star(g, ...point(427, angle), i % 3 ? 9 : 20, i % 3 ? ice : gold);
  }

  // Trace the pull request from the main branch back to the merge point.
  const at = p => [372 * p - 216, -116 + 187 * Math.sin(Math.PI * p) ** 2];
  const progress = clamp(time / 2.15);
  g.lineCap = 'round';
  line(g, [-325, -116], [325, -116], ice + 'a6', 5);
  g.beginPath();
  for (let i = 0; i <= 80; i++) g.lineTo(...at(i / 80));
  g.lineWidth = 7;
  g.strokeStyle = gold + '44';
  g.stroke();
  g.beginPath();
  for (let i = 0; i <= 80; i++) g.lineTo(...at(progress * i / 80));
  g.strokeStyle = gold;
  g.stroke();
  for (const p of [0, .5, 1]) {
    const color = progress >= p ? gold : ice;
    circle(g, ...at(p), 21, '#132542', color, 6);
  }
  circle(g, -30, -116, 12, ice);
  star(g, ...at(progress), 33);

  const merged = ease((time - 2.15) / .65);
  if (merged) {
    g.save();
    g.translate(...at(1));
    g.scale(merged, merged);
    circle(g, 0, 0, 93, null, '#ffda9899', 2);
    moon(g, 75);
    line(g, [-32, 0], [-8, 24], '#4c351b', 11);
    line(g, [-8, 24], [34, -26], '#4c351b', 11);
    star(g, ...point(93, time * .62), 19);
    g.restore();
  }
  text(g, '#' + data.firstPR.number, 0, 230, 144, gold, 'Instrument, serif', 493);
}

function block(g, x, y, size, color) {
  g.save();
  g.translate(x,y);
  g.scale(size, size);
  const top = [0, -1], left = [-.87,-.5], right = [.87,-.5], center = [0,0];
  const faces = [
    [left, center, [0,1], [-.87,.5]],
    [center, right, [.87,.5], [0,1]],
    [top, right, center, left],
  ];
  for (const [i, face] of faces.entries()) {
    g.beginPath();
    for (const p of face) g.lineTo(...p);
    g.closePath();
    g.fillStyle = ['#183457','#0c1a33','#305e89'][i];
    g.fill();
    g.fillStyle = color + ['92','4a','e3'][i];
    g.fill();
    g.strokeStyle = color;
    g.lineWidth = .025;
    g.stroke();
  }
  g.restore();
}

function blocks(g, data, time) {
  const count = Math.min(64, data.merged);
  const side = Math.ceil(Math.cbrt(count));
  const unit = 415 / side;
  glow(g, 0, 0, 490, '#528bc54d');
  // Send one block at a time to its slot in the isometric cache.
  const places = [];
  for (let i = 0; i < count; i++) {
    const col = i % side, row = Math.floor(i / side) % side;
    const height = Math.floor(i / (side * side));
    places.push({ i, x: (col - row) * .92, y: (row + col) * .53 - height * 1.06, depth: col + row + height });
  }
  places.sort((a,b) => a.depth - b.depth);
  for (const {i,x,y} of places) {
    const flying = 1 - ease(time * 1.25 - i / count * 2.5);
    const [dx,dy] = point(760 * flying, i * 2.39);
    block(g, x * unit + dx, y * unit + dy + Math.sin(time + x) * 8, unit * .92, i % 5 === 0 ? gold : ice);
  }
}

function dna(g, data, time, t) {
  const expanded = data.areas.length > 5;
  g.save();
  g.translate(0, expanded ? -184 : -95);
  moon(g, 171);
  let a = -tau / 4;
  data.areas.forEach(([, n], i) => {
    const arc = n / data.merged * tau;
    if (n) {
      g.beginPath();
      const gap = Math.min(.024, expanded ? arc * .15 : arc);
      g.arc(0, 0, 251, a, a + (arc - gap) * ease(time - i * .13));
      g.lineWidth = 65;
      g.strokeStyle = dnaColors[i];
      g.stroke();
    }
    a += arc;
  });
  g.restore();
  const rows = data.areas.map(([name, count]) => (Array.isArray(name) ? t(...name) : name) + '  ·  ' + count);
  rows.forEach((row, i) => {
    const lastRowAlone = i >= 4 && i === rows.length - 1 && i % 2 === 0;
    const x = lastRowAlone ? 0 : (i % 2 ? 1 : -1) * (expanded ? 260 : 207);
    const y = (expanded ? 180 : 285) + Math.floor(i / 2) * (expanded ? 72 : 65);
    text(g, row, x, y, expanded ? 39 : 35, dnaColors[i], undefined, expanded ? 490 : 390);
  });
}

function orbit(g, data, time, t) {
  const max = data.months[data.peak];
  moon(g, 137);
  for (let i = 0; i < 12; i++) {
    const n = data.months[i], angle = tau * (i / 12 - .25);
    const highlighted = i === data.peak;
    const color = highlighted ? gold : ice;
    const reach = 190 + n / max * 146 * ease(time * 1.4 - i * .1);
    line(g, point(169, angle), point(reach, angle), color, 4);
    const [x,y] = point(reach,angle);
    if (highlighted) star(g,x,y,30);
    else circle(g,x,y,n ? 9 : 4,color);
    text(g, n, ...point(reach + 41, angle), 35, color);
    text(g, t(monthLabels[i], (i + 1) + '月'), ...point(463, angle), 33, highlighted ? gold : white);
  }
}

// Keep the project links stationary while light travels along the two orbits.
const projectRadii = [238, 454];
const orbitCenterY = -27;

export function placePlanet(link, index, total) {
  const inner = Math.min(8, total);
  const outer = index >= inner;
  const turn = outer ? (index - inner) / (total - inner) : (index + .5) / inner;
  const [x, y] = point(projectRadii[outer ? 1 : 0], tau * (turn - .25));
  link.style.left = (50 + x / 1080 * 100) + '%';
  link.style.top = (50 + (y + orbitCenterY) / 1080 * 100) + '%';
  link.style.setProperty('--tint', palette[index % palette.length]);
}

function ecosystem(g, data, time) {
  g.translate(0, orbitCenterY);
  glow(g, 0, 0, 524, '#538bde42');
  projectRadii.forEach((radius, i) => {
    const color = i ? ice : gold;
    circle(g, 0, 0, radius, null, color + '60', 2);
    const angle = time * (i ? -.26 : .38);
    for (let j = 0; j < 3; j++) {
      star(g, ...point(radius, angle + j * tau / 3), 10, color);
    }
  });
  moon(g, 87);
}

// Two curved paths carry light in opposite directions between collaborators.
function exchange(g, from, to, bend, phase, color, featured) {
  const [x, y] = from;
  const dx = to[0] - x, dy = to[1] - y;
  const at = p => {
    const curve = 4 * bend * p * (1 - p);
    return [x + p * dx - curve * dy, y + p * dy + curve * dx];
  };
  const control = [x + dx / 2 - 2 * bend * dy, y + dy / 2 + 2 * bend * dx];
  g.beginPath();
  g.moveTo(x, y);
  g.quadraticCurveTo(...control, ...to);
  g.strokeStyle = color + (featured ? '78' : '48');
  g.lineWidth = featured ? 2.5 : 1.6;
  g.stroke();

  const p = phase % 1;
  const head = at(p);
  const tail = at(Math.max(0, p - .32));
  const trail = g.createLinearGradient(...tail, ...head);
  trail.addColorStop(0, color + '00');
  trail.addColorStop(.8, color);
  trail.addColorStop(1, white);
  g.strokeStyle = trail;
  g.lineWidth = featured ? 6 : 3.5;
  g.beginPath();
  for (let j = 12; j >= 0; j--) g.lineTo(...at(Math.max(0, p - j * .32 / 12)));
  g.stroke();
  glow(g, ...head, featured ? 50 : 32, color + '99');
  star(g, ...head, featured ? 20 : 13, white);
}

function networkNode(g, [x, y], r, color, initials, time, pulse) {
  g.save();
  g.translate(x, y);
  glow(g, 0, 0, r * 2.1, color + '55');
  const opacity = g.globalAlpha;
  g.globalAlpha = opacity * .65 * (1 - pulse);
  circle(g, 0, 0, r * (1 + .72 * pulse), null, color, 3);
  g.globalAlpha = opacity;
  const surface = g.createRadialGradient(-r * .35, -r * .5, 0, 0, 0, r);
  surface.addColorStop(0, '#314566');
  surface.addColorStop(.72, '#0a1731');
  surface.addColorStop(1, '#122443');
  circle(g, 0, 0, r, surface, color, 3);
  circle(g, 0, 0, r * .93, null, color + '50', 1.5);
  g.beginPath();
  g.arc(0, 0, r, time - 1.1, time);
  g.lineWidth = 5;
  g.strokeStyle = white;
  g.stroke();
  star(g, ...point(r, time), r * .2, color);
  text(g, initials, 0, 0, r * 1.07, color, 'Instrument, serif', r * 1.52);
  g.restore();
}

function networkOrbits(g, time) {
  const turn = time * .16;
  glow(g, 0, 0, 530, '#3c76d54d');
  // Inclined orbits and drifting dust behind the names and transfer paths.
  for (let i = 0; i < 3; i++) {
    const rx = 585 - i * 28, ry = 255 + i * 80;
    const angle = (i % 2 ? -turn : turn) + i * 2;
    g.save();
    g.rotate((i - 1) * .46 + .09 * Math.sin(turn + i));
    g.beginPath();
    g.ellipse(0, 0, rx, ry, 0, 0, tau);
    g.strokeStyle = ice + '38';
    g.lineWidth = 1.5;
    g.stroke();
    const color = i ? ice : gold;
    for (let j = 1; j <= 18; j++) {
      const a = angle - (i % 2 ? -1 : 1) * j * .014;
      circle(g, rx * Math.cos(a), ry * Math.sin(a), 4 - j * .2, color);
    }
    star(g, rx * Math.cos(angle), ry * Math.sin(angle), 17, color);
    for (let j = 0; j < 72; j++) {
      const a = j * 2.4 + angle * .38;
      const drift = 27 * Math.sin(j * 43 + time * .54);
      circle(g, (rx + drift) * Math.cos(a), (ry + drift) * Math.sin(a),
        j % 5 ? 1.4 : 2.6, j % 5 ? '#acd7ff77' : '#fff4d8b0');
    }
    g.restore();
  }
}

function network(g, data, time) {
  const count = data.peers.length;
  const pair = count === 1;
  const center = pair ? [-328, 142] : [0, 0];
  networkOrbits(g, time);
  // Paint all paths behind the nodes so that light disappears into each sphere.
  const nodes = data.peers.map((name, i) => {
    const a = count <= 2 ? -.46 + i * Math.PI : tau * (i / count - .25);
    const drift = Math.sin(time * .8 + i * 2);
    const position = pair ? [328, -142 + 12 * drift] :
      [(476 + 10 * drift) * Math.cos(a), (382 + 9 * drift) * Math.sin(a)];
    const color = i ? [ice, '#8ff2e2', '#bcacff'][(i - 1) % 3] : gold;
    const r = pair ? 104 : count === 2 ? 86 : i ? 60 : 73;
    const phase = time * (i ? .34 : .43) + i * .37;
    const bend = pair ? .31 : count === 2 ? .25 : .14;
    g.globalAlpha = ease(time * 1.5 - i * .09);
    exchange(g, center, position, bend, phase, color, !i);
    exchange(g, position, center, bend, phase + .42, i ? ice : gold, !i);
    return { name, position, color, r, phase };
  });
  g.globalAlpha = 1;
  networkNode(g, center, 114, gold, data.login.slice(0, 2).toUpperCase(), time, (time * .43 + .56) % 1);
  nodes.forEach(({ name, position, color, r, phase }, i) => {
    g.globalAlpha = ease(time * 1.5 - i * .09);
    networkNode(g, position, r, color, name[0].toUpperCase(), time * .78 + i, (phase + .15) % 1);
    const [x, y] = position;
    const labelY = y + (y < -50 ? -1 : 1) * (r + 42);
    const width = Math.min(450, 2 * (648 - Math.abs(x)));
    g.shadowColor = '#040d22';
    g.shadowBlur = 9;
    text(g, '@' + name, x, labelY, i ? 42 : 47, i ? white : gold, undefined, width);
    g.shadowBlur = 0;
  });
}

function review(g, data, time) {
  for (let i = 0; i < 6; i++) {
    const y = i * 91 - 227;
    line(g, [-450,y], [450,y], '#9bcfff36', 1.8);
    for (let j = 0; j < 4; j++) {
      const x = (time * 140 + j * 225 + i * 79) % 900 - 450;
      block(g,x,y,29,x > 0 ? gold : i % 2 ? ice : '#f89770');
    }
  }
  glow(g,0,0,300,'#91bdff8a');
  g.beginPath();
  g.moveTo(0,-221);
  g.lineTo(169,-142);
  g.bezierCurveTo(168,103,114,141,0,210);
  g.bezierCurveTo(-114,141,-168,103,-169,-142);
  g.closePath();
  g.fillStyle = '#0f2446f5';
  g.fill();
  g.strokeStyle = gold;
  g.lineWidth = 5;
  g.stroke();
  line(g,[-79,-23],[-22,34],gold,16);
  line(g,[-22,34],[85,-73],gold,16);
}

function journey(g, data, time) {
  // Each stop is centered in its release link's row, from bottom to top.
  const stops = data.releaseTimeline.map((_, i, releases) => [
    i % 2 ? -54 : 54, 540 - (i + .5) * 1080 / releases.length,
  ]);
  const duration = 2.6;
  const progress = clamp(time / duration) * (stops.length - 1);
  for (let i = 1; i < stops.length; i++) {
    const [x,y] = stops[i-1], [endX,endY] = stops[i];
    const p = clamp(progress - i + 1);
    const bend = i % 2 ? 48 : -48;
    const cx = (x + endX) / 2 + bend, cy = y - 100;
    const at = u => [
      (1-u)**2*x + 2*(1-u)*u*cx + u*u*endX,
      (1-u)**2*y + 2*(1-u)*u*cy + u*u*endY,
    ];
    g.beginPath();
    g.moveTo(x,y);
    g.quadraticCurveTo(cx,cy,endX,endY);
    g.setLineDash([6,12]);
    g.lineWidth = 3;
    g.strokeStyle = '#a4cfff76';
    g.stroke();
    g.setLineDash([]);
    g.beginPath();
    g.moveTo(x,y);
    g.quadraticCurveTo(x+(cx-x)*p, y+(cy-y)*p, ...at(p));
    g.strokeStyle = gold;
    g.stroke();
    if (p > 0 && p < 1) star(g,...at(p),38);
  }
  stops.forEach(([x,y],i) => {
    const color = progress >= i ? gold : ice;
    glow(g,x,y,96,color + '82');
    circle(g,x,y,19,color);
  });
  g.save();
  const lift = ease((time - duration) / 1.2);
  const direction = stops.length % 2 ? -1 : 1;
  g.translate(direction * (115 + 120 * lift), -397 - 54 * lift + 6 * Math.sin(3 * time));
  g.rotate(direction * 1.1);
  g.scale(.85, .85);
  const plume = 69 + lift * 80 + Math.sin(time * 21) * 10;
  glow(g,0,62,135,gold + '60');
  g.fillStyle = gold;
  g.beginPath();
  g.moveTo(-19,45);
  g.lineTo(0,plume);
  g.lineTo(19,45);
  g.fill();
  g.fillStyle = '#e59e51';
  g.beginPath();
  g.moveTo(0,-10);
  g.lineTo(49,53);
  g.lineTo(0,33);
  g.lineTo(-49,53);
  g.fill();
  g.fillStyle = white;
  g.beginPath();
  g.moveTo(0,-83);
  g.quadraticCurveTo(-41,-34,-22,43);
  g.lineTo(22,43);
  g.quadraticCurveTo(41,-34,0,-83);
  g.fill();
  circle(g,0,-20,14,'#1c385c','#da9d56',5);
  g.restore();
}

function identity(g, data, time) {
  glow(g,0,0,475,'#ffbd5244');
  for (let i = 0; i < 3; i++) circle(g,0,0,301+i*19,null,gold + '99',2);
  for (let i = 0; i < 48; i++) {
    const angle = tau * i / 48 + time * .05;
    const length = i % 4 ? 358 : 432;
    line(g,point(319,angle),point(length,angle),gold,2);
    if (!(i % 4)) star(g,...point(length,angle),15);
  }
  moon(g,261);
  circle(g,0,0,262,'#101d36a8');
  text(g, data.login.slice(0,2).toUpperCase(),0,-15,231,gold,'Instrument, serif',424);
  text(g, '2 0 2 6',0,130,37);
}

function revealCake(g, data, time, t, cake) {
  const stamp = ease((time - 1.65) * 1.25);
  const r = 297 + 98 * stamp;
  if (stamp < 1) moon(g,r);
  if (time < 2.5) {
    for (let i = 0; i < 48; i++) {
      const p = clamp((time - i * .014) / 1.1);
      const a = i * 2.4 + p * 1.2;
      block(g,...point(724 - 451 * p, a), 23 * (1 - p) + .1, i % 2 ? ice : gold);
    }
  }
  for (let i = 0; i < 64; i++) {
    const a = i * 2.4 + time * (.09 + (i % 4) * .02);
    const distance = 439 + Math.sin(a * 4) * 26 + 220 * (1 - ease(time - i * .008));
    star(g,...point(distance,a),i % 5 ? 6 : 16, i % 3 ? gold : white);
  }
  g.save();
  g.globalAlpha = stamp;
  g.shadowColor = '#ffb13d88';
  g.shadowBlur = 37;
  g.drawImage(cake,-r,-r,r*2,r*2);
  g.restore();
  if (time > .9 && time < 2.55) {
    // The die descends and lifts from the new relief.
    const approach = ease((time - .9) / .75);
    const leave = clamp((time - 1.7) / .85) ** 2;
    g.save();
    g.translate(0, -955 * (1 - approach + leave));
    circle(g,0,21,404,'#633214');
    circle(g,0,0,404,'#a76530',gold,6);
    circle(g,0,0,355,'#512711',gold,3);
    for (let i = 0; i < 32; i++) {
      const a = tau * i / 32;
      line(g,point(362,a),point(393,a),gold,4);
    }
    text(g,'Mooncake',0,-46,140,gold,'Instrument, serif');
    text(g,'2 0 2 6',0,87,52,gold);
    g.restore();
  }
  if (stamp > 0 && stamp < 1) glow(g,0,0,630,'#fff5cf' + Math.round(Math.sin(stamp * Math.PI)*241).toString(16).padStart(2,'0'));
}

const scenes = { landing, firstPR, blocks, dna, orbit, ecosystem, network, review, journey, identity, cake: revealCake };

export function animate(canvas, scene, data, cake, t) {
  canvas.classList.toggle('community-dna', scene === 'dna' && data.community);
  canvas.classList.toggle('network', scene === 'network');
  const width = scene === 'network' ? 1320 : 1080;
  if (canvas.width !== width) canvas.width = width;
  const g = canvas.getContext('2d');
  const start = performance.now();
  let frame;
  function paint(now) {
    g.clearRect(0,0,width,1080);
    g.save();
    g.translate(width / 2,540);
    const time = reduce.matches ? 4 : (now - start) / 1000;
    scenes[scene](g, data, time, t, cake);
    g.restore();
    if (!reduce.matches) frame = requestAnimationFrame(paint);
  }
  paint(start);
  return () => cancelAnimationFrame(frame);
}

// The sky and orbiting points stay independent of chapter navigation.
export function sky(canvas) {
  const g = canvas.getContext('2d');
  const particles = Array.from({length: 175}, () => ({
    x: Math.random(), y: Math.random(), size: .3 + Math.random() ** 4 * 1.55,
  }));
  let frame;
  let cover;
  function paint(now) {
    const w = canvas.width, h = canvas.height;
    g.clearRect(0,0,w,h);
    const time = now / 1000;
    particles.forEach(({x,y,size},i) => {
      g.globalAlpha = .5 + .47 * Math.sin(time * (size + .4) + i);
      if (i % 23 === 0) star(g,x*w,y*h,5);
      else circle(g,x*w,y*h,size,i % 4 ? white : gold);
    });
    g.globalAlpha = 1;
    if (!document.body.classList.contains('playing')) {
      g.save();
      g.translate(cover.left,cover.top);
      g.scale(cover.width / 1672,cover.height / 941);
      // Orbit follows the illuminated near edge of the painted lunar rings.
      for (let i = 0; i < 3; i++) {
        const phase = (time / 14 + i / 3) % 1;
        g.globalAlpha = Math.sin(phase * Math.PI);
        for (let j = 0; j < 25; j++) {
          const a = Math.PI * (.96 - (phase - j * .0025) * .94);
          const x = 1125 + 500 * Math.cos(a);
          const y = 462 - 123 * Math.cos(a) + 73 * Math.sin(a);
          if (!j) star(g,x,y,12);
          else circle(g,x,y,2 - j * .065,gold);
        }
      }
      g.restore();
    }
    if (!reduce.matches) frame = requestAnimationFrame(paint);
  }
  function resize() {
    cancelAnimationFrame(frame);
    canvas.width = canvas.clientWidth;
    canvas.height = canvas.clientHeight;
    cover = document.getElementById('cover').getBoundingClientRect();
    paint(performance.now());
  }
  window.addEventListener('resize', resize);
  document.getElementById('cover').addEventListener('transitionend', resize);
  reduce.addEventListener('change', resize);
  resize();
}

export async function loadAvatar(data) {
  if (!data.avatar) return null;
  const avatar = new Image();
  avatar.crossOrigin = 'anonymous';
  avatar.src = data.avatar;
  let timer;
  try {
    return await Promise.race([
      avatar.decode().then(() => avatar),
      new Promise(resolve => { timer = setTimeout(() => resolve(null), 2500); }),
    ]);
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

function drawAvatar(g, avatar, seed, x, y, size) {
  g.save();
  g.translate(x, y);
  const r = size / 2;
  circle(g, 0, 0, r + 5, '#0a152c', gold, 2);
  circle(g, 0, 0, r);
  g.clip();
  if (avatar) {
    g.drawImage(avatar, -r, -r, size, size);
  } else {
    // A symmetric five-column pattern gives each GitHub handle a stable avatar.
    g.fillStyle = '#f7f4ff';
    g.fillRect(-r, -r, size, size);
    g.fillStyle = 'hsl(' + seed % 360 + ' 52% 43%)';
    const bits = Math.imul(seed ^ 0x9e3779b9, 0x45d9f3b) | (1 << 6);
    const cell = Math.floor(size / 7);
    for (let row = 0; row < 5; row++) {
      for (let col = -2; col <= 2; col++) {
        if (bits & (1 << (row * 3 + Math.abs(col)))) {
          g.fillRect((col - .5) * cell, (row - 2.5) * cell, cell, cell);
        }
      }
    }
  }
  g.restore();
}

const githubMark = new Path2D(document.querySelector('#github-mark path').getAttribute('d'));

function drawFlavor(g, lines, x, y, lineHeight, width) {
  g.textAlign = 'center';
  g.textBaseline = 'middle';
  lines.forEach((label, i) => {
    g.fillText(label, x, y + (i - (lines.length - 1) / 2) * lineHeight, width);
  });
}

function drawProfile(g, data, avatar, x, y, size, rowWidth, flavor) {
  const login = '@' + data.login;
  const nameSize = Math.round(size * .45);
  const handleSize = Math.round(size * .31);
  const nameFont = '600 ' + nameSize + 'px "DM Sans", sans-serif';
  const handleFont = handleSize + 'px "DM Sans", sans-serif';
  const flavorFont = '500 ' + Math.round(size * .32) + 'px "DM Sans", sans-serif';
  const gap = size * .25;
  const iconWidth = handleSize * 1.3;
  g.save();
  g.font = flavorFont;
  const flavorWidth = Math.min(Math.max(...flavor.map(label => g.measureText(label).width)), rowWidth * .4);
  const divider = size * .72;
  const maxWidth = rowWidth - size - gap;
  const nameLimit = maxWidth - divider - flavorWidth;
  g.font = nameFont;
  let name = data.name;
  if (g.measureText(name).width > nameLimit) {
    while (g.measureText(name + '…').width > nameLimit) name = name.slice(0, -1);
    name += '…';
  }
  const nameWidth = g.measureText(name).width;
  g.font = handleFont;
  const handleWidth = iconWidth + g.measureText(login).width;
  // Only a single-line flavor leaves the whole second line free for a long handle.
  const longHandle = flavor.length === 1 && handleWidth > nameLimit;
  const column = longHandle ? nameWidth : Math.min(nameLimit, Math.max(nameWidth, handleWidth));
  const width = Math.min(maxWidth, Math.max(handleWidth, column + divider + flavorWidth));
  const left = x - (size + gap + width) / 2;
  drawAvatar(g, avatar, data.seed, left + size / 2, y, size);
  g.translate(left + size + gap, y);
  const markX = column + divider / 2;
  const flavorY = longHandle ? -size * .21 : 0;
  if (!longHandle) {
    for (const side of [-1, 1]) {
      line(g, [markX, side * size * .16], [markX, side * size * .39], '#ffda9880', 2);
    }
  }
  star(g, markX, flavorY, size * .1);
  g.font = flavorFont;
  g.fillStyle = gold;
  drawFlavor(g, flavor, column + divider + flavorWidth / 2, flavorY, size * .42, flavorWidth);
  g.textAlign = 'left';
  g.font = nameFont;
  g.fillStyle = white;
  g.fillText(name, 0, -size * .21);
  g.font = handleFont;
  g.fillStyle = '#d4e2f8';
  g.translate(0, size * .26);
  g.fillText(login, iconWidth, 0, (longHandle ? width : column) - iconWidth);
  g.translate(0, -handleSize / 2);
  g.scale(handleSize / 24, handleSize / 24);
  g.fill(githubMark);
  g.restore();
}

function drawPosterCake(g, cake, cakeX, cakeY, r) {
  glow(g,cakeX,cakeY,r*1.36,'#eda24680');
  circle(g,cakeX,cakeY,r*1.09,null,'#f8d89599',2);
  for (let i = 0; i < 12; i++) {
    const [dx,dy] = point(r*1.09,i*tau/12);
    star(g,cakeX+dx,cakeY+dy, i % 3 ? 8 : 18);
  }
  g.drawImage(cake,cakeX-r,cakeY-r,r*2,r*2);
}

const posterMuted = '#c2d2ea';
const posterRule = '#b6cfff45';

function drawPosterAwards(g, awards, width, t) {
  if (!awards.length) return;
  // The full collection stays on the title slide, ordered by rarity.
  const featured = awards.slice(0, 5);
  const rows = featured.length > 3 ? 2 : 1;
  const columns = Math.ceil(featured.length / rows);
  const gap = 18;
  const limit = (width - (columns - 1) * gap) / columns;
  const size = columns === 3 ? 29 : 32;
  const height = 60;
  const heading = t('Achievements  ·  ' + awards.length + ' earned', '年度成就  ·  共 ' + awards.length + ' 枚');
  text(g, heading, width / 2, rows === 1 ? 767 : 745, 29, gold);
  g.font = size + 'px "DM Sans", sans-serif';
  const badges = featured.map(award => {
    const name = t(...award.name);
    return { name, color: award.rarity.color, width: Math.min(limit, g.measureText(name).width + 68) };
  });
  for (let i = 0; i < rows; i++) {
    const row = badges.slice(i * columns, (i + 1) * columns);
    const y = 851 + (i - (rows - 1) / 2) * 76;
    let left = (width - row.reduce((sum, badge) => sum + badge.width, 0) - gap * (row.length - 1)) / 2;
    for (const badge of row) {
      const { name, color, width: w } = badge;
      g.beginPath();
      g.roundRect(left, y - height / 2, w, height, height / 2);
      g.fillStyle = color + '18';
      g.fill();
      g.lineWidth = 1.5;
      g.strokeStyle = color + '96';
      g.stroke();
      star(g, left + 26, y, 12, color);
      text(g, name, left + w / 2 + 12, y, size, color, undefined, w - 60);
      left += w + gap;
    }
  }
}

function drawPosterStats(g, data, width, t) {
  const rows = [
    [
      [data.merged, t('PRs merged', '合入 PR')],
      [data.reviewed, t('PRs reviewed', '评审 PR')],
      [t(monthLabels[data.peak], data.peak + 1), t('Peak month', '年度高光月'), '', white, t('', '月')],
      [data.partners, t('Collaborators', '合作伙伴')],
    ],
    [
      [data.added, t('Lines added', '新增行数'), '+', '#95ead1'],
      [data.removed, t('Lines removed', '删减行数'), '−', '#ffb5a8'],
      [data.issues, t('Issues discussed', '参与讨论的 Issue')],
      [data.mentees, t('Newcomers helped', '帮助的新人')],
    ],
  ];
  rows.forEach((row, i) => {
    const visible = row.filter(([n]) => n);
    if (!visible.length) return;
    const cell = width / visible.length;
    const y = i ? 149 : 40;
    visible.forEach(([n, label, sign = '', color, unit], j) => {
      const x = (j + .5) * cell;
      const value = sign + n.toLocaleString('en-US');
      text(g, value, unit ? x - 22 : x, y, i ? 54 : 72, color, 'Instrument, serif', cell - 20);
      if (unit) text(g, unit, x + g.measureText(value).width / 2, y + 9, 38, color);
      text(g, label, x, y + (i ? 44 : 53), 25, posterMuted, undefined, cell - 12);
    });
  });
}

function drawPosterCharts(g, data, width, t) {
  const column = width / 2 - 42;
  text(g, t('Mooncake DNA', '技术 DNA'), column / 2, 269, 30, gold);
  const areas = data.areas.slice(0, 3);
  const other = data.merged - areas.reduce((sum, [, count]) => sum + count, 0);
  if (other) areas.push([t('Other', '其他'), other]);
  let left = 0;
  for (const [i, [name, count]] of areas.entries()) {
    const share = count / data.merged;
    const color = dnaColors[i];
    g.fillStyle = color;
    g.fillRect(left, 306, column * share, 14);
    left += column * share;
    const y = 400 + (i - (areas.length - 1) / 2) * 35;
    circle(g, 9, y, 6, color);
    g.font = '25px "DM Sans", sans-serif';
    g.textAlign = 'left';
    g.fillStyle = white;
    g.fillText(Array.isArray(name) ? t(...name) : name, 28, y, column - 120);
    g.textAlign = 'right';
    g.fillStyle = color;
    g.fillText(share < .005 ? '<1%' : Math.round(share * 100) + '%', column, y);
  }

  line(g, [width / 2, 258], [width / 2, 467], posterRule, 2);
  const start = width - column;
  const step = column / 12;
  const peak = data.months[data.peak];
  text(g, t('PRs merged by month', '年度轨道 · 每月合入 PR'), start + column / 2, 269, 30, gold);
  data.months.forEach((count, i) => {
    const x = start + (i + .5) * step;
    const color = i === data.peak ? gold : ice;
    const h = count ? Math.max(5, count / peak * 98) : 2;
    g.fillStyle = count ? color : posterRule;
    g.beginPath();
    g.roundRect(x - step * .3, 429 - h, step * .6, h, 4);
    g.fill();
    if (count) text(g, count, x, 409 - h, 23, color, undefined, step - 3);
    text(g, t(monthLabels[i][0], i + 1), x, 461, 22, i === data.peak ? gold : posterMuted);
  });
}

function drawPosterMilestones(g, data, width, t) {
  const date = formatDate(data.firstPR.mergedAt, t('en-US', 'zh-CN'), 'medium');
  const rows = [[t('First merge of 2026', '年度首次合入'), date + '   ·   PR #' + data.firstPR.number]];
  if (data.releases) {
    rows.push([t(data.releases + (data.releases === 1 ? ' release' : ' releases'),
      '参与 ' + data.releases + ' 个正式版'), data.releaseTags.join('   ·   ')]);
  }
  if (data.peers.length) {
    rows.push([t('Zero-copy friendship', '零拷贝的友谊'), data.peers.slice(0, 3).map(name => '@' + name).join('   ·   ')]);
  }
  const split = width * .27;
  rows.forEach(([label, value], i) => {
    const y = 598 + (i - (rows.length - 1) / 2) * 62;
    text(g, label, split / 2, y, 27, gold, undefined, split - 46);
    star(g, split, y, 9);
    text(g, value, (width + split) / 2, y, 29, white, undefined, width - split - 42);
  });
}

function drawPersonalPoster(g, data, cake, wide, avatar, t) {
  const x = wide ? 372 : 540;
  const serif = 'Instrument, serif';
  text(g, '✦    2 0 2 6    ✦', x, 83, 29, gold);
  text(g, t('Mooncake Wrapped', 'Mooncake 年度回顾'), x, 156, t(78, 65), white, serif, 600);
  drawPosterCake(g, cake, x, wide ? 492 : 426, wide ? 245 : 192);
  drawProfile(g, data, avatar, x, wide ? 836 : 712, wide ? 84 : 86, wide ? 600 : 880, t(...data.posterFlavor));
  text(g, t(...data.mainTitle), x, wide ? 944 : 821, t(79, 61), gold, serif, wide ? 608 : 910);

  // Keep the same reading order beside the mooncake or below it.
  const width = wide ? 1060 : 932;
  if (wide) line(g, [715, 83], [715, 994], posterRule, 2);
  g.save();
  g.translate(wide ? 785 : 74, wide ? 57 : 882);
  for (const y of [230, 498, 700]) line(g, [0, y], [width, y], posterRule, 2);
  drawPosterStats(g, data, width, t);
  drawPosterCharts(g, data, width, t);
  drawPosterMilestones(g, data, width, t);
  drawPosterAwards(g, data.awards, width, t);
  const footer = ['KVCache.AI'];
  if (data.percentile < 100) footer.push(t('Top ' + data.percentile + '% by merged PRs', '合入 PR 数前 ' + data.percentile + '%'));
  const date = formatDate(data.cutoff, t('en-US', 'zh-CN'), 'medium');
  footer.push(t('Through ' + date, '截至 ' + date));
  text(g, footer.join('    /    '), width / 2, 954, 23, posterMuted);
  g.restore();
}

export function drawPoster(canvas, data, cake, format, avatar, t) {
  const wide = format === '16:9';
  const [w,h] = wide ? [1920,1080] : [1080,1920];
  canvas.width = w;
  canvas.height = h;
  const g = canvas.getContext('2d');
  g.fillStyle = '#071327';
  g.fillRect(0,0,w,h);
  g.globalAlpha = .23;
  const scale = Math.max(w / backdrop.width,h / backdrop.height);
  g.drawImage(backdrop,(w - backdrop.width * scale)/2,0,backdrop.width*scale,backdrop.height*scale);
  g.globalAlpha = 1;
  for (let i = 0; i < 200; i++) {
    const sx = (i * 997) % w, sy = (i * i * 79) % h;
    circle(g,sx,sy,1 + i % 2,'#f9e2b668');
  }
  g.strokeStyle = '#f7d39288';
  g.lineWidth = 2;
  g.strokeRect(32,32,w-64,h-64);
  if (!data.community) return drawPersonalPoster(g, data, cake, wide, avatar, t);

  const x = wide ? 1300 : w / 2;
  const serif = 'Instrument, serif';
  const top = wide ? 155 : 145;
  const r = wide ? 405 : 370;
  const cakeX = wide ? 504 : x;
  const cakeY = wide ? 524 : 775;
  text(g,'✦    2 0 2 6    ✦',x,top,35,gold);
  const headingSize = t(wide ? 111 : 114, wide ? 90 : 100);
  text(g,t('Mooncake Wrapped', 'Mooncake 年度回顾'),x,top + (wide ? 107 : 119),headingSize,white,serif);
  drawPosterCake(g, cake, cakeX, cakeY, r);
  const flavor = t(...data.posterFlavor);
  const community = t('Mooncake community', 'Mooncake 社区') + '  ✦  ';
  const flavorY = wide ? 407 : 1308;
  const flavorSize = t(wide ? 37 : 43, 43);
  g.font = flavorSize + 'px "DM Sans", sans-serif';
  const communityWidth = g.measureText(community).width;
  const flavorWidth = Math.max(...flavor.map(label => g.measureText(label).width));
  text(g, community, x - flavorWidth / 2, flavorY, flavorSize);
  drawFlavor(g, flavor, x + communityWidth / 2, flavorY, flavorSize * 1.2, flavorWidth);
  const titleSize = t(wide ? 103 : 114, wide ? 75 : 82);
  text(g, t(...data.mainTitle), x, wide ? 550 : 1465, titleSize, gold, serif, 870);
  const stats = [
    [data.merged, t('PRs merged', '合入 PR')],
    [data.reviewed, t('PRs reviewed', '评审 PR')],
    [data.contributors, t('contributors', '贡献者')],
  ];
  const baseline = wide ? 708 : 1620;
  const gap = 285;
  stats.forEach(([number,label],i) => {
    const cx = x + (i-1) * gap;
    text(g,number,cx,baseline,88,white,serif);
    text(g,label,cx,baseline+70,31);
  });
  const bottom = h - (wide ? 125 : 117);
  const footer = ['KVCache.AI'];
  const date = formatDate(data.cutoff, t('en-US', 'zh-CN'), 'medium');
  footer.push(t('Through ' + date, '截至 ' + date));
  text(g, footer.join('    /    '), x, bottom, 30, '#cfd7e9');
}
