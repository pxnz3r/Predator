// The six objects of the shop, modelled as small distance fields, lit once, and drawn as grains of ink.
// One canvas holds every grain on the page, so an object can glide, come loose, and become the eye.
(function () {
  'use strict';

  const { compileProgram, shutGrain, still, rgb } = window.InkEyeTools;
  const NAMES = ['lamp', 'chair', 'jug', 'knife', 'candle', 'pear'];

  // ---- Shapes. The table is at y = -1. Each function returns a distance and sets `stuff`, how light the material is.
  let stuff = 1;
  const clamp = (value, low, high) => (value < low ? low : value > high ? high : value);
  const smooth = (value) => { const t = clamp(value, 0, 1); return t * t * (3 - 2 * t); };
  const blend = (a, b, k) => { const h = Math.max(k - Math.abs(a - b), 0) / k; return Math.min(a, b) - h * h * k * 0.25; };

  function rod(x, y, z, ax, ay, az, bx, by, bz, radius) {
    const px = x - ax, py = y - ay, pz = z - az, ux = bx - ax, uy = by - ay, uz = bz - az;
    const t = clamp((px * ux + py * uy + pz * uz) / (ux * ux + uy * uy + uz * uz), 0, 1);
    return Math.hypot(px - ux * t, py - uy * t, pz - uz * t) - radius;
  }

  function box(x, y, z, a, b, c, round) {
    const dx = Math.abs(x) - a + round, dy = Math.abs(y) - b + round, dz = Math.abs(z) - c + round;
    return Math.hypot(Math.max(dx, 0), Math.max(dy, 0), Math.max(dz, 0)) + Math.min(Math.max(dx, dy, dz), 0) - round;
  }

  // A radius read from a short list of [height, radius] pairs, eased between them.
  function profile(points, y) {
    if (y <= points[0][0]) return points[0][1];
    for (let i = 1; i < points.length; i += 1) {
      if (y > points[i][0]) continue;
      const [y0, r0] = points[i - 1], [y1, r1] = points[i];
      const p = points[i - 2] || points[i - 1], q = points[i + 1] || points[i];
      const t = (y - y0) / (y1 - y0);
      const m0 = (r1 - p[1]) / (y1 - p[0]) * (y1 - y0), m1 = (q[1] - r0) / (q[0] - y0) * (y1 - y0);
      const t2 = t * t, t3 = t2 * t;
      return (2 * t3 - 3 * t2 + 1) * r0 + (t3 - 2 * t2 + t) * m0 + (3 * t2 - 2 * t3) * r1 + (t3 - t2) * m1;
    }
    return points[points.length - 1][1];
  }

  const JUG = [[-1, 0.34], [-0.92, 0.42], [-0.55, 0.6], [-0.15, 0.56], [0.2, 0.36], [0.48, 0.27], [0.75, 0.31], [0.86, 0.37]];

  const SHAPES = {
    lamp: { turn: 0, solid(x, y, z) {
      const q = Math.hypot(x, z);
      const dome = (Math.hypot(q / 0.82, (y - 0.24) / 0.66) - 1) * 0.6;
      const shade = Math.max(Math.abs(dome) - 0.014, 0.24 - y);
      const foot = Math.max((q - 0.045 - 0.5 * Math.exp(-(y + 1) * 6.5)) * 0.5, -1 - y, y - 0.8);
      stuff = shade < foot ? 1.02 : 0.82;
      return Math.min(shade, foot);
    } },
    chair: { turn: 0.62, solid(x, y, z) {
      let d = box(x, y + 0.14, z, 0.52, 0.035, 0.46, 0.03);
      stuff = 0.95;
      const mx = Math.abs(x);
      let wood = Math.min(
        rod(mx, y, z, 0.44, -0.16, 0.38, 0.49, -0.98, 0.42, 0.036),
        rod(mx, y, z, 0.42, 0.98, -0.62, 0.46, -0.14, -0.41, 0.034),
        rod(mx, y, z, 0.46, -0.14, -0.41, 0.49, -0.98, -0.5, 0.036),
        rod(mx, y, z, 0.47, -0.66, 0.4, 0.47, -0.66, -0.44, 0.02),
        rod(x, y, z, -0.46, -0.52, 0.4, 0.46, -0.52, 0.4, 0.02),
      );
      const bend = 0.09 * (1 - (x * x) / 0.2);
      for (const [height, half] of [[0.84, 0.085], [0.5, 0.07], [0.18, 0.06]]) {
        const lean = -0.41 - (height + 0.14) * 0.187;
        wood = Math.min(wood, box(x, y - height, z - lean + bend, 0.43, half, 0.016, 0.015) * 0.85);
      }
      if (wood < d) { d = wood; stuff = 0.74; }
      return d;
    } },
    jug: { turn: -0.35, solid(x, y, z) {
      const q = Math.hypot(x, z);
      const lip = 0.2 * smooth((y - 0.45) / 0.4) * Math.max(0, x / (q || 1)) ** 5;
      const radius = profile(JUG, y) + lip;
      let d = Math.max((q - radius) * 0.62, -1 - y, y - 0.84 - lip * 0.35);
      if (y > 0.2) d = Math.max(d, (radius - 0.045 - q) * 0.62);
      const loop = (Math.hypot((x + 0.46) / 0.36, (y - 0.2) / 0.47) - 1) * 0.36;
      const handle = Math.max(Math.hypot(loop, z * 0.8) - 0.05, x + 0.3);
      stuff = 1.0;
      return blend(d, handle, 0.07);
    } },
    knife: { turn: 0.42, solid(x0, y0, z) {
      const c = 0.985, s = 0.17;
      const x = x0 * c + (y0 + 1) * -s, y = x0 * s + (y0 + 1) * c;
      const wide = 0.36 * clamp(y / 1.12, 0, 1) ** 0.5;
      const edge = 0.15 - wide;
      const thick = 0.004 + 0.034 * smooth((x - edge) / 0.3);
      const blade = Math.max((edge - x) * 0.7, x - 0.15, (Math.abs(z) - thick) * 0.8, y - 1.12, -y) ;
      const grip = box(x - 0.055, y - 1.56, z, 0.088 + 0.02 * smooth((y - 1.7) / 0.3), 0.46, 0.055, 0.05);
      stuff = grip < blade ? 0.2 : 0.98;
      return Math.min(blade, grip);
    } },
    candle: { turn: 0.5, solid(x, y, z) {
      const q = Math.hypot(x, z);
      const plate = Math.max(q - 0.62, Math.abs(y + 0.965) - 0.022);
      const rim = Math.hypot(q - 0.62, y + 0.92) - 0.035;
      const cup = Math.max(Math.abs(q - 0.185) - 0.02, Math.abs(y + 0.84) - 0.11);
      const ring = Math.hypot(Math.hypot(x - 0.78, y + 0.87) - 0.13, z) - 0.026;
      let d = Math.min(blend(plate, rim, 0.05), cup, ring);
      stuff = 0.6;
      const top = 0.46 + 0.035 * Math.sin(Math.atan2(z, x) * 2 + 1);
      let wax = Math.max(q - 0.15, y - top, -0.95 - y);
      wax = blend(wax, rod(x, y, z, 0.13, 0.42, 0.08, 0.135, 0.08, 0.085, 0.026), 0.05);
      wax = blend(wax, rod(x, y, z, -0.1, 0.42, 0.115, -0.1, -0.2, 0.12, 0.024), 0.05);
      if (wax < d) { d = wax; stuff = 1.04; }
      const wick = rod(x, y, z, 0, 0.4, 0, 0.015, 0.6, 0, 0.012);
      if (wick < d) { d = wick; stuff = 0.05; }
      const tall = clamp((y - 0.56) / 0.44, 0, 1);
      const flame = Math.max((q - 0.1 * Math.sqrt(tall) * (1 - tall) * 2.3) * 0.6, 0.56 - y, y - 1);
      if (flame < d) { d = flame; stuff = 1.5; }
      return d;
    } },
    pear: { turn: 0, solid(x, y, z) {
      const lean = x - 0.07 * smooth((y + 0.4) / 0.9);
      const low = Math.hypot(lean, (y + 0.44) * 1.03, z) - 0.55;
      const high = Math.hypot(lean, y - 0.24, z) - 0.25;
      let d = blend(low, high, 0.62) * 0.9;
      d = Math.max(d, -(Math.hypot(lean, y - 0.6, z) - 0.09));
      stuff = 0.93;
      const stem = Math.min(rod(x, y, z, 0.07, 0.42, 0, 0.1, 0.66, 0, 0.022), rod(x, y, z, 0.1, 0.66, 0, 0.19, 0.84, 0.02, 0.026));
      if (stem < d) { d = stem; stuff = 0.3; }
      return d;
    } },
  };

  // ---- Light. Each object is lit once into a small map of how dark and how bright every spot is.
  const WIDE = 384, HIGH = 320, CELL = 4;
  const LEFT = -1.35, TOP = 1.25, SPOT = 3 / WIDE; // the map spans 3 units across and 2.5 down
  const PITCH = 0.2, SIN = Math.sin(PITCH), COS = Math.cos(PITCH);
  const SUN = [-0.56, 0.66, 0.5];
  const TRIES = 400000, FULL = 290; // grains to try, and the size in pixels per unit that needs all of them
  const maps = {};

  function light(solid, turn, x, y, z) {
    // Marches toward the sun; a near miss leaves a soft edge.
    let open = 1;
    for (let t = 0.03, i = 0; i < 26 && t < 2.6; i += 1) {
      const d = solid(x + SUN[0] * t, y + SUN[1] * t, z + SUN[2] * t);
      if (d < 0.001) return 0;
      open = Math.min(open, 9 * d / t);
      t += Math.max(d, 0.025);
    }
    return smooth(open);
  }

  function* lightObject(name) {
    const { turn, solid: model } = SHAPES[name];
    const ct = Math.cos(turn), st = Math.sin(turn);
    const solid = (x, y, z) => model(x * ct - z * st, y, x * st + z * ct);
    const dark = new Float32Array(WIDE * HIGH), bright = new Float32Array(WIDE * HIGH);
    let nearest = 9;
    const march = (u, v) => {
      // Straight rays from a little above the table.
      const oy = v * COS + 4 * SIN, oz = -v * SIN + 4 * COS;
      nearest = 9;
      for (let t = 2, i = 0; i < 70 && t < 6.2; i += 1) {
        const d = solid(u, oy - SIN * t, oz - COS * t);
        if (d < nearest) nearest = d;
        if (d < 0.0025) return t;
        t += d;
      }
      return -1;
    };
    const table = (u, v) => {
      const t = (v * COS + 4 * SIN + 1) / SIN;
      const z = -v * SIN + 4 * COS - COS * t;
      const near = solid(u, -0.995, z);
      if (Math.abs(z) > 3) return 0;
      const shade = 1 - light(solid, turn, u, -0.99, z);
      return shade * 0.6 * Math.exp(-Math.max(0, near) * 2.1) + 0.42 * Math.exp(-Math.max(0, near) * 17);
    };
    const across = WIDE / CELL + 1, ground = new Float32Array(across * (HIGH / CELL + 1));
    let rest = performance.now();
    for (let row = 0; row <= HIGH; row += CELL) {
      for (let col = 0; col <= WIDE; col += CELL) ground[row / CELL * across + col / CELL] = table(LEFT + col * SPOT, TOP - row * SPOT);
      if (performance.now() - rest > 9) { yield; rest = performance.now(); }
    }
    for (let row = 0; row < HIGH; row += CELL) {
      for (let col = 0; col < WIDE; col += CELL) {
        march(LEFT + (col + CELL / 2) * SPOT, TOP - (row + CELL / 2) * SPOT);
        const empty = nearest > CELL * SPOT;
        for (let j = 0; j < CELL; j += 1) for (let i = 0; i < CELL; i += 1) {
          const u = LEFT + (col + i) * SPOT, v = TOP - (row + j) * SPOT, at = (row + j) * WIDE + col + i;
          const t = empty ? -1 : march(u, v);
          if (t < 0) {
            const g = row / CELL * across + col / CELL, fx = i / CELL, fy = j / CELL;
            dark[at] = (ground[g] * (1 - fx) + ground[g + 1] * fx) * (1 - fy) + (ground[g + across] * (1 - fx) + ground[g + across + 1] * fx) * fy;
            continue;
          }
          const x = u, y = v * COS + 4 * SIN - SIN * t, z = -v * SIN + 4 * COS - COS * t, e = 0.004;
          solid(x, y, z);
          const matter = stuff;
          let nx = solid(x + e, y, z) - solid(x - e, y, z), ny = solid(x, y + e, z) - solid(x, y - e, z), nz = solid(x, y, z + e) - solid(x, y, z - e);
          const size = Math.hypot(nx, ny, nz) || 1;
          nx /= size; ny /= size; nz /= size;
          const facing = Math.max(0, ny * SIN + nz * COS);
          const sun = Math.max(0, nx * SUN[0] + ny * SUN[1] + nz * SUN[2]);
          const lit = sun > 0 ? sun * light(solid, turn, x + nx * 0.02, y + ny * 0.02, z + nz * 0.02) : 0;
          const close = clamp(solid(x + nx * 0.12, y + ny * 0.12, z + nz * 0.12) / 0.12, 0, 1);
          const glint = Math.max(0, nx * -0.31 + ny * 0.48 + nz * 0.82) ** 40 * 0.5;
          const glow = clamp(matter * ((0.3 + 0.12 * ny) * (0.4 + 0.6 * close) + 0.85 * lit) + glint, 0, 1);
          const rim = (1 - facing) ** 3;
          dark[at] = clamp((1 - glow) ** 1.55 * 1.05 + rim * 0.5, 0, 1);
          bright[at] = clamp(glow ** 1.5 * 0.9 + rim * 0.35, 0.02, 1);
        }
      }
      if (performance.now() - rest > 9) { yield; rest = performance.now(); }
    }
    maps[name] = { dark, bright };
  }

  // Evenly spread candidates (an R3 sequence with a little jitter), kept where the map is dark enough.
  // They come out in random-looking order, so drawing the first half gives the same picture in fewer grains.
  function grainsOf(map) {
    const values = [];
    for (let i = 1; i < TRIES; i += 1) {
      const u = (0.5 + i * 0.8191725134) % 1, v = (0.5 + i * 0.6710436067) % 1, w = (0.5 + i * 0.5497004779) % 1;
      const x = clamp(u * WIDE + Math.random() - 0.5, 0, WIDE - 1.01), y = clamp(v * HIGH + Math.random() - 0.5, 0, HIGH - 1.01);
      const col = x | 0, row = y | 0, fx = x - col, fy = y - row, at = row * WIDE + col;
      const here = (map[at] * (1 - fx) + map[at + 1] * fx) * (1 - fy) + (map[at + WIDE] * (1 - fx) + map[at + WIDE + 1] * fx) * fy;
      if (here > w * 0.97 + 0.015) values.push(LEFT + x * SPOT, y * SPOT - TOP, Math.random(), Math.random(), Math.random());
    }
    return { values: new Float32Array(values), count: values.length / 5 };
  }

  // ---- Drawing.
  const POINT = `#version 300 es
precision highp float;
layout(location = 0) in vec2 aPlace;
layout(location = 1) in vec3 aSeed;
uniform vec2 uView;
uniform vec2 uAt;
uniform vec2 uMouse;
uniform float uScale;
uniform float uLoose;
uniform float uPush;
uniform float uTime;
uniform float uDot;
uniform float uAlpha;
out float vAlpha;
void main() {
  vec2 p = uAt + aPlace * uScale;
  vec2 away = p - uMouse;
  float near = exp(-dot(away, away) / 3200.0) * uPush;
  p += normalize(away + 0.001) * near * 26.0 * aSeed.x;
  float turn = aSeed.y * 6.2832 + uTime * (0.3 + aSeed.z) * 0.6;
  p += vec2(cos(turn), sin(turn)) * uLoose * aSeed.x * aSeed.x * 190.0;
  gl_Position = vec4(p / uView * vec2(2.0, -2.0) + vec2(-1.0, 1.0), 0.0, 1.0);
  gl_PointSize = uDot * (0.8 + 0.45 * aSeed.z);
  vAlpha = uAlpha * (1.0 - 0.6 * min(1.0, uLoose));
}`;
  const FLIGHT = `#version 300 es
precision highp float;
layout(location = 0) in vec4 aTrip;
layout(location = 1) in vec3 aSeed;
uniform vec2 uView;
uniform float uTime;
uniform float uDot;
out float vAlpha;
void main() {
  float k = clamp(uTime * 1.55 - aSeed.x * 0.55, 0.0, 1.0);
  float s = k * k * k * (k * (k * 6.0 - 15.0) + 10.0);
  vec2 trip = aTrip.zw - aTrip.xy;
  float lift = sin(k * 3.14159);
  vec2 side = vec2(-trip.y, trip.x) * (aSeed.y - 0.5) * 0.9;
  float turn = aSeed.z * 6.2832 + k * 5.0;
  vec2 p = aTrip.xy + trip * s + lift * (side + vec2(cos(turn), sin(turn)) * (30.0 + 130.0 * aSeed.y));
  gl_Position = vec4(p / uView * vec2(2.0, -2.0) + vec2(-1.0, 1.0), 0.0, 1.0);
  gl_PointSize = uDot * (0.8 + 0.6 * aSeed.z);
  vAlpha = 0.95 * (aSeed.x > 0.5 ? 1.0 - smoothstep(0.6, 1.0, k) : 1.0);
}`;
  const PAINT = `#version 300 es
precision mediump float;
in float vAlpha;
uniform vec3 uColor;
out vec4 outColor;
void main() {
  float a = vAlpha * (1.0 - smoothstep(0.3, 0.5, length(gl_PointCoord - 0.5)));
  outColor = vec4(uColor * a, a);
}`;

  const INK = rgb('#2B1020'), RED = rgb('#D7193F');

  class Grain {
    constructor(canvas) {
      this.canvas = canvas;
      this.sprites = new Map();
      this.sets = {};
      this.mouse = { x: -999, y: -999, push: 0, goal: 0 };
      this.flight = null;
      this.time = 0;
      this.idle = 0;
      this.jobs = [];
      const gl = canvas.getContext('webgl2', { alpha: true, antialias: false, depth: false });
      const point = gl && compileProgram(gl, POINT, PAINT), flight = gl && compileProgram(gl, FLIGHT, PAINT);
      this.gl = point && flight ? gl : null;
      if (this.gl) {
        const find = (program) => new Proxy({}, { get: (seen, name) => (name in seen ? seen[name] : (seen[name] = gl.getUniformLocation(program, name))) });
        this.point = { program: point, at: find(point) };
        this.trip = { program: flight, at: find(flight) };
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      } else this.pen = canvas.getContext('2d');
      window.addEventListener('pointermove', (event) => {
        if (event.pointerType === 'touch') return;
        Object.assign(this.mouse, { x: event.clientX, y: event.clientY, goal: 1 });
        this.idle = 0;
      }, { passive: true });
      for (const name of ['resize', 'scroll']) window.addEventListener(name, () => { this.idle = 0; }, { passive: true, capture: true });
      requestAnimationFrame((time) => { this.last = time; this.draw(time); });
    }

    // Lights the objects in order, a few milliseconds at a time.
    prepare(names) {
      for (const name of names) if (!maps[name] && !this.jobs.some((job) => job.name === name)) this.jobs.push({ name, work: lightObject(name) });
    }

    first(name) {
      const at = this.jobs.findIndex((job) => job.name === name);
      if (at > 0) this.jobs.unshift(...this.jobs.splice(at, 1));
    }

    grains(name, mood) {
      const key = name + mood;
      if (this.sets[key] || !maps[name]) return this.sets[key];
      const set = grainsOf(maps[name][mood]);
      if (this.gl) {
        set.buffer = this.gl.createBuffer();
        this.gl.bindBuffer(this.gl.ARRAY_BUFFER, set.buffer);
        this.gl.bufferData(this.gl.ARRAY_BUFFER, set.values, this.gl.STATIC_DRAW);
      }
      this.sets[key] = set;
      return set;
    }

    // Every element with data-obj on the page is a place for an object. Called after the page changed.
    settle() {
      const seen = new Set();
      for (const spot of document.querySelectorAll('[data-obj]')) {
        const key = spot.dataset.obj + (spot.dataset.mood || 'dark');
        seen.add(key);
        this.prepare([spot.dataset.obj]);
        const place = this.placeOf(spot);
        const old = this.sprites.get(key);
        if (old && old.spot !== spot) {
          const was = old.shown;
          Object.assign(old, { spot, gone: false, off: still() || !was ? { x: 0, y: 0, s: 1 } : { x: was.x - place.x, y: was.y - place.y, s: was.s / place.s } });
        } else if (!old) this.sprites.set(key, { name: spot.dataset.obj, mood: spot.dataset.mood || 'dark', spot, loose: still() ? 0 : 0.5, alpha: 0, off: { x: 0, y: 0, s: 1 } });
        else old.gone = false;
      }
      for (const [key, sprite] of this.sprites) if (!seen.has(key)) sprite.gone = true;
      this.idle = 0;
    }

    placeOf(spot) {
      const box = spot.getBoundingClientRect();
      const s = box.height / 2.25 * Number(spot.dataset.size || 1);
      return { x: box.left + box.width / 2, y: box.bottom - box.height * 0.09 - s * 0.98, s };
    }

    clear() {
      this.sprites.clear();
      this.flight = null;
      this.idle = 0;
    }

    // The grains on the page leave their objects and gather into the shut lids of the eye.
    gather(eye, done) {
      const box = eye.getBoundingClientRect();
      const trips = [];
      for (const sprite of this.sprites.values()) {
        const set = this.sets[sprite.name + sprite.mood];
        if (!set || !sprite.shown || sprite.gone) continue;
        const count = this.countOf(set, sprite.shown.s);
        for (let i = 0; i < count; i += 1) trips.push([sprite.shown.x + set.values[i * 5] * sprite.shown.s, sprite.shown.y + set.values[i * 5 + 1] * sprite.shown.s]);
      }
      this.sprites.clear();
      this.idle = 0;
      if (!this.gl || still() || trips.length === 0) { done(); return; }
      const values = new Float32Array(trips.length * 7);
      trips.forEach(([x, y], i) => {
        const [tx, ty] = shutGrain();
        values.set([x, y, box.left + (tx / 1.16 + 1) * box.width / 2, box.top + (ty / 1.16 + 1) * box.height / 2, Math.random(), Math.random(), Math.random()], i * 7);
      });
      const buffer = this.gl.createBuffer();
      this.gl.bindBuffer(this.gl.ARRAY_BUFFER, buffer);
      this.gl.bufferData(this.gl.ARRAY_BUFFER, values, this.gl.STATIC_DRAW);
      this.flight = { buffer, count: trips.length, t: 0, done };
    }

    countOf(set, s) {
      return Math.round(set.count * clamp((s / FULL) ** 2 * 1.15, 0.05, 1));
    }

    draw(time) {
      requestAnimationFrame((next) => this.draw(next));
      const step = Math.min(0.05, Math.max(0, time - this.last) / 1000);
      this.last = time;
      if (this.jobs.length) {
        const job = this.jobs[0];
        // A name first in line may finish several slices in one frame; the page stays responsive.
        const until = performance.now() + 14;
        while (performance.now() < until) if (job.work.next().done) { this.jobs.shift(); this.idle = 0; break; }
      }
      const calm = still();
      const living = [...this.sprites.values()].some((sprite) => sprite.mood === 'bright');
      if (this.idle > 90 && !this.flight && !living) return;
      this.idle += 1;
      this.time += calm ? 0 : step;
      const { mouse } = this;
      mouse.goal *= Math.exp(-1.1 * step);
      mouse.push += (mouse.goal - mouse.push) * (1 - Math.exp(-9 * step));
      if (mouse.push > 0.01) this.idle = 0;
      const wide = innerWidth, high = innerHeight, ratio = Math.min(devicePixelRatio || 1, 2);
      if (this.canvas.width !== Math.round(wide * ratio) || this.canvas.height !== Math.round(high * ratio)) {
        this.canvas.width = Math.round(wide * ratio);
        this.canvas.height = Math.round(high * ratio);
      }
      const { gl, pen } = this;
      if (gl) {
        gl.viewport(0, 0, this.canvas.width, this.canvas.height);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.useProgram(this.point.program);
        const { at } = this.point;
        gl.uniform2f(at.uView, wide, high);
        gl.uniform2f(at.uMouse, mouse.x, mouse.y);
        gl.uniform1f(at.uPush, calm ? 0 : mouse.push);
        gl.uniform1f(at.uTime, this.time);
      } else if (pen) pen.setTransform(ratio, 0, 0, ratio, 0, 0), pen.clearRect(0, 0, wide, high);

      for (const [key, sprite] of this.sprites) {
        const set = this.grains(sprite.name, sprite.mood);
        const lit = sprite.mood === 'bright';
        const ease = (speed) => (calm ? 1 : 1 - Math.exp(-speed * step));
        if (sprite.gone) {
          sprite.alpha -= sprite.alpha * ease(9);
          sprite.loose += (0.5 - sprite.loose) * ease(4);
          this.idle = 0;
          if (sprite.alpha < 0.02) { this.sprites.delete(key); continue; }
        }
        if (!set) { this.idle = 0; continue; }
        if (!sprite.gone) {
          sprite.alpha += (1 - sprite.alpha) * ease(5);
          sprite.loose += ((lit && !calm ? 0.035 : 0) - sprite.loose) * ease(4.2);
          const place = this.placeOf(sprite.spot);
          const { off } = sprite;
          off.x -= off.x * ease(7); off.y -= off.y * ease(7); off.s += (1 - off.s) * ease(7);
          sprite.shown = { x: place.x + off.x, y: place.y + off.y, s: place.s * off.s };
          if (sprite.alpha < 0.99 || Math.abs(off.x) + Math.abs(off.y) > 0.3) this.idle = 0;
        }
        if (!sprite.shown) continue;
        const { x, y, s } = sprite.shown, count = this.countOf(set, s);
        if (gl) {
          const { at } = this.point;
          gl.bindBuffer(gl.ARRAY_BUFFER, set.buffer);
          this.slots([2, 3], 20);
          gl.uniform2f(at.uAt, x, y);
          gl.uniform1f(at.uScale, s);
          gl.uniform1f(at.uLoose, sprite.loose);
          gl.uniform1f(at.uAlpha, sprite.alpha * (lit ? 0.95 : 0.92));
          gl.uniform1f(at.uDot, (s < 130 ? 1.15 : 1.4) * ratio + 0.35);
          gl.uniform3f(at.uColor, ...(lit ? RED : INK));
          gl.drawArrays(gl.POINTS, 0, count);
        } else if (pen) {
          pen.fillStyle = lit ? '#D7193F' : '#2B1020';
          for (let i = 0; i < count; i += 1) pen.fillRect(x + set.values[i * 5] * s, y + set.values[i * 5 + 1] * s, 1, 1);
        }
      }

      if (gl && this.flight) {
        const { flight } = this;
        flight.t = Math.min(1, flight.t + step / 2.9);
        gl.useProgram(this.trip.program);
        const { at } = this.trip;
        gl.bindBuffer(gl.ARRAY_BUFFER, flight.buffer);
        this.slots([4, 3], 28);
        const heat = smooth(flight.t / 0.28);
        gl.uniform2f(at.uView, wide, high);
        gl.uniform1f(at.uTime, flight.t);
        gl.uniform1f(at.uDot, 1.5 * ratio + 0.3);
        gl.uniform3f(at.uColor, ...INK.map((part, i) => part + (RED[i] - part) * heat));
        gl.drawArrays(gl.POINTS, 0, flight.count);
        if (flight.t >= 1) {
          this.flight = null;
          gl.deleteBuffer(flight.buffer);
          flight.done();
          this.idle = 60;
        }
      }
    }

    slots([first, second], stride) {
      const { gl } = this;
      gl.enableVertexAttribArray(0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(0, first, gl.FLOAT, false, stride, 0);
      gl.vertexAttribPointer(1, second, gl.FLOAT, false, stride, first * 4);
    }
  }

  window.Grain = Grain;
  window.OBJECTS = NAMES;
})();
