// One eye drawn in grain. Its iris has 60 fibres, one for each digit that Python made from the visit,
// so every visit gets its own iris. The shader, lids, blink and gaze come from the author's own ink eye.
(function () {
  'use strict';

  const FIBRES = 60;
  const PER_FIBRE = 230;
  const RIM = 3600;
  const LID = 3400;
  const FLOATS = 6;
  const MAX_PIXEL_RATIO = 2;
  const LASHES = 34;
  // Fibre number for grains that belong to the rim or to a lid.
  const KIND = { rim: -1, upper: -2, lower: -3 };

const VERTEX = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aGrain;
layout(location = 1) in vec3 aSeed;
uniform vec2 uGaze;
uniform float uTime;
uniform float uOpen;
uniform float uLoose;
uniform float uSplit;
uniform float uWide;
uniform float uGroup;
uniform float uFocus;
uniform float uSize;
out float vAlpha;

float lid(float x, float open) {
  float w = clamp(1.0 - x * x / 1.21, 0.0, 1.0);
  return pow(w, 0.72) * 0.86 * open;
}

const float LASHES = 34.0;

/** Shut lids rest on the curve of the lower one. */
float droop(float x) {
  return lid(x, 0.24) * (1.0 - uOpen);
}

void main() {
  float kind = aGrain.x;
  float t = aGrain.y;
  float drift = uTime * (0.4 + aSeed.z);
  vec2 wander = vec2(cos(aSeed.x * 40.0 + drift), sin(aSeed.y * 40.0 + drift * 1.1));
  vec2 place;
  float alpha = 1.0;
  float size = 0.75 + 0.75 * aSeed.z;
  if (kind > -1.5) {
    float turn = aGrain.z;
    float pupil = 0.2 + 0.045 * uWide;
    float reach = kind < -0.5 ? t : mix(pupil, 0.665, t);
    turn += sin(t * 9.0 + kind * 2.3) * 0.012 * (1.0 - step(kind, -0.5));
    place = vec2(sin(turn), -cos(turn)) * reach;
    float far = 0.006 + 0.05 * aSeed.y * aSeed.y;
    place += wander * far * uLoose;
    alpha = mix(1.0, 0.42 + 0.5 * aSeed.z, uLoose);
    float group = floor(kind / 5.0);
    float lit = uGroup < -0.5 ? 1.0 : (abs(group - uGroup) < 0.5 ? 1.0 : 0.16);
    alpha *= mix(1.0, lit, uFocus);
    if (uGroup > -0.5 && abs(group - uGroup) < 0.5) size += 0.5 * uFocus;
    float tear = place.x * 0.82 + place.y * 0.42 + 0.05 * sin(place.y * 21.0) + 0.024 * sin(place.y * 57.0);
    float side = sign(tear);
    float turnBy = side * 0.075 * uSplit;
    place = mat2(cos(turnBy), sin(turnBy), -sin(turnBy), cos(turnBy)) * place;
    place += vec2(0.05, 0.028 * side) * side * uSplit;
    float edge = 1.0 - smoothstep(0.0, 0.1, abs(tear));
    float fall = fract(aSeed.x * 7.0 + uTime * (0.09 + 0.12 * aSeed.y));
    float loosened = uSplit * edge * step(0.55, aSeed.z);
    place += loosened * vec2(wander.x * 0.03, fall * fall * 0.62);
    alpha *= 1.0 - loosened * fall;
    place += uGaze * 0.055;
    float cover = lid(place.x, uOpen);
    alpha *= smoothstep(-0.012, 0.03, cover - abs(place.y - droop(place.x)));
  } else {
    float upper = kind < -2.5 ? -1.0 : 1.0;
    float x = (t * 2.0 - 1.0) * 1.1;
    float spread = aGrain.z;
    float shut = smoothstep(0.35, 0.0, uOpen);
    float full = 0.35 + 0.65 * (1.0 - x * x / 1.21);
    // A shut eye gathers the grain of its upper lid into lashes that hang and fan out.
    float lash = upper * 0.5 + 0.5;
    float strand = (floor(t * LASHES) + 0.5) / LASHES;
    x = mix(x, (strand * 2.0 - 1.0) * 1.1, shut * lash * sqrt(spread));
    place = vec2(x, -upper * lid(x, uOpen) + droop(x));
    float rise = -upper * (upper > 0.0 ? 0.085 : 0.028) * full;
    float hang = 0.2 * full * (0.8 + 0.2 * sin(strand * 71.0));
    place.y += spread * mix(rise, mix(0.0, hang, lash), shut);
    place.x += shut * lash * x * spread * spread * 0.12;
    place += wander * 0.004;
    place.x += uGaze.x * 0.012;
    alpha = (1.0 - spread * 0.9) * (upper > 0.0 ? 1.0 : 0.62) * smoothstep(1.1, 0.96, abs(x));
  }
  gl_Position = vec4(place.x / 1.16, -place.y / 1.16, 0.0, 1.0);
  gl_PointSize = size * uSize;
  vAlpha = alpha;
}`;

const FRAGMENT = `#version 300 es
precision mediump float;
in float vAlpha;
uniform vec3 uColor;
out vec4 outColor;
void main() {
  float a = vAlpha * (1.0 - smoothstep(0.34, 0.5, length(gl_PointCoord - 0.5)));
  outColor = vec4(uColor * a, a);
}`;

  const UNIFORMS = ['uGaze', 'uTime', 'uOpen', 'uLoose', 'uSplit', 'uWide', 'uGroup', 'uFocus', 'uSize', 'uColor'];

  const still = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
  const highContrast = () => matchMedia('(prefers-contrast: more)').matches;
  const ease = (from, to, speed, step) => from + (to - from) * (1 - Math.exp(-speed * step));
  const rgb = (hex) => [1, 3, 5].map((at) => parseInt(hex.slice(at, at + 2), 16) / 255);

  // Compiles and links one shader pair. A shader that does not compile is reported, never ignored.
  function compileProgram(gl, vertex, fragment) {
    const program = gl.createProgram();
    for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
      const shader = gl.createShader(type);
      if (!program || !shader) return undefined;
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      gl.attachShader(program, shader);
    }
    gl.linkProgram(program);
    if (gl.getProgramParameter(program, gl.LINK_STATUS)) return program;
    if (!gl.isContextLost()) console.error('Shader failed', gl.getProgramInfoLog(program));
    return undefined;
  }

  class InkEye {
    constructor(color) {
      this.element = document.createElement('canvas');
      this.element.className = 'ink-eye';
      this.element.setAttribute('aria-hidden', 'true');
      this.hex = color;
      this.color = rgb(color);
      this.count = 0;
      this.frame = 0;
      this.last = 0;
      this.time = 0;
      this.digits = '5'.repeat(FIBRES);
      this.gaze = { x: 0, y: 0 };
      // What the eye is moving to, and where it is now.
      this.goal = { open: 0, loose: 1, split: 0, wide: 0, focus: 0, x: 0, y: 0 };
      this.now = { open: 0, loose: 1, split: 0, wide: 0, focus: 0 };
      this.follow = (event) => this.lookAt(event.clientX, event.clientY);
      const gl = this.element.getContext('webgl2', { alpha: true, antialias: false, depth: false });
      const program = gl && compileProgram(gl, VERTEX, FRAGMENT);
      this.gl = gl;
      this.works = Boolean(program);
      if (!this.works) return;
      gl.useProgram(program);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      this.at = Object.fromEntries(UNIFORMS.map((name) => [name, gl.getUniformLocation(program, name)]));
      this.buffer = gl.createBuffer();
      this.element.addEventListener('webglcontextlost', () => this.dispose());
      if (!still()) window.addEventListener('pointermove', this.follow, { passive: true });
    }

    // Loads the iris of one visit. The lids stay as they are.
    show(digits) {
      this.digits = /^\d{60}$/.test(digits) ? digits : this.digits;
      if (!this.works) return this.drawStill();
      const gl = this.gl;
      const grains = irisGrains(this.digits);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.buffer);
      gl.bufferData(gl.ARRAY_BUFFER, grains, gl.STATIC_DRAW);
      for (const slot of [0, 1]) {
        gl.enableVertexAttribArray(slot);
        gl.vertexAttribPointer(slot, 3, gl.FLOAT, false, FLOATS * 4, slot * 12);
      }
      this.count = grains.length / FLOATS;
      this.wake();
    }

    // Sharp and wide when it is sure of you, loose when it is not.
    feel(probability) {
      this.goal.loose = 0.75 * (1 - probability);
      this.goal.wide = probability * 1.6;
      this.wake();
    }

    open(amount = 1) {
      this.goal.open = amount;
      this.wake();
    }

    shut() {
      this.goal.open = 0;
      this.wake();
    }

    // The lids meet, `change` runs while nothing can be seen, and the eye opens again.
    async blink(change) {
      const amount = this.goal.open;
      if (this.works && !still() && amount > 0) {
        this.goal.open = 0;
        this.wake();
        await new Promise((resolve) => setTimeout(resolve, 190));
      }
      if (change) change();
      if (this.goal.open === 0 && amount > 0) this.open(amount);
    }

    // A shut eye flutters, as one does under a light touch.
    stir() {
      if (still() || this.goal.open === 1) return;
      this.goal.open = 0.1;
      this.goal.x = Math.random() * 2 - 1;
      this.wake();
      clearTimeout(this.settling);
      this.settling = setTimeout(() => {
        if (this.goal.open < 1) this.goal.open = 0;
      }, 90);
    }

    lookAt(clientX, clientY) {
      const box = this.element.getBoundingClientRect();
      const x = clientX - (box.left + box.width / 2);
      const y = clientY - (box.top + box.height / 2);
      const far = Math.hypot(x, y) || 1;
      const pull = Math.min(1, far / (box.width * 0.9 || 1));
      this.goal.x = (x / far) * pull;
      this.goal.y = (y / far) * pull;
      this.wake();
    }

    dispose() {
      cancelAnimationFrame(this.frame);
      clearTimeout(this.settling);
      this.frame = 0;
      this.count = 0;
      window.removeEventListener('pointermove', this.follow);
      if (this.gl) this.gl.getExtension('WEBGL_lose_context')?.loseContext();
    }

    wake() {
      if (!this.works) return this.drawStill();
      if (this.frame || this.count === 0) return;
      this.last = performance.now();
      this.frame = requestAnimationFrame((time) => this.draw(time));
    }

    draw(time) {
      this.frame = 0;
      const { gl, at } = this;
      if (!this.element.isConnected) return;
      const calm = still();
      const step = Math.min(0.05, Math.max(0, time - this.last) / 1000);
      this.last = time;
      this.time += calm ? 0 : step;
      for (const key of ['open', 'loose', 'split', 'wide', 'focus']) {
        const speed = key === 'open' ? (this.goal.open < this.now.open ? 17 : 6.5) : key === 'focus' ? 12 : 5;
        this.now[key] = calm ? this.goal[key] : ease(this.now[key], this.goal[key], speed, step);
      }
      this.gaze.x = calm ? 0 : ease(this.gaze.x, this.goal.x, 8, step);
      this.gaze.y = calm ? 0 : ease(this.gaze.y, this.goal.y, 8, step);
      const ratio = Math.min(devicePixelRatio || 1, MAX_PIXEL_RATIO);
      const size = Math.round(this.element.clientWidth * ratio);
      if (this.element.width !== size) {
        this.element.width = this.element.height = size;
        gl.viewport(0, 0, size, size);
      }
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.uniform2f(at.uGaze, this.gaze.x, this.gaze.y);
      gl.uniform1f(at.uTime, this.time);
      gl.uniform1f(at.uOpen, this.now.open);
      gl.uniform1f(at.uLoose, highContrast() ? 0 : this.now.loose);
      gl.uniform1f(at.uSplit, this.now.split);
      gl.uniform1f(at.uWide, this.now.wide);
      gl.uniform1f(at.uGroup, -1);
      gl.uniform1f(at.uFocus, this.now.focus);
      gl.uniform1f(at.uSize, Math.max(1.2, size / 430));
      gl.uniform3f(at.uColor, ...this.color);
      gl.drawArrays(gl.POINTS, 0, this.count);
      if (!calm) this.frame = requestAnimationFrame((next) => this.draw(next));
    }

    // Without WebGL2 the same grains are placed once, by hand, on a plain canvas.
    drawStill() {
      const size = Math.round(this.element.clientWidth * Math.min(devicePixelRatio || 1, 2));
      const pen = this.element.getContext('2d');
      if (!pen || !size) return;
      this.element.width = this.element.height = size;
      pen.fillStyle = this.hex;
      const open = this.goal.open;
      const grains = irisGrains(this.digits);
      for (let at = 0; at < grains.length; at += FLOATS) {
        const [kind, along, turn] = grains.subarray(at, at + 3);
        let place;
        if (kind > -1.5) {
          const reach = kind < -0.5 ? along : 0.2 + 0.465 * along;
          place = [Math.sin(turn) * reach, -Math.cos(turn) * reach];
          if (Math.abs(place[1]) > lid(place[0], open)) continue;
        } else place = lidPlace(kind, along, turn, open);
        pen.fillRect((place[0] / 1.16 + 1) * size / 2, (place[1] / 1.16 + 1) * size / 2, 1.2, 1.2);
      }
    }
  }

  function lid(x, open) {
    return Math.max(0, 1 - x * x / 1.21) ** 0.72 * 0.86 * open;
  }

  // Where one lid grain rests, the same sum as in the shader without its drift.
  function lidPlace(kind, t, spread, open) {
    const upper = kind < -2.5 ? -1 : 1;
    const lash = upper > 0 ? 1 : 0;
    const shut = Math.max(0, Math.min(1, 1 - open / 0.35));
    const strand = (Math.floor(t * LASHES) + 0.5) / LASHES;
    let x = (t * 2 - 1) * 1.1;
    const full = 0.35 + 0.65 * (1 - x * x / 1.21);
    x += ((strand * 2 - 1) * 1.1 - x) * shut * lash * Math.sqrt(spread);
    const rise = -upper * (upper > 0 ? 0.085 : 0.028) * full;
    const hang = lash * 0.2 * full * (0.8 + 0.2 * Math.sin(strand * 71));
    const y = -upper * lid(x, open) + lid(x, 0.24) * (1 - open) + spread * (rise + (hang - rise) * shut);
    return [x + shut * lash * x * spread * spread * 0.12, y];
  }

  // Fibre, distance along it and angle, then three seeds, for every grain.
  function irisGrains(digits) {
    const values = new Float32Array((FIBRES * PER_FIBRE + RIM + LID) * FLOATS);
    let index = 0;
    const add = (kind, along, turn) => {
      values.set([kind, along, turn, Math.random(), Math.random(), Math.random()], index * FLOATS);
      index += 1;
    };
    const wedge = (Math.PI * 2) / FIBRES;
    for (let fibre = 0; fibre < FIBRES; fibre += 1) {
      const digit = Number(digits[fibre]);
      // The digit is how far the fibre reaches; a few fine strands make it read as one stroke.
      const reach = 0.24 + 0.76 * (digit / 9);
      for (let grain = 0; grain < PER_FIBRE; grain += 1) {
        const strand = Math.floor(Math.random() * 4);
        const along = Math.random() ** 0.86;
        const stray = Math.random() < 0.05;
        const turn = (fibre + 0.2 + 0.2 * strand + (Math.random() - 0.5) * (stray ? 0.8 : 0.07)) * wedge;
        add(fibre, along * (stray ? 1 : reach * (1 - strand * 0.05)), turn);
      }
    }
    for (let grain = 0; grain < RIM; grain += 1) {
      const inner = grain % 4 === 0;
      const reach = inner ? 0.195 + Math.random() * 0.012 : 0.672 + Math.random() ** 2 * 0.05;
      add(KIND.rim, reach, Math.random() * Math.PI * 2);
    }
    for (let grain = 0; grain < LID; grain += 1) {
      add(grain % 3 === 0 ? KIND.lower : KIND.upper, Math.random(), Math.random() ** 2.4);
    }
    return values;
  }

  // One grain of a shut lid, for the grains that gather into the eye.
  const shutGrain = () => lidPlace(Math.random() < 0.34 ? KIND.lower : KIND.upper, Math.random(), Math.random() ** 2.4, 0);

  window.InkEye = InkEye;
  window.InkEyeTools = { compileProgram, shutGrain, still, rgb };
})();
