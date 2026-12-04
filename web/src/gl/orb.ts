/* The voice orb: a sphere that breathes with the real recording's loudness, drawn on the GPU (WebGL2).
   Left of the seam it is set in characters (the real voice); right of it, ordered-dither pixels in the cloned colour.
   Pass 1 shades one value per character cell into a small texture; pass 2 turns each cell into a glyph or a pixel.
   `intro` (0..1) resolves the cells in from the centre; `out` (0..1) dissolves them again. */
import { COLOURS_EVENT, REDUCED, gsap } from "../lib/motion";

export interface OrbOptions {
  envelope: number[];
  seam?: number;
  reveal?: number; // starting intro value (0 = hidden until animated in)
  host?: HTMLElement;
  autoSeam?: boolean;
}

export interface OrbState {
  seam: number;
  seamTarget: number;
  intro: number;
  out: number;
  user: boolean;
  destroy(): void;
}

const VS = `#version 300 es
in vec2 p; out vec2 uv; void main(){ uv = p * .5 + .5; gl_Position = vec4(p, 0., 1.); }`;

const SHADE = `#version 300 es
precision highp float; in vec2 uv; out vec4 o;
uniform vec2 cells; uniform float t, amp, aspect; uniform vec2 rot;
mat3 rx(float a){ float c=cos(a), s=sin(a); return mat3(1.,0.,0., 0.,c,-s, 0.,s,c); }
mat3 ry(float a){ float c=cos(a), s=sin(a); return mat3(c,0.,s, 0.,1.,0., -s,0.,c); }
float wob(vec3 q){ return sin(3.1*q.x + t*1.3) * sin(2.7*q.y - t*1.1) * sin(3.3*q.z + t*.9) + .5*sin(6.*q.y + t*2.1)*sin(5.*q.x - t*1.7); }
float sdf(vec3 q){ return length(q) - (1. + amp * .22 * wob(q)); }
void main(){
  vec2 c = (floor(uv * cells) + .5) / cells;
  vec2 sp = (c * 2. - 1.) * vec2(aspect, 1.) * .86;
  vec3 ro = vec3(0., 0., 3.6), rd = normalize(vec3(sp, -2.4));
  mat3 R = ry(rot.x + t * .18) * rx(rot.y + .25);
  float d = 0., hit = 0.;
  for (int i = 0; i < 56; i++) { vec3 q = R * (ro + rd * d); float s = sdf(q); if (s < .002) { hit = 1.; break; } d += s * .7; if (d > 7.) break; }
  float lum = 0.;
  if (hit > .5) {
    vec3 q = R * (ro + rd * d); vec2 e = vec2(.004, 0.);
    vec3 n = normalize(vec3(sdf(q+e.xyy)-sdf(q-e.xyy), sdf(q+e.yxy)-sdf(q-e.yxy), sdf(q+e.yyx)-sdf(q-e.yyx)));
    n = transpose(R) * n;
    vec3 L = normalize(vec3(-.55, .65, .8));
    float dif = max(dot(n, L), 0.), rim = pow(1. - max(dot(n, -rd), 0.), 2.2);
    lum = clamp(.08 + .78 * dif + .35 * rim, 0., 1.);
  }
  o = vec4(lum, hit, 0., 1.);
}`;

const DRAW = `#version 300 es
precision highp float; in vec2 uv; out vec4 o;
uniform sampler2D shade, atlas; uniform vec2 cells, res; uniform float seam, glyphs, seamAlpha, cellAspect, reveal;
uniform vec3 ink, accent, cloned;
float h21(vec2 p){ return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
float bayer4(vec2 p){ ivec2 i = ivec2(mod(p, 4.)); int m[16] = int[16](0,8,2,10,12,4,14,6,3,11,1,9,15,7,13,5); return float(m[i.y*4+i.x]) / 16.; }
void main(){
  vec2 cell = floor(uv * cells), f = fract(uv * cells);
  vec2 s = texelFetch(shade, ivec2(cell), 0).rg; float lum = s.r;
  vec4 col = vec4(0.);
  bool right = (cell.x + .5) / cells.x > seam;
  if (s.g > .5) {
    if (!right) {
      float gi = floor(clamp(lum, 0., .999) * glyphs);
      float a = texture(atlas, vec2((gi + f.x) / glyphs, 1. - f.y)).a;
      vec3 c = lum > .86 ? accent : ink;
      col = vec4(c, 1.) * a * (.35 + .65 * lum);
    } else {
      float th = bayer4(cell);
      if (lum * 1.08 > th + .04) { vec2 g = abs(f - .5); float box = step(g.x, .4) * step(g.y, .4 * cellAspect); col = vec4(cloned, 1.) * box * (.55 + .45 * lum); }
    }
  }
  float k = .68 * length((cell + .5) / cells - .5) * 1.41 + .32 * h21(cell), r = reveal * 1.02;
  if (k > r) col = vec4(0.); else if (r < 1. && k > r - .06) col = vec4(accent, 1.) * min(1., col.a * 1.6);
  float sx = abs(uv.x - seam) * res.x;
  float fade = smoothstep(0., .18, uv.y) * smoothstep(1., .82, uv.y);
  col = mix(col, vec4(ink, 1.), (1. - smoothstep(.5, 1.5, sx)) * seamAlpha * fade * smoothstep(.55, 1., reveal));
  o = col;
}`;

const RAMP = " .,:-=+*cs#%@";

/** Returns null when WebGL2 isn't available (the caller shows a still image instead). */
export function createOrb(canvas: HTMLCanvasElement, opts: OrbOptions): OrbState | null {
  const gl = canvas.getContext("webgl2", { premultipliedAlpha: true, alpha: true, antialias: false });
  if (!gl) return null;
  const env = opts.envelope.length ? opts.envelope : [0.5];
  const st = { seam: opts.seam ?? 0.5, seamTarget: opts.seam ?? 0.5, rotX: 0, rotY: 0, tx: 0, ty: 0, t: 0, visible: true, user: false, intro: REDUCED ? 1 : opts.reveal ?? 1, out: 0, ampS: 0.6 };

  type Prog = { p: WebGLProgram; u: Record<string, WebGLUniformLocation | null> };
  function prog(fs: string): Prog {
    const p = gl!.createProgram()!;
    for (const [type, src] of [[gl!.VERTEX_SHADER, VS], [gl!.FRAGMENT_SHADER, fs]] as const) {
      const sh = gl!.createShader(type)!;
      gl!.shaderSource(sh, src);
      gl!.compileShader(sh);
      if (!gl!.getShaderParameter(sh, gl!.COMPILE_STATUS)) throw new Error(gl!.getShaderInfoLog(sh) || "shader");
      gl!.attachShader(p, sh);
    }
    gl!.bindAttribLocation(p, 0, "p");
    gl!.linkProgram(p);
    if (!gl!.getProgramParameter(p, gl!.LINK_STATUS)) throw new Error(gl!.getProgramInfoLog(p) || "link");
    const u: Prog["u"] = {};
    const n = gl!.getProgramParameter(p, gl!.ACTIVE_UNIFORMS) as number;
    for (let i = 0; i < n; i++) { const a = gl!.getActiveUniform(p, i)!; u[a.name] = gl!.getUniformLocation(p, a.name); }
    return { p, u };
  }
  let shadeP: Prog, drawP: Prog;
  try { shadeP = prog(SHADE); drawP = prog(DRAW); } catch { return null; }

  const vbo = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  const shadeTex = gl.createTexture(), fbo = gl.createFramebuffer(), atlasTex = gl.createTexture();
  let cols = 0, rows = 0, cw = 0, ch = 0;

  function buildAtlas(pxW: number, pxH: number) {
    const c = document.createElement("canvas");
    c.width = pxW * RAMP.length; c.height = pxH;
    const x = c.getContext("2d")!;
    x.fillStyle = "#fff"; x.textAlign = "center"; x.textBaseline = "middle";
    x.font = `500 ${Math.round(pxH * 0.78)}px "Geist Mono Variable", ui-monospace, monospace`;
    [...RAMP].forEach((g, i) => x.fillText(g, i * pxW + pxW / 2, pxH * 0.54));
    gl!.bindTexture(gl!.TEXTURE_2D, atlasTex);
    gl!.pixelStorei(gl!.UNPACK_FLIP_Y_WEBGL, false);
    gl!.texImage2D(gl!.TEXTURE_2D, 0, gl!.RGBA, gl!.RGBA, gl!.UNSIGNED_BYTE, c);
    gl!.texParameteri(gl!.TEXTURE_2D, gl!.TEXTURE_MIN_FILTER, gl!.NEAREST);
    gl!.texParameteri(gl!.TEXTURE_2D, gl!.TEXTURE_MAG_FILTER, gl!.NEAREST);
    gl!.texParameteri(gl!.TEXTURE_2D, gl!.TEXTURE_WRAP_S, gl!.CLAMP_TO_EDGE);
    gl!.texParameteri(gl!.TEXTURE_2D, gl!.TEXTURE_WRAP_T, gl!.CLAMP_TO_EDGE);
  }
  function resize() {
    const r = canvas.getBoundingClientRect(), d = Math.min(devicePixelRatio || 1, 2);
    canvas.width = Math.max(1, Math.round(r.width * d));
    canvas.height = Math.max(1, Math.round(r.height * d));
    cw = r.width < 520 ? 6 : 8; ch = Math.round(cw * 1.7);
    cols = Math.max(8, Math.floor(r.width / cw)); rows = Math.max(8, Math.floor(r.height / ch));
    gl!.bindTexture(gl!.TEXTURE_2D, shadeTex);
    gl!.texImage2D(gl!.TEXTURE_2D, 0, gl!.RG8, cols, rows, 0, gl!.RG, gl!.UNSIGNED_BYTE, null);
    gl!.texParameteri(gl!.TEXTURE_2D, gl!.TEXTURE_MIN_FILTER, gl!.NEAREST);
    gl!.texParameteri(gl!.TEXTURE_2D, gl!.TEXTURE_MAG_FILTER, gl!.NEAREST);
    gl!.bindFramebuffer(gl!.FRAMEBUFFER, fbo);
    gl!.framebufferTexture2D(gl!.FRAMEBUFFER, gl!.COLOR_ATTACHMENT0, gl!.TEXTURE_2D, shadeTex, 0);
    gl!.bindFramebuffer(gl!.FRAMEBUFFER, null);
    buildAtlas(Math.round(canvas.width / cols), Math.round(canvas.height / rows));
    draw();
  }
  let C: { ink: number[]; accent: number[]; cloned: number[] } | null = null;
  function readColours() {
    const cs = getComputedStyle(document.documentElement);
    const hex = (v: string) => { const h = cs.getPropertyValue(v).trim().replace("#", ""); return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16) / 255); };
    C = { ink: hex("--ink"), accent: hex("--accent"), cloned: hex("--cloned") };
    draw();
  }
  const amp = () => 0.35 + 0.9 * env[Math.floor((st.t * 41) % env.length)];
  function draw() {
    if (!cols || !C) return;
    gl!.bindFramebuffer(gl!.FRAMEBUFFER, fbo);
    gl!.viewport(0, 0, cols, rows);
    gl!.useProgram(shadeP.p);
    gl!.uniform2f(shadeP.u.cells, cols, rows);
    gl!.uniform1f(shadeP.u.t, st.t);
    gl!.uniform1f(shadeP.u.amp, st.ampS);
    gl!.uniform1f(shadeP.u.aspect, (cols * cw) / (rows * ch));
    gl!.uniform2f(shadeP.u.rot, st.rotX, st.rotY);
    gl!.drawArrays(gl!.TRIANGLE_STRIP, 0, 4);
    gl!.bindFramebuffer(gl!.FRAMEBUFFER, null);
    gl!.viewport(0, 0, canvas.width, canvas.height);
    gl!.clearColor(0, 0, 0, 0);
    gl!.clear(gl!.COLOR_BUFFER_BIT);
    gl!.useProgram(drawP.p);
    gl!.activeTexture(gl!.TEXTURE0); gl!.bindTexture(gl!.TEXTURE_2D, shadeTex); gl!.uniform1i(drawP.u.shade, 0);
    gl!.activeTexture(gl!.TEXTURE1); gl!.bindTexture(gl!.TEXTURE_2D, atlasTex); gl!.uniform1i(drawP.u.atlas, 1);
    gl!.uniform2f(drawP.u.cells, cols, rows);
    gl!.uniform2f(drawP.u.res, canvas.width, canvas.height);
    gl!.uniform1f(drawP.u.cellAspect, cw / ch);
    gl!.uniform1f(drawP.u.seam, st.seam);
    gl!.uniform1f(drawP.u.glyphs, RAMP.length);
    gl!.uniform1f(drawP.u.reveal, Math.max(0, st.intro * (1 - st.out)));
    gl!.uniform1f(drawP.u.seamAlpha, 0.8);
    gl!.uniform3fv(drawP.u.ink, C.ink); gl!.uniform3fv(drawP.u.accent, C.accent); gl!.uniform3fv(drawP.u.cloned, C.cloned);
    gl!.drawArrays(gl!.TRIANGLE_STRIP, 0, 4);
  }

  // pointer tilts the orb; dragging moves the seam
  const host = opts.host || canvas.parentElement!;
  let dragging = false;
  const pos = (e: PointerEvent) => { const r = canvas.getBoundingClientRect(); return { nx: (e.clientX - r.left) / r.width, ny: (e.clientY - r.top) / r.height }; };
  const onMove = (e: PointerEvent) => {
    const { nx, ny } = pos(e);
    st.tx = (nx - 0.5) * 0.9; st.ty = (ny - 0.5) * 0.6;
    if (dragging) { st.seamTarget = Math.min(0.92, Math.max(0.08, nx)); st.user = true; }
  };
  const onDown = (e: PointerEvent) => { dragging = true; host.setPointerCapture(e.pointerId); st.seamTarget = Math.min(0.92, Math.max(0.08, pos(e).nx)); st.user = true; };
  const onUp = () => (dragging = false);
  const onLeave = () => { st.tx = 0; st.ty = 0; };
  host.addEventListener("pointermove", onMove);
  host.addEventListener("pointerdown", onDown);
  host.addEventListener("pointerup", onUp);
  host.addEventListener("pointerleave", onLeave);
  const io = new IntersectionObserver(([e]) => (st.visible = e.isIntersecting));
  io.observe(canvas);
  const ro = new ResizeObserver(resize);
  ro.observe(canvas);
  addEventListener(COLOURS_EVENT, readColours);
  readColours();
  resize();
  void document.fonts.ready.then(resize);

  const tick = (_time: number, dms: number) => {
    if (!st.visible) return;
    const dt = Math.min(0.05, dms / 1000);
    if (!REDUCED) st.t += dt;
    if (!st.user && !REDUCED && opts.autoSeam !== false) st.seamTarget = 0.5 + Math.sin(st.t * 0.45) * 0.12;
    st.seam += (st.seamTarget - st.seam) * Math.min(1, dt * 7);
    st.rotX += (st.tx - st.rotX) * Math.min(1, dt * 3);
    st.rotY += (st.ty - st.rotY) * Math.min(1, dt * 3);
    const a = REDUCED ? 0.6 : amp();
    st.ampS += (a - st.ampS) * Math.min(1, dt * 9);
    draw();
  };
  gsap.ticker.add(tick);

  const api: OrbState = {
    get seam() { return st.seam; }, set seam(v) { st.seam = v; },
    get seamTarget() { return st.seamTarget; }, set seamTarget(v) { st.seamTarget = v; },
    get intro() { return st.intro; }, set intro(v) { st.intro = v; },
    get out() { return st.out; }, set out(v) { st.out = v; },
    get user() { return st.user; }, set user(v) { st.user = v; },
    destroy() {
      gsap.ticker.remove(tick);
      io.disconnect(); ro.disconnect();
      removeEventListener(COLOURS_EVENT, readColours);
      host.removeEventListener("pointermove", onMove);
      host.removeEventListener("pointerdown", onDown);
      host.removeEventListener("pointerup", onUp);
      host.removeEventListener("pointerleave", onLeave);
      // the canvas may be reused (React StrictMode mounts twice in dev), so free GPU objects but keep the context
      gl!.deleteTexture(shadeTex); gl!.deleteTexture(atlasTex); gl!.deleteFramebuffer(fbo); gl!.deleteBuffer(vbo);
      gl!.deleteProgram(shadeP.p); gl!.deleteProgram(drawP.p);
    },
  };
  return api;
}
