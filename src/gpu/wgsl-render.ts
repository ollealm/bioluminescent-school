/**
 * WGSL render sources: single-triangle sprites drawn in one non-instanced
 * draw(count * 3) call (a port of the reference's point-sprite GLSL — same
 * styles, velocity stretch, twinkle, in-hue flash mix) accumulated additively
 * into an HDR target, then a hue-preserving shoulder tonemap onto the canvas.
 *
 * The tonemap is the structural "never white" law (HANDOFF §4.5): additive
 * pile-ups compress toward brightness 1 while keeping their hue ratios, so
 * a dense flash saturates *as the palette color*, not as white.
 *
 * Render uniform slots (struct RU):
 *   vp     view-projection matrix
 *   a      viewport.xy (device px), dpr, time
 *   b      size (density-compensated), opacity (compensated), flashBright, twinkle
 *   c      stretch, motionGlow, style, tonemapKnee
 *   flash  flash color rgb, camera z
 *   crowd  nRef (expected 27-fine-cell count at the school's live mean density), crowdDim, flashSize,
 *          foreign (expected fish from other cells in 27 hashed buckets: 27 · count / buckets)
 *   swim   swimming on/off, unused yzw
 */
import { GPU_TUNING } from "../params";

export function makeSpriteShader(useF16: boolean): string {
  const F = useF16 ? "f16" : "f32";
  return /* wgsl */ `
${useF16 ? "enable f16;" : ""}
struct RU {
  vp: mat4x4f,
  a: vec4f,
  b: vec4f,
  c: vec4f,
  flash: vec4f,
  crowd: vec4f,
  swim: vec4f,
}

struct Hot {
  pe: vec4f,
  vf: vec4f,
  colorSize: vec4f,
  gsfc: vec2f,
  flagsCrowd: u32,
  origId: u32,
}

@group(0) @binding(0) var<uniform> R: RU;
@group(0) @binding(1) var<storage, read> hot: array<Hot>;

struct VOut {
  @builtin(position) clip: vec4f,
  @location(0) body: vec3<${F}>, // swim-frame uv, taper
  // Per-instance shading terms hoisted out of the fragment shader.
  @location(1) @interpolate(flat) baseCol: vec3<${F}>,
  @location(2) @interpolate(flat) brightAlpha: vec2<${F}>, // base brightness, alpha multiplier
}

@vertex
fn vsSprite(
  @builtin(vertex_index) vi: u32,
) -> VOut {
  // Single circumscribing triangle in one non-instanced draw(count * 3):
  // half the triangles, 25% fewer vertex invocations, zero index buffer,
  // and full 32-lane SIMD occupancy. Inscribed radius 1.0 covers even max-tapered
  // swimming bodies with flat edge at +x (nose) and apex at -x (tail).
  const TRI = array<vec2f, 3>(
    vec2f(1.0, -1.7320508),
    vec2f(1.0, 1.7320508),
    vec2f(-2.0, 0.0),
  );
  let ii = vi / 3u;
  let corner = TRI[vi - ii * 3u];
  let h = hot[ii];
  let pos = h.pe.xyz;
  let energy = h.pe.w;
  let vel = h.vf.xyz;
  let glow = h.gsfc.x;
  let seed = h.gsfc.y;

  let time = R.a.w;
  let uTwinkle = R.b.w;
  let uStretch = R.c.x;
  let style = u32(R.c.z);

  // Slow per-particle brightness oscillation ("breathing" of individuals).
  let tw = 1.0 - uTwinkle * 0.5
    * (0.5 + 0.5 * sin(time * (0.5 + seed * 1.9) + seed * 87.0));

  // Perspective matters at the edges: a fish swimming toward the
  // camera also moves away from screen center.
  let depth = R.flash.w - pos.z;
  let invDepth = 1.0 / max(depth, 0.1);
  let swimming = R.swim.x > 0.5 && style == 0u;
  let motion = select(vel.xy, vel.xy + pos.xy * (vel.z * invDepth), swimming);
  let sp2 = dot(motion, motion);
  let invSp = inverseSqrt(max(sp2, 1e-12));
  let sp = sp2 * invSp;
  let basePx = h.colorSize.w * R.b.x * (1.0 + energy * R.crowd.z)
    * (0.72 + 0.28 * tw) * R.a.z * (340.0 * invDepth);
  // Tiny cores shimmer as they cross pixels if narrowed any further.
  let taper = select(0.0, min(1.0, uStretch * 2.0) * smoothstep(0.15, 1.65, sp)
    * smoothstep(3.0, 7.0, basePx) * ${GPU_TUNING.swimTaper}, swimming);
  // Trade width for length to preserve the light budget. A resting
  // swimmer is still a round mote.
  let slender = 1.0 + 0.68 * taper;
  let stretch = (1.0 + uStretch * min(sp * 0.16, 1.7)) * slender;
  let dir = select(vec2f(1.0, 0.0), motion * invSp, sp > 0.001);

  let sizePx = select(0.0, basePx * stretch, depth >= 0.1);

  // Orient the triangle itself so long, thin swimmers cost no extra fill.
  let across = vec2f(-dir.y, dir.x);
  let offset = dir * corner.x + across * (corner.y / (stretch * slender));
  var clip = R.vp * vec4f(pos, 1.0);
  clip = vec4f(
    clip.xy + offset * (sizePx / R.a.xy) * clip.w,
    clip.zw,
  );

  // Crowd dim: nLocal was accumulated once per fish during simStep's fine-grid
  // pass and packed into the upper 16 bits of flagsCrowd. Skip pow() whenever
  // nLocal <= nRef (crowdFade is exactly 1.0).
  var crowdFade = 1.0;
  let crowdDim = R.crowd.y;
  if (crowdDim > 0.0) {
    let nLocal = unpack2x16float(h.flagsCrowd).y;
    if (nLocal > R.crowd.x && nLocal > 1.0) {
      crowdFade = pow(R.crowd.x / nLocal, 0.8 * crowdDim);
    }
  }

  let e = clamp(energy, 0.0, 1.0);
  let g = clamp(glow, 0.0, 1.0) * R.c.y;
  let baseCol = mix(h.colorSize.rgb, R.flash.rgb, min(1.0, e * 0.45 + g * 0.15));
  let brightBase = 1.0 + e * R.b.z + g * 0.8;
  var alphaScale = R.b.y * (0.35 + 0.65 * tw) * (1.0 + e * 0.5 + g * 0.3) * crowdFade;
  if (style == 3u) {
    let blink = 0.18 + 0.82
      * pow(0.5 + 0.5 * sin(time * (0.9 + seed * 1.4) + seed * 92.0), 5.0);
    alphaScale *= blink;
  }

  var out: VOut;
  out.clip = clip;
  out.body = vec3<${F}>(vec3f(corner * 0.5, taper));
  out.baseCol = vec3<${F}>(baseCol);
  out.brightAlpha = vec2<${F}>(vec2f(brightBase, alphaScale));
  return out;
}

@fragment
fn fsSprite(in: VOut) -> @location(0) vec4<${F}> {
  // Fuller at the leading shoulder, fading to a fine tail.
  let taper = in.body.z;
  let x = in.body.x - ${F}(0.08) * taper;
  let pr = vec2<${F}>(
    x * (${F}(1.0) + taper * clamp(${F}(2.0) * x, ${F}(-0.2), ${F}(0.4))),
    in.body.y * (${F}(1.0) + taper * (max(${F}(-2.0) * x, ${F}(0.0)) - ${F}(0.1))),
  );
  let d2 = dot(pr, pr) * ${F}(4.0);
  if (d2 > ${F}(1.0)) { discard; }

  let style = u32(R.c.z);
  let core = exp(-d2 * ${F}(12.0));
  var a: ${F};

  if (style == 0u || style == 3u) {
    // glow / firefly — soft gaussian blob (firefly blink baked into alphaScale)
    a = exp(-d2 * ${F}(4.5)) * ${F}(0.8) + core * ${F}(0.6);
  } else if (style == 1u) {
    // orb — defined body with a faint halo
    let d = sqrt(d2);
    a = smoothstep(${F}(0.55), ${F}(0.38), d) * ${F}(0.9) + exp(-d2 * ${F}(2.6)) * ${F}(0.3);
  } else {
    // spark — bright core with a flare along the swim axis
    let px2 = pr.x * pr.x;
    let py2 = pr.y * pr.y;
    let c1 = exp(-px2 * ${F}(256.0) - py2 * ${F}(4.84));
    let c2 = exp(-py2 * ${F}(256.0) - px2 * ${F}(4.84));
    a = core * ${F}(0.85) + max(c1, c2) * ${F}(0.7);
  }

  let col = in.baseCol * (in.brightAlpha.x + core * ${F}(0.55));
  a *= in.brightAlpha.y;
  return vec4<${F}>(col * a, a);
}
`;
}

export function makeTonemapShader(useF16: boolean): string {
  const F = useF16 ? "f16" : "f32";
  return /* wgsl */ `
${useF16 ? "enable f16;" : ""}
struct RU {
  vp: mat4x4f,
  a: vec4f,
  b: vec4f,
  c: vec4f,
  flash: vec4f,
  crowd: vec4f,
  swim: vec4f,
}

@group(0) @binding(0) var<uniform> R: RU;
@group(0) @binding(1) var hdr: texture_2d<f32>;

struct VOut {
  @builtin(position) clip: vec4f,
}

@vertex
fn vsFull(@builtin(vertex_index) vi: u32) -> VOut {
  // One oversized triangle covering the screen.
  var out: VOut;
  let x = f32(i32(vi & 1u) * 4 - 1);
  let y = f32(i32(vi >> 1u) * 4 - 1);
  out.clip = vec4f(x, y, 0.0, 1.0);
  return out;
}

@fragment
fn fsTonemap(in: VOut) -> @location(0) vec4f {
  let t = vec4<${F}>(textureLoad(hdr, vec2i(in.clip.xy), 0));
  let c = t.rgb;
  let knee = ${F}(R.c.w);
  let m = max(c.r, max(c.g, c.b));
  var scale = ${F}(1.0);
  if (m > knee) {
    // Soft shoulder, asymptotic to 1: identity below the knee, compressed
    // above — applied to the max channel so hue ratios are preserved.
    let span = ${F}(1.0) - knee;
    let mapped = knee + span * (${F}(1.0) - exp(-(m - knee) / span));
    scale = mapped / m;
  }
  let a = clamp(t.a, ${F}(0.0), ${F}(1.0));
  return vec4f(vec3f(c * scale), f32(a));
}
`;
}
