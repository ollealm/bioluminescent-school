import * as THREE from "three";
import { baseStops, flashFromBase, hexToRgb, mulberry32 } from "../color";
import {
  DEFAULT_PARAMS,
  GPU_TUNING,
  PALETTES,
  STYLE_IDS,
  TUNING,
  type Palette,
  type PaletteName,
  type StyleName,
  type SwarmParams,
} from "../params";
import {
  CATEGORY_KEYS,
  DEFAULT_PRESETS,
  PRESET_REGISTRY,
  type PresetCategory,
} from "../presets";
import { SNAPSHOT_VERSION, type Snapshot, type SwarmSystem } from "../system";
import { SchoolDirector, type Vec3 } from "../director";
import { startSwimming, turnOrigin } from "../swim";

// Behavioral modes (per particle)
const FLOCK = 0;
const WANDER = 1;
const RETURN = 2;

// Spatial grid: dense, directly indexed. D³ cells of edge `perception`,
// centered on the origin; positions outside clamp to border cells (distance
// checks still filter, so far-flung wanderers stay correct, just unbucketed).
const D = TUNING.gridDim;
const CELLS = D * D * D;
const D_MASK = D - 1;
const D_SHIFT = Math.round(Math.log2(D));
const D2_SHIFT = D_SHIFT * 2;
if ((D & D_MASK) !== 0 || 1 << D_SHIFT !== D) {
  throw new Error("TUNING.gridDim must be a power of two");
}
const MAX_NEIGHBORS = TUNING.maxNeighbors;
const MAX_FORCE = TUNING.maxForce;
const MAX_FORCE2 = MAX_FORCE * MAX_FORCE;
const INV_CONTAG_SPAN = 1 / (1 - TUNING.contagiousAbove);
const GLOW_KNEE2 = TUNING.glowKnee * TUNING.glowKnee;

// Stratified neighbor sampling (GPU_TUNING.sampleCandidates): candidates
// examined per fish from an L1-resident uniformly-shuffled 27-cell pool.
const SAMPLE_CAND = GPU_TUNING.sampleCandidates;
/** Partial Fisher-Yates cap for multi-fish coarse cells (> 2.5× SAMPLE_CAND). */
const POOL_SHUFFLE_K = 256;

/** PCG hash in signed int32 registers (no float64 boxing in V8 or JSC). */
function pcg32(v: number): number {
  const s = (Math.imul(v, 747796405) + 2891336453) | 0;
  const w = Math.imul((s >>> ((s >>> 28) + 4)) ^ s, 277803737);
  return (w >>> 22) ^ w;
}

// Contagion gain on this engine, calibrated separately from the GPU's
// GPU_TUNING.transmissionScale. With heat-weighted contagion, the kick and
// last-frame neighbor reads (the GPU's mechanics), a centroid burst on
// olle-work (12 runs each) grows 2.5× in its first ⅓ s at 1.0, 3.0× at
// 1.2, 3.4× at 1.4; the GPU grows 3.5×. So the mechanics agree near the
// GPU's own 1.35. The CPU still peaks earlier and dies sooner (~1.75 s vs
// 2.75 s) because its smaller school (RMS 3.9 vs 4.4 u) gives the burst
// twice the seed share and less fuel; that is the feel's geometry, not
// contagion. At 1.35 the flash also stays near the old CPU's (lit 0.67 vs
// 0.73 of the school at ⅓ s).
const CPU_TRANSMISSION_SCALE = 1.35;

// Fine collision grid (GPU_TUNING.fineGridDims cells of fineCellSize): close-range
// personal space, every overlap seen every frame. v3's flocking scan stopped
// at the first 16 neighbors in cell order; in a dense school those all sat
// in one corner cell, separation then pushes every fish the same way (no
// divergence, so it can't hold pressure) and herd/sheet/contract crushed
// the school to a 1 u pancake. Same fix, cells and extent as the GPU
// kernel: the counting sort touches only occupied cells, so the screen-wide
// extent costs memory, not time (a 64³ cube clamped wanderers into its edge
// cells and a school moved past ±14.4 u checked 677k pairs instead of 77k).
const [FX, FY, FZ] = GPU_TUNING.fineGridDims;
const FXY = FX * FY;
const FCELLS = FX * FY * FZ;
const F_INV = 1 / GPU_TUNING.fineCellSize;

// 13 strictly-forward neighbor offsets for symmetric (Newton's 3rd law)
// pairwise fine-grid collision: every adjacent cell pair {c1, c2} is visited once.
const FWD_OX = new Int8Array([1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1]);
const FWD_OY = new Int8Array([0, 1, 1, 1, -1, -1, -1, 0, 0, 0, 1, 1, 1]);
const FWD_OZ = new Int8Array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1]);
const FWD_DC = new Int32Array(13);
for (let m = 0; m < 13; m++) {
  FWD_DC[m] = FWD_OX[m] + FWD_OY[m] * FX + FWD_OZ[m] * FXY;
}

// Crowd-dim density grid: counts only, cells of half a perception radius.
// The flocking scan stops at 16 neighbors, so it can't tell a crowded core
// from a merely full one; this grid can, for a few lookups per fish. It
// spans the fine grid's screen-wide extent at the panel's lowest perception
// (1.2; a wider perception only widens it), and a fish outside is neither
// counted nor dimmed: a 48³ cube clamped fish into its edge cells, and a
// wander group crossing x ≈ ±14.4 at perception 1.2 dimmed to 0.3×.
const CROWD_CELL_MIN = 1.2 * 0.5;
const CX = Math.round((FX * GPU_TUNING.fineCellSize) / CROWD_CELL_MIN); // 108
const CY = Math.round((FY * GPU_TUNING.fineCellSize) / CROWD_CELL_MIN); // 72
const CZ = Math.round((FZ * GPU_TUNING.fineCellSize) / CROWD_CELL_MIN); // 48
const CXY = CX * CY;

function smoothstep(e0: number, e1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0)));
  return t * t * (3 - 2 * t);
}

// Scratch for shapeAniso (no per-fish allocation in the hot loop).
const ANISO = new Float64Array(3);

/**
 * Body-shape anisotropy: soften the pull along the school's heading and
 * stiffen it across, so the body relaxes into a traveling shoal instead of
 * a ball. Same as the GPU kernel's shapeAniso; result lands in ANISO.
 */
function shapeAniso(
  x: number, y: number, z: number,
  hx: number, hy: number, hz: number,
  shape: number,
): void {
  const d = x * hx + y * hy + z * hz;
  const px = d * hx;
  const py = d * hy;
  const pz = d * hz;
  const a = 1 - 0.6 * shape;
  const b = 1 + 0.8 * shape;
  ANISO[0] = px * a + (x - px) * b;
  ANISO[1] = py * a + (y - py) * b;
  ANISO[2] = pz * a + (z - pz) * b;
}

/**
 * Set a THREE.Color to a "#rrggbb" as raw sRGB values, as the GPU backend
 * and the vertex colors (hexToRgb) take it. A plain set() converts sRGB to
 * linear under ColorManagement, which made the CPU's flash hue darker and
 * more saturated than the GPU's; declaring the input linear skips that.
 */
function setRaw(color: THREE.Color, hex: string): THREE.Color {
  return color.setStyle(hex, THREE.LinearSRGBColorSpace);
}

function detectMobile(): boolean {
  if (typeof window === "undefined") return false;
  return (
    window.matchMedia?.("(pointer: coarse)").matches ||
    window.innerWidth < 768
  );
}

export interface ParticleSystemOptions {
  /** Feel parameters needed to place the very first school. */
  initial?: Partial<SwarmParams>;
  /** Camera used to project the pointer onto the swarm plane. */
  camera?: THREE.PerspectiveCamera;
  /** Particle count. Defaults to 2600 desktop / 1400 mobile. */
  count?: number;
  /**
   * Slots to allocate up front (at least the count), so resize() up to
   * this many thins and revives the living school instead of respawning it.
   */
  capacity?: number;
  /** Starting presets per category, e.g. { motion: "shoal", look: "reef" }. */
  presets?: Partial<Record<PresetCategory, string>>;
}

/**
 * A living school of bioluminescent motes.
 *
 * Four interacting layers produce the "alive" feel:
 *  1. Boids flocking (separation / alignment / cohesion) over a spatial hash
 *     grid, plus a curl-like flow field for water.
 *  2. A swarm director — a mood machine (cruise → turn-as-one → mill →
 *     hover, with spontaneous startles) that gives the school long-term
 *     temporal drama: it travels, changes its mind, rests, panics at
 *     nothing. Turns are seeded through a vanguard cluster so direction
 *     changes propagate as visible waves.
 *  3. Individuals: burst-and-glide swimming gaits, per-fish speed and
 *     sociability, wanderer groups that leave and come home.
 *  4. Light bound to motion: an excitable flash medium (chain-reaction
 *     bubbles with shared epicenters) *plus* shear-triggered luminescence —
 *     agitated particles glow, so every maneuver paints itself in light,
 *     the way real dinoflagellates fire when the water shears.
 *
 * This is the v3 engine carrying the GPU fork's levers (bite, flight,
 * rally, evade, herd + contract, shiver, sheet, shape, roamDepth, the turn
 * wave, the strike, crowd dim, accent/base overrides), ported from
 * src/gpu/wgsl-sim.ts and GpuSwarm.ts so the fallback feels like the GPU
 * school with fewer fish. Every lever defaults to 0. Also ported: the fine
 * collision grid, because the levers pack the school dense enough that
 * v3's 16-neighbor cap starves separation here too, and the GPU's
 * stratified neighbor sampling, because v3's fixed cell-order scan is a
 * position-quantized bias that bands the school along the grid planes. Not
 * ported: the other compensations for 20× density (transmission /
 * fear-spread / refractory scales, predator crowd relief).
 */
export class ParticleSystem extends SchoolDirector implements SwarmSystem {
  presetNames: Record<PresetCategory, string> = { ...DEFAULT_PRESETS };
  paletteName: PaletteName;
  styleName: StyleName;

  private scene: THREE.Scene;
  private camera?: THREE.PerspectiveCamera;
  /** Allocated slots; fish in [count, capacity) are dormant. */
  private capacity = 0;
  private minCapacity: number;
  /** Multiplies the Opacity slider; see setOpacityScale(). */
  private opacityScale = 1;

  private geometry!: THREE.BufferGeometry;
  private material: THREE.ShaderMaterial;
  private points!: THREE.Points;

  // Simulation state — pos/vel/energy/glow alias the GPU attribute arrays.
  private pos!: Float32Array;
  private vel!: Float32Array;
  private energy!: Float32Array;
  private glow!: Float32Array;
  /** Crowd-dim alpha per fish (1 = untouched); a render attribute. */
  private fade!: Float32Array;
  private refract!: Float32Array;
  private fired!: Uint8Array;
  private mode!: Uint8Array;
  private modeTimer!: Float32Array;
  private wanderDir!: Float32Array;
  private seeds!: Float32Array;
  /** Predator fear per particle (0..1) — drives fleeing and panic spread. */
  private fear!: Float32Array;
  /** Epicenter of the cascade that lit each particle; pulses are radial. */
  private pulse!: Float32Array;
  /** +1 = outburst (bubble bursting), -1 = inburst (bubble collapsing). */
  private pulseSign!: Float32Array;
  // Last frame's state. Neighbors read these, never the live arrays:
  // updating in place let a cascade or a panic hop several fish per frame
  // along increasing indices, and made motion depend on array order (two
  // fish swapping indices reversed their drift). The GPU reads last frame's
  // buffer the same way.
  private velPrev!: Float32Array;
  private energyPrev!: Float32Array;
  private fearPrev!: Float32Array;
  private pulsePrev!: Float32Array;
  private pulseSignPrev!: Float32Array;
  // Individuality
  private speedFactor!: Float32Array;
  private social!: Float32Array;
  private gaitClock!: Float32Array;

  // Spatial grid (counting sort over occupied cells, rebuilt every frame)
  private gridCount = new Int32Array(CELLS);
  private gridStart = new Int32Array(CELLS);
  private gridEntries!: Int32Array;
  private coarseX!: Float32Array;
  private coarseY!: Float32Array;
  private coarseZ!: Float32Array;
  private cellOf!: Int32Array;
  // L1-resident scratch pool for the current coarse cell's 27-cell neighborhood
  private poolJ!: Int32Array;
  private poolX!: Float32Array;
  private poolY!: Float32Array;
  private poolZ!: Float32Array;
  private poolN = 0;
  private poolLim = 0;
  private poolRng = 1;
  /** Cells holding fish last frame (cleared at the next sort). */
  private gridTouched!: Int32Array;
  private gridTouchedN = 0;
  /** Stepped-frame counter: seeds the per-frame neighbor sampling hash. */
  private frameNo = 0;
  // Fine collision grid (same counting sort + symmetric pairwise push arrays)
  private fineCount = new Int32Array(FCELLS);
  private fineStart = new Int32Array(FCELLS);
  private fineEntries!: Int32Array;
  private fineX!: Float32Array;
  private fineY!: Float32Array;
  private fineZ!: Float32Array;
  private fineCellOf!: Int32Array;
  private fineTouched!: Int32Array;
  private fineTouchedN = 0;
  private hpXArr!: Float32Array;
  private hpYArr!: Float32Array;
  private hpZArr!: Float32Array;
  // Static per-fish jitter trig (seed never changes; turns 3 Math.sin/fish into FMA)
  private jSin1!: Float32Array;
  private jCos1!: Float32Array;
  private jSin2!: Float32Array;
  private jCos2!: Float32Array;
  private jSin3!: Float32Array;
  private jCos3!: Float32Array;

  // Crowd dim (counts only; cleared through the touched list like the grids)
  private crowdCount = new Int32Array(CXY * CZ);
  private crowdTouched!: Int32Array;
  private crowdTouchedN = 0;
  /** Smoothed mean local count over the school; -1 = not measured yet. */
  private nRef = -1;
  private crowdOn = false;

  // Colors
  private _accent: string | null = null;
  private _base: string | null = null;
  private lastAccentShare = NaN;
  private colorSeed = 0;

  private time = 0;
  private pointer = new THREE.Vector3();
  private prevPointerW = new THREE.Vector3();
  private pointerVel = new THREE.Vector3();
  private hadPointerFrame = false;
  private pointerActive = false;
  private mouseSpeed = 0;
  private lastPointerTime = 0;
  private prevNDC = new THREE.Vector2();
  private hasPrevNDC = false;
  private aspect = 1;

  private centroidX = 0;
  private centroidY = 0;
  private centroidZ = 0;
  private wanderClock = 5;

  // Evade: smoothed displacement of the school's center away from a parked
  // predator (stays zero at evade 0).
  private evadeX = 0;
  private evadeY = 0;
  private evadeZ = 0;

  // Strike (flick) detection.
  onStrike: (() => void) | null = null;
  private strikeCooldown = 0;
  private lastSlowTime = 0;

  constructor(scene: THREE.Scene, options: ParticleSystemOptions = {}) {
    const aspect = typeof window !== "undefined" ? window.innerWidth / Math.max(1, window.innerHeight) : 1;
    super(aspect, options.initial);
    this.scene = scene;
    this.camera = options.camera;
    this.aspect = aspect;
    this.paletteName = "emerald";
    this.styleName = "glow";

    this.material = this.createMaterial();
    this.setStyle(this.styleName);
    this.minCapacity = options.capacity ?? 0;
    this.rebuild(options.count ?? (detectMobile() ? 1400 : 2600));

    if (options.presets) {
      for (const [cat, name] of Object.entries(options.presets)) {
        if (name) this.applyPreset(cat as PresetCategory, name);
      }
    }
  }

  getMood(): string {
    return this.moodName;
  }

  // ------------------------------------------------------------------
  // Presets / palettes / styles
  // ------------------------------------------------------------------

  /**
   * Apply one preset. Only the params belonging to that category are reset
   * to defaults and overwritten, so motion / reaction / look combine freely.
   */
  applyPreset(category: PresetCategory, name: string): void {
    const preset = PRESET_REGISTRY[category]?.[name];
    if (!preset) return;
    this.presetNames[category] = name;

    const params = this.params as unknown as Record<string, number>;
    const defaults = DEFAULT_PARAMS as unknown as Record<string, number>;
    for (const key of CATEGORY_KEYS[category]) {
      params[key] = (preset.params as Record<string, number>)[key] ?? defaults[key];
    }
  }

  setPalette(name: PaletteName): void {
    if (!PALETTES[name]) return;
    this.paletteName = name;
    this.syncFlashColor();
    this.applyPaletteColors();
  }

  /** The accent override, or null while the palette's own accent shows. */
  get accentColor(): string | null {
    return this._accent;
  }

  /** Override the palette's accent ("#rrggbb"); null restores it. */
  setAccent(hex: string | null): void {
    if (hex !== null && !/^#[0-9a-f]{6}$/i.test(hex)) return;
    const next = hex === null ? null : hex.toLowerCase();
    if (next === this._accent) return;
    this._accent = next;
    this.applyPaletteColors();
  }

  /** The base override, or null while the palette's own gradient shows. */
  get baseColor(): string | null {
    return this._base;
  }

  /** Derive the gradient (and flash hue) from one color; null restores the palette's. */
  setBase(hex: string | null): void {
    if (hex !== null && !/^#[0-9a-f]{6}$/i.test(hex)) return;
    const next = hex === null ? null : hex.toLowerCase();
    if (next === this._base) return;
    this._base = next;
    this.syncFlashColor();
    this.applyPaletteColors();
  }

  /** Flash hue ("#rrggbb"): the palette's, or derived from the base override. */
  get flashColor(): string {
    return this._base ? flashFromBase(this._base) : PALETTES[this.paletteName].flash;
  }

  private syncFlashColor(): void {
    setRaw(this.material.uniforms.uFlashColor.value as THREE.Color, this.flashColor);
  }

  setStyle(name: StyleName): void {
    if (!(name in STYLE_IDS)) return;
    this.styleName = name;
    this.material.uniforms.uStyle.value = STYLE_IDS[name];
  }

  getSnapshot(): Snapshot {
    return {
      version: SNAPSHOT_VERSION,
      presets: { ...this.presetNames },
      palette: this.paletteName,
      style: this.styleName,
      count: this.count,
      params: { ...this.params },
      // Only when set: a snapshot without one follows the palette.
      ...(this._accent ? { accent: this._accent } : {}),
      ...(this._base ? { base: this._base } : {}),
    };
  }

  /**
   * Snapshots are applied key-by-key with validation, so older/newer
   * snapshots degrade gracefully: unknown presets/palettes are skipped and
   * unknown params are simply extra keys. `version` is informational.
   */
  applySnapshot(s: Partial<Snapshot>): void {
    if (s.presets) {
      for (const [cat, name] of Object.entries(s.presets)) {
        if (name) this.applyPreset(cat as PresetCategory, name);
      }
    }
    if (s.params) {
      const params = this.params as unknown as Record<string, number>;
      for (const [k, v] of Object.entries(s.params)) {
        if (k in DEFAULT_PARAMS && typeof v === "number") params[k] = v;
      }
    }
    if (s.accent !== undefined) this.setAccent(s.accent);
    if (s.base !== undefined) this.setBase(s.base);
    if (s.palette) this.setPalette(s.palette);
    if (s.style) this.setStyle(s.style);
    if (s.count && s.count !== this.count) this.rebuild(s.count);
  }

  // ------------------------------------------------------------------
  // Construction
  // ------------------------------------------------------------------

  private createMaterial(): THREE.ShaderMaterial {
    const vertexShader = /* glsl */ `
      attribute float aSize;
      attribute float aEnergy;
      attribute float aSeed;
      attribute float aGlow;
      attribute float aFade;
      attribute vec3 aVel;

      uniform float uTime;
      uniform float uSize;
      uniform float uDpr;
      uniform float uTwinkle;
      uniform float uStretch;
      uniform float uFlashSize;
      uniform float uSwim;
      uniform float uOpacity;
      uniform float uFlashBright;
      uniform float uMotionGlow;
      uniform vec3 uFlashColor;
      uniform int uStyle;

      varying vec3 vBaseCol;
      varying vec2 vBrightAlpha;
      varying vec2 vDir;
      varying float vStretch;
      varying float vTaper;

      void main() {
        // Slow per-particle brightness oscillation ("breathing" of individuals)
        float tw = 1.0 - uTwinkle * 0.5 * (0.5 + 0.5 * sin(uTime * (0.5 + aSeed * 1.9) + aSeed * 87.0));

        vec4 mv = modelViewMatrix * vec4(position, 1.0);

        // Velocity in view space → screen-space swim direction + stretch.
        // Fast particles render as streaks along their motion; still ones
        // stay round motes.
        vec3 vv = (modelViewMatrix * vec4(aVel, 0.0)).xyz;
        bool swimming = uSwim > 0.5 && uStyle == 0;
        vec2 motion = vv.xy;
        if (swimming) motion += mv.xy * (vv.z / max(-mv.z, 0.1));
        float sp2 = dot(motion, motion);
        float invSp = inversesqrt(max(sp2, 1e-12));
        float sp = sp2 * invSp;
        float size = aSize * uSize * (1.0 + aEnergy * uFlashSize) * (0.72 + 0.28 * tw);
        float basePx = size * uDpr * (340.0 / -mv.z);
        vTaper = swimming ? min(1.0, uStretch * 2.0) * smoothstep(0.15, 1.65, sp)
          * smoothstep(3.0, 7.0, basePx) * ${GPU_TUNING.swimTaper} : 0.0;
        float slender = 1.0 + 0.68 * vTaper;
        float st = (1.0 + uStretch * min(sp * 0.16, 1.7)) * slender;
        vDir = sp > 0.001 ? motion * invSp : vec2(1.0, 0.0);
        vStretch = st * slender;

        // Per-particle shading hoisted out of the fragment shader.
        float e = clamp(aEnergy, 0.0, 1.0);
        float g = clamp(aGlow, 0.0, 1.0) * uMotionGlow;
        vBaseCol = mix(color, uFlashColor, min(1.0, e * 0.45 + g * 0.15));
        float bright = 1.0 + e * uFlashBright + g * 0.8;
        float alpha = uOpacity * (0.35 + 0.65 * tw) * (1.0 + e * 0.5 + g * 0.3) * aFade;
        if (uStyle == 3) {
          float blink = 0.18 + 0.82 * pow(0.5 + 0.5 * sin(uTime * (0.9 + aSeed * 1.4) + aSeed * 92.0), 5.0);
          alpha *= blink;
        }
        vBrightAlpha = vec2(bright, alpha);

        gl_PointSize = basePx * st;
        gl_Position = projectionMatrix * mv;
      }
    `;

    const fragmentShader = /* glsl */ `
      uniform int uStyle;

      varying vec3 vBaseCol;
      varying vec2 vBrightAlpha;
      varying vec2 vDir;
      varying float vStretch;
      varying float vTaper;

      void main() {
        vec2 uvc = gl_PointCoord - 0.5;
        // Point coordinates run down from the top, view velocity runs up.
        if (vTaper > 0.0) uvc.y = -uvc.y;
        // Rotate into the swim frame and compress the across-axis: the
        // sprite becomes a streak along the direction of motion.
        vec2 pr = vec2(
          dot(uvc, vDir),
          (uvc.x * vDir.y - uvc.y * vDir.x) * vStretch
        );
        float x = pr.x - 0.08 * vTaper;
        pr = vec2(x * (1.0 + vTaper * clamp(2.0 * x, -0.2, 0.4)),
          pr.y * (1.0 + vTaper * (max(-2.0 * x, 0.0) - 0.1)));
        float d2 = dot(pr, pr) * 4.0;
        if (d2 > 1.0) discard;

        float core = exp(-d2 * 12.0);
        float a;

        if (uStyle == 0 || uStyle == 3) {
          // glow / firefly — soft gaussian blob (firefly blink baked into vBrightAlpha.y)
          a = exp(-d2 * 4.5) * 0.8 + core * 0.6;
        } else if (uStyle == 1) {
          // orb — defined body with a faint halo
          float d = sqrt(d2);
          a = smoothstep(0.55, 0.38, d) * 0.9 + exp(-d2 * 2.6) * 0.3;
        } else {
          // spark — bright core with a flare along the swim axis
          float px2 = pr.x * pr.x;
          float py2 = pr.y * pr.y;
          float c1 = exp(-px2 * 256.0 - py2 * 4.84);
          float c2 = exp(-py2 * 256.0 - px2 * 4.84);
          a = core * 0.85 + max(c1, c2) * 0.7;
        }

        vec3 col = vBaseCol * (vBrightAlpha.x + core * 0.55);
        a *= vBrightAlpha.y;
        gl_FragColor = vec4(col * a, a);
      }
    `;

    const dpr =
      typeof window !== "undefined"
        ? Math.min(window.devicePixelRatio || 1, 2)
        : 1;

    return new THREE.ShaderMaterial({
      uniforms: {
        uTime: { value: 0 },
        uSize: { value: this.params.particleSize },
        uDpr: { value: dpr },
        uTwinkle: { value: this.params.twinkle },
        uStretch: { value: this.params.stretch },
        uSwim: { value: this.params.swim },
        uFlashSize: { value: this.params.flashSize },
        uMotionGlow: { value: this.params.motionGlow },
        uStyle: { value: 0 },
        uOpacity: { value: this.params.opacity },
        uFlashBright: { value: this.params.flashBrightness },
        uFlashColor: { value: setRaw(new THREE.Color(), this.flashColor) },
      },
      vertexShader,
      fragmentShader,
      transparent: true,
      blending: THREE.AdditiveBlending,
      depthTest: false,
      depthWrite: false,
      vertexColors: true,
    });
  }

  /**
   * Respawn the school at a new count (the harness relies on this for a
   * clean field). Params are untouched. Buffers are sized to the capacity,
   * so later resizes within it keep the school.
   */
  rebuild(count: number): void {
    count = Math.max(64, Math.floor(count));
    const cap = Math.max(count, this.minCapacity);
    if (this.points) {
      this.scene.remove(this.points);
      this.geometry.dispose();
    }

    this.count = count;
    this.capacity = cap;
    const positions = new Float32Array(cap * 3);
    const colors = new Float32Array(cap * 3);
    const sizes = new Float32Array(cap);
    const energies = new Float32Array(cap);
    const glows = new Float32Array(cap);
    const seeds = new Float32Array(cap);
    const fades = new Float32Array(cap).fill(1);

    this.vel = new Float32Array(cap * 3);
    this.refract = new Float32Array(cap);
    this.fired = new Uint8Array(cap);
    this.mode = new Uint8Array(cap);
    this.modeTimer = new Float32Array(cap);
    this.wanderDir = new Float32Array(cap * 3);
    this.fear = new Float32Array(cap);
    this.pulse = new Float32Array(cap * 3);
    this.pulseSign = new Float32Array(cap);
    this.velPrev = new Float32Array(cap * 3);
    this.energyPrev = new Float32Array(cap);
    this.fearPrev = new Float32Array(cap);
    this.pulsePrev = new Float32Array(cap * 3);
    this.pulseSignPrev = new Float32Array(cap);
    this.speedFactor = new Float32Array(cap);
    this.social = new Float32Array(cap);
    this.gaitClock = new Float32Array(cap);
    this.gridEntries = new Int32Array(cap);
    this.coarseX = new Float32Array(cap);
    this.coarseY = new Float32Array(cap);
    this.coarseZ = new Float32Array(cap);
    this.cellOf = new Int32Array(cap);
    const poolCap = cap + SAMPLE_CAND + 16;
    this.poolJ = new Int32Array(poolCap);
    this.poolX = new Float32Array(poolCap);
    this.poolY = new Float32Array(poolCap);
    this.poolZ = new Float32Array(poolCap);
    this.fineEntries = new Int32Array(cap);
    this.fineX = new Float32Array(cap);
    this.fineY = new Float32Array(cap);
    this.fineZ = new Float32Array(cap);
    this.fineCellOf = new Int32Array(cap);
    this.hpXArr = new Float32Array(cap);
    this.hpYArr = new Float32Array(cap);
    this.hpZArr = new Float32Array(cap);
    this.jSin1 = new Float32Array(cap);
    this.jCos1 = new Float32Array(cap);
    this.jSin2 = new Float32Array(cap);
    this.jCos2 = new Float32Array(cap);
    this.jSin3 = new Float32Array(cap);
    this.jCos3 = new Float32Array(cap);
    // New touched lists for the new capacity: the counts they'd clear go now.
    this.gridCount.fill(0);
    this.fineCount.fill(0);
    this.crowdCount.fill(0);
    this.gridTouched = new Int32Array(cap);
    this.fineTouched = new Int32Array(cap);
    this.crowdTouched = new Int32Array(cap);
    this.gridTouchedN = this.fineTouchedN = this.crowdTouchedN = 0;
    this.seeds = seeds;
    this.fade = fades;
    this.crowdOn = false;
    this.nRef = -1;
    this.turnActive = 0;
    this.rmsRadius = this.nominalRmsRadius();
    this.meanFear = 0;

    const R = this.params.containRadius;
    // Dormant slots spawn too: their statics (size, seed, personality,
    // color) are what resize() wakes them with.
    for (let i = 0; i < cap; i++) {
      // Spawn in a soft sphere; a few in an outer shell for loose whiskers.
      // A 1% fringe of strays, not v3's 15% halo out to 1.4R: the halo
      // read as "a sphere inside a sparser sphere" on every reload and the
      // first seconds were always the same collapse (owner's note).
      const shell = Math.random() < 0.01;
      const r = shell
        ? R * (0.85 + Math.random() * 0.2)
        : R * 0.8 * Math.cbrt(Math.random());
      const theta = Math.random() * Math.PI * 2;
      const cosPhi = Math.random() * 2 - 1;
      const sinPhi = Math.sqrt(1 - cosPhi * cosPhi);

      positions[i * 3] = r * sinPhi * Math.cos(theta);
      positions[i * 3 + 1] = r * sinPhi * Math.sin(theta);
      positions[i * 3 + 2] = r * cosPhi;

      this.vel[i * 3] = (Math.random() - 0.5) * 0.6;
      this.vel[i * 3 + 1] = (Math.random() - 0.5) * 0.6;
      this.vel[i * 3 + 2] = (Math.random() - 0.5) * 0.6;

      // Mostly small motes, a few large ones.
      sizes[i] = 0.5 + Math.pow(Math.random(), 1.6) * 0.9;
      const sd = Math.random();
      seeds[i] = sd;
      this.jSin1[i] = Math.sin(sd * 61.0);
      this.jCos1[i] = Math.cos(sd * 61.0);
      this.jSin2[i] = Math.sin(sd * 47.0);
      this.jCos2[i] = Math.cos(sd * 47.0);
      this.jSin3[i] = Math.sin(sd * 29.0);
      this.jCos3[i] = Math.cos(sd * 29.0);

      // Individuality: pace, sociability, staggered swim rhythm.
      this.speedFactor[i] = 0.82 + Math.random() * 0.36;
      this.social[i] = 0.7 + Math.random() * 0.6;
      this.gaitClock[i] = Math.random() * 1.5;
    }

    if (this.params.swim) {
      startSwimming(positions, this.vel, 3, 0, this.params, this.headX, this.headY);
    }
    this.geometry = new THREE.BufferGeometry();
    this.geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    this.geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    this.geometry.setAttribute("aSize", new THREE.BufferAttribute(sizes, 1));
    this.geometry.setAttribute("aEnergy", new THREE.BufferAttribute(energies, 1));
    this.geometry.setAttribute("aGlow", new THREE.BufferAttribute(glows, 1));
    this.geometry.setAttribute("aSeed", new THREE.BufferAttribute(seeds, 1));
    this.geometry.setAttribute("aFade", new THREE.BufferAttribute(fades, 1));
    // The physics velocity array doubles as the GPU attribute for stretch.
    this.geometry.setAttribute("aVel", new THREE.BufferAttribute(this.vel, 3));

    this.pos = positions;
    this.energy = energies;
    this.glow = glows;

    this.colorSeed = (Math.random() * 2 ** 32) >>> 0;
    this.applyPaletteColors();

    this.geometry.setDrawRange(0, count);
    this.points = new THREE.Points(this.geometry, this.material);
    this.points.frustumCulled = false;
    this.scene.add(this.points);
  }

  /**
   * Change the count without resetting the school, as GpuSwarm.resize does:
   * shrinking puts the tail to sleep (the sim, the grids and the draw range
   * all stop at count), growing wakes dormant slots near the centroid. Only
   * a count past the allocated capacity respawns.
   */
  resize(count: number): void {
    count = Math.max(64, Math.floor(count));
    if (count > this.capacity) {
      this.rebuild(count);
      return;
    }
    const grow = count > this.count;
    if (grow) this.reviveRange(this.count, count);
    this.count = count;
    this.geometry.setDrawRange(0, count);
    // Upload the woken fish now: a paused school (timeScale 0) returns from
    // update() before it queues them, and they'd draw where they slept.
    if (grow) {
      const attrs = this.geometry.attributes;
      for (const name of ["position", "aVel", "aEnergy", "aGlow", "aFade"]) {
        this.markLive(attrs[name] as THREE.BufferAttribute);
      }
    }
  }

  /**
   * Wake dormant slots [from, to) in a soft ball around the school's
   * center, at rest and unlit; their statics were spawned with the
   * capacity. The previous-frame copies get the same state, so no
   * neighbor reads a woken fish where it slept.
   */
  private reviveRange(from: number, to: number): void {
    const R = this.params.containRadius;
    for (let i = from; i < to; i++) {
      const r = R * 0.7 * Math.cbrt(Math.random());
      const theta = Math.random() * Math.PI * 2;
      const cosPhi = Math.random() * 2 - 1;
      const sinPhi = Math.sqrt(1 - cosPhi * cosPhi);
      const i3 = i * 3;
      this.pos[i3] = this.centroidX + r * sinPhi * Math.cos(theta);
      this.pos[i3 + 1] = this.centroidY + r * sinPhi * Math.sin(theta);
      this.pos[i3 + 2] = this.centroidZ + r * cosPhi;
      this.vel[i3] = (Math.random() - 0.5) * 0.6;
      this.vel[i3 + 1] = (Math.random() - 0.5) * 0.6;
      this.vel[i3 + 2] = (Math.random() - 0.5) * 0.6;
      this.wanderDir[i3] = this.wanderDir[i3 + 1] = this.wanderDir[i3 + 2] = 0;
      this.pulse[i3] = this.pulse[i3 + 1] = this.pulse[i3 + 2] = 0;
      this.pulseSign[i] = 0;
      this.energy[i] = 0;
      this.glow[i] = 0;
      this.fear[i] = 0;
      this.refract[i] = 0;
      this.fired[i] = 0;
      this.mode[i] = FLOCK;
      this.modeTimer[i] = 0;
      this.fade[i] = 1;
      this.gaitClock[i] = Math.random() * 1.5;
    }
    const a3 = from * 3;
    const b3 = to * 3;
    this.velPrev.set(this.vel.subarray(a3, b3), a3);
    this.pulsePrev.set(this.pulse.subarray(a3, b3), a3);
    this.energyPrev.fill(0, from, to);
    this.fearPrev.fill(0, from, to);
    this.pulseSignPrev.fill(0, from, to);
  }

  /**
   * Brightness for a school the count governor has thinned: multiplies the
   * Opacity slider (1 = literal), so fewer fish keep the perceived mass.
   */
  setOpacityScale(k: number): void {
    this.opacityScale = k;
  }

  /**
   * Same draws as the GPU backend: every fish takes five draws from the
   * spawn's seed whichever branch it lands in, so dragging the accent share
   * flips only the fish crossing it and a new accent recolors only accent
   * fish. accentShare replaces the palette's own accentChance.
   */
  private applyPaletteColors(): void {
    if (!this.geometry) return;
    const palette: Palette = PALETTES[this.paletteName];
    const stops = this._base ? baseStops(this._base) : palette.stops.map(hexToRgb);
    const accent = hexToRgb(this._accent ?? palette.accent);
    const share = this.params.accentShare ?? palette.accentChance;
    this.lastAccentShare = this.params.accentShare;
    const rand = mulberry32(this.colorSeed);
    const colors = this.geometry.attributes.color.array as Float32Array;

    // The whole capacity, so a woken fish already has its color.
    for (let i = 0; i < this.capacity; i++) {
      const pick = rand();
      // Sample the gradient, biased toward the brighter end.
      const t = Math.pow(rand(), 0.8) * (stops.length - 1);
      let r: number, g: number, b: number;
      if (pick < share) {
        [r, g, b] = accent;
      } else {
        const idx = Math.min(stops.length - 2, Math.floor(t));
        const f = t - idx;
        r = stops[idx][0] + (stops[idx + 1][0] - stops[idx][0]) * f;
        g = stops[idx][1] + (stops[idx + 1][1] - stops[idx][1]) * f;
        b = stops[idx][2] + (stops[idx + 1][2] - stops[idx][2]) * f;
      }
      colors[i * 3] = Math.min(1, r * (0.9 + rand() * 0.2));
      colors[i * 3 + 1] = Math.min(1, g * (0.9 + rand() * 0.2));
      colors[i * 3 + 2] = Math.min(1, b * (0.9 + rand() * 0.2));
    }
    this.geometry.attributes.color.needsUpdate = true;
  }

  // ------------------------------------------------------------------
  // Pointer
  // ------------------------------------------------------------------

  /** NDC coordinates in [-1, 1]. Same signature as the old system. */
  updateMousePosition(ndc: { x: number; y: number }): void {
    const now =
      typeof performance !== "undefined" ? performance.now() : Date.now();

    if (this.hasPrevNDC) {
      const dt = Math.max(0.008, (now - this.lastPointerTime) / 1000);
      const dx = ndc.x - this.prevNDC.x;
      const dy = ndc.y - this.prevNDC.y;
      const speed = Math.min(8, Math.sqrt(dx * dx + dy * dy) / dt);
      this.mouseSpeed += (speed - this.mouseSpeed) * 0.35;
    }
    this.prevNDC.set(ndc.x, ndc.y);
    this.lastPointerTime = now;
    this.hasPrevNDC = true;
    this.pointerActive = true;

    if (this.camera) {
      // Aim at the school's mid-depth, not a fixed z=0 plane, so the
      // predator column tracks wherever the school swims (as on the GPU).
      // Clamped so a degenerate centroid can't fling the pointer.
      const R = this.params.containRadius;
      const planeZ = Math.max(-R, Math.min(R, this.centroidZ));
      // unproject reads matrixWorld, which only a render refreshes: before
      // the first frame (a harness run at load) it is identity and the
      // pointer collapsed ~60x toward the center.
      this.camera.updateMatrixWorld();
      const v = new THREE.Vector3(ndc.x, ndc.y, 0.5).unproject(this.camera);
      const dir = v.sub(this.camera.position).normalize();
      if (Math.abs(dir.z) > 1e-4) {
        const t = (planeZ - this.camera.position.z) / dir.z;
        this.pointer.copy(this.camera.position).addScaledVector(dir, t);
        return;
      }
    }
    // Fallback without a camera: approximate screen→world mapping.
    this.pointer.set(ndc.x * 13 * this.aspect, ndc.y * 13, 0);
  }

  clearPointer(): void {
    this.pointerActive = false;
    this.hadPointerFrame = false;
    this.pointerVel.set(0, 0, 0);
    this.hasPrevNDC = false;
    this.mouseSpeed = 0;
  }

  updateRendererSize(halfX: number, halfY: number): void {
    this.aspect = halfX / Math.max(1, halfY);
  }

  // ------------------------------------------------------------------
  // Actions
  // ------------------------------------------------------------------

  /** Detonate a chain reaction at the pointer (or swarm center). */
  burst(at?: Vec3): void {
    const cx = at ? at.x : this.pointerActive ? this.pointer.x : 0;
    const cy = at ? at.y : this.pointerActive ? this.pointer.y : 0;
    const cz = at ? at.z : this.pointerActive ? this.pointer.z : 0;
    // Small seed — the chain reaction itself should do the spreading.
    const radius = Math.max(2, this.params.mouseRadius * TUNING.burstSeedRatio);

    for (let i = 0; i < this.count; i++) {
      const dx = this.pos[i * 3] - cx;
      const dy = this.pos[i * 3 + 1] - cy;
      const dz = this.pos[i * 3 + 2] - cz;
      const d = Math.sqrt(dx * dx + dy * dy + dz * dz);
      if (d > radius) continue;

      const fall = 1 - d / radius;
      const inv = 1 / Math.max(0.2, d);
      this.vel[i * 3] += dx * inv * (9 * fall + 2);
      this.vel[i * 3 + 1] += dy * inv * (9 * fall + 2);
      this.vel[i * 3 + 2] += dz * inv * (9 * fall + 2) * 0.5;

      this.refract[i] = 0;
      this.energy[i] = 1;
      this.fired[i] = 1;
      this.glow[i] = 1;
      this.pulse[i * 3] = cx;
      this.pulse[i * 3 + 1] = cy;
      this.pulse[i * 3 + 2] = cz;
      this.pulseSign[i] = 1;
    }
  }

  /** Blow the whole swarm apart; it will drift back and reunite. */
  scatter(): void {
    for (let i = 0; i < this.count; i++) {
      const x = this.pos[i * 3];
      const y = this.pos[i * 3 + 1];
      const z = this.pos[i * 3 + 2];
      const d = Math.max(0.5, Math.sqrt(x * x + y * y + z * z));
      const jx = (Math.random() - 0.5) * 0.8;
      const jy = (Math.random() - 0.5) * 0.8;
      const jz = (Math.random() - 0.5) * 0.8;
      const s = 5 + Math.random() * 7;
      this.vel[i * 3] += (x / d + jx) * s;
      this.vel[i * 3 + 1] += (y / d + jy) * s;
      this.vel[i * 3 + 2] += (z / d + jz) * s * 0.6;

      if (Math.random() < 0.35) {
        this.mode[i] = WANDER;
        this.modeTimer[i] = 2 + Math.random() * 2.5;
        this.wanderDir[i * 3] = x / d + jx;
        this.wanderDir[i * 3 + 1] = y / d + jy;
        this.wanderDir[i * 3 + 2] = (z / d + jz) * 0.5;
      }
    }
    for (let k = 0; k < 12; k++) {
      const i = (Math.random() * this.count) | 0;
      this.igniteIndex(
        i,
        true,
        this.pos[i * 3],
        this.pos[i * 3 + 1],
        this.pos[i * 3 + 2],
        1,
      );
    }
  }

  /**
   * A false alarm: fear erupts at a point inside the school and a wave of
   * panic + light sweeps outward, the school tightens, then calms down.
   * Happens spontaneously (rate = params.startle); callable for fun.
   */
  protected startlePocket(at?: Vec3): void {
    let ex: number, ey: number, ez: number;
    if (at) {
      ex = at.x; ey = at.y; ez = at.z;
    } else {
      const i = (Math.random() * this.count) | 0;
      ex = this.pos[i * 3]; ey = this.pos[i * 3 + 1]; ez = this.pos[i * 3 + 2];
    }
    for (let i = 0; i < this.count; i++) {
      const dx = this.pos[i * 3] - ex;
      const dy = this.pos[i * 3 + 1] - ey;
      const dz = this.pos[i * 3 + 2] - ez;
      const d = Math.sqrt(dx * dx + dy * dy + dz * dz);
      // Ragged pocket (see seedTurnVanguard): per-fish radius jitter.
      const R = 3.4 * (0.6 + 0.8 * Math.random());
      if (d > R) continue;
      const f = 0.25 + 0.75 * (1 - d / R);
      if (f > this.fear[i]) this.fear[i] = f;
      this.glow[i] = Math.max(this.glow[i], f * 0.8);
      if (d < 1.8 && Math.random() < 0.5) {
        this.igniteIndex(i, false, ex, ey, ez, 1);
      }
    }
  }

  /**
   * The strike: a flick of the pointer detonates a directional V-blast at
   * the lunge tip. Fish inside a forward-opening V part hard away from the
   * strike line, take contact-grade fear, and a wake of outward ignitions
   * lights the path. Depth uses the pointer column's squash.
   */
  private strike(cx: number, cy: number, cz: number, hx: number, hy: number, hz: number): void {
    const R = this.params.mouseRadius;
    const reach = R * GPU_TUNING.strikeReach;
    const apex = GPU_TUNING.strikeApexWidth;
    for (let i = 0; i < this.count; i++) {
      const i3 = i * 3;
      const dx = this.pos[i3] - cx;
      const dy = this.pos[i3 + 1] - cy;
      const dzS = (this.pos[i3 + 2] - cz) * 0.45;
      const along = dx * hx + dy * hy + dzS * hz;
      if (along <= -R * 0.2 || along >= reach) continue;
      const px = dx - along * hx;
      const py = dy - along * hy;
      const pz = dzS - along * hz;
      const perp = Math.sqrt(px * px + py * py + pz * pz);
      const t01 = Math.max(0, Math.min(1, along / reach));
      const sideR = R * (apex + (1 - apex) * t01); // the V opens forward
      if (perp >= sideR) continue;
      // Strongest at the apex, fading toward the tip and edges.
      const fall = (1 - perp / sideR) * (1 - 0.55 * t01);
      let ux: number, uy: number, uz: number;
      if (perp > 1e-3) {
        ux = px / perp; uy = py / perp; uz = pz / perp;
      } else {
        ux = -hy; uy = hx; uz = 0; // on the line: stable side
      }
      const blast = 9 * fall + 2;
      this.vel[i3] += ux * blast + hx * fall * 2;
      this.vel[i3 + 1] += uy * blast + hy * fall * 2;
      this.vel[i3 + 2] += (uz * blast + hz * fall * 2) * 0.6;
      this.fear[i] = Math.max(this.fear[i], 0.35 + 0.65 * fall);
      this.glow[i] = Math.max(this.glow[i], 0.5 + 0.5 * fall);
      if (Math.random() < 0.35 * fall + 0.08) {
        this.igniteIndex(i, false, cx, cy, cz, 1);
      }
    }
  }

  /**
   * Resting agitation: a pocket around a random fish takes fear and darts
   * outward; fear contagion carries the shiver on. No ignition or glow, so
   * movement comes before (and here without) light.
   */
  protected spawnShiver(): void {
    const amp0 = 0.55 + 0.3 * Math.random();
    const rMul = (2 + Math.random()) * Math.max(0.5, this.params.perception);
    const c = (Math.random() * this.count) | 0;
    const ex = this.pos[c * 3];
    const ey = this.pos[c * 3 + 1];
    const ez = this.pos[c * 3 + 2];
    for (let i = 0; i < this.count; i++) {
      const i3 = i * 3;
      const dx = this.pos[i3] - ex;
      const dy = this.pos[i3 + 1] - ey;
      const dz = this.pos[i3 + 2] - ez;
      const d = Math.sqrt(dx * dx + dy * dy + dz * dz);
      // Ragged pocket: jittered radius per fish.
      const r = rMul * (0.6 + 0.8 * Math.random());
      if (d >= r) continue;
      const amp = amp0 * (1 - d / r);
      if (amp > this.fear[i]) this.fear[i] = amp;
      // The epicenter fish has no outward direction: it darts ahead.
      let ux = this.headX, uy = this.headY, uz = this.headZ;
      if (d > 1e-3) {
        ux = dx / d; uy = dy / d; uz = dz / d;
      }
      const kick = 2.5 * amp;
      this.vel[i3] += ux * kick;
      this.vel[i3 + 1] += uy * kick;
      this.vel[i3 + 2] += uz * kick * 0.6;
    }
  }

  private igniteIndex(
    i: number,
    force: boolean,
    cx: number,
    cy: number,
    cz: number,
    sign: number,
  ): void {
    if (!force && (this.refract[i] > 0 || this.energy[i] > 0.6)) return;
    if (force) this.refract[i] = 0;
    this.energy[i] = 1;
    this.fired[i] = 1;
    this.pulse[i * 3] = cx;
    this.pulse[i * 3 + 1] = cy;
    this.pulse[i * 3 + 2] = cz;
    this.pulseSign[i] = sign;

    const kick = this.params.kick;
    if (kick <= 0) return;

    let kx = (this.pos[i * 3] - cx) * sign;
    let ky = (this.pos[i * 3 + 1] - cy) * sign;
    let kz = (this.pos[i * 3 + 2] - cz) * sign;
    const len = Math.sqrt(kx * kx + ky * ky + kz * kz);
    if (len > 1e-4) {
      kx /= len;
      ky /= len;
      kz /= len;
    } else {
      // The epicenter itself just shivers.
      const a = Math.random() * Math.PI * 2;
      const c = Math.random() * 2 - 1;
      const s = Math.sqrt(1 - c * c) * 0.4;
      kx = Math.cos(a) * s;
      ky = Math.sin(a) * s;
      kz = c * 0.4;
    }
    const m = kick * (0.7 + Math.random() * 0.6);
    this.vel[i * 3] += (kx + (Math.random() - 0.5) * 0.25) * m;
    this.vel[i * 3 + 1] += (ky + (Math.random() - 0.5) * 0.25) * m;
    this.vel[i * 3 + 2] += (kz + (Math.random() - 0.5) * 0.25) * m * 0.6;
    this.glow[i] = 1;
  }

  /** Spawn a spontaneous cascade at particle i — sometimes an implosion. */
  private igniteSpontaneous(i: number): void {
    const sign = Math.random() < this.params.inburst ? -1 : 1;
    this.igniteIndex(
      i,
      false,
      this.pos[i * 3],
      this.pos[i * 3 + 1],
      this.pos[i * 3 + 2],
      sign,
    );
  }

  // ------------------------------------------------------------------
  // Turn waves
  // ------------------------------------------------------------------

  /**
   * Seed a turn through a vanguard: one pocket darts onto the new heading
   * and the wave front grows from its leader. A ragged pocket with a soft
   * falloff and no glow: a hard disc darting and lighting up together read
   * as "a perfect circle turning" once the school became a sheet.
   */
  protected seedTurnVanguard(leader: number): void {
    const lx = this.pos[leader * 3];
    const ly = this.pos[leader * 3 + 1];
    const lz = this.pos[leader * 3 + 2];
    for (let i = 0; i < this.count; i++) {
      const dx = this.pos[i * 3] - lx;
      const dy = this.pos[i * 3 + 1] - ly;
      const dz = this.pos[i * 3 + 2] - lz;
      const rv = 3.5 * (0.55 + 0.9 * Math.random());
      const dv = Math.sqrt(dx * dx + dy * dy + dz * dz);
      if (dv > rv) continue;
      const w = 1 - dv / rv;
      const dart = (1.9 + Math.random() * 1.0) * (0.4 + 0.6 * w);
      this.vel[i * 3] += this.headX * dart;
      this.vel[i * 3 + 1] += this.headY * dart;
      this.vel[i * 3 + 2] += this.headZ * dart * 0.6;
      this.gaitClock[i] = 0;
    }
  }

  /** One arrival time per flock member, fixed at the start of the bend.
   * FLOCK has no expiry, so its timer is free until it changes mode. */
  protected seedBankingTurn(): void {
    const [x, y, z] = turnOrigin(
      this.centroidX, this.centroidY, this.centroidZ, this.rmsRadius,
      this.turnOldX, this.turnOldY, this.arc,
    );
    for (let i = 0; i < this.count; i++) {
      if (this.mode[i] !== FLOCK) continue;
      const d = Math.hypot(this.pos[i * 3] - x, this.pos[i * 3 + 1] - y, this.pos[i * 3 + 2] - z);
      const lag = Math.max(0, Math.min(2.4 * this.rmsRadius, d - 1.2 + 0.8 * (this.seeds[i] - 0.5)));
      this.modeTimer[i] = GPU_TUNING.turnArcSeconds + lag / GPU_TUNING.turnWaveSpeed;
      if (lag < 0.5) this.gaitClock[i] = GPU_TUNING.strokeDuration + 0.24 * this.seeds[i];
    }
  }

  // ------------------------------------------------------------------
  // Wanderers
  // ------------------------------------------------------------------

  private spawnWanderGroup(): void {
    const P = this.params;
    let leader = -1;
    for (let tries = 0; tries < 12; tries++) {
      const i = (Math.random() * this.count) | 0;
      if (this.mode[i] === FLOCK) {
        leader = i;
        break;
      }
    }
    if (leader < 0) return;

    const lx = this.pos[leader * 3];
    const ly = this.pos[leader * 3 + 1];
    const lz = this.pos[leader * 3 + 2];

    // Head roughly outward from the centroid, with some tangent wobble.
    let dx = lx - this.centroidX + (Math.random() - 0.5) * 2;
    let dy = ly - this.centroidY + (Math.random() - 0.5) * 2;
    let dz = (lz - this.centroidZ) * 0.6 + (Math.random() - 0.5) * 1.5;
    const dl = Math.sqrt(dx * dx + dy * dy + dz * dz) || 1;
    dx /= dl;
    dy /= dl;
    dz /= dl;

    const duration = 6 + Math.random() * 7;
    // Large groups recruit a bigger pocket so they leave as a sub-school,
    // not a thinned-out cloud (v3's 2.8 at its sizes). groupSize is read
    // as a fish count here; the GPU reads it per 2,600 fish.
    const recruitR = 2.8 + 2.0 * Math.min(1, P.groupSize / 200);
    const recruitR2 = recruitR * recruitR;
    let recruited = 0;
    const cap = Math.max(1, Math.round(P.groupSize));

    for (let i = 0; i < this.count && recruited < cap; i++) {
      if (this.mode[i] !== FLOCK) continue;
      const ddx = this.pos[i * 3] - lx;
      const ddy = this.pos[i * 3 + 1] - ly;
      const ddz = this.pos[i * 3 + 2] - lz;
      if (i !== leader && ddx * ddx + ddy * ddy + ddz * ddz > recruitR2) continue;

      this.mode[i] = WANDER;
      this.modeTimer[i] = duration * (0.85 + Math.random() * 0.3);
      // Shared heading with individual variation, so the group stays loose.
      let wx = dx + (Math.random() - 0.5) * 0.35;
      let wy = dy + (Math.random() - 0.5) * 0.35;
      let wz = dz + (Math.random() - 0.5) * 0.35;
      const wl = Math.sqrt(wx * wx + wy * wy + wz * wz) || 1;
      this.wanderDir[i * 3] = wx / wl;
      this.wanderDir[i * 3 + 1] = wy / wl;
      this.wanderDir[i * 3 + 2] = wz / wl;
      recruited++;
    }
  }

  // ------------------------------------------------------------------
  // Spatial grid
  // ------------------------------------------------------------------

  private buildGrid(invCell: number): void {
    const n = this.count;
    this.buildCoarseGrid(n, invCell);
    this.buildFineGrid(n);
  }

  /** Counting sort into coarse cells, packing contiguous SoA coarseX/Y/Z. */
  private buildCoarseGrid(n: number, invCell: number): void {
    const pos = this.pos;
    const cellOf = this.cellOf;
    const count = this.gridCount;
    const start = this.gridStart;
    const entries = this.gridEntries;
    const cX = this.coarseX;
    const cY = this.coarseY;
    const cZ = this.coarseZ;
    const touched = this.gridTouched;
    const halfD = D >> 1;
    const maxD = D - 1;

    for (let k = 0; k < this.gridTouchedN; k++) count[touched[k]] = 0;
    let tn = 0;
    for (let i = 0, i3 = 0; i < n; i++, i3 += 3) {
      let cx = Math.floor(pos[i3] * invCell) + halfD;
      cx = cx < 0 ? 0 : cx > maxD ? maxD : cx;
      let cy = Math.floor(pos[i3 + 1] * invCell) + halfD;
      cy = cy < 0 ? 0 : cy > maxD ? maxD : cy;
      let cz = Math.floor(pos[i3 + 2] * invCell) + halfD;
      cz = cz < 0 ? 0 : cz > maxD ? maxD : cz;
      const c = cx + (cy << D_SHIFT) + (cz << D2_SHIFT);
      cellOf[i] = c;
      if (count[c]++ === 0) touched[tn++] = c;
    }
    let sum = 0;
    for (let k = 0; k < tn; k++) {
      const c = touched[k];
      start[c] = sum;
      sum += count[c];
    }
    for (let i = 0, i3 = 0; i < n; i++, i3 += 3) {
      const s = start[cellOf[i]]++;
      entries[s] = i;
      cX[s] = pos[i3];
      cY[s] = pos[i3 + 1];
      cZ[s] = pos[i3 + 2];
    }
    for (let k = 0; k < tn; k++) {
      const c = touched[k];
      start[c] -= count[c];
    }
    this.gridTouchedN = tn;
  }

  /**
   * Gather cell c's non-empty 27-cell neighborhood into the L1-resident scratch
   * pool and uniformly shuffle it. Because the pool is uniformly shuffled, each
   * fish in cell c can scan from its own random offset and stop at 16 accepts
   * with zero grid-plane bias and zero reservoir sampling overhead.
   */
  private buildCellPool(c: number, cntC: number): void {
    const count = this.gridCount;
    const start = this.gridStart;
    const entries = this.gridEntries;
    const cX = this.coarseX;
    const cY = this.coarseY;
    const cZ = this.coarseZ;
    const pJ = this.poolJ;
    const pX = this.poolX;
    const pY = this.poolY;
    const pZ = this.poolZ;
    const maxD = D - 1;
    const cx = c & D_MASK;
    const cy = (c >> D_SHIFT) & D_MASK;
    const cz = c >> D2_SHIFT;
    const ozLo = cz > 0 ? -1 : 0;
    const ozHi = cz < maxD ? 1 : 0;
    const oyLo = cy > 0 ? -1 : 0;
    const oyHi = cy < maxD ? 1 : 0;
    const oxLo = cx > 0 ? -1 : 0;
    const oxHi = cx < maxD ? 1 : 0;

    let tot = 0;
    for (let oz = ozLo; oz <= ozHi; oz++) {
      const zOff = (cz + oz) << D2_SHIFT;
      for (let oy = oyLo; oy <= oyHi; oy++) {
        const row = zOff + ((cy + oy) << D_SHIFT);
        for (let ox = oxLo; ox <= oxHi; ox++) {
          const nc = row + cx + ox;
          const cnt = count[nc];
          if (cnt === 0) continue;
          const s0 = start[nc];
          const sEnd = s0 + cnt;
          for (let e = s0; e < sEnd; e++) {
            pJ[tot] = entries[e];
            pX[tot] = cX[e];
            pY[tot] = cY[e];
            pZ[tot] = cZ[e];
            tot++;
          }
        }
      }
    }
    const lim = tot < SAMPLE_CAND ? tot : SAMPLE_CAND;
    this.poolLim = lim;
    if (tot <= 1) {
      this.poolN = tot;
      return;
    }

    let rng = this.poolRng;
    let poolN = tot;
    const K = cntC === 1 ? SAMPLE_CAND : POOL_SHUFFLE_K;
    if (tot > K) {
      for (let a = 0; a < K; a++) {
        rng ^= rng << 13; rng ^= rng >>> 17; rng ^= rng << 5;
        const b = a + (Math.imul(rng >>> 16, tot - a) >>> 16);
        const tj = pJ[a]; pJ[a] = pJ[b]; pJ[b] = tj;
        const tx = pX[a]; pX[a] = pX[b]; pX[b] = tx;
        const ty = pY[a]; pY[a] = pY[b]; pY[b] = ty;
        const tz = pZ[a]; pZ[a] = pZ[b]; pZ[b] = tz;
      }
      poolN = K;
    } else if (tot > MAX_NEIGHBORS) {
      for (let a = tot - 1; a > 0; a--) {
        rng ^= rng << 13; rng ^= rng >>> 17; rng ^= rng << 5;
        const b = Math.imul(rng >>> 16, a + 1) >>> 16;
        const tj = pJ[a]; pJ[a] = pJ[b]; pJ[b] = tj;
        const tx = pX[a]; pX[a] = pX[b]; pX[b] = tx;
        const ty = pY[a]; pY[a] = pY[b]; pY[b] = ty;
        const tz = pZ[a]; pZ[a] = pZ[b]; pZ[b] = tz;
      }
    }
    this.poolRng = rng;
    this.poolN = poolN;

    // Duplicate wrap tail so every cyclic slice [off .. off + lim) is 1 flat loop.
    if (cntC > 1 && poolN > MAX_NEIGHBORS) {
      for (let a = 0; a < lim; a++) {
        pJ[poolN + a] = pJ[a];
        pX[poolN + a] = pX[a];
        pY[poolN + a] = pY[a];
        pZ[poolN + a] = pZ[a];
      }
    }
  }

  /** Counting sort into fine collision cells, packing contiguous SoA fineX/Y/Z. */
  private buildFineGrid(n: number): void {
    const pos = this.pos;
    const cellOf = this.fineCellOf;
    const count = this.fineCount;
    const start = this.fineStart;
    const entries = this.fineEntries;
    const fX = this.fineX;
    const fY = this.fineY;
    const fZ = this.fineZ;
    const touched = this.fineTouched;
    const hx = FX >> 1;
    const hy = FY >> 1;
    const hz = FZ >> 1;
    const mx = FX - 1;
    const my = FY - 1;
    const mz = FZ - 1;

    for (let k = 0; k < this.fineTouchedN; k++) count[touched[k]] = 0;
    let tn = 0;
    for (let i = 0, i3 = 0; i < n; i++, i3 += 3) {
      let fx = Math.floor(pos[i3] * F_INV) + hx;
      fx = fx < 0 ? 0 : fx > mx ? mx : fx;
      let fy = Math.floor(pos[i3 + 1] * F_INV) + hy;
      fy = fy < 0 ? 0 : fy > my ? my : fy;
      let fz = Math.floor(pos[i3 + 2] * F_INV) + hz;
      fz = fz < 0 ? 0 : fz > mz ? mz : fz;
      const c = fx + fy * FX + fz * FXY;
      cellOf[i] = c;
      if (count[c]++ === 0) touched[tn++] = c;
    }
    let sum = 0;
    for (let k = 0; k < tn; k++) {
      const c = touched[k];
      start[c] = sum;
      sum += count[c];
    }
    for (let i = 0, i3 = 0; i < n; i++, i3 += 3) {
      const s = start[cellOf[i]]++;
      entries[s] = i;
      fX[s] = pos[i3];
      fY[s] = pos[i3 + 1];
      fZ[s] = pos[i3 + 2];
    }
    for (let k = 0; k < tn; k++) {
      const c = touched[k];
      start[c] -= count[c];
    }
    this.fineTouchedN = tn;
  }

  /**
   * All close-range pairwise pushes for the frame (into hpXArr/Y/Z).
   * Walks only occupied fine cells (~1,300 vs 2,200×27 = 59,400 lookups),
   * evaluates every pair once (self a<b + 13 forward neighbors), and handles
   * the dominant 1×1 cell pair inline without method-call overhead.
   */
  private computeCollisions(): void {
    const n = this.count;
    const hpX = this.hpXArr;
    const hpY = this.hpYArr;
    const hpZ = this.hpZArr;
    hpX.fill(0, 0, n);
    hpY.fill(0, 0, n);
    hpZ.fill(0, 0, n);
    if (!(this.params.separation > 0)) return;

    const fX = this.fineX;
    const fY = this.fineY;
    const fZ = this.fineZ;
    const fineEntries = this.fineEntries;
    const fineCount = this.fineCount;
    const fineStart = this.fineStart;
    const touched = this.fineTouched;
    const tn = this.fineTouchedN;
    const pushR2 = this.frPushR2;
    const invPushR = this.frInvPushR;
    const pairPush = GPU_TUNING.pairPush;
    const fxMax = FX - 1;
    const fyMax = FY - 1;
    const fzMax = FZ - 1;

    for (let t = 0; t < tn; t++) {
      const c = touched[t];
      const sA = fineStart[c];
      const cntA = fineCount[c];
      const eA = sA + cntA;
      if (cntA > 1) {
        for (let a = sA; a < eA - 1; a++) {
          const ax = fX[a], ay = fY[a], az = fZ[a];
          const ia = fineEntries[a];
          let hax = hpX[ia], hay = hpY[ia], haz = hpZ[ia];
          for (let b = a + 1; b < eA; b++) {
            const dx = fX[b] - ax, dy = fY[b] - ay, dz = fZ[b] - az;
            const d2 = dx * dx + dy * dy + dz * dz;
            if (d2 >= pushR2) continue;
            const d = Math.sqrt(d2);
            const k = ((d > 1e-4 ? 1 / d : 1e4) - invPushR) * pairPush;
            const px = dx * k, py = dy * k, pz = dz * k;
            hax -= px; hay -= py; haz -= pz;
            const ib = fineEntries[b];
            hpX[ib] += px; hpY[ib] += py; hpZ[ib] += pz;
          }
          hpX[ia] = hax; hpY[ia] = hay; hpZ[ia] = haz;
        }
      }
      const fz = (c / FXY) | 0;
      const rem = c - fz * FXY;
      const fy = (rem / FX) | 0;
      const fx = rem - fy * FX;
      const interior = fx > 0 && fx < fxMax && fy > 0 && fy < fyMax && fz < fzMax;
      for (let m = 0; m < 13; m++) {
        if (!interior) {
          const nx = fx + FWD_OX[m], ny = fy + FWD_OY[m], nz = fz + FWD_OZ[m];
          if (nx < 0 || nx >= FX || ny < 0 || ny >= FY || nz >= FZ) continue;
        }
        const c2 = c + FWD_DC[m];
        const cntB = fineCount[c2];
        if (cntB === 0) continue;
        const sB = fineStart[c2];
        if (cntA === 1 && cntB === 1) {
          const dx = fX[sB] - fX[sA], dy = fY[sB] - fY[sA], dz = fZ[sB] - fZ[sA];
          const d2 = dx * dx + dy * dy + dz * dz;
          if (d2 < pushR2) {
            const d = Math.sqrt(d2);
            const k = ((d > 1e-4 ? 1 / d : 1e4) - invPushR) * pairPush;
            const px = dx * k, py = dy * k, pz = dz * k;
            const ia = fineEntries[sA], ib = fineEntries[sB];
            hpX[ia] -= px; hpY[ia] -= py; hpZ[ia] -= pz;
            hpX[ib] += px; hpY[ib] += py; hpZ[ib] += pz;
          }
        } else {
          const eB = sB + cntB;
          for (let a = sA; a < eA; a++) {
            const ax = fX[a], ay = fY[a], az = fZ[a];
            const ia = fineEntries[a];
            let hax = hpX[ia], hay = hpY[ia], haz = hpZ[ia];
            for (let b = sB; b < eB; b++) {
              const dx = fX[b] - ax, dy = fY[b] - ay, dz = fZ[b] - az;
              const d2 = dx * dx + dy * dy + dz * dz;
              if (d2 >= pushR2) continue;
              const d = Math.sqrt(d2);
              const k = ((d > 1e-4 ? 1 / d : 1e4) - invPushR) * pairPush;
              const px = dx * k, py = dy * k, pz = dz * k;
              hax -= px; hay -= py; haz -= pz;
              const ib = fineEntries[b];
              hpX[ib] += px; hpY[ib] += py; hpZ[ib] += pz;
            }
            hpX[ia] = hax; hpY[ia] = hay; hpZ[ia] = haz;
          }
        }
      }
    }
  }

  /**
   * Crowd dim: fade each fish by (nRef / nLocal)^(0.8·crowdDim), where
   * nLocal is the fish count around it and nRef the school's mean, so only
   * local excess dims and a contracted school keeps its brightness.
   *
   * nLocal must be position-continuous or the fade bands along grid
   * planes: each cell's count is weighted by a separable tent of its
   * center's offset from the fish (in cells, w = 0 at |d| = 1.5), the same
   * stencil as the GPU sprite shader, so a face crossing swaps slabs at
   * zero weight. Fish outside the grid keep full brightness and stay out
   * of the mean.
   */
  private updateCrowdFade(dt: number): void {
    const dim = this.params.crowdDim ?? 0;
    const fade = this.fade;
    const attr = this.geometry.attributes.aFade as THREE.BufferAttribute;
    if (!(dim > 0)) {
      if (this.crowdOn) {
        // The whole buffer, dormant slots too: with crowd dim off nothing
        // re-uploads a fish's fade when it wakes.
        fade.fill(1);
        attr.clearUpdateRanges();
        attr.needsUpdate = true;
        this.crowdOn = false;
        this.nRef = -1;
      }
      return;
    }
    this.crowdOn = true;
    const n = this.count;
    const pos = this.pos;
    const inv = 1 / (Math.max(0.5, this.params.perception) * 0.5);
    const hx = CX >> 1;
    const hy = CY >> 1;
    const hz = CZ >> 1;
    const counts = this.crowdCount;
    const touched = this.crowdTouched;
    for (let k = 0; k < this.crowdTouchedN; k++) counts[touched[k]] = 0;
    let tn = 0;
    for (let i = 0; i < n; i++) {
      const cx = Math.floor(pos[i * 3] * inv) + hx;
      const cy = Math.floor(pos[i * 3 + 1] * inv) + hy;
      const cz = Math.floor(pos[i * 3 + 2] * inv) + hz;
      if (cx < 0 || cx >= CX || cy < 0 || cy >= CY || cz < 0 || cz >= CZ) continue;
      const c = cx + cy * CX + cz * CXY;
      if (counts[c]++ === 0) touched[tn++] = c;
    }
    this.crowdTouchedN = tn;

    // Pass 1: nLocal into fade (as scratch, -1 = outside the grid) and the
    // school's mean. Separable 3-weight tent avoids 27 Math.abs + divisions/fish.
    let sum = 0;
    let inGrid = 0;
    const inv15 = 1 / 1.5;
    const cxM1 = CX - 1;
    const cyM1 = CY - 1;
    const czM1 = CZ - 1;
    for (let i = 0, i3 = 0; i < n; i++, i3 += 3) {
      const gx = pos[i3] * inv + hx;
      const gy = pos[i3 + 1] * inv + hy;
      const gz = pos[i3 + 2] * inv + hz;
      const fx = Math.floor(gx);
      const fy = Math.floor(gy);
      const fz = Math.floor(gz);
      if (fx < 0 || fx >= CX || fy < 0 || fy >= CY || fz < 0 || fz >= CZ) {
        fade[i] = -1;
        continue;
      }
      const rx = gx - fx;
      const ry = gy - fy;
      const rz = gz - fz;
      const wx0 = (1 - rx) * inv15;
      const wx1 = 1 - Math.abs(0.5 - rx) * inv15;
      const wx2 = rx * inv15;
      const wy0 = (1 - ry) * inv15;
      const wy1 = 1 - Math.abs(0.5 - ry) * inv15;
      const wy2 = ry * inv15;
      const wz0 = (1 - rz) * inv15;
      const wz1 = 1 - Math.abs(0.5 - rz) * inv15;
      const wz2 = rz * inv15;

      let nSum = 0;
      let wSum = 0;
      if (fx > 0 && fx < cxM1 && fy > 0 && fy < cyM1 && fz > 0 && fz < czM1) {
        wSum = (wx0 + wx1 + wx2) * (wy0 + wy1 + wy2) * (wz0 + wz1 + wz2);
        const c0 = fx + fy * CX + fz * CXY;
        const z0 = c0 - CXY;
        const z2 = c0 + CXY;
        nSum =
          wz0 * (
            wy0 * (wx0 * counts[z0 - CX - 1] + wx1 * counts[z0 - CX] + wx2 * counts[z0 - CX + 1]) +
            wy1 * (wx0 * counts[z0 - 1] + wx1 * counts[z0] + wx2 * counts[z0 + 1]) +
            wy2 * (wx0 * counts[z0 + CX - 1] + wx1 * counts[z0 + CX] + wx2 * counts[z0 + CX + 1])
          ) +
          wz1 * (
            wy0 * (wx0 * counts[c0 - CX - 1] + wx1 * counts[c0 - CX] + wx2 * counts[c0 - CX + 1]) +
            wy1 * (wx0 * counts[c0 - 1] + wx1 * counts[c0] + wx2 * counts[c0 + 1]) +
            wy2 * (wx0 * counts[c0 + CX - 1] + wx1 * counts[c0 + CX] + wx2 * counts[c0 + CX + 1])
          ) +
          wz2 * (
            wy0 * (wx0 * counts[z2 - CX - 1] + wx1 * counts[z2 - CX] + wx2 * counts[z2 - CX + 1]) +
            wy1 * (wx0 * counts[z2 - 1] + wx1 * counts[z2] + wx2 * counts[z2 + 1]) +
            wy2 * (wx0 * counts[z2 + CX - 1] + wx1 * counts[z2 + CX] + wx2 * counts[z2 + CX + 1])
          );
      } else {
        for (let oz = -1; oz <= 1; oz++) {
          const cz = fz + oz;
          if (cz < 0 || cz >= CZ) continue;
          const wz = oz < 0 ? wz0 : oz === 0 ? wz1 : wz2;
          for (let oy = -1; oy <= 1; oy++) {
            const cy = fy + oy;
            if (cy < 0 || cy >= CY) continue;
            const wzy = wz * (oy < 0 ? wy0 : oy === 0 ? wy1 : wy2);
            const row = cy * CX + cz * CXY;
            for (let ox = -1; ox <= 1; ox++) {
              const cx = fx + ox;
              if (cx < 0 || cx >= CX) continue;
              const w = wzy * (ox < 0 ? wx0 : ox === 0 ? wx1 : wx2);
              nSum += w * counts[cx + row];
              wSum += w;
            }
          }
        }
      }
      const nLocal = (nSum / Math.max(wSum, 1e-6)) * 27;
      fade[i] = nLocal;
      sum += nLocal;
      inGrid++;
    }
    // One-pole smoothed (0.5 s) so the reference never flickers.
    const nRefNow = sum / Math.max(1, inGrid);
    this.nRef = this.nRef < 0 ? nRefNow : this.nRef + (nRefNow - this.nRef) * (1 - Math.exp(-dt / 0.5));

    // Pass 2: the fade itself. Sparse fish (nLocal <= nRef) stay 1 without pow().
    const k = 0.8 * dim;
    const nRef = this.nRef;
    for (let i = 0; i < n; i++) {
      const nl = fade[i];
      fade[i] = nl <= nRef || nl <= 1 ? 1 : Math.pow(nRef / nl, k);
    }
    this.markLive(attr);
  }

  // ------------------------------------------------------------------
  // Main update
  // ------------------------------------------------------------------
  //
  // The frame is a few setup methods, a fish loop of small methods and a
  // wrap-up. It was one ~1,000-line update(), and on iPhones JavaScriptCore
  // dropped it to a 5-8x slower tier for seconds at a time once the school
  // ran, often for good (V8 never did). The likely cause: a frame value
  // flips type speculation (int vs double), say on a mood switch, JSC
  // throws the compiled function away whole, and recompiling 1,000 lines
  // takes long enough on a phone that its backoff makes the slow tier
  // stick. Small methods compile fast and fail on their own.
  //
  // The methods share state through the fields below instead of locals.
  // Each holds a number from construction (flags as 0/1), so the object's
  // shape never changes. The split kept every floating-point operation and
  // Math.random() call in its old order: the step is bit for bit the old
  // one.

  // Frame constants: set by the setup methods before the fish loop, only
  // read inside it.
  private frDt = 0;
  private frT = 0;
  private frPerception2 = 0;
  private frSepR = 0;
  private frInvSepR = 0;
  private frInvArriveR = 0;
  private frPushR2 = 0;
  private frInvPushR = 0;
  private frSepClamp = 0;
  private frSwim = 0;
  private frInvCell = 0;
  private frDragF = 0;
  private frEnergyDecay = 0;
  private frFearDecayF = 0;
  private frFearSpreadDt = 0;
  private frGlowK = 0;
  private frBreatheR = 0;
  private frBreatheR2 = 0;
  private frFarR = 0;
  /** Flow-field wave numbers, phase and precomputed jitter frame trig. */
  private frKx = 0;
  private frKy = 0;
  private frKz = 0;
  private frFt = 0;
  private frFt07 = 0;
  private frFt11 = 0;
  private frFt06 = 0;
  private frFt08 = 0;
  private frFt05 = 0;
  private frFlowS = 0;
  private frFlowSZ = 0;
  private frSwirl = 0;
  private frJitXY = 0;
  private frJitZ = 0;
  private frSinT1 = 0;
  private frCosT1 = 0;
  private frSinT2 = 0;
  private frCosT2 = 0;
  private frSinT3 = 0;
  private frCosT3 = 0;
  private frMaxSpeedBase = 0;
  private frMouseR = 0;
  private frSplashBoost = 0;
  private frIgniteRate = 0;
  // The levers (each 0 = v3); frEvOn is evade's on flag.
  private frShape = 0;
  private frSheet = 0;
  private frHerd = 0;
  private frRally = 0;
  private frEvade = 0;
  private frEvOn = 0;
  private frFlight = 0;
  private frBite = 0;
  private frThreatBand = 0;
  // The predator: pointer on flag and position, its smoothed speed and
  // heading, and the lead point the danger zone is measured from.
  private frPointerOn = 0;
  private frPx = 0;
  private frPy = 0;
  private frPz = 0;
  private frPvm = 0;
  private frVhx = 0;
  private frVhy = 0;
  private frVhz = 0;
  private frTpx = 0;
  private frTpy = 0;
  private frTpz = 0;
  // The school: roam target, heading, the director's gains, recentering,
  // last frame's centroid and the (evade-shifted) herd center.
  private frRoamX = 0;
  private frRoamY = 0;
  private frRoamZ = 0;
  private frHeadX = 0;
  private frHeadY = 0;
  private frHeadZ = 0;
  private frCohBase = 0;
  private frAlnBase = 0;
  private frRegroup08 = 0;
  private frRefractory = 0;
  private frGaitOn = 0;
  private frDtGait = 0;
  private frGaitBase = 0;
  private frGaitDir = 0;
  private frHerdScale = 0;
  private frInvHerdRef = 0;
  private frHerdRun = 0;
  private frHerdBoost = 0;
  private frDirSpeed = 0;
  private frDriveW = 0;
  private frMillF = 0;
  private frSepW = 0;
  private frReCenterX = 0;
  private frReCenterY = 0;
  private frReCenterZ = 0;
  private frCenX = 0;
  private frCenY = 0;
  private frCenZ = 0;
  private frHcX = 0;
  private frHcY = 0;
  private frHcZ = 0;
  // The turn wave: on flag, leader position, front radius², old heading.
  private frTurnOn = 0;
  private frTcx = 0;
  private frTcy = 0;
  private frTcz = 0;
  private frTurnR2 = 0;
  private frOldHX = 0;
  private frOldHY = 0;
  private frOldHZ = 0;

  // School-wide sums over the fish loop.
  private sumCX = 0;
  private sumCY = 0;
  private sumCZ = 0;
  private sumCN = 0;
  private sumSpread = 0;
  private sumFear = 0;

  // The fish being stepped: its state at the start of the step and the
  // working values the per-fish methods hand along.
  private curX = 0;
  private curY = 0;
  private curZ = 0;
  /** Velocity being built; integrate() stores it. */
  private curVX = 0;
  private curVY = 0;
  private curVZ = 0;
  private curSpd = 0;
  /** Mode at the start of the step (the step may switch this.mode[i]). */
  private curMode = 0;
  private curSocial = 0;
  private curSpdF = 0;
  private curSeed = 0;
  /** The heading this fish follows: the old one outside the turn front. */
  private curMhX = 0;
  private curMhY = 0;
  private curMhZ = 0;
  /** Fear after decay and spread; contact with the predator raises it. */
  private curFear = 0;
  // Predator proximity (fearAndThreat()); threatNear and inFlight are 0/1.
  private curPdx = 0;
  private curPdy = 0;
  private curPdz = 0;
  private curPd = 0;
  private curUNorm = 0;
  private curThreatNear = 0;
  private curPredFall = 0;
  private curInFlight = 0;
  // The steering sum, the collision push integrated beside it, the speed
  // the steering aims for and the cap's rush boost.
  private curAX = 0;
  private curAY = 0;
  private curAZ = 0;
  private curPkX = 0;
  private curPkY = 0;
  private curPkZ = 0;
  private curMaxSpeed = 0;
  private curRallyBoost = 0;
  // escapeHeading()'s result.
  private escX = 0;
  private escY = 0;
  private escZ = 0;
  // The neighbor pass's sums; bestJ is the strongest glowing neighbor.
  private nbSepX = 0;
  private nbSepY = 0;
  private nbSepZ = 0;
  private nbCohX = 0;
  private nbCohY = 0;
  private nbCohZ = 0;
  private nbAlnX = 0;
  private nbAlnY = 0;
  private nbAlnZ = 0;
  private nbAlnWeight = 0;
  private nbFound = 0;
  private nbContagion = 0;
  private nbBestJ = -1;
  private nbMaxFear = 0;

  update(deltaTime: number): void {
    const P = this.params;
    // The panel writes params directly, so the share is polled. Ahead of
    // the dt check so a paused school still recolors.
    if (P.accentShare !== this.lastAccentShare) this.applyPaletteColors();
    const dt = Math.min(deltaTime, 0.05) * P.timeScale;
    if (dt <= 0) return;
    this.time += dt;
    this.frameNo = (this.frameNo + 1) >>> 0;
    this.frDt = dt;
    this.frT = this.time;

    // In this order: each step reads state the one before it moved.
    this.setFrameConstants();
    this.trackPointer();
    this.steerSchool();
    this.setSchoolConstants();
    this.snapshotFrame();
    this.spontaneousEvents();

    // Fresh sampling order every frame, so no subset is favored over time.
    const frameHash = pcg32(Math.imul(this.frameNo, 2654435761));
    this.poolRng = (frameHash ^ 0x9e3779b9) | 1;

    this.sumCX = 0;
    this.sumCY = 0;
    this.sumCZ = 0;
    this.sumCN = 0;
    this.sumSpread = 0;
    this.sumFear = 0;

    // Step fish in coarse-cell order so all fish in a cell share one L1-resident
    // shuffled 27-cell neighborhood pool. Every neighbor read uses *Prev arrays,
    // so traversal order has zero effect on the physics.
    const touched = this.gridTouched;
    const tn = this.gridTouchedN;
    const gridCount = this.gridCount;
    const gridStart = this.gridStart;
    const gridEntries = this.gridEntries;
    const refract = this.refract;
    const energy = this.energy;
    const pointerOn = this.frPointerOn === 1;

    for (let k = 0; k < tn; k++) {
      const c = touched[k];
      const cntC = gridCount[c];
      this.buildCellPool(c, cntC);
      const poolN = this.poolN;
      const lim = this.poolLim;
      const randomOff = cntC > 1 && poolN > MAX_NEIGHBORS;
      const sC = gridStart[c];
      const eC = sC + cntC;
      for (let e = sC; e < eC; e++) {
        const i = gridEntries[e];
        this.loadFish(i);
        const off = randomOff ? Math.imul(pcg32(i ^ frameHash) >>> 16, poolN) >>> 16 : 0;
        this.sampleAndAccumulate(i, off, lim);
        if (refract[i] > 0) refract[i] -= dt;
        if (this.nbContagion > 0) this.exciteMedium(i);
        this.fearAndThreat(i);
        this.steerSeparation(i);
        this.steerCohesionAlignment();
        this.ambientAndDrive(i);
        this.modeBehavior(i);
        if (pointerOn) this.pointerEscape(i);
        if (this.curFear > 0.02 && this.curThreatNear === 0 && this.curInFlight === 0) {
          this.regroup();
        }
        if (energy[i] > 0.12) this.bubblePulse(i);
        this.gaitStep(i);
        this.integrateAndBookkeep(i);
      }
    }

    this.endFrame();
  }

  // ---- Frame setup ----

  /** The frame's constants from the params, the clock and the pointer. */
  private setFrameConstants(): void {
    const P = this.params;
    const dt = this.frDt;
    const t = this.frT;

    const perception = Math.max(0.5, P.perception);
    this.frPerception2 = perception * perception;
    const sepR = perception * TUNING.separationRatio;
    this.frSepR = sepR;
    this.frInvSepR = 1 / sepR;
    const arriveR = perception * TUNING.arriveRatio;
    this.frInvArriveR = 1 / arriveR;
    const pushR = Math.min(sepR * GPU_TUNING.pairPushRange, GPU_TUNING.fineCellSize);
    this.frPushR2 = pushR * pushR;
    this.frInvPushR = 1 / pushR;
    this.frSepClamp = Math.min(1, P.separation);
    this.frSwim = P.swim ? 1 : 0;
    this.frInvCell = 1 / perception;
    this.frDragF = Math.exp(-P.drag * dt);
    this.frEnergyDecay = Math.exp(-P.flashDecay * dt);
    this.frFearDecayF = Math.exp(-P.fearDecay * dt);
    this.frFearSpreadDt = Math.min(1, P.fearSpread * dt);
    this.frGlowK = Math.min(1, dt * 5);
    const breatheR = P.containRadius * (1 + P.breathe * Math.sin(t * 0.45));
    this.frBreatheR = breatheR;
    this.frBreatheR2 = breatheR * breatheR;
    this.frFarR = breatheR * 2.1;
    this.frKx = P.flowScale;
    this.frKy = P.flowScale * 1.33;
    this.frKz = P.flowScale * 0.77;
    const ft = t * 0.6;
    this.frFt = ft;
    this.frFt07 = ft * 0.7;
    this.frFt11 = ft * 1.1;
    this.frFt06 = ft * 0.6;
    this.frFt08 = ft * 0.8;
    this.frFt05 = ft * 0.5;
    this.frFlowS = P.flowStrength;
    this.frFlowSZ = P.flowStrength * 0.6;
    this.frSwirl = P.swirl;
    this.frJitXY = P.jitter * 1.2;
    this.frJitZ = P.jitter * 0.8;
    if (P.jitter > 0) {
      const t1 = t * 1.9;
      const t2 = t * 1.6;
      const t3 = t * 2.2;
      this.frSinT1 = Math.sin(t1); this.frCosT1 = Math.cos(t1);
      this.frSinT2 = Math.sin(t2); this.frCosT2 = Math.cos(t2);
      this.frSinT3 = Math.sin(t3); this.frCosT3 = Math.cos(t3);
    }
    this.frMaxSpeedBase = P.maxSpeed;
    this.frMouseR = P.mouseRadius;
    this.frPointerOn = this.pointerActive ? 1 : 0;
    this.frPx = this.pointer.x;
    this.frPy = this.pointer.y;
    this.frPz = this.pointer.z;
    this.frSplashBoost = Math.min(2.5, this.mouseSpeed * P.splash * 0.6);
    this.frIgniteRate = this.mouseSpeed * P.splash * 1.2;

    // The levers (each 0 = v3).
    this.frShape = P.shape ?? 0;
    this.frSheet = P.sheet ?? 0;
    this.frHerd = P.herd ?? 0;
    this.frRally = P.rally ?? 0;
    this.frEvade = P.evade ?? 0;
    this.frFlight = P.flight ?? 0;
    // Below 1: smoothstep's edges must not meet.
    const bite = Math.min(0.9, Math.max(0, P.bite ?? 0));
    this.frBite = bite;
    // The "still threatened" band shrinks with bite: a crisp predator must
    // not hold a wide halo open around a resting cursor. v3's 1.4 at 0.
    this.frThreatBand = 1.4 - 0.4 * bite;

    this.mouseSpeed *= Math.exp(-2.5 * dt);
  }

  /** The predator's heading, its danger zone's lead point, and the strike. */
  private trackPointer(): void {
    const dt = this.frDt;
    const t = this.frT;
    const pointerOn = this.frPointerOn === 1;
    const px = this.frPx;
    const py = this.frPy;
    const pz = this.frPz;

    // World-space pointer velocity (smoothed) — the predator's heading.
    if (pointerOn) {
      if (this.hadPointerFrame) {
        const k = Math.min(1, dt * 8);
        this.pointerVel.x += ((px - this.prevPointerW.x) / dt - this.pointerVel.x) * k;
        this.pointerVel.y += ((py - this.prevPointerW.y) / dt - this.pointerVel.y) * k;
        this.pointerVel.z += ((pz - this.prevPointerW.z) / dt - this.pointerVel.z) * k;
        if (this.pointerVel.lengthSq() > 80 * 80) this.pointerVel.setLength(80);
      }
      this.prevPointerW.set(px, py, pz);
      this.hadPointerFrame = true;
    } else {
      this.hadPointerFrame = false;
      this.pointerVel.multiplyScalar(Math.exp(-4 * dt));
    }
    const pvm = this.pointerVel.length();
    const vhx = pvm > 1e-3 ? this.pointerVel.x / pvm : 0;
    const vhy = pvm > 1e-3 ? this.pointerVel.y / pvm : 0;
    const vhz = pvm > 1e-3 ? this.pointerVel.z / pvm : 0;
    // The danger zone leads a moving predator — prey react to its approach.
    const lead = Math.min(pvm * 0.22, this.frMouseR * 0.9);
    const tpx = px + vhx * lead;
    const tpy = py + vhy * lead;
    const tpz = pz + vhz * lead;
    this.frPvm = pvm;
    this.frVhx = vhx;
    this.frVhy = vhy;
    this.frVhz = vhz;
    this.frTpx = tpx;
    this.frTpy = tpy;
    this.frTpz = tpz;

    // The strike: a flick (rest bursting into speed) detonates a V-blast
    // at the lunge tip. Sustained fast movement never triggers it.
    this.strikeCooldown -= dt;
    if (pvm < GPU_TUNING.strikeSpeed * 0.45) this.lastSlowTime = t;
    if (
      pointerOn &&
      pvm > GPU_TUNING.strikeSpeed &&
      t - this.lastSlowTime < GPU_TUNING.strikeFlickWindow &&
      this.strikeCooldown <= 0
    ) {
      this.strikeCooldown = GPU_TUNING.strikeCooldown;
      this.onStrike?.();
      this.strike(tpx, tpy, tpz, vhx, vhy, vhz);
    }
  }

  /** Roam, evade and the director: where the school heads this frame. */
  private steerSchool(): void {
    const P = this.params;
    const dt = this.frDt;
    const t = this.frT;
    const evade = this.frEvade;
    const pointerOn = this.frPointerOn === 1;
    const px = this.frPx;
    const py = this.frPy;
    const pz = this.frPz;

    // Roaming home region: a slow-wandering anchor the school patrols around.
    const roamR = (P.containRadius * 0.75 * P.roam) / 1.5;
    const targetX =
      (Math.sin(t * 0.13) + 0.5 * Math.sin(t * 0.23 + 2.1)) * roamR;
    const targetY =
      (Math.sin(t * 0.107 + 1.3) + 0.5 * Math.sin(t * 0.19)) * roamR * 0.8;
    const targetZ = Math.sin(t * 0.147 + 4.2) * roamR * 0.45
      * Math.max(0, Math.min(1, P.roamDepth ?? 1));

    // Evade: the school dodges a parked predator as a body. Its herd center
    // and roam target shift away from the pointer and the heading bends off
    // it, so the threat ends up at the edge with the body streaming past.
    let evW = 0;
    let evNX = 0;
    let evNY = 0;
    let evNZ = 0;
    if (pointerOn && evade > 0) {
      const dx = this.centroidX - px;
      const dy = this.centroidY - py;
      const dz = this.centroidZ - pz;
      const dist = Math.sqrt(dx * dx + dy * dy + dz * 0.45 * (dz * 0.45));
      // Full strength until the pointer is outside the school, then a short
      // ramp: a linear fade from the center settled with the cursor still
      // inside the edge.
      const edge = Math.max(2, this.rmsRadius * 1.6);
      evW = evade * Math.min(1, Math.max(0, (edge * 1.25 - dist) / (edge * 0.25)));
      if (dist < 0.3) {
        // Pointer on the centroid: step aside across the heading.
        const hl = Math.hypot(this.headX, this.headY) || 1;
        evNX = -this.headY / hl;
        evNY = this.headX / hl;
      } else {
        const len = Math.sqrt(dx * dx + dy * dy + dz * dz);
        evNX = dx / len;
        evNY = dy / len;
        evNZ = dz / len;
      }
    }
    const evTarget = P.containRadius * 0.9 * evW;
    // One pole (0.35 s) so the center never jumps.
    const ek = 1 - Math.exp(-dt / 0.35);
    this.evadeX += (evNX * evTarget - this.evadeX) * ek;
    this.evadeY += (evNY * evTarget - this.evadeY) * ek;
    this.evadeZ += (evNZ * evTarget - this.evadeZ) * ek;
    if (
      !(evade > 0) &&
      Math.abs(this.evadeX) + Math.abs(this.evadeY) + Math.abs(this.evadeZ) < 1e-4
    ) {
      this.evadeX = this.evadeY = this.evadeZ = 0;
    }
    this.frRoamX = targetX + this.evadeX;
    this.frRoamY = targetY + this.evadeY;
    this.frRoamZ = targetZ + this.evadeZ;

    this.updateDirector(dt, targetX - this.centroidX, targetY - this.centroidY, evW, evNX, evNY);
  }

  /** The school's frame constants, once the director has moved. */
  private setSchoolConstants(): void {
    const P = this.params;
    this.frHeadX = this.headX;
    this.frHeadY = this.headY;
    this.frHeadZ = this.headZ;
    this.frCohBase = P.cohesion * this.dirCoh;
    this.frAlnBase = P.alignment * this.dirAlign;
    this.frRegroup08 = P.regroup * 0.8;
    this.frRefractory = P.refractory;
    const dirSpeed = this.dirSpeed;
    this.frDirSpeed = dirSpeed;
    this.frDriveW = P.schoolDrive * this.dirDrive;
    const gaitRate = 0.55 + dirSpeed * 1.3;
    this.frGaitOn = P.gait > 0.01 ? 1 : 0;
    this.frDtGait = this.frDt * gaitRate;
    this.frGaitBase = P.gait * this.frMaxSpeedBase * 0.34;
    this.frGaitDir = 0.4 + dirSpeed * 0.9;
    this.frMillF = (P.mill + this.dirMill) * 2.6;
    // The director's separation gain: 1 except the release pop.
    this.frSepW = P.separation * this.dirSep;
    const herdGain = this.dirHerd;
    this.frHerdScale = this.frHerd * herdGain * 12;
    this.frInvHerdRef = 1 / Math.max(1, P.containRadius * 0.8);
    this.frHerdRun = this.frShape * smoothstep(0.3, 0.85, dirSpeed);
    this.frHerdBoost = 0.5 * this.frHerd * (herdGain - 1);

    // Group-level recentering: gentle, the cruise dynamics do the framing.
    this.frReCenterX = (this.frRoamX - this.centroidX) * 0.22;
    this.frReCenterY = (this.frRoamY - this.centroidY) * 0.22;
    this.frReCenterZ = (this.frRoamZ - this.centroidZ) * 0.22;
    const cenX = this.centroidX;
    const cenY = this.centroidY;
    const cenZ = this.centroidZ;
    this.frCenX = cenX;
    this.frCenY = cenY;
    this.frCenZ = cenZ;
    // Herd/rally/regroup aim here: with evade on, the center shifted off
    // a parked predator, so the school pulls away from the threat instead
    // of into it.
    const evOn = this.frEvade > 0.001;
    this.frEvOn = evOn ? 1 : 0;
    this.frHcX = evOn ? cenX + this.evadeX : cenX;
    this.frHcY = evOn ? cenY + this.evadeY : cenY;
    this.frHcZ = evOn ? cenZ + this.evadeZ : cenZ;

    // The turn wave: until the front (a sphere growing from the vanguard
    // fish) reaches a fish it keeps the old heading, so the turn is led by
    // a small group and spreads by alignment. Last frame's leader position.
    const pos = this.pos;
    const turnOn = !P.swim && this.turnActive > 0 && this.turnIndex < this.count;
    this.frTurnOn = turnOn ? 1 : 0;
    this.frTcx = turnOn ? pos[this.turnIndex * 3] : 0;
    this.frTcy = turnOn ? pos[this.turnIndex * 3 + 1] : 0;
    this.frTcz = turnOn ? pos[this.turnIndex * 3 + 2] : 0;
    this.frTurnR2 = this.turnRadius * this.turnRadius;
    this.frOldHX = this.turnOldX;
    this.frOldHY = this.turnOldY;
    this.frOldHZ = this.turnOldZ;
  }

  /** Rebuild the neighbor grid, compute pairwise collisions, and snapshot state. */
  private snapshotFrame(): void {
    const n = this.count;
    this.buildGrid(this.frInvCell);
    this.computeCollisions();
    // Snapshot before this frame's ignitions, so a seed lights its
    // neighbors next frame, as on the GPU. (Positions are already copied into
    // coarseX/Y/Z and fineX/Y/Z by buildGrid.)
    this.velPrev.set(this.vel.subarray(0, n * 3));
    this.energyPrev.set(this.energy.subarray(0, n));
    this.fearPrev.set(this.fear.subarray(0, n));
    this.pulsePrev.set(this.pulse.subarray(0, n * 3));
    this.pulseSignPrev.set(this.pulseSign.subarray(0, n));
  }

  /** Spontaneous flashes and wander groups. */
  private spontaneousEvents(): void {
    const P = this.params;
    const dt = this.frDt;
    const n = this.count;

    // Spontaneous flashes: the swarm glimmers on its own.
    let spontAcc = P.spontaneous * dt;
    while (spontAcc > 0) {
      if (Math.random() < spontAcc) {
        this.igniteSpontaneous((Math.random() * n) | 0);
      }
      spontAcc -= 1;
    }

    // Occasionally a small group breaks away.
    if (P.wanderRate > 0.001) {
      this.wanderClock -= dt;
      if (this.wanderClock <= 0) {
        const interval = 18 - 15 * Math.min(1, P.wanderRate);
        this.wanderClock = interval * (0.6 + Math.random() * 0.8);
        this.spawnWanderGroup();
      }
    }
  }

  // ---- The fish step, in loop order ----

  /** Fish i's start-of-step state, and the heading it follows. */
  private loadFish(i: number): void {
    const i3 = i * 3;
    const pos = this.pos;
    const vel = this.vel;
    const x = pos[i3];
    const y = pos[i3 + 1];
    const z = pos[i3 + 2];
    const vx = vel[i3];
    const vy = vel[i3 + 1];
    const vz = vel[i3 + 2];
    this.curX = x;
    this.curY = y;
    this.curZ = z;
    this.curVX = vx;
    this.curVY = vy;
    this.curVZ = vz;
    this.curSpd = Math.sqrt(vx * vx + vy * vy + vz * vz);
    this.curMode = this.mode[i];
    this.curSocial = this.social[i];
    this.curSpdF = this.speedFactor[i];
    this.curSeed = this.seeds[i];

    let mhX = this.frHeadX, mhY = this.frHeadY, mhZ = this.frHeadZ;
    if (this.frSwim === 1) {
      if (this.curMode === FLOCK && this.modeTimer[i] > 0) {
        const remaining = Math.max(0, this.modeTimer[i] - this.frDt);
        this.modeTimer[i] = remaining;
        const t = 1 - smoothstep(0, GPU_TUNING.turnArcSeconds, remaining);
        const c = Math.cos(t * this.arc), s = Math.sin(t * this.arc);
        mhX = this.frOldHX * c - this.frOldHY * s;
        mhY = this.frOldHY * c + this.frOldHX * s;
        mhZ = this.frOldHZ + (mhZ - this.frOldHZ) * t;
        const len = Math.sqrt(mhX * mhX + mhY * mhY + mhZ * mhZ) || 1;
        mhX /= len; mhY /= len; mhZ /= len;
      }
    } else {
      if (this.curMode === FLOCK) this.modeTimer[i] = 0;
      if (this.frTurnOn === 1) {
        const ddx = x - this.frTcx;
        const ddy = y - this.frTcy;
        const ddz = z - this.frTcz;
        if (ddx * ddx + ddy * ddy + ddz * ddz > this.frTurnR2) {
          mhX = this.frOldHX; mhY = this.frOldHY; mhZ = this.frOldHZ;
        }
      }
    }
    this.curMhX = mhX;
    this.curMhY = mhY;
    this.curMhZ = mhZ;
  }

  /**
   * Neighbor pass: scan up to `lim` entries from the cell's L1-resident
   * shuffled 27-cell pool starting at `off`, stopping at MAX_NEIGHBORS
   * in-range accepts and accumulating boids + contagion + maxFear in registers.
   * 2-wide unrolled distance checks hide FP latency on modern OoO cores.
   */
  private sampleAndAccumulate(i: number, off: number, lim: number): void {
    const x = this.curX;
    const y = this.curY;
    const z = this.curZ;
    const p2 = this.frPerception2;
    const sepR = this.frSepR;
    const invSepR = this.frInvSepR;
    const invPerc = this.frInvCell;
    const invPerc65 = 0.65 * invPerc;
    const pX = this.poolX;
    const pY = this.poolY;
    const pZ = this.poolZ;
    const pJ = this.poolJ;
    const velPrev = this.velPrev;
    const energyPrev = this.energyPrev;
    const fearPrev = this.fearPrev;
    const swim = this.frSwim === 1;
    const invSpd08 = 0.8 / (this.curSpd > 0.8 ? this.curSpd : 0.8);
    const vxS = this.curVX * invSpd08;
    const vyS = this.curVY * invSpd08;
    const vzS = this.curVZ * invSpd08;

    let sepX = 0, sepY = 0, sepZ = 0;
    let cohX = 0, cohY = 0, cohZ = 0;
    let alnX = 0, alnY = 0, alnZ = 0;
    let alnWeight = 0;
    let found = 0;
    let contagion = 0;
    let bestJ = -1;
    let bestW = 0;
    let maxFear = 0;

    let s = off;
    const pEnd = off + lim;
    const pEnd2 = pEnd - 1;
    for (; s < pEnd2; s += 2) {
      const dx0 = pX[s] - x, dy0 = pY[s] - y, dz0 = pZ[s] - z;
      const d20 = dx0 * dx0 + dy0 * dy0 + dz0 * dz0;
      const dx1 = pX[s + 1] - x, dy1 = pY[s + 1] - y, dz1 = pZ[s + 1] - z;
      const d21 = dx1 * dx1 + dy1 * dy1 + dz1 * dz1;
      if (d20 <= p2 && (d20 > 0 || pJ[s] !== i)) {
        const j = pJ[s];
        const d = Math.sqrt(d20) || 1e-4;
        const invD = 1 / d;
        if (d < sepR) {
          const w = 1 - d * invSepR;
          const inv = w * w * invD;
          sepX -= dx0 * inv; sepY -= dy0 * inv; sepZ -= dz0 * inv;
        }
        cohX += dx0; cohY += dy0; cohZ += dz0;
        const att = swim ? (1 + (vxS * dx0 + vyS * dy0 + vzS * dz0) * invD) * (1 - d * invPerc65) : 1;
        const j3 = j * 3;
        alnX += velPrev[j3] * att; alnY += velPrev[j3 + 1] * att; alnZ += velPrev[j3 + 2] * att;
        alnWeight += att;
        const ej = energyPrev[j];
        if (ej > TUNING.contagiousAbove) {
          const w = (1 - d * invPerc) * (ej - TUNING.contagiousAbove) * INV_CONTAG_SPAN;
          contagion += w;
          if (w > bestW) { bestW = w; bestJ = j; }
        }
        const fj = fearPrev[j];
        if (fj > maxFear) maxFear = fj;
        if (++found === MAX_NEIGHBORS) break;
      }
      if (d21 <= p2 && (d21 > 0 || pJ[s + 1] !== i)) {
        const j = pJ[s + 1];
        const d = Math.sqrt(d21) || 1e-4;
        const invD = 1 / d;
        if (d < sepR) {
          const w = 1 - d * invSepR;
          const inv = w * w * invD;
          sepX -= dx1 * inv; sepY -= dy1 * inv; sepZ -= dz1 * inv;
        }
        cohX += dx1; cohY += dy1; cohZ += dz1;
        const att = swim ? (1 + (vxS * dx1 + vyS * dy1 + vzS * dz1) * invD) * (1 - d * invPerc65) : 1;
        const j3 = j * 3;
        alnX += velPrev[j3] * att; alnY += velPrev[j3 + 1] * att; alnZ += velPrev[j3 + 2] * att;
        alnWeight += att;
        const ej = energyPrev[j];
        if (ej > TUNING.contagiousAbove) {
          const w = (1 - d * invPerc) * (ej - TUNING.contagiousAbove) * INV_CONTAG_SPAN;
          contagion += w;
          if (w > bestW) { bestW = w; bestJ = j; }
        }
        const fj = fearPrev[j];
        if (fj > maxFear) maxFear = fj;
        if (++found === MAX_NEIGHBORS) break;
      }
    }
    if (s < pEnd && found < MAX_NEIGHBORS) {
      const dx0 = pX[s] - x, dy0 = pY[s] - y, dz0 = pZ[s] - z;
      const d20 = dx0 * dx0 + dy0 * dy0 + dz0 * dz0;
      if (d20 <= p2 && (d20 > 0 || pJ[s] !== i)) {
        const j = pJ[s];
        const d = Math.sqrt(d20) || 1e-4;
        const invD = 1 / d;
        if (d < sepR) {
          const w = 1 - d * invSepR;
          const inv = w * w * invD;
          sepX -= dx0 * inv; sepY -= dy0 * inv; sepZ -= dz0 * inv;
        }
        cohX += dx0; cohY += dy0; cohZ += dz0;
        const att = swim ? (1 + (vxS * dx0 + vyS * dy0 + vzS * dz0) * invD) * (1 - d * invPerc65) : 1;
        const j3 = j * 3;
        alnX += velPrev[j3] * att; alnY += velPrev[j3 + 1] * att; alnZ += velPrev[j3 + 2] * att;
        alnWeight += att;
        const ej = energyPrev[j];
        if (ej > TUNING.contagiousAbove) {
          const w = (1 - d * invPerc) * (ej - TUNING.contagiousAbove) * INV_CONTAG_SPAN;
          contagion += w;
          if (w > bestW) { bestW = w; bestJ = j; }
        }
        const fj = fearPrev[j];
        if (fj > maxFear) maxFear = fj;
        found++;
      }
    }

    this.nbSepX = sepX;
    this.nbSepY = sepY;
    this.nbSepZ = sepZ;
    this.nbCohX = cohX;
    this.nbCohY = cohY;
    this.nbCohZ = cohZ;
    this.nbAlnX = alnX;
    this.nbAlnY = alnY;
    this.nbAlnZ = alnZ;
    this.nbAlnWeight = alnWeight;
    this.nbFound = found;
    this.nbContagion = contagion;
    this.nbBestJ = bestJ;
    this.nbMaxFear = maxFear;
  }

  /** Excitable medium: catch fire from glowing neighbors (refract ticked in update()). */
  private exciteMedium(i: number): void {
    const contagion = this.nbContagion;
    const bestJ = this.nbBestJ;
    if (
      bestJ >= 0 &&
      this.fired[i] === 0 &&
      this.refract[i] <= 0 &&
      this.energy[i] < TUNING.contagiousAbove
    ) {
      const p = 1 - Math.exp(
        -contagion * this.params.transmission * CPU_TRANSMISSION_SCALE * this.frDt,
      );
      // Inherit the igniter's epicenter — the whole cascade stays one bubble.
      if (Math.random() < p) {
        this.igniteIndex(
          i,
          false,
          this.pulsePrev[bestJ * 3],
          this.pulsePrev[bestJ * 3 + 1],
          this.pulsePrev[bestJ * 3 + 2],
          this.pulseSignPrev[bestJ],
        );
        // igniteIndex kicks this.vel; the velocity being built would
        // overwrite it at integration (v3 lost every contagion kick that
        // way).
        const i3 = i * 3;
        const nvx = this.vel[i3];
        const nvy = this.vel[i3 + 1];
        const nvz = this.vel[i3 + 2];
        this.curVX = nvx;
        this.curVY = nvy;
        this.curVZ = nvz;
        this.curSpd = Math.sqrt(nvx * nvx + nvy * nvy + nvz * nvz);
      }
    }
  }

  /**
   * Fear: wears off over time, spreads from panicked neighbors. Then the
   * predator's proximity, and the commitment to return.
   */
  private fearAndThreat(i: number): void {
    const fear = this.fear;
    const pointerOn = this.frPointerOn === 1;
    const maxFear = this.nbMaxFear;
    const prevFear = fear[i];
    if (!pointerOn && maxFear === 0 && prevFear === 0) {
      this.curFear = 0;
      this.curThreatNear = 0;
      this.curPredFall = 0;
      this.curInFlight = 0;
      return;
    }
    const x = this.curX;
    const y = this.curY;
    const z = this.curZ;

    let fearI = prevFear * this.frFearDecayF;
    if (maxFear * TUNING.fearSpreadCeiling > fearI) {
      fearI += (maxFear * TUNING.fearSpreadCeiling - fearI) * this.frFearSpreadDt;
    }
    fear[i] = fearI < 0.005 ? 0 : fearI;
    if (fearI < 0.005) fearI = 0;

    // Predator proximity, depth-squashed, measured against the lead point
    // (needed before steering: fear means scatter while the threat is
    // close, regroup once it's gone). uNorm is "how deep into the danger
    // zone" (1 = its edge).
    let pdx = 0, pdy = 0, pdz = 0, pd = 1e9, uNorm = 1e9;
    if (pointerOn) {
      pdx = x - this.frTpx;
      pdy = y - this.frTpy;
      pdz = z - this.frTpz;
      const pdzS = pdz * 0.45;
      pd = Math.sqrt(pdx * pdx + pdy * pdy + pdzS * pdzS) || 1e-4;
      // Each fish has its own zone radius so the hollow is never a clean
      // circle: a static per-fish jitter (0.75-1.25x) and an upstream
      // stretch (a fish swimming toward the predator shies off up to 60%
      // earlier). A real vacuole is a teardrop against the flow.
      const vx = this.curVX;
      const vy = this.curVY;
      const vz = this.curVZ;
      const spd0 = this.curSpd;
      const toward =
        spd0 > 0.2 ? Math.max(0, -(vx * pdx + vy * pdy + vz * pdz) / (spd0 * pd)) : 0;
      uNorm = pd / (this.frMouseR * (0.75 + 0.5 * this.curSeed) * (1 + 0.6 * toward));
    }
    const threatNear = uNorm < this.frThreatBand;
    // Bite moves the falloff's inner edge out: nothing until a fish is
    // close, then the full bolt. Bite 0 is v3's u*u*(3-2u) exactly.
    const predFall = pointerOn && uNorm < 1 ? 1 - smoothstep(this.frBite, 1, uNorm) : 0;
    // Flight: fear above 1 - flight keeps a fish bolting past the threat
    // band, so hit fish (and those panic spread infects) stream out of
    // the school before regrouping. Needs the pointer for a direction.
    const flight = this.frFlight;
    const inFlight = flight > 0.001 && pointerOn && fearI > 1 - flight;

    // After a strike, far-flung survivors commit to returning: RETURN mode
    // persists until they actually reach the shoal, outliving the fear
    // itself (takes effect next frame).
    if (this.curMode === FLOCK && fearI > 0.12 && !threatNear && !inFlight) {
      const hx = x - this.frCenX;
      const hy = y - this.frCenY;
      const hz = z - this.frCenZ;
      const breatheR = this.frBreatheR;
      if (hx * hx + hy * hy + hz * hz > breatheR * breatheR * 0.72) {
        this.mode[i] = RETURN;
        this.modeTimer[i] = 30;
      }
    }

    this.curFear = fearI;
    this.curPdx = pdx;
    this.curPdy = pdy;
    this.curPdz = pdz;
    this.curPd = pd;
    this.curUNorm = uNorm;
    this.curThreatNear = threatNear ? 1 : 0;
    this.curPredFall = predFall;
    this.curInFlight = inFlight ? 1 : 0;
  }

  /**
   * Steering forces, part 1: the speed to steer for, separation and the
   * collision pushout. Starts the steering sum.
   */
  private steerSeparation(i: number): void {
    const energy = this.energy;
    const fearI = this.curFear;
    let ax = 0, ay = 0, az = 0;
    // Lifts the hard speed cap for the herd and rally rushes; 0 = v3.
    this.curRallyBoost = 0;
    let pkX = 0, pkY = 0, pkZ = 0;
    const maxSpeed =
      this.frMaxSpeedBase *
      this.curSpdF *
      (1 + energy[i] * TUNING.energySpeedBoost + fearI * TUNING.fearSpeedBoost);

    // During an inburst, lit particles allow the crowd to condense —
    // when the flash fades, separation snaps back and the bubble pops.
    const relaxMul =
      this.pulseSign[i] < 0 ? 1 - Math.min(1, energy[i]) * TUNING.inburstSepRelax : 1;

    if (this.nbFound > 0) {
      // Separation (all modes — personal space is universal)
      const sepX = this.nbSepX;
      const sepY = this.nbSepY;
      const sepZ = this.nbSepZ;
      const sl2 = sepX * sepX + sepY * sepY + sepZ * sepZ;
      if (sl2 > 1e-10) {
        const invSl = maxSpeed / Math.sqrt(sl2);
        const sepW = this.frSepW;
        let sx = sepX * invSl - this.curVX;
        let sy = sepY * invSl - this.curVY;
        let sz = sepZ * invSl - this.curVZ;
        const sm2 = sx * sx + sy * sy + sz * sz;
        if (sm2 > MAX_FORCE2) {
          const f = MAX_FORCE / Math.sqrt(sm2);
          sx *= f; sy *= f; sz *= f;
        }
        const swr = sepW * relaxMul;
        ax += sx * swr;
        ay += sy * swr;
        az += sz * swr;
      }

      // Collision pushout: precomputed pairwise in computeCollisions().
      if (this.curThreatNear === 0 && this.frSepClamp > 0) {
        const k = this.frSepClamp * relaxMul * (1 - fearI);
        pkX = this.hpXArr[i] * k;
        pkY = this.hpYArr[i] * k;
        pkZ = this.hpZArr[i] * k;
      }
    }

    this.curMaxSpeed = maxSpeed;
    this.curAX = ax;
    this.curAY = ay;
    this.curAZ = az;
    this.curPkX = pkX;
    this.curPkY = pkY;
    this.curPkZ = pkZ;
  }

  /** Steering forces, part 2: cohesion and alignment. */
  private steerCohesionAlignment(): void {
    const found = this.nbFound;
    if (!(found > 0)) return;
    const m = this.curMode;
    const social = this.curSocial;
    const fearI = this.curFear;
    const maxSpeed = this.curMaxSpeed;
    const vx = this.curVX;
    const vy = this.curVY;
    const vz = this.curVZ;
    let ax = this.curAX, ay = this.curAY, az = this.curAZ;

    // Wanderers cohere too, so a recruited group peels off as a
    // sub-school instead of dust; away from the cloud their only
    // neighbors are each other, so they can still leave it.
    if (m === FLOCK || m === WANDER) {
      const shape = this.frShape;
      // Cohesion — nbCohX/Y/Z hold summed relative offsets (dx, dy, dz).
      const invFound = 1 / found;
      let tx = this.nbCohX * invFound;
      let ty = this.nbCohY * invFound;
      // Sheet: pull harder toward the neighbors' depth. x1 at 0.
      let tz = this.nbCohZ * invFound * (1 + 2 * this.frSheet);
      // Shape: anisotropic before arrival damping, so damping still
      // governs the body and the stretch is a gain, not a spring.
      if (shape >= 0.001) {
        if (this.frSwim === 1) shapeAniso(tx, ty, tz, this.curMhX, this.curMhY, this.curMhZ, shape);
        else shapeAniso(tx, ty, tz, this.frHeadX, this.frHeadY, this.frHeadZ, shape);
        tx = ANISO[0]; ty = ANISO[1]; tz = ANISO[2];
      }
      const tl2 = tx * tx + ty * ty + tz * tz;
      if (tl2 > 1e-10) {
        const tl = Math.sqrt(tl2);
        const arrive = maxSpeed * Math.min(1, tl * this.frInvArriveR);
        const invTl = arrive / tl;
        tx = tx * invTl - vx;
        ty = ty * invTl - vy;
        tz = tz * invTl - vz;
        const c2 = tx * tx + ty * ty + tz * tz;
        if (c2 > MAX_FORCE2) {
          const f = MAX_FORCE / Math.sqrt(c2);
          tx *= f; ty *= f; tz *= f;
        }
        // Threat close (or in flight): panic scatters the shoal. Threat
        // gone: fear flips into an urgent drive to get back to the group.
        const threatNear = this.curThreatNear === 1;
        const inFlight = this.curInFlight === 1;
        let coh = this.frCohBase * social;
        if ((threatNear && fearI > 0.01) || inFlight) {
          coh *= 1 - fearI * 0.6;
        } else if (fearI > 0.08) {
          // sqrt keeps the regroup urge alive — but not into the tail,
          // or the shoal slowly packs itself into a center clump.
          coh *= 1 + Math.sqrt(fearI) * this.frRegroup08;
        }
        ax += tx * coh;
        ay += ty * coh;
        az += tz * coh;
      }
    }

    // Alignment — match the neighbors' heading at their actual pace
    // (normalizing to maxSpeed would make an idle swarm race around).
    // Every mode, so a wander group swims as one body.
    const invAlnW = 1 / this.nbAlnWeight;
    let mx = this.nbAlnX * invAlnW;
    let my = this.nbAlnY * invAlnW;
    let mz = this.nbAlnZ * invAlnW;
    const ml2 = mx * mx + my * my + mz * mz;
    if (ml2 > 1e-10) {
      const ml = Math.sqrt(ml2);
      const match = Math.min(maxSpeed, ml * 1.15);
      const invMl = match / ml;
      mx = mx * invMl - vx;
      my = my * invMl - vy;
      mz = mz * invMl - vz;
      const mm2 = mx * mx + my * my + mz * mz;
      if (mm2 > MAX_FORCE2) {
        const f = MAX_FORCE / Math.sqrt(mm2);
        mx *= f; my *= f; mz *= f;
      }
      // ...but a fleeing (or turning) school moves as one.
      const aln = this.frAlnBase * social * (1 + fearI * 0.8);
      ax += mx * aln;
      ay += my * aln;
      az += mz * aln;
    }

    this.curAX = ax;
    this.curAY = ay;
    this.curAZ = az;
  }

  /** School collective drive + ambient flow/swirl/jitter + sheet flattening. */
  private ambientAndDrive(i: number): void {
    const x = this.curX;
    const y = this.curY;
    const z = this.curZ;
    let ax = this.curAX, ay = this.curAY, az = this.curAZ;
    const m = this.curMode;

    const driveW = this.frDriveW;
    if (m === FLOCK && driveW > 0.01) {
      const want = this.frMaxSpeedBase * this.curSpdF * this.frDirSpeed;
      let wx = this.curMhX * want - this.curVX;
      let wy = this.curMhY * want - this.curVY;
      let wz = this.curMhZ * want - this.curVZ;
      const wl2 = wx * wx + wy * wy + wz * wz;
      if (wl2 > MAX_FORCE2) {
        const f = MAX_FORCE / Math.sqrt(wl2);
        wx *= f; wy *= f; wz *= f;
      }
      const w = driveW * (0.7 + 0.3 * this.curSocial);
      ax += wx * w;
      ay += wy * w;
      az += wz * w;
    }

    const flowS = this.frFlowS;
    if (flowS > 0) {
      const kx = this.frKx * x;
      const ky = this.frKy * y;
      const kz = this.frKz * z;
      ax += Math.sin(ky + this.frFt) * Math.cos(kz - this.frFt07) * flowS;
      ay += Math.sin(kz + this.frFt11) * Math.cos(kx + this.frFt06) * flowS;
      az += Math.sin(kx - this.frFt08) * Math.cos(ky + this.frFt05) * this.frFlowSZ;
    }
    const swirl = this.frSwirl;
    if (swirl > 0) {
      const k = swirl / (Math.sqrt(x * x + z * z) + 1);
      ax += -z * k;
      az += x * k;
    }
    const jitXY = this.frJitXY;
    if (jitXY > 0) {
      // sin(t*w + seed*k) = sin(t*w)*cos(seed*k) + cos(t*w)*sin(seed*k)
      ax += (this.frSinT1 * this.jCos1[i] + this.frCosT1 * this.jSin1[i]) * jitXY;
      ay += (this.frSinT2 * this.jCos2[i] + this.frCosT2 * this.jSin2[i]) * jitXY;
      az += (this.frSinT3 * this.jCos3[i] + this.frCosT3 * this.jSin3[i]) * this.frJitZ;
    }
    const sheet = this.frSheet;
    if (sheet > 0.001 && (m === FLOCK || m === WANDER)) {
      az += (this.frCenZ - z) * (sheet * 6) - this.curVZ * (sheet * 2);
    }

    this.curAX = ax;
    this.curAY = ay;
    this.curAZ = az;
  }

  /** Mode behaviors: flock (flockHome), wander, return. */
  private modeBehavior(i: number): void {
    const m = this.curMode;
    if (m === FLOCK) {
      this.flockHome();
      return;
    }
    const P = this.params;
    const dt = this.frDt;
    const x = this.curX;
    const y = this.curY;
    const z = this.curZ;
    const fearI = this.curFear;
    const modeTimer = this.modeTimer;
    let ax = this.curAX, ay = this.curAY, az = this.curAZ;

    if (m === WANDER) {
      const i3 = i * 3;
      const rCenter = Math.sqrt(x * x + y * y + z * z);
      modeTimer[i] -= dt;
      ax += this.wanderDir[i3] * P.wanderPull * 3.2;
      ay += this.wanderDir[i3 + 1] * P.wanderPull * 3.2;
      az += this.wanderDir[i3 + 2] * P.wanderPull * 3.2;
      // Far wall only — wanderers may leave the cloud, not the scene.
      const farR = this.frFarR;
      if (rCenter > farR) {
        const over = rCenter - farR;
        const k = (over * over * 0.3) / rCenter;
        ax += -x * k;
        ay += -y * k;
        az += -z * k;
      }
      // Time's up — or a frightened wanderer gives up and heads home.
      if (modeTimer[i] <= 0 || fearI > 0.35) {
        this.mode[i] = RETURN;
        modeTimer[i] = 30;
      }
    } else {
      // RETURN — home in on the swarm centroid.
      modeTimer[i] -= dt;
      const hx = this.frCenX - x;
      const hy = this.frCenY - y;
      const hz = this.frCenZ - z;
      const hd = Math.sqrt(hx * hx + hy * hy + hz * hz) || 1;
      ax += (hx / hd) * P.returnPull * 3.5;
      ay += (hy / hd) * P.returnPull * 3.5;
      az += (hz / hd) * P.returnPull * 3.5;
      // Release at the rim — arriving at dead center would clump it.
      if (hd < P.containRadius * 0.95 || modeTimer[i] <= 0) {
        this.mode[i] = FLOCK;
        modeTimer[i] = 0;
        // A soft rejoining glow (below the contagion threshold).
        if (this.energy[i] < 0.5) this.energy[i] = 0.5;
      }
    }

    this.curAX = ax;
    this.curAY = ay;
    this.curAZ = az;
  }

  /** The flock mode: roam anchor, recentering, selfish herd, wall, mill. */
  private flockHome(): void {
    const x = this.curX;
    const y = this.curY;
    const z = this.curZ;
    let ax = this.curAX, ay = this.curAY, az = this.curAZ;

    // Soft anchor plus group recentering, both chasing the roam target.
    const hx = x - this.frRoamX;
    const hy = y - this.frRoamY;
    const hz = z - this.frRoamZ;
    let anX = -hx * 0.02, anY = -hy * 0.02, anZ = -hz * 0.02;
    // The resting body elongates too: same anisotropy on the anchor.
    const shape = this.frShape;
    const swim = this.frSwim === 1;
    if (shape >= 0.001) {
      if (swim) shapeAniso(anX, anY, anZ, this.curMhX, this.curMhY, this.curMhZ, shape);
      else shapeAniso(anX, anY, anZ, this.frHeadX, this.frHeadY, this.frHeadZ, shape);
      anX = ANISO[0]; anY = ANISO[1]; anZ = ANISO[2];
    }
    ax += anX + this.frReCenterX;
    ay += anY + this.frReCenterY;
    az += anZ + this.frReCenterZ;
    // Selfish herd: every fish wants deeper into the school; rel² makes
    // edge fish rush and core fish idle. No arrival damping on purpose:
    // separation and crowd dim push back, and that standoff is the pulse.
    if (this.frHerd > 0.001) {
      const hvx = this.frHcX - x;
      const hvy = this.frHcY - y;
      const hvz = this.frHcZ - z;
      const hdc2 = hvx * hvx + hvy * hvy + hvz * hvz;
      if (hdc2 > 0.09) {
        const hdc = Math.sqrt(hdc2);
        const rel = Math.min(2, hdc * this.frInvHerdRef);
        const g = (this.frHerdScale * rel * rel) / hdc;
        if (swim) {
          const run = this.frHerdRun * (1 - this.curFear);
          shapeAniso(hvx, hvy, hvz, this.curMhX, this.curMhY, this.curMhZ, run);
          ax += ANISO[0] * g;
          ay += ANISO[1] * g;
          az += ANISO[2] * g;
        } else {
          ax += hvx * g;
          ay += hvy * g;
          az += hvz * g;
        }
      }
      // An alarm collapse lifts the speed cap so the rush in is
      // visible. Nothing at herdGain 1 (every mood but contract).
      if (this.frHerdBoost > this.curRallyBoost) this.curRallyBoost = this.frHerdBoost;
    }
    const rHome2 = hx * hx + hy * hy + hz * hz;
    if (rHome2 > this.frBreatheR2) {
      const rHome = Math.sqrt(rHome2);
      const over = rHome - this.frBreatheR;
      const k = (over * over * 0.16) / rHome;
      ax += -hx * k;
      ay += -hy * k;
      az += -hz * k;
    }
    // Fish mill: coherent rotation around the shoal's own center.
    const millF = this.frMillF;
    if (millF > 0.01) {
      const mvx = x - this.frCenX;
      const mvy = y - this.frCenY;
      const mr = Math.sqrt(mvx * mvx + mvy * mvy) + 0.5;
      ax += (-mvy / mr) * millF;
      ay += (mvx / mr) * millF;
    }

    this.curAX = ax;
    this.curAY = ay;
    this.curAZ = az;
  }

  /**
   * The escape heading from the predator (into escX/Y/Z): radial, or
   * around a slow predator with evade on.
   */
  private escapeHeading(): void {
    const pdx = this.curPdx;
    const pdy = this.curPdy;
    const pdz = this.curPdz;
    const pd = this.curPd;
    let fdx = pdx / pd;
    let fdy = pdy / pd;
    let fdz = pdz / pd;
    // Evade around a slow predator: blend the radial escape toward the
    // fish's own sideways momentum, so the hollow is a ring of fish
    // sliding past rather than a static shell. Radial at evade 0.
    if (this.frEvOn === 1 && this.frPvm <= 1.5) {
      const evade = this.frEvade;
      const vx = this.curVX;
      const vy = this.curVY;
      const vz = this.curVZ;
      const pl = Math.max(Math.sqrt(pdx * pdx + pdy * pdy + pdz * pdz), 1e-6);
      const erx = pdx / pl;
      const ery = pdy / pl;
      const erz = pdz / pl;
      const vr = vx * erx + vy * ery + vz * erz;
      let tgx = vx - erx * vr;
      let tgy = vy - ery * vr;
      let tgz = vz - erz * vr;
      let tl = Math.sqrt(tgx * tgx + tgy * tgy + tgz * tgz);
      if (tl < 0.15) {
        // Barely moving sideways: pick a side per fish so both occur.
        const side = this.curSeed > 0.5 ? 1 : -1;
        tgx = -ery * side;
        tgy = erx * side;
        tgz = 0;
        tl = Math.sqrt(tgx * tgx + tgy * tgy);
      }
      // tl ~ 0 only when the predator is straight along z; stay radial.
      if (tl > 1e-5) {
        const ex = erx * (1 - 0.6 * evade) + (tgx / tl) * (1.2 * evade);
        const ey = ery * (1 - 0.6 * evade) + (tgy / tl) * (1.2 * evade);
        const ez = erz * (1 - 0.6 * evade) + (tgz / tl) * (1.2 * evade);
        const el = Math.max(Math.sqrt(ex * ex + ey * ey + ez * ez), 1e-6);
        fdx = ex / el;
        fdy = ey / el;
        fdz = ez / el;
      }
    }
    this.escX = fdx;
    this.escY = fdy;
    this.escZ = fdz;
  }

  /**
   * Pointer: a predator to escape. Not a radial force field: threatened
   * particles pick an escape heading and are steered to *swim* along it —
   * turning tail like fish. When the predator is moving, the heading parts
   * sideways around its line of travel and drops behind it: the fountain
   * maneuver.
   */
  private pointerEscape(i: number): void {
    if (this.frPointerOn === 0) return;
    const P = this.params;
    this.escapeHeading();
    const fdx = this.escX;
    const fdy = this.escY;
    const fdz = this.escZ;
    const threatNear = this.curThreatNear === 1;
    let fearI = this.curFear;
    let ax = this.curAX, ay = this.curAY, az = this.curAZ;

    if (this.curUNorm < 1) {
      const fall = this.curPredFall;

      let ex = fdx;
      let ey = fdy;
      let ez = fdz;
      if (this.frPvm > 1.5) {
        const vhx = this.frVhx;
        const vhy = this.frVhy;
        const vhz = this.frVhz;
        // Sideways component of the radial escape, relative to the
        // predator's heading.
        const along = ex * vhx + ey * vhy + ez * vhz;
        let sx = ex - along * vhx;
        let sy = ey - along * vhy;
        let sz = ez - along * vhz;
        let sl = Math.sqrt(sx * sx + sy * sy + sz * sz);
        if (sl < 0.15) {
          // Dead ahead on the path — dodge to a stable side.
          sx = -vhy;
          sy = vhx;
          sz = 0;
          sl = Math.sqrt(sx * sx + sy * sy) || 1;
        }
        sx /= sl;
        sy /= sl;
        sz /= sl;
        // Part sideways, drift back relative to its travel: fountain.
        ex = ex * 0.45 + sx - vhx * 0.35;
        ey = ey * 0.45 + sy - vhy * 0.35;
        ez = ez * 0.45 + sz - vhz * 0.35;
        const el = Math.sqrt(ex * ex + ey * ey + ez * ez) || 1;
        ex /= el;
        ey /= el;
        ez /= el;
      }

      // Steer toward swimming at panic speed along the escape heading.
      const maxSpeed = this.curMaxSpeed;
      let stx = ex * maxSpeed - this.curVX;
      let sty = ey * maxSpeed - this.curVY;
      let stz = ez * maxSpeed - this.curVZ;
      const stl = Math.sqrt(stx * stx + sty * sty + stz * stz) || 1;
      const force = P.repelForce * fall * (1 + this.frSplashBoost);
      ax += (stx / stl) * force;
      ay += (sty / stl) * force;
      az += (stz / stl) * force * 0.6;

      // Contact with the predator instills lasting fear.
      if (fall > fearI) this.fear[i] = fearI = fall;

      // Fast movement excites the swarm → cascades bursting away
      // from the predator's bow like a wake.
      const igniteRate = this.frIgniteRate;
      if (igniteRate > 0.05 && this.fired[i] === 0 && this.refract[i] <= 0) {
        if (Math.random() < igniteRate * fall * this.frDt) {
          this.igniteIndex(i, false, this.frTpx, this.frTpy, this.frTpz, 1);
          const i3 = i * 3;
          this.curVX = this.vel[i3];
          this.curVY = this.vel[i3 + 1];
          this.curVZ = this.vel[i3 + 2];
        }
      }
    }
    // Frightened particles keep swimming away even outside the radius —
    // but only while the threat is still close; regrouping takes over
    // the moment it is not.
    if (fearI > 0.02 && threatNear) {
      const flee = P.fleeForce * fearI;
      ax += fdx * flee;
      ay += fdy * flee;
      az += fdz * flee * 0.35;
    }
    // In flight past the threat band: keep bolting, weaker at low
    // flight so the carry-out grows with the slider.
    if (this.curInFlight === 1 && !threatNear) {
      const flee = P.fleeForce * fearI * (0.35 + 0.65 * this.frFlight);
      const pd = this.curPd;
      ax += (this.curPdx / pd) * flee;
      ay += (this.curPdy / pd) * flee;
      az += (this.curPdz / pd) * flee * 0.35;
    }

    this.curFear = fearI;
    this.curAX = ax;
    this.curAY = ay;
    this.curAZ = az;
  }

  /**
   * Regroup urgency: still afraid but the threat is out of range — swim
   * straight back to the shoal (works with the pointer gone too). Only
   * particles still *outside* the shoal body are pulled home — once
   * inside, the urge releases so the center doesn't clump. Waits until
   * flight has burned off.
   */
  private regroup(): void {
    const fearI = this.curFear;
    if (fearI > 0.02 && this.curThreatNear === 0 && this.curInFlight === 0) {
      const P = this.params;
      const x = this.curX;
      const y = this.curY;
      const z = this.curZ;
      let ax = this.curAX, ay = this.curAY, az = this.curAZ;
      const hx = this.frHcX - x;
      const hy = this.frHcY - y;
      const hz = this.frHcZ - z;
      const hd = Math.sqrt(hx * hx + hy * hy + hz * hz);
      if (hd > P.containRadius * 0.75) {
        const g = (P.regroup * 3.2 * Math.sqrt(fearI)) / hd;
        ax += hx * g;
        ay += hy * g;
        az += hz * g;
      }
      // Rally: frightened fish want the school's center, not its edge.
      // No distance gate and no arrival damping, so they overshoot
      // through the center; separation and crowd dim absorb the pile-up.
      const rally = this.frRally;
      if (rally > 0.001 && hd > 0.5) {
        const g = (P.regroup * 3.2 * Math.sqrt(fearI) * rally * 1.5) / hd;
        ax += hx * g;
        ay += hy * g;
        az += hz * g;
        this.curRallyBoost = Math.max(this.curRallyBoost, rally * Math.sqrt(fearI));
      }
      this.curAX = ax;
      this.curAY = ay;
      this.curAZ = az;
    }
  }

  /**
   * Bubble pulse: sustained radial push from the cascade epicenter,
   * outward for a burst (+1), inward for a collapse (-1).
   */
  private bubblePulse(i: number): void {
    const P = this.params;
    const ei = this.energy[i];
    if (ei > 0.12 && P.kick > 0) {
      const i3 = i * 3;
      const pulse = this.pulse;
      const rx = this.curX - pulse[i3];
      const ry = this.curY - pulse[i3 + 1];
      const rz = this.curZ - pulse[i3 + 2];
      const rd = Math.sqrt(rx * rx + ry * ry + rz * rz);
      if (rd > 0.25) {
        // Collapses need extra gain to beat the crowd pressure.
        const gain =
          this.pulseSign[i] > 0 ? TUNING.radialGainOut : TUNING.radialGainIn;
        const f = (this.pulseSign[i] * ei * P.kick * gain) / rd;
        this.curAX += rx * f;
        this.curAY += ry * f;
        this.curAZ += rz * f * 0.7;
      }
    }
  }

  /** Burst-and-glide gait: thrust, then coast. */
  private gaitStep(i: number): void {
    if (this.frGaitOn === 0) return;
    const gaitClock = this.gaitClock;
    const before = gaitClock[i];
    const after = before - this.frDtGait;
    const duration = GPU_TUNING.strokeDuration;
    const swim = this.frSwim === 1;
    // ~85% of fish are coasting past the stroke window: skip smoothstep entirely.
    if (after >= duration) {
      gaitClock[i] = after;
      return;
    }
    gaitClock[i] = after <= 0 ? 0.35 + Math.random() * 1.1 + (swim ? after : 0) : after;
    const stroke = swim
      ? smoothstep(0, duration, before) - smoothstep(0, duration, after)
      : after <= 0 ? 1 : 0;
    if (stroke > 0) {
      let vx = this.curVX;
      let vy = this.curVY;
      let vz = this.curVZ;
      const mhX = this.curMhX;
      const mhY = this.curMhY;
      const mhZ = this.curMhZ;
      const sp = this.curSpd;
      const blend = this.curMode === FLOCK ? this.frDirSpeed * 1.2 : 0.2;
      const dxT = (sp > 0.2 ? vx / sp : mhX) + mhX * blend;
      const dyT = (sp > 0.2 ? vy / sp : mhY) + mhY * blend;
      const dzT = (sp > 0.2 ? vz / sp : mhZ) + mhZ * blend;
      const dl = Math.sqrt(dxT * dxT + dyT * dyT + dzT * dzT) || 1;
      const imp = this.frGaitBase * this.curSpdF * (this.frGaitDir + this.curFear * 0.7);
      const s = (imp * stroke) / dl;
      vx += dxT * s;
      vy += dyT * s;
      vz += dzT * s * 0.7;
      this.curVX = vx;
      this.curVY = vy;
      this.curVZ = vz;
      const crest = before > 0.5 * duration && after <= 0.5 * duration;
      if (imp > 0.35 && (!swim || crest)) {
        const g = imp * (swim ? 0.32 : 0.5);
        if (g > this.glow[i]) this.glow[i] = g;
      }
    }
  }

  /** Integrate velocity/position, update shear glow, decay flash, and accumulate school sums. */
  private integrateAndBookkeep(i: number): void {
    const i3 = i * 3;
    const dt = this.frDt;
    const dragF = this.frDragF;
    const ax = this.curAX;
    const ay = this.curAY;
    const az = this.curAZ;
    let vx = (this.curVX + (ax + this.curPkX) * dt) * dragF;
    let vy = (this.curVY + (ay + this.curPkY) * dt) * dragF;
    let vz = (this.curVZ + (az + this.curPkZ) * dt) * dragF;

    const sp2 = vx * vx + vy * vy + vz * vz;
    const cap =
      this.curMaxSpeed * (1 + 0.8 * this.curRallyBoost) *
      (this.curMode === WANDER ? 0.85 : 1) + 0.4;
    if (sp2 > cap * cap) {
      const f = cap / Math.sqrt(sp2);
      vx *= f; vy *= f; vz *= f;
    }

    const nx = this.curX + vx * dt;
    const ny = this.curY + vy * dt;
    const nz = this.curZ + vz * dt;
    const vel = this.vel;
    const pos = this.pos;
    vel[i3] = vx;
    vel[i3 + 1] = vy;
    vel[i3 + 2] = vz;
    pos[i3] = nx;
    pos[i3 + 1] = ny;
    pos[i3 + 2] = nz;

    // Shear-triggered luminescence with the soft knee (HANDOFF §4.6).
    const a2 = ax * ax + ay * ay + az * az;
    const gTarget =
      a2 <= GLOW_KNEE2 ? 0 : Math.min(1, (Math.sqrt(a2) - TUNING.glowKnee) * TUNING.glowGain);
    const glow = this.glow;
    glow[i] += (gTarget - glow[i]) * this.frGlowK;

    // Flash decay & refractory bookkeeping.
    const energy = this.energy;
    let e = energy[i] * this.frEnergyDecay;
    if (e < 0.005) e = 0;
    energy[i] = e;
    if (this.fired[i] === 1 && e < TUNING.flashEndsBelow) {
      this.fired[i] = 0;
      this.refract[i] = this.frRefractory;
    }

    // School-wide sums (centroid, spread about last frame's centroid, mean fear).
    this.sumFear += this.curFear;
    if (this.mode[i] === FLOCK) {
      this.sumCX += nx;
      this.sumCY += ny;
      this.sumCZ += nz;
      this.sumCN++;
      const sx = nx - this.frCenX;
      const sy = ny - this.frCenY;
      const sz = nz - this.frCenZ;
      this.sumSpread += sx * sx + sy * sy + sz * sz;
    }
  }

  // ---- Frame wrap-up ----

  /** School-wide stats, crowd dim, uniforms and uploads. */
  private endFrame(): void {
    const P = this.params;
    const cNum = this.sumCN;
    // Centroid used next frame by returning wanderers.
    if (cNum > 0) {
      this.centroidX = this.sumCX / cNum;
      this.centroidY = this.sumCY / cNum;
      this.centroidZ = this.sumCZ / cNum;
      this.rmsRadius = Math.sqrt(this.sumSpread / cNum);
    } else {
      this.centroidX = this.centroidY = this.centroidZ = 0;
    }
    this.meanFear = this.sumFear / Math.max(1, this.count);

    this.updateCrowdFade(this.frDt);

    // Push cheap uniforms every frame so panel tweaks apply instantly.
    const u = this.material.uniforms;
    u.uTime.value = this.frT;
    u.uSize.value = P.particleSize;
    u.uOpacity.value = P.opacity * this.opacityScale;
    u.uFlashBright.value = P.flashBrightness;
    u.uTwinkle.value = P.twinkle;
    u.uStretch.value = P.stretch;
    u.uSwim.value = P.swim ? 1 : 0;
    u.uFlashSize.value = P.flashSize ?? 0.45;
    u.uMotionGlow.value = P.motionGlow;

    const attrs = this.geometry.attributes;
    this.markLive(attrs.position as THREE.BufferAttribute);
    this.markLive(attrs.aEnergy as THREE.BufferAttribute);
    this.markLive(attrs.aGlow as THREE.BufferAttribute);
    this.markLive(attrs.aVel as THREE.BufferAttribute);
  }

  /**
   * Queue an upload of the live fish only: the dormant tail isn't drawn.
   * Cleared first, because the harness steps many frames per render and
   * three.js keeps every queued range until the next upload.
   */
  private markLive(attr: THREE.BufferAttribute): void {
    attr.clearUpdateRanges();
    attr.addUpdateRange(0, this.count * attr.itemSize);
    attr.needsUpdate = true;
  }

  setPixelRatio(dpr: number): void {
    this.material.uniforms.uDpr.value = Math.min(dpr, 2);
  }

  dispose(): void {
    this.scene.remove(this.points);
    this.geometry.dispose();
    this.material.dispose();
  }
}
