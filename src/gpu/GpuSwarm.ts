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
import { baseStops, flashFromBase, hexToRgb, mulberry32 } from "../color";
import { SNAPSHOT_VERSION, type Snapshot, type SwarmSystem } from "../system";
import { SchoolDirector, type Vec3 } from "../director";
import { startSwimming, turnOrigin } from "../swim";
import { SwarmCamera } from "./camera";
import {
  FINE_CELLS,
  SCAN_BLOCKS_COARSE,
  SCAN_BLOCKS_FINE,
  U_VEC4S,
  WGSL_GRID,
  WGSL_REDUCE,
  WGSL_RESOLVE,
  WGSL_SCAN,
  WGSL_SIM,
  WGSL_UTIL,
} from "./wgsl-sim";
import { profileStages, type ProfileOptions, type StageReport } from "./profile";
import { GpuRenderer } from "./renderer";

// Event kinds — mirror the EV_* constants in wgsl-sim.ts.
const EV_BURST = 1;
const EV_STARTLE = 2;
const EV_VANGUARD = 3;
const EV_WANDER = 4;
const EV_SCATTER = 5;
const EV_IGNITE = 6;
const EV_STRIKE = 7;
const EV_SHIVER = 8;

const D = TUNING.gridDim;
const CELLS = D * D * D;
const MAX_EVENTS = GPU_TUNING.maxEvents;
const EVENT_STRIDE = 16; // floats/u32s per event (4 × vec4)
const WG = GPU_TUNING.workgroupSize;
const REDUCE_WGS = 64;
/** Clears the lure's per-frame count of curious fish. */
const LURE_POP_ZERO = new Uint32Array(1);

/** Preserve the chance of no event over the same elapsed simulation time.
 * The click effects were tuned at 60 Hz. Compute once per frame on the host. */
function stepChance(at60Hz: number, dt: number): number {
  return 1 - (1 - at60Hz) ** (60 * dt);
}

interface PendingEvent {
  kind: number;
  index?: number;
  needsResolve?: boolean;
  center?: [number, number, number];
  radius?: number;
  dir?: [number, number, number];
  sign?: number;
  misc?: [number, number, number, number];
}

/** Full sim state pulled back to the host — the harness's window in. */
export interface GpuStateSnapshot {
  pos: Float32Array;
  vel: Float32Array;
  energy: Float32Array;
  glow: Float32Array;
  fear: Float32Array;
  pulse: Float32Array;
  pulseSign: Float32Array;
  mode: Uint8Array;
  pointer: Vec3;
}

/**
 * The GPU rewrite of the living school. Same four behavior layers as the
 * CPU reference; the split follows docs/HANDOFF-GPU.md §2.2: the swarm director
 * (a handful of scalars) stays host-side, every per-particle quantity lives
 * in GPU storage buffers, and host→swarm interventions travel through a
 * small event queue resolved on-GPU (no readback in the loop; the centroid
 * comes back asynchronously, 1–2 frames stale — same semantics as the CPU
 * version's "last frame's centroid").
 */
export class GpuSwarm extends SchoolDirector implements SwarmSystem {
  presetNames: Record<PresetCategory, string> = { ...DEFAULT_PRESETS };
  paletteName: PaletteName = "emerald";
  styleName: StyleName = "glow";

  readonly camera: SwarmCamera;
  /** Bumped on rebuild so the renderer refreshes its bind groups. */
  generation = 0;

  private device: GPUDevice;
  /** Allocated particle slots; count ≤ capacity. Grows only on demand. */
  private capacity = 0;

  // --- GPU resources (rebuilt with the particle count) ---
  // Ping-pong spatially-sorted particle state: hot (64B: render + grid + flags)
  // and cold (48B: pulse + gait/timers + traits).
  private hot: [GPUBuffer, GPUBuffer] | null = null;
  private cold!: [GPUBuffer, GPUBuffer];
  /** Color+size table indexed by origId (for instant recoloring of sorted state). */
  private colorsB!: GPUBuffer;
  /** Small uniform buffer for rare utility passes (recolor / resize partition). */
  private utilUB!: GPUBuffer;
  /** Counts + scatter cursors for both grids (atomic u32, const offsets). */
  private gridAtomics!: GPUBuffer;
  /** Cell starts + sorted coarse IDs (u32; layout in wgsl-sim). */
  private gridData!: GPUBuffer;
  /** Spatially-sorted finePos + coarsePe + coarseVf (3 × capacity × vec4f). */
  private gridPos!: GPUBuffer;
  /** Per-block sums for the grid scans (coarse blocks, then fine). */
  private scanBlocksB!: GPUBuffer;
  private eventsB!: GPUBuffer;
  private uniformsB!: GPUBuffer;
  private centroidB!: GPUBuffer;
  /** Lure counters [0..3] + turn leader slot per parity [4..5] (32 bytes). */
  private lureCountB!: GPUBuffer;
  private parity = 0; // hot[parity]/cold[parity] is the read side this frame

  private scanLayout!: GPUBindGroupLayout;
  private pipelines!: {
    count: GPUComputePipeline;
    scanReduce: GPUComputePipeline;
    scanBlocks: GPUComputePipeline;
    scanDown: GPUComputePipeline;
    scatter: GPUComputePipeline;
    resolve: GPUComputePipeline;
    sim: GPUComputePipeline;
    reduce1: GPUComputePipeline;
    reduce2: GPUComputePipeline;
    recolor: GPUComputePipeline;
    partition: GPUComputePipeline;
  };
  private groups!: {
    count: [GPUBindGroup, GPUBindGroup];
    scan: GPUBindGroup;
    scatter: [GPUBindGroup, GPUBindGroup];
    resolve: [GPUBindGroup, GPUBindGroup];
    sim: [GPUBindGroup, GPUBindGroup];
    reduce: [GPUBindGroup, GPUBindGroup];
    reduce2: GPUBindGroup;
    recolor: [GPUBindGroup, GPUBindGroup];
    partition: [GPUBindGroup, GPUBindGroup];
  };

  // Host mirrors for statics (indexed by origId) so recolors and resize revivals
  // preserve every fish's original size and personality.
  private staticsHost!: Float32Array;
  private colorsHost!: Float32Array;
  private utilU = new Uint32Array(4);
  /** Accent override ("#rrggbb"); null = the palette's own accent. */
  private _accent: string | null = null;
  /** Base override ("#rrggbb"); null = the palette's own gradient stops. */
  private _base: string | null = null;
  /** accentShare the colors were last generated with (update() polls it). */
  private lastAccentShare = NaN;
  /** Per-spawn seed so a recolor reuses each fish's draws. */
  private colorSeed = 0;

  private uniforms = new Float32Array(U_VEC4S * 4);
  private eventData = new ArrayBuffer(MAX_EVENTS * EVENT_STRIDE * 4);
  private eventF32 = new Float32Array(this.eventData);
  private eventU32 = new Uint32Array(this.eventData);
  private pending: PendingEvent[] = [];

  // Centroid readback ring.
  private staging: { buf: GPUBuffer; state: "free" | "pending" | "mapping" }[] =
    [];
  private centroid: Vec3 = { x: 0, y: 0, z: 0 };
  /** GPU-reduced stats, 1–2 frames stale (readback ring). */
  private meanSpeed = 0;
  private hotGlowCount = 0;
  // --- Simulation clock ---
  private time = 0;
  private frame = 0;

  // --- Pointer state (port of the CPU fields) ---
  private pointer: Vec3 = { x: 0, y: 0, z: 0 };
  private prevPointerW: Vec3 = { x: 0, y: 0, z: 0 };
  private pointerVel: Vec3 = { x: 0, y: 0, z: 0 };
  private hadPointerFrame = false;
  private pointerActive = false;
  private mouseSpeed = 0;
  private lastPointerTime = 0;
  private prevNDC = { x: 0, y: 0 };
  private hasPrevNDC = false;

  private wanderClock = 5;

  // The lure (GPU-only): where the last click was, how interested the
  // school still is, and the notice wave looking for curious fish.
  private lureX = 0;
  private lureY = 0;
  private lureZ = 0;
  private lureInterest = 0;
  /** Notice wave radius; < 0 = no wave out. */
  private lureWaveR = -1;
  private lureTarget = 0;
  /** Standoff scale for the current click: 1 off the school, lureInsideNear at its core. */
  private lureNear = 1;
  /** How deep in the school the first click of this run of clicks was (0-1). */
  private lureCore = 0;
  /** The cursor hasn't moved off the last click (lureStillPx); until it
   * does, lured fish don't fear it. */
  private lureStill = false;
  private lureNDC = { x: 0, y: 0 };
  /** Half the canvas in CSS px, to measure the cursor's move in px. */
  private viewHalf = { x: 1, y: 1 };
  /** Fish curious right now (readback, 1-2 frames stale). */
  private lurePop = 0;
  /** Clicks since interest last lapsed. */
  private lureClicks = 0;
  // The click's spark: position, heading (xy) and distance left to run.
  private sparkX = 0;
  private sparkY = 0;
  private sparkZ = 0;
  private sparkAngle = 0;
  private sparkLeft = 0;

  // Evade: smoothed displacement of the school's center away from a parked
  // predator (stays zero at evade 0).
  private evadeX = 0;
  private evadeY = 0;
  private evadeZ = 0;

  // Strike (flick) detection.
  onStrike: (() => void) | null = null;
  private strikeCooldown = 0;
  private lastSlowTime = 0;

  constructor(device: GPUDevice, aspect: number, count: number, initial?: Partial<SwarmParams>) {
    super(aspect, initial);
    this.device = device;
    this.camera = new SwarmCamera(aspect);
    this.createPipelines();
    this.rebuild(count);
  }

  /** Latest known centroid (async readback; 1–2 frames stale). */
  getCentroid(): Vec3 {
    return this.centroid;
  }

  /**
   * GPU-reduced frame stats (mean |vel|, count of glow ≥ 0.8, school RMS
   * radius, mean fear); ~2 frames stale.
   */
  stats(): { meanSpeed: number; hotGlow: number; rmsRadius: number; meanFear: number } {
    return {
      meanSpeed: this.meanSpeed,
      hotGlow: this.hotGlowCount,
      rmsRadius: this.rmsRadius,
      meanFear: this.meanFear,
    };
  }

  /**
   * RMS distance of flock fish from their centroid — the school's live
   * spread (contracts with the director's contract mood). ~2 frames stale.
   */
  schoolRmsRadius(): number {
    return this.rmsRadius;
  }

  // ------------------------------------------------------------------
  // Presets / palettes / styles / snapshots — same logic as the reference
  // ------------------------------------------------------------------

  applyPreset(category: PresetCategory, name: string): void {
    const preset = PRESET_REGISTRY[category]?.[name];
    if (!preset) return;
    this.presetNames[category] = name;
    const params = this.params as unknown as Record<string, number>;
    const defaults = DEFAULT_PARAMS as unknown as Record<string, number>;
    for (const key of CATEGORY_KEYS[category]) {
      params[key] =
        (preset.params as Record<string, number>)[key] ?? defaults[key];
    }
  }

  setPalette(name: PaletteName): void {
    if (!PALETTES[name]) return;
    this.paletteName = name;
    this.recolor();
  }

  /** The accent override, or null while the palette's own accent shows. */
  get accentColor(): string | null {
    return this._accent;
  }

  /**
   * Override the palette's accent color ("#rrggbb"); null restores the
   * palette's own. Malformed input is ignored rather than clearing.
   */
  setAccent(hex: string | null): void {
    if (hex !== null && !/^#[0-9a-f]{6}$/i.test(hex)) return;
    const next = hex === null ? null : hex.toLowerCase();
    if (next === this._accent) return;
    this._accent = next;
    this.recolor();
  }

  /** The base override, or null while the palette's own gradient shows. */
  get baseColor(): string | null {
    return this._base;
  }

  /**
   * Override the palette's gradient with one derived from a base color
   * ("#rrggbb"); null restores the palette's stops. Malformed input is
   * ignored rather than clearing.
   */
  setBase(hex: string | null): void {
    if (hex !== null && !/^#[0-9a-f]{6}$/i.test(hex)) return;
    const next = hex === null ? null : hex.toLowerCase();
    if (next === this._base) return;
    this._base = next;
    this.recolor();
  }

  /** Flash hue ("#rrggbb"): the palette's, or derived from the base override. */
  get flashColor(): string {
    return this._base ? flashFromBase(this._base) : PALETTES[this.paletteName].flash;
  }

  setStyle(name: StyleName): void {
    if (!(name in STYLE_IDS)) return;
    this.styleName = name;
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

  private makeModule(code: string, label: string): GPUShaderModule {
    const module = this.device.createShaderModule({ code, label });
    module.getCompilationInfo().then((info) => {
      for (const m of info.messages) {
        if (m.type === "error") {
          console.error(`[wgsl:${label}] ${m.lineNum}:${m.linePos} ${m.message}`);
        }
      }
    });
    return module;
  }

  private createPipelines(): void {
    const dev = this.device;
    const mk = (
      code: string,
      entry: string,
      label: string,
      layout: GPUPipelineLayout | "auto" = "auto",
    ) =>
      dev.createComputePipeline({
        label,
        layout,
        compute: { module: this.makeModule(code, label), entryPoint: entry },
      });

    // The three scan passes share one explicit layout so a single bind group
    // serves them all (an auto layout would drop the bindings a pass skips).
    const rw = (binding: number): GPUBindGroupLayoutEntry => ({
      binding,
      visibility: GPUShaderStage.COMPUTE,
      buffer: { type: "storage" },
    });
    this.scanLayout = dev.createBindGroupLayout({
      label: "scan",
      entries: [rw(0), rw(1), rw(2)],
    });
    const scanPipelineLayout = dev.createPipelineLayout({
      bindGroupLayouts: [this.scanLayout],
    });

    const gridModCode = WGSL_GRID;
    this.pipelines = {
      count: mk(gridModCode, "countGrid", "countGrid"),
      scanReduce: mk(WGSL_SCAN, "scanReduce", "scanReduce", scanPipelineLayout),
      scanBlocks: mk(WGSL_SCAN, "scanBlocks", "scanBlocks", scanPipelineLayout),
      scanDown: mk(WGSL_SCAN, "scanDown", "scanDown", scanPipelineLayout),
      scatter: mk(gridModCode, "scatterGrid", "scatterGrid"),
      resolve: mk(WGSL_RESOLVE, "resolveEvents", "resolveEvents"),
      sim: mk(WGSL_SIM, "simStep", "simStep"),
      reduce1: mk(WGSL_REDUCE, "reducePass1", "reducePass1"),
      reduce2: mk(WGSL_REDUCE, "reducePass2", "reducePass2"),
      recolor: mk(WGSL_UTIL, "recolorState", "recolorState"),
      partition: mk(WGSL_UTIL, "partitionState", "partitionState"),
    };
  }

  /**
   * Reset the swarm to a fresh spawn at the given count (v3 rebuild
   * semantics — the harness relies on this giving every probe a clean
   * field). Buffers are only reallocated when the count outgrows the
   * allocated capacity; otherwise the respawn happens in place.
   */
  rebuild(count: number): void {
    count = Math.max(64, Math.floor(count));
    this.count = count;
    if (!this.hot || count > this.capacity) this.allocateBuffers(count);

    this.initParticles();
    this.pending.length = 0;
    this.turnActive = 0;
    this.parity = 0;
    this.centroid = { x: 0, y: 0, z: 0 };
    this.rmsRadius = this.nominalRmsRadius();
    this.meanFear = 0;
    this.evadeX = this.evadeY = this.evadeZ = 0;
    this.lureInterest = this.lureTarget = this.lurePop = 0;
    this.lureWaveR = -1;
    this.sparkLeft = 0;
  }

  private allocateBuffers(count: number): void {
    this.destroyBuffers();
    this.capacity = count;
    const dev = this.device;

    const mkStorage = (bytes: number, label: string, extra: number = 0) =>
      dev.createBuffer({
        label,
        size: bytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC | extra,
      });

    this.hot = [
      mkStorage(this.capacity * 64, "hotA"),
      mkStorage(this.capacity * 64, "hotB"),
    ];
    this.cold = [
      mkStorage(this.capacity * 48, "coldA"),
      mkStorage(this.capacity * 48, "coldB"),
    ];
    this.colorsB = mkStorage(this.capacity * 16, "colors");
    this.utilUB = dev.createBuffer({
      label: "utilU",
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.gridAtomics = mkStorage(2 * (CELLS + FINE_CELLS) * 4, "gridAtomics");
    this.scanBlocksB = mkStorage(
      (SCAN_BLOCKS_COARSE + SCAN_BLOCKS_FINE) * 4,
      "scanBlocks",
    );
    // fine starts + coarse starts + coarse IDs (fine IDs live in gridPos.w).
    this.gridData = mkStorage(
      (FINE_CELLS + 1 + CELLS + 1 + this.capacity) * 4,
      "gridData",
    );
    // Spatially-sorted finePos + coarsePe + coarseVf (3 × capacity vec4fs).
    this.gridPos = mkStorage(this.capacity * 3 * 16, "gridPos");
    this.eventsB = mkStorage(
      this.eventData.byteLength,
      "events",
      GPUBufferUsage.UNIFORM,
    );
    // [0] centroid+flockN, [1] stats (Σ|vel|, hotGlow, Σ|pos−cen|², Σfear),
    // then 2×64 partial blocks.
    this.centroidB = mkStorage(16 * (2 + 2 * REDUCE_WGS), "centroid");
    this.lureCountB = mkStorage(32, "lureCount");
    this.uniformsB = dev.createBuffer({
      label: "uniforms",
      size: this.uniforms.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.staging = Array.from({ length: 3 }, (_, k) => ({
      buf: dev.createBuffer({
        label: `centroid-staging-${k}`,
        size: 48,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      }),
      state: "free" as const,
    }));

    this.createBindGroups();
    this.generation++;
  }

  resize(count: number): void {
    count = Math.max(64, Math.floor(count));
    if (!this.hot || count > this.capacity) {
      this.rebuild(count);
      return;
    }
    if (count > this.count) {
      this.reviveRange(this.count, count);
    } else if (count < this.count) {
      this.shrinkTo(count);
    }
    this.count = count;
  }

  /** Compact fish with origId < newCount into [0, newCount) so shrinking
   * removes a spatially uniform subset rather than a spatial slice. */
  private shrinkTo(newCount: number): void {
    const oldCount = this.count;
    const pr = this.parity as 0 | 1;
    this.utilU[0] = this.capacity;
    this.utilU[1] = oldCount;
    this.utilU[2] = newCount;
    this.utilU[3] = 0;
    const q = this.device.queue;
    q.writeBuffer(this.utilUB, 0, this.utilU);
    q.writeBuffer(this.gridAtomics, 0, LURE_POP_ZERO);
    const enc = this.device.createCommandEncoder({ label: "shrink-partition" });
    const pass = enc.beginComputePass({ label: "partition" });
    pass.setPipeline(this.pipelines.partition);
    pass.setBindGroup(0, this.groups.partition[pr]);
    pass.dispatchWorkgroups(Math.ceil(oldCount / 256));
    pass.end();
    q.submit([enc.finish()]);
    this.parity = 1 - this.parity;
  }

  /** Wake dormant slots [from, to) near the school's current center. */
  private reviveRange(from: number, to: number): void {
    const n = to - from;
    const cen = this.centroid;
    const R = this.params.containRadius;
    const hotBuf = new ArrayBuffer(n * 64);
    const hotF = new Float32Array(hotBuf);
    const hotU = new Uint32Array(hotBuf);
    const coldF = new Float32Array(n * 12);
    for (let i = 0; i < n; i++) {
      const origId = from + i;
      const r = R * 0.7 * Math.cbrt(Math.random());
      const theta = Math.random() * Math.PI * 2;
      const cosPhi = Math.random() * 2 - 1;
      const sinPhi = Math.sqrt(1 - cosPhi * cosPhi);
      const h = i * 16;
      hotF[h] = cen.x + r * sinPhi * Math.cos(theta);
      hotF[h + 1] = cen.y + r * sinPhi * Math.sin(theta);
      hotF[h + 2] = cen.z + r * cosPhi;
      hotF[h + 4] = (Math.random() - 0.5) * 0.6;
      hotF[h + 5] = (Math.random() - 0.5) * 0.6;
      hotF[h + 6] = (Math.random() - 0.5) * 0.6;
      const st = origId * 8;
      hotF[h + 8] = this.staticsHost[st];
      hotF[h + 9] = this.staticsHost[st + 1];
      hotF[h + 10] = this.staticsHost[st + 2];
      hotF[h + 11] = this.staticsHost[st + 3];
      hotF[h + 12] = 0; // glow
      hotF[h + 13] = this.staticsHost[st + 6]; // seed
      hotU[h + 14] = 0; // FLOCK, not fired, nLocal = 0
      hotU[h + 15] = origId;

      const c = i * 12;
      coldF[c + 5] = Math.random() * 1.5; // gaitClock
      coldF[c + 7] = this.staticsHost[st + 4]; // speedFactor
      coldF[c + 11] = this.staticsHost[st + 5]; // social
    }
    const q = this.device.queue;
    q.writeBuffer(this.hot![0], from * 64, hotBuf);
    q.writeBuffer(this.hot![1], from * 64, hotBuf);
    q.writeBuffer(this.cold[0], from * 48, coldF);
    q.writeBuffer(this.cold[1], from * 48, coldF);
  }

  private initParticles(): void {
    const n = this.capacity;
    const R = this.params.containRadius;
    const hotBuf = new ArrayBuffer(n * 64);
    const hotF = new Float32Array(hotBuf);
    const hotU = new Uint32Array(hotBuf);
    const coldF = new Float32Array(n * 12);
    this.staticsHost = new Float32Array(n * 8);
    this.colorsHost = new Float32Array(n * 4);

    for (let i = 0; i < n; i++) {
      const shell = Math.random() < 0.01;
      const r = shell
        ? R * (0.85 + Math.random() * 0.2)
        : R * 0.8 * Math.cbrt(Math.random());
      const theta = Math.random() * Math.PI * 2;
      const cosPhi = Math.random() * 2 - 1;
      const sinPhi = Math.sqrt(1 - cosPhi * cosPhi);

      const h = i * 16;
      hotF[h] = r * sinPhi * Math.cos(theta);
      hotF[h + 1] = r * sinPhi * Math.sin(theta);
      hotF[h + 2] = r * cosPhi;
      hotF[h + 3] = 0; // energy
      hotF[h + 4] = (Math.random() - 0.5) * 0.6;
      hotF[h + 5] = (Math.random() - 0.5) * 0.6;
      hotF[h + 6] = (Math.random() - 0.5) * 0.6;
      hotF[h + 7] = 0; // fear

      const size = 0.5 + Math.pow(Math.random(), 1.6) * 0.9;
      const speedFactor = 0.82 + Math.random() * 0.36;
      const social = 0.7 + Math.random() * 0.6;
      const seed = Math.random();

      const st = i * 8;
      this.staticsHost[st + 3] = size;
      this.staticsHost[st + 4] = speedFactor;
      this.staticsHost[st + 5] = social;
      this.staticsHost[st + 6] = seed;

      hotF[h + 12] = 0; // glow
      hotF[h + 13] = seed;
      hotU[h + 14] = 0; // flagsCrowd: FLOCK, not fired, nLocal = 0
      hotU[h + 15] = i; // origId

      const c = i * 12;
      coldF[c + 5] = Math.random() * 1.5; // gaitClock
      coldF[c + 7] = speedFactor;
      coldF[c + 11] = social;
    }
    if (this.params.swim) {
      startSwimming(hotF, hotF, 16, 4, this.params, this.headX, this.headY);
    }
    this.colorSeed = (Math.random() * 2 ** 32) >>> 0;
    this.regenerateColors();
    for (let i = 0; i < n; i++) {
      const h = i * 16;
      const col = i * 4;
      hotF[h + 8] = this.colorsHost[col];
      hotF[h + 9] = this.colorsHost[col + 1];
      hotF[h + 10] = this.colorsHost[col + 2];
      hotF[h + 11] = this.colorsHost[col + 3];
    }

    const q = this.device.queue;
    q.writeBuffer(this.hot![0], 0, hotBuf);
    q.writeBuffer(this.hot![1], 0, hotBuf);
    q.writeBuffer(this.cold[0], 0, coldF);
    q.writeBuffer(this.cold[1], 0, coldF);
    q.writeBuffer(this.colorsB, 0, this.colorsHost);
    q.writeBuffer(this.centroidB, 0, new Float32Array(4 * (2 + 2 * REDUCE_WGS)));
  }

  private regenerateColors(): void {
    const palette: Palette = PALETTES[this.paletteName];
    const stops = this._base ? baseStops(this._base) : palette.stops.map(hexToRgb);
    const accent = hexToRgb(this._accent ?? palette.accent);
    const share = this.params.accentShare;
    this.lastAccentShare = share;
    const rand = mulberry32(this.colorSeed);
    for (let i = 0; i < this.capacity; i++) {
      const pick = rand();
      const t = Math.pow(rand(), 0.8) * (stops.length - 1);
      let rgb: [number, number, number];
      if (pick < share) {
        rgb = accent;
      } else {
        const idx = Math.min(stops.length - 2, Math.floor(t));
        const f = t - idx;
        rgb = [
          stops[idx][0] + (stops[idx + 1][0] - stops[idx][0]) * f,
          stops[idx][1] + (stops[idx + 1][1] - stops[idx][1]) * f,
          stops[idx][2] + (stops[idx + 1][2] - stops[idx][2]) * f,
        ];
      }
      const st = i * 8;
      const r = Math.min(1, rgb[0] * (0.9 + rand() * 0.2));
      const g = Math.min(1, rgb[1] * (0.9 + rand() * 0.2));
      const b = Math.min(1, rgb[2] * (0.9 + rand() * 0.2));
      this.staticsHost[st] = r;
      this.staticsHost[st + 1] = g;
      this.staticsHost[st + 2] = b;
      const col = i * 4;
      this.colorsHost[col] = r;
      this.colorsHost[col + 1] = g;
      this.colorsHost[col + 2] = b;
      this.colorsHost[col + 3] = this.staticsHost[st + 3];
    }
  }

  /** Regenerate and upload colors (no-op before the first spawn). */
  private recolor(): void {
    if (!this.staticsHost || !this.hot) return;
    this.regenerateColors();
    const q = this.device.queue;
    q.writeBuffer(this.colorsB, 0, this.colorsHost);
    this.utilU[0] = this.count;
    q.writeBuffer(this.utilUB, 0, this.utilU);
    const enc = this.device.createCommandEncoder({ label: "recolor" });
    const pass = enc.beginComputePass({ label: "recolor" });
    pass.setPipeline(this.pipelines.recolor);
    pass.setBindGroup(0, this.groups.recolor[this.parity as 0 | 1]);
    pass.dispatchWorkgroups(Math.ceil(this.count / 256));
    pass.end();
    q.submit([enc.finish()]);
  }

  private createBindGroups(): void {
    const dev = this.device;
    const p = this.pipelines;
    const hot = this.hot!;
    const cold = this.cold;
    const bg = (
      pipeline: GPUComputePipeline,
      entries: (GPUBuffer | null)[],
    ): GPUBindGroup =>
      dev.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: entries.flatMap((buf, i) =>
          buf ? [{ binding: i, resource: { buffer: buf } }] : [],
        ),
      });

    const both = (
      pipeline: GPUComputePipeline,
      make: (
        hotIn: GPUBuffer,
        hotOut: GPUBuffer,
        coldIn: GPUBuffer,
        coldOut: GPUBuffer,
      ) => (GPUBuffer | null)[],
    ): [GPUBindGroup, GPUBindGroup] => [
      bg(pipeline, make(hot[0], hot[1], cold[0], cold[1])),
      bg(pipeline, make(hot[1], hot[0], cold[1], cold[0])),
    ];

    this.groups = {
      count: both(p.count, (hotIn) => [
        this.uniformsB,
        hotIn,
        this.gridAtomics,
      ]),
      scan: dev.createBindGroup({
        layout: this.scanLayout,
        entries: [this.gridAtomics, this.gridData, this.scanBlocksB].map(
          (buffer, binding) => ({ binding, resource: { buffer } }),
        ),
      }),
      scatter: both(p.scatter, (hotIn) => [
        this.uniformsB,
        hotIn,
        this.gridAtomics,
        this.gridData,
        this.gridPos,
      ]),
      resolve: both(p.resolve, (hotIn) => [
        this.uniformsB,
        hotIn,
        this.eventsB,
        this.centroidB,
      ]),
      sim: both(p.sim, (hotIn, hotOut, coldIn, coldOut) => [
        this.uniformsB,
        hotIn,
        hotOut,
        coldIn,
        coldOut,
        this.gridData,
        this.eventsB,
        this.centroidB,
        this.lureCountB,
        this.gridPos,
      ]),
      reduce: both(p.reduce1, (_hotIn, hotOut) => [
        this.uniformsB,
        hotOut,
        this.centroidB,
      ]),
      // reducePass2 only touches `centroid`, declared at binding 2.
      reduce2: bg(p.reduce2, [null, null, this.centroidB]),
      recolor: both(p.recolor, (hotIn) => [
        hotIn,
        this.colorsB,
        this.utilUB,
      ]),
      partition: both(p.partition, (hotIn, hotOut, coldIn, coldOut) => [
        hotIn,
        hotOut,
        coldIn,
        coldOut,
        this.gridAtomics,
        this.utilUB,
      ]),
    };
  }

  private destroyBuffers(): void {
    if (!this.hot) return;
    for (const b of [
      ...this.hot,
      ...this.cold,
      this.colorsB,
      this.utilUB,
      this.gridAtomics,
      this.gridData,
      this.gridPos,
      this.scanBlocksB,
      this.eventsB,
      this.uniformsB,
      this.centroidB,
      this.lureCountB,
      ...this.staging.map((s) => s.buf),
    ]) {
      b?.destroy();
    }
    this.hot = null;
    this.staging = [];
  }

  // ------------------------------------------------------------------
  // Pointer — verbatim port of the reference host logic
  // ------------------------------------------------------------------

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
    this.prevNDC = { x: ndc.x, y: ndc.y };
    this.lastPointerTime = now;
    if (this.lureStill) {
      const mx = (ndc.x - this.lureNDC.x) * this.viewHalf.x;
      const my = (ndc.y - this.lureNDC.y) * this.viewHalf.y;
      if (Math.hypot(mx, my) > GPU_TUNING.lureStillPx) this.lureStill = false;
    }
    this.hasPrevNDC = true;
    this.pointerActive = true;

    // Aim at the school's mid-depth, not the fixed z=0 plane: the predator
    // column tracks wherever the school is actually swimming. Clamped so a
    // degenerate centroid (boot, empty flock) can't fling the pointer.
    const planeZ = Math.max(
      -this.params.containRadius,
      Math.min(this.params.containRadius, this.centroid.z),
    );
    this.pointer = this.camera.unprojectToSwarmPlane(ndc, planeZ);
  }

  clearPointer(): void {
    this.pointerActive = false;
    this.hadPointerFrame = false;
    this.pointerVel.x = this.pointerVel.y = this.pointerVel.z = 0;
    this.hasPrevNDC = false;
    this.mouseSpeed = 0;
  }

  updateRendererSize(halfX: number, halfY: number): void {
    this.viewHalf = { x: halfX, y: halfY };
    this.camera.setAspect(halfX / Math.max(1, halfY));
  }

  setPixelRatio(_dpr: number): void {
    // The renderer reads devicePixelRatio directly; kept for interface parity.
  }

  // ------------------------------------------------------------------
  // Actions → events
  // ------------------------------------------------------------------

  burst(at?: Vec3): void {
    const c = at ?? (this.pointerActive ? this.pointer : { x: 0, y: 0, z: 0 });
    this.pending.push({
      kind: EV_BURST,
      center: [c.x, c.y, c.z],
      radius: Math.max(2, this.params.mouseRadius * TUNING.burstSeedRatio),
    });
  }

  lure(): void {
    const c = this.pointerActive ? this.pointer : { x: 0, y: 0, z: 0 };
    this.lureX = c.x;
    this.lureY = c.y;
    this.lureZ = c.z;
    this.lureStill = this.pointerActive;
    this.lureNDC = { ...this.prevNDC };
    const cen = this.centroid;
    const dx = cen.x - c.x;
    const dy = cen.y - c.y;
    const d = Math.hypot(dx, dy);
    const inside = d < this.rmsRadius * 0.6;
    // A click tops the curious up to lureBase, plus lureStep per click
    // while someone keeps clicking. Topping up rather than adding keeps a
    // click from drawing nobody once the last ones have lost interest.
    // Inside the school a handful is lost among the rest, so up to
    // lureInside times as many come, the most at its core.
    // The first click of a run decides, so a school drifting under a
    // clicking cursor doesn't swell the group.
    if (this.lureInterest < 0.05) {
      this.lureClicks = 0;
      this.lureCore = Math.max(0, Math.min(1, 1.5 - d / this.rmsRadius));
    }
    this.lureClicks++;
    const core = this.lureCore;
    const want = (GPU_TUNING.lureBase + GPU_TUNING.lureStep * (this.lureClicks - 1))
      * (1 + (GPU_TUNING.lureInside - 1) * core);
    this.lureTarget = Math.max(0, Math.floor(want + Math.random()) - this.lurePop);
    // There they also come right in, into the hollow the cursor keeps:
    // at the usual standoff they line its rim and vanish into the wall.
    this.lureNear = 1 - (1 - GPU_TUNING.lureInsideNear) * core;
    this.lureInterest += GPU_TUNING.lureGain * (1 - this.lureInterest);
    // A fresh notice wave: the first fish it reaches may get curious.
    this.lureWaveR = 0;
    this.device.queue.writeBuffer(this.lureCountB, 0, new Uint32Array(4));
    // The spark heads for the school, off its center by up to sparkSpread,
    // and runs out past it. From inside the school it picks any heading.
    this.sparkAngle = inside
      ? Math.random() * Math.PI * 2
      : Math.atan2(dy, dx) + (Math.random() * 2 - 1) * GPU_TUNING.sparkSpread;
    this.sparkX = c.x;
    this.sparkY = c.y;
    this.sparkZ = cen.z;
    this.sparkLeft = (inside ? 0 : d) + this.rmsRadius * GPU_TUNING.sparkBeyond;
  }

  scatter(): void {
    this.pending.push({ kind: EV_SCATTER });
  }

  protected startlePocket(at?: Vec3): void {
    if (at) {
      this.pending.push({ kind: EV_STARTLE, center: [at.x, at.y, at.z] });
    } else {
      this.pending.push({
        kind: EV_STARTLE,
        index: (Math.random() * this.count) | 0,
        needsResolve: true,
      });
    }
  }

  /** Spawn a spontaneous cascade at a random fish — sometimes an implosion. */
  private igniteSpontaneous(): void {
    this.pending.push({
      kind: EV_IGNITE,
      index: (Math.random() * this.count) | 0,
      sign: Math.random() < this.params.inburst ? -1 : 1,
    });
  }

  /** A shiver pocket around a random fish; radius in units of perception. */
  protected spawnShiver(): void {
    this.pending.push({
      kind: EV_SHIVER,
      index: (Math.random() * this.count) | 0,
      needsResolve: true,
      misc: [0.55 + 0.3 * Math.random(), 2.0 + Math.random(), 0, 0],
    });
  }

  private spawnWanderGroup(): void {
    const P = this.params;
    // groupSize is "fish per referenceCount" (HANDOFF §5: fractions, not
    // absolute counts). Recruit within rRecruit of the leader with
    // probability targetGroup / expectedInRadius; both scale with count, so
    // p doesn't. Large groups recruit a bigger pocket so they leave as a
    // sub-school, not a thinned-out cloud (2.8 at the reference's sizes).
    const rRecruit = 2.8 + 2.0 * Math.min(1, P.groupSize / 200);
    const schoolR = Math.max(2, P.containRadius * 0.85);
    const vSchool = (4 / 3) * Math.PI * schoolR ** 3;
    const vRecruit = (4 / 3) * Math.PI * rRecruit ** 3;
    const prob = Math.min(1, (P.groupSize * vSchool) / (GPU_TUNING.referenceCount * vRecruit));
    this.pending.push({
      kind: EV_WANDER,
      index: (Math.random() * this.count) | 0,
      needsResolve: true,
      misc: [6 + Math.random() * 7, prob, rRecruit, 0],
    });
  }

  protected seedTurnVanguard(leader: number): void {
    if (this.lureCountB) {
      this.device.queue.writeBuffer(this.lureCountB, 16, new Uint32Array([leader, leader]));
    }
    this.pending.push({ kind: EV_VANGUARD, index: leader, needsResolve: true });
  }

  protected seedBankingTurn(): void {
    const c = this.centroid;
    this.pending.push({
      kind: EV_VANGUARD,
      center: turnOrigin(c.x, c.y, c.z, this.rmsRadius, this.turnOldX, this.turnOldY, this.arc),
      radius: this.rmsRadius,
    });
  }

  // ------------------------------------------------------------------
  // Main update
  // ------------------------------------------------------------------

  update(deltaTime: number): void {
    if (!this.hot) return;
    const enc = this.device.createCommandEncoder({ label: "sim-frame" });
    const postSubmit = this.encodeUpdate(deltaTime, enc);
    if (!postSubmit && !this.encodedThisCall) return;
    this.device.queue.submit([enc.finish()]);
    postSubmit?.();
  }

  private encodedThisCall = false;

  /**
   * Encode one sim step into `enc`. Returns a callback to run after
   * `queue.submit()` (kicks off async centroid readback), or null if no
   * readback was scheduled this frame. Sets `encodedThisCall` so standalone
   * `update()` skips empty submits when dt <= 0.
   */
  encodeUpdate(deltaTime: number, enc: GPUCommandEncoder): (() => void) | null {
    this.encodedThisCall = false;
    if (!this.hot) return null;
    const P = this.params;
    // The panel writes params directly, so the share is polled. Ahead of
    // the dt check so a paused school still recolors.
    if (P.accentShare !== this.lastAccentShare) this.recolor();
    const dt = Math.min(deltaTime, 0.05) * P.timeScale;
    if (dt <= 0) return null;
    this.encodedThisCall = true;
    this.time += dt;
    this.frame++;

    const t = this.time;

    // Frame constants (order matches the reference).
    const perception = Math.max(0.5, P.perception);
    const breatheR = P.containRadius * (1 + P.breathe * Math.sin(t * 0.45));
    const splashBoost = Math.min(2.5, this.mouseSpeed * P.splash * 0.6);
    const igniteRate = this.mouseSpeed * P.splash * 1.2;
    this.mouseSpeed *= Math.exp(-2.5 * dt);

    // World-space pointer velocity (smoothed) — the predator's heading.
    const px = this.pointer.x;
    const py = this.pointer.y;
    const pz = this.pointer.z;
    if (this.pointerActive) {
      if (this.hadPointerFrame) {
        const k = Math.min(1, dt * 8);
        this.pointerVel.x += ((px - this.prevPointerW.x) / dt - this.pointerVel.x) * k;
        this.pointerVel.y += ((py - this.prevPointerW.y) / dt - this.pointerVel.y) * k;
        this.pointerVel.z += ((pz - this.prevPointerW.z) / dt - this.pointerVel.z) * k;
        const m2 =
          this.pointerVel.x ** 2 + this.pointerVel.y ** 2 + this.pointerVel.z ** 2;
        if (m2 > 80 * 80) {
          const f = 80 / Math.sqrt(m2);
          this.pointerVel.x *= f;
          this.pointerVel.y *= f;
          this.pointerVel.z *= f;
        }
      }
      this.prevPointerW = { x: px, y: py, z: pz };
      this.hadPointerFrame = true;
    } else {
      this.hadPointerFrame = false;
      const f = Math.exp(-4 * dt);
      this.pointerVel.x *= f;
      this.pointerVel.y *= f;
      this.pointerVel.z *= f;
    }
    const pvm = Math.sqrt(
      this.pointerVel.x ** 2 + this.pointerVel.y ** 2 + this.pointerVel.z ** 2,
    );
    const vhx = pvm > 1e-3 ? this.pointerVel.x / pvm : 0;
    const vhy = pvm > 1e-3 ? this.pointerVel.y / pvm : 0;
    const vhz = pvm > 1e-3 ? this.pointerVel.z / pvm : 0;
    // The danger zone leads a moving predator.
    const lead = Math.min(pvm * 0.22, P.mouseRadius * 0.9);
    const tpx = px + vhx * lead;
    const tpy = py + vhy * lead;
    const tpz = pz + vhz * lead;

    // The strike: a flick — rest bursting into speed — detonates a
    // directional V-blast at the lunge tip (see GPU_TUNING.strikeSpeed).
    // Sustained fast movement never triggers it; the flick edge does.
    this.strikeCooldown -= dt;
    if (pvm < GPU_TUNING.strikeSpeed * 0.45) this.lastSlowTime = t;
    if (
      this.pointerActive &&
      pvm > GPU_TUNING.strikeSpeed &&
      t - this.lastSlowTime < GPU_TUNING.strikeFlickWindow &&
      this.strikeCooldown <= 0
    ) {
      this.strikeCooldown = GPU_TUNING.strikeCooldown;
      this.onStrike?.();
      this.pending.push({
        kind: EV_STRIKE,
        center: [tpx, tpy, tpz],
        radius: P.mouseRadius,
        dir: [vhx, vhy, vhz],
      });
    }

    // Roaming home region.
    const roamR = (P.containRadius * 0.75 * P.roam) / 1.5;
    const targetX = (Math.sin(t * 0.13) + 0.5 * Math.sin(t * 0.23 + 2.1)) * roamR;
    const targetY =
      (Math.sin(t * 0.107 + 1.3) + 0.5 * Math.sin(t * 0.19)) * roamR * 0.8;
    const targetZ = Math.sin(t * 0.147 + 4.2) * roamR * 0.45
      * Math.max(0, Math.min(1, P.roamDepth ?? 1));

    // Evade: the school dodges a parked predator as a body. Its herd
    // center and roam target shift away from the pointer and the heading
    // bends off it, so the threat ends up at the edge with the body
    // streaming past instead of a static shell around it.
    const cen = this.centroid;
    let evW = 0;
    let evNX = 0;
    let evNY = 0;
    let evNZ = 0;
    if (this.pointerActive && P.evade > 0) {
      const dx = cen.x - px;
      const dy = cen.y - py;
      const dz = cen.z - pz;
      // Depth-squashed metric, like the kernel's danger zone.
      const dist = Math.sqrt(dx * dx + dy * dy + dz * 0.45 * (dz * 0.45));
      // Full strength until the pointer is OUTSIDE the school (measured
      // against the live RMS radius), then a short ramp to zero. A linear
      // fade from the center settled with the cursor still inside the
      // edge; a school keeps going until the predator is out.
      const edge = Math.max(2, this.rmsRadius * 1.6);
      evW = P.evade * Math.min(1, Math.max(0, (edge * 1.25 - dist) / (edge * 0.25)));
      if (dist < 0.3) {
        // Pointer on the centroid: no direction to read, so step aside
        // perpendicular to the heading (stable frame to frame).
        const hl = Math.hypot(this.headX, this.headY) || 1;
        evNX = -this.headY / hl;
        evNY = this.headX / hl;
      } else {
        // Direction from the true offset; the squash only sets the range.
        const len = Math.sqrt(dx * dx + dy * dy + dz * dz);
        evNX = dx / len;
        evNY = dy / len;
        evNZ = dz / len;
      }
    }
    const evTarget = P.containRadius * 0.9 * evW;
    // One pole (0.35 s) so the center never jumps; with the pointer gone
    // the target is 0 and it decays at the same rate.
    const ek = 1 - Math.exp(-dt / 0.35);
    this.evadeX += (evNX * evTarget - this.evadeX) * ek;
    this.evadeY += (evNY * evTarget - this.evadeY) * ek;
    this.evadeZ += (evNZ * evTarget - this.evadeZ) * ek;
    // Snap home so evade 0 is the reference exactly (the pole only
    // approaches zero).
    const evRest =
      Math.abs(this.evadeX) + Math.abs(this.evadeY) + Math.abs(this.evadeZ);
    if (!(P.evade > 0) && evRest < 1e-4) {
      this.evadeX = this.evadeY = this.evadeZ = 0;
    }
    const roamX = targetX + this.evadeX;
    const roamY = targetY + this.evadeY;
    const roamZ = targetZ + this.evadeZ;

    this.updateDirector(dt, targetX - cen.x, targetY - cen.y, evW, evNX, evNY);

    // Spontaneous flashes: swarm-wide rate, NOT per-particle (HANDOFF §4.8).
    let spontAcc = P.spontaneous * dt;
    while (spontAcc > 0) {
      if (Math.random() < spontAcc) this.igniteSpontaneous();
      spontAcc -= 1;
    }

    // The lure: interest fades, the notice wave spreads until it has
    // crossed the scene.
    this.lureInterest *= Math.exp(-dt / GPU_TUNING.lureHold);
    if (this.lureInterest < 0.01) this.lureInterest = 0;
    if (this.sparkLeft > 0) {
      // A slow meander, so the line isn't ruled straight.
      this.sparkAngle += Math.sin(t * 2.3 + this.sparkLeft) * 0.5 * dt;
      const step = GPU_TUNING.sparkSpeed * dt;
      this.sparkX += Math.cos(this.sparkAngle) * step;
      this.sparkY += Math.sin(this.sparkAngle) * step;
      this.sparkLeft -= step;
    }
    if (this.lureWaveR >= 0) {
      this.lureWaveR += GPU_TUNING.lureWaveSpeed * dt;
      if (this.lureWaveR > P.containRadius * 5) this.lureWaveR = -1;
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

    // ---- Pack uniforms (slot map in wgsl-sim.ts) ----
    const U = this.uniforms;
    U[0] = dt;
    U[1] = t;
    U[2] = this.frame % 1e6;
    U[3] = this.count;
    U[4] = this.headX;
    U[5] = this.headY;
    U[6] = this.headZ;
    // U[7] eventCount — set below.
    U[8] = this.dirAlign;
    U[9] = this.dirCoh;
    U[10] = P.schoolDrive * this.dirDrive;
    U[11] = this.dirSpeed;
    U[12] = (P.mill + this.dirMill) * 2.6;
    U[13] = 0.55 + this.dirSpeed * 1.3;
    U[14] = breatheR;
    U[15] = breatheR * 2.1;
    U[16] = roamX;
    U[17] = roamY;
    U[18] = roamZ;
    // Allocated capacity (vec4f stride between finePos, coarsePe, coarseVf in gridPos).
    U[19] = this.capacity;
    U[20] = px;
    U[21] = py;
    U[22] = pz;
    U[23] = this.pointerActive ? 1 : 0;
    U[24] = tpx;
    U[25] = tpy;
    U[26] = tpz;
    U[27] = pvm;
    U[28] = vhx;
    U[29] = vhy;
    U[30] = vhz;
    U[31] = P.mouseRadius;
    U[32] = splashBoost;
    U[33] = igniteRate;
    U[34] = perception;
    U[35] = 1 / perception;
    U[36] = perception * TUNING.separationRatio;
    U[37] = perception * TUNING.arriveRatio;
    U[38] = P.cohesion;
    U[39] = P.alignment;
    U[40] = P.separation;
    U[41] = P.maxSpeed;
    U[42] = Math.exp(-P.drag * dt);
    U[43] = Math.exp(-P.flashDecay * dt);
    U[44] = Math.exp(-P.fearDecay * dt);
    U[45] = Math.min(1, P.fearSpread * GPU_TUNING.fearSpreadScale * dt);
    U[46] = Math.min(1, dt * 5);
    U[47] = P.transmission * GPU_TUNING.transmissionScale;
    U[48] = P.refractory * GPU_TUNING.refractoryScale;
    U[49] = P.kick;
    U[50] = P.flowStrength;
    U[51] = t * 0.6;
    U[52] = P.flowScale;
    U[53] = P.flowScale * 1.33;
    U[54] = P.flowScale * 0.77;
    U[55] = P.swirl;
    U[56] = P.jitter;
    U[57] = P.wanderPull;
    U[58] = P.returnPull;
    U[59] = P.repelForce;
    U[60] = P.fleeForce;
    U[61] = P.regroup;
    U[62] = P.containRadius;
    U[63] = P.gait;
    U[64] = this.dirSep;
    U[65] = P.shape;
    // Clamped below 1: WGSL smoothstep is undefined when its edges meet.
    U[66] = Math.min(0.9, Math.max(0, P.bite ?? 0));
    U[67] = P.flight ?? 0;
    U[68] = P.rally ?? 0;
    U[69] = P.herd ?? 0;
    U[70] = this.dirHerd;
    U[71] = P.evade ?? 0;
    U[72] = cen.x + this.evadeX;
    U[73] = cen.y + this.evadeY;
    U[74] = cen.z + this.evadeZ;
    U[75] = P.sheet ?? 0;
    U[76] = this.lureX;
    U[77] = this.lureY;
    U[78] = this.lureZ;
    U[79] = this.lureInterest;
    U[80] = this.turnOldX;
    U[81] = this.turnOldY;
    U[82] = this.turnOldZ;
    U[83] = this.turnRadius;
    U[84] = this.turnIndex;
    U[85] = this.turnActive;
    U[86] = this.lureWaveR;
    U[87] = this.lureTarget;
    U[88] = this.sparkX;
    U[89] = this.sparkY;
    U[90] = this.sparkZ;
    U[91] = this.sparkLeft > 0 ? GPU_TUNING.sparkRadius : 0;
    U[92] = this.lureNear;
    U[93] = this.lureStill ? 1 : 0;
    U[94] = P.swim ? 1 : 0;
    U[95] = this.arc;
    U[96] = this.sparkLeft > 0 ? stepChance(GPU_TUNING.sparkP, dt) : 0;
    U[97] = this.lureWaveR >= 0 ? stepChance(GPU_TUNING.lureP, dt) : 0;
    U[98] = P.crowdDim ?? 0;
    U[99] = this.parity;

    // ---- Pack events ----
    const batch = this.pending.splice(0, MAX_EVENTS);
    U[7] = batch.length;
    const q = this.device.queue;
    q.writeBuffer(this.uniformsB, 0, U);
    if (batch.length > 0) {
      this.eventU32.fill(0, 0, batch.length * EVENT_STRIDE);
      for (let k = 0; k < batch.length; k++) {
        const ev = batch[k];
        const b = k * EVENT_STRIDE;
        this.eventU32[b] = ev.kind;
        this.eventU32[b + 1] = ev.index ?? 0;
        this.eventU32[b + 2] = ev.needsResolve ? 1 : 0;
        const c = ev.center ?? [0, 0, 0];
        this.eventF32[b + 4] = c[0];
        this.eventF32[b + 5] = c[1];
        this.eventF32[b + 6] = c[2];
        this.eventF32[b + 7] = ev.radius ?? 0;
        const dir = ev.dir ?? [0, 0, 0];
        this.eventF32[b + 8] = dir[0];
        this.eventF32[b + 9] = dir[1];
        this.eventF32[b + 10] = dir[2];
        this.eventF32[b + 11] = ev.sign ?? 1;
        const misc = ev.misc ?? [0, 0, 0, 0];
        this.eventF32[b + 12] = misc[0];
        this.eventF32[b + 13] = misc[1];
        this.eventF32[b + 14] = misc[2];
        this.eventF32[b + 15] = misc[3];
      }
      q.writeBuffer(this.eventsB, 0, this.eventData, 0, batch.length * EVENT_STRIDE * 4);
    }
    if (this.lureInterest > 0 || this.lurePop > 0) {
      q.writeBuffer(this.lureCountB, 8, LURE_POP_ZERO);
    }

    // ---- Encode the frame ----
    const g = this.groups;
    const pr = this.parity as 0 | 1;
    enc.clearBuffer(this.gridAtomics, 0, (CELLS + FINE_CELLS) * 4);
    const pass = enc.beginComputePass({ label: "sim" });
    const run = (
      pipeline: GPUComputePipeline,
      group: GPUBindGroup,
      workgroups: number,
    ) => {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(workgroups);
    };
    const nWg256 = Math.ceil(this.count / 256);
    run(this.pipelines.count, g.count[pr], nWg256);
    run(this.pipelines.scanReduce, g.scan, SCAN_BLOCKS_COARSE + SCAN_BLOCKS_FINE);
    run(this.pipelines.scanBlocks, g.scan, 2); // one workgroup per grid
    run(this.pipelines.scanDown, g.scan, SCAN_BLOCKS_COARSE + SCAN_BLOCKS_FINE);
    run(this.pipelines.scatter, g.scatter[pr], nWg256);
    if (batch.length > 0) run(this.pipelines.resolve, g.resolve[pr], 1);
    run(this.pipelines.sim, g.sim[pr], Math.ceil(this.count / WG));
    run(this.pipelines.reduce1, g.reduce[pr], REDUCE_WGS);
    run(this.pipelines.reduce2, g.reduce2, 1);
    pass.end();

    // Centroid + stats readback (ring; skipped while all buffers are busy).
    const st = this.staging[this.frame % 3];
    if (st && st.state === "free") {
      enc.copyBufferToBuffer(this.centroidB, 0, st.buf, 0, 32);
      enc.copyBufferToBuffer(this.lureCountB, 0, st.buf, 32, 16);
      st.state = "pending";
    }

    this.parity = 1 - this.parity;

    if (st && st.state === "pending") {
      return () => {
        st.state = "mapping";
        st.buf
          .mapAsync(GPUMapMode.READ)
          .then(() => {
            const v = new Float32Array(st.buf.getMappedRange());
            this.centroid = { x: v[0], y: v[1], z: v[2] };
            this.meanSpeed = v[4] / Math.max(1, this.count);
            this.hotGlowCount = v[5];
            // [1].z = Σ|pos − cen|² over flock fish (see WGSL_REDUCE).
            this.rmsRadius = Math.sqrt(Math.max(0, v[6]) / Math.max(1, v[3]));
            // [1].w = Σfear over active fish.
            this.meanFear = v[7] / Math.max(1, this.count);
            this.lurePop = new Uint32Array(v.buffer, 32, 4)[2];
            st.buf.unmap();
            st.state = "free";
          })
          .catch(() => {
            st.state = "free"; // buffer destroyed mid-map (rebuild)
          });
      };
    }
    return null;
  }

  encodeStage(enc: GPUCommandEncoder, stage: SimStage, k: number): void {
    if (stage === "clear") {
      for (let i = 0; i < k; i++) enc.clearBuffer(this.gridAtomics, 0, (CELLS + FINE_CELLS) * 4);
      return;
    }
    const p = this.pipelines;
    const g = this.groups;
    const pr = this.parity as 0 | 1;
    const nWg256 = Math.ceil(this.count / 256);
    const pass = enc.beginComputePass({ label: `profile:${stage}` });
    const run = (pipeline: GPUComputePipeline, group: GPUBindGroup, workgroups: number) => {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(workgroups);
    };
    for (let i = 0; i < k; i++) {
      if (stage === "count") run(p.count, g.count[pr], nWg256);
      else if (stage === "scan") {
        run(p.scanReduce, g.scan, SCAN_BLOCKS_COARSE + SCAN_BLOCKS_FINE);
        run(p.scanBlocks, g.scan, 2);
        run(p.scanDown, g.scan, SCAN_BLOCKS_COARSE + SCAN_BLOCKS_FINE);
      } else if (stage === "scatter") run(p.scatter, g.scatter[pr], nWg256);
      else if (stage === "sim") run(p.sim, g.sim[pr], Math.ceil(this.count / WG));
      else {
        run(p.reduce1, g.reduce[pr], REDUCE_WGS);
        run(p.reduce2, g.reduce2, 1);
      }
    }
    pass.end();
  }

  currentParity(): 0 | 1 {
    return this.parity as 0 | 1;
  }
  hotBuffers(): [GPUBuffer, GPUBuffer] {
    return this.hot!;
  }
  /** Grid buffer; fine-cell starts sit at offset 0. */
  gridDataBuffer(): GPUBuffer {
    return this.gridData;
  }
  /** Simulation clock — drives twinkle/blink phases in the renderer. */
  get simTime(): number {
    return this.time;
  }

  /** Await all submitted GPU work (harness timing). */
  waitIdle(): Promise<undefined> {
    return this.device.queue.onSubmittedWorkDone();
  }

  /**
   * Pull the full sim state back to the host — the harness's probe window.
   * De-interleaved into the same tight arrays the CPU harness reads.
   */
  async readState(): Promise<GpuStateSnapshot> {
    const n = this.count;
    const dev = this.device;
    const pr = this.parity as 0 | 1;
    const hotStage = dev.createBuffer({
      label: "readState-hot",
      size: n * 64,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const coldStage = dev.createBuffer({
      label: "readState-cold",
      size: n * 48,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const enc = dev.createCommandEncoder();
    enc.copyBufferToBuffer(this.hot![pr], 0, hotStage, 0, n * 64);
    enc.copyBufferToBuffer(this.cold[pr], 0, coldStage, 0, n * 48);
    dev.queue.submit([enc.finish()]);
    await Promise.all([
      hotStage.mapAsync(GPUMapMode.READ),
      coldStage.mapAsync(GPUMapMode.READ),
    ]);
    const hotBuf = hotStage.getMappedRange();
    const hotF = new Float32Array(hotBuf);
    const hotU = new Uint32Array(hotBuf);
    const coldF = new Float32Array(coldStage.getMappedRange());

    const out: GpuStateSnapshot = {
      pos: new Float32Array(n * 3),
      vel: new Float32Array(n * 3),
      energy: new Float32Array(n),
      glow: new Float32Array(n),
      fear: new Float32Array(n),
      pulse: new Float32Array(n * 3),
      pulseSign: new Float32Array(n),
      mode: new Uint8Array(n),
      pointer: { ...this.pointer },
    };
    for (let i = 0; i < n; i++) {
      const h = i * 16;
      const c = i * 12;
      out.pos[i * 3] = hotF[h];
      out.pos[i * 3 + 1] = hotF[h + 1];
      out.pos[i * 3 + 2] = hotF[h + 2];
      out.energy[i] = hotF[h + 3];
      out.vel[i * 3] = hotF[h + 4];
      out.vel[i * 3 + 1] = hotF[h + 5];
      out.vel[i * 3 + 2] = hotF[h + 6];
      out.fear[i] = hotF[h + 7];
      out.glow[i] = hotF[h + 12];
      out.mode[i] = hotU[h + 14] & 3;
      out.pulse[i * 3] = coldF[c];
      out.pulse[i * 3 + 1] = coldF[c + 1];
      out.pulse[i * 3 + 2] = coldF[c + 2];
      out.pulseSign[i] = coldF[c + 3];
    }
    hotStage.destroy();
    coldStage.destroy();
    return out;
  }

  dispose(): void {
    this.destroyBuffers();
  }
}

/** The sim frame's stages, in dispatch order (the event resolve is left
 * out: one workgroup, and only on frames with events). */
export type SimStage = "clear" | "count" | "scan" | "scatter" | "sim" | "reduce";

export interface GpuApp {
  system: GpuSwarm;
  render: () => void;
  /** Encode sim + render into a single command buffer and submit once. */
  stepAndRender: (dt: number) => void;
  /** Per-stage GPU cost on this device (src/gpu/profile.ts). */
  profile: (opts?: ProfileOptions) => Promise<StageReport>;
  resize: (width: number, height: number, dpr: number) => void;
  dispose: () => void;
}

/** Boot the WebGPU backend: device, sim, canvas, renderer. Throws if the
 * device can't be created — the caller falls back to the CPU backend.
 *
 * `lost` resolves when the device goes away under us (driver reset, GPU
 * process crash, tab backgrounded on some mobile GPUs, or a debugging
 * `device.destroy()` from the console) and never resolves for our own
 * `dispose()` - so the caller can re-mount on it without filtering out
 * intentional teardown. `device` is exposed for that debugging poke. */
export async function createGpuApp(
  container: HTMLElement,
  adapter: GPUAdapter,
  count: number,
  initial?: Partial<SwarmParams>,
): Promise<
  GpuApp & { device: GPUDevice; lost: Promise<GPUDeviceLostInfo> }
> {
  const requiredFeatures: GPUFeatureName[] = [];
  if (adapter.features.has("shader-f16")) requiredFeatures.push("shader-f16");
  const device = await adapter.requestDevice({
    label: "bioluminescent",
    requiredFeatures,
  });
  device.addEventListener("uncapturederror", (e) => {
    console.error("[webgpu]", (e as GPUUncapturedErrorEvent).error.message);
  });
  let disposing = false;
  const lost = new Promise<GPUDeviceLostInfo>((resolve) => {
    device.lost.then((info) => {
      if (!disposing) resolve(info);
    });
  });

  const canvas = document.createElement("canvas");
  container.appendChild(canvas);

  const width = window.innerWidth;
  const height = window.innerHeight;
  let system: GpuSwarm;
  let renderer: GpuRenderer;
  try {
    system = new GpuSwarm(device, width / Math.max(1, height), count, initial);
    renderer = new GpuRenderer(device, canvas, system);
    renderer.resize(width, height, window.devicePixelRatio || 1);
  } catch (err) {
    // The caller falls back to the CPU backend: leave no dead canvas over
    // it and no live device behind it.
    disposing = true;
    canvas.remove();
    device.destroy();
    throw err;
  }

  return {
    system,
    device,
    lost,
    render: () => renderer.render(),
    stepAndRender: (dt: number) => {
      const enc = device.createCommandEncoder({ label: "frame" });
      const postSubmit = system.encodeUpdate(dt, enc);
      renderer.encodeRender(enc);
      device.queue.submit([enc.finish()]);
      postSubmit?.();
    },
    profile: (opts) => profileStages(device, system, renderer, opts),
    resize: (w, h, dpr) => {
      system.updateRendererSize(w / 2, h / 2);
      renderer.resize(w, h, dpr);
    },
    dispose: () => {
      disposing = true;
      renderer.dispose(); // also removes the canvas
      system.dispose();
      device.destroy();
    },
  };
}
