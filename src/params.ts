// Shared parameter/palette/style definitions for the swarm.

/**
 * The load-bearing constants that aren't user-facing sliders — the real spec
 * of the simulation, hoisted out of the code so a rewrite (see
 * docs/HANDOFF-GPU.md) can diff against it instead of excavating literals.
 * Changing anything here changes behavior; each entry says what breaks.
 */
export const TUNING = {
  /** Spatial grid cells per axis (cells have edge = perception). */
  gridDim: 32,
  /** Neighbor cap per particle. Higher = smoother boids, linear cost. */
  maxNeighbors: 16,
  /** Steering clamp (u/s²) for each boids force before its weight. */
  maxForce: 14,
  /** Separation radius as a fraction of perception. */
  separationRatio: 0.66,
  /**
   * Cohesion "arrival" radius as a fraction of perception. Without arrival
   * damping the swarm collapses into a ball (see docs/HANDOFF-GPU.md §4.1).
   */
  arriveRatio: 1.2,
  /** A flash is contagious while energy is above this. */
  contagiousAbove: 0.55,
  /** The flash "ends" (refractory starts) when energy drops below this. */
  flashEndsBelow: 0.35,
  /** Shear-glow knee (u/s²): accelerations below this stay dark. */
  glowKnee: 22,
  /** Shear-glow gain per u/s² above the knee. */
  glowGain: 0.04,
  /** Sustained radial pulse gain for outbursts (× energy × kick). */
  radialGainOut: 2.4,
  /** Inbursts need extra gain to beat crowd pressure. */
  radialGainIn: 3.4,
  /** Fear spreads toward this fraction of the scariest neighbor's fear. */
  fearSpreadCeiling: 0.92,
  /** Speed-cap boost at full flash energy. */
  energySpeedBoost: 1.1,
  /** Speed-cap boost at full fear. */
  fearSpeedBoost: 1.2,
  /** How much a lit inburst particle relaxes separation (0..1). */
  inburstSepRelax: 0.6,
  /** Click-burst seed radius as a fraction of mouseRadius. */
  burstSeedRatio: 0.5,
} as const;

/**
 * Fork-specific constants for the GPU rewrite. The behavior constants above
 * are shared verbatim with the CPU reference; everything here exists only
 * because of the 20× density jump (docs/HANDOFF-GPU.md §5) or the GPU execution
 * model. Each entry says what breaks.
 */
export const GPU_TUNING = {
  /**
   * The particle count all aesthetic params were tuned at (the canonical
   * snapshot). Density compensation is relative to this.
   */
  referenceCount: 2600,
  /**
   * Perceived brightness ≈ count × size² × opacity under additive blending.
   * Rendered size/opacity are scaled by (referenceCount/count)^exponent so
   * the same tuned params read the same at any count. The two exponents sum
   * to ~1 in the size²·opacity product; size takes the larger share so 50k
   * reads as *finer grain*, not just dimmer motes.
   */
  sizeCompExp: 0,
  opacityCompExp: 0.35,
  /**
   * Size compensation is 0 since 2026-10-13: scaling sprites with count
   * made a phone at 12k draw bigger sprites than a desktop at 25k, which
   * read as blur. Opacity compensation stays (owner: "opacity makes
   * sense, size doesn't"), relative to opacityRefCount. The CPU engine
   * never had either; its values live in a feel's `cpu` block.
   */
  /**
   * The count the Opacity slider is literal at. Opacity (not size) scales
   * by (opacityRefCount / count)^opacityCompExp: 0.4 at 25k reads as ~0.52
   * at 12k and ~0.8-1.0 in the low thousands, which is what the owner
   * found right by hand. Separate from referenceCount (2,600), which still
   * scales v3's absolute counts (scatter seeds, wander group size).
   */
  opacityRefCount: 25000,
  /** Compensation is clamped so tiny counts don't blow up (≤ this factor). */
  maxComp: 3.0,
  /**
   * HDR shoulder tonemap knee: below this the transfer is identity, above it
   * brightness compresses asymptotically to 1 while preserving hue. This is
   * the structural "never white" enforcement — additive pile-ups saturate
   * toward the palette hue instead of clipping RGB to white.
   */
  tonemapKnee: 0.72,
  /**
   * Absolute-count params expressed as fractions of referenceCount
   * (HANDOFF §5): scatter's ignition seeds scale with count through this,
   * and params.groupSize is read as "fish per referenceCount".
   */
  scatterIgniteFrac: 12 / 2600,
  /**
   * Contagion normalization at 20× density (HANDOFF §5). The GPU kernel
   * weights each lit neighbor by its remaining heat — (energy − 0.55)/0.45
   * — where v3 counted every lit neighbor at full strength. That starves
   * "spark carriers" (lit fish that fly a perception radius while still
   * contagious and re-seed the burn indefinitely in dense fuel — the
   * cascades-never-die failure) but also slows the fresh wavefront by the
   * mean heat factor; this scale restores the click-cascade growth curve to
   * the measured CPU reference under fair sampling. It's the calibration
   * dial — retune it first if the sampling scheme ever changes.
   */
  transmissionScale: 1.35,
  /**
   * Refractory re-derivation at 50k (invariant §4.3: refractory must exceed
   * the cascade's crossing time, "re-derive this at 50k"). The wave crosses
   * the denser school in ~1.5× the reference time, and the dense fringe can
   * sustain a circulating smolder (a spiral wave) whose lap time marginally
   * outlives the tuned 2.2 s refractory — cascades then never die (the §6
   * cascadeDied probe fails ~1 run in 3). Scaling effective refractory by
   * the same ~1.5× restores the reference's refractory/crossing ratio and
   * starves the spiral. Applied host-side; the user slider keeps meaning.
   */
  refractoryScale: 2.0,
  /**
   * Crowd-pressure compensation around the predator (HANDOFF §5 "kick vs
   * crowd pressure", §6 predator signatures). Two jams at 50k the reference
   * never felt: the dense wall around the cleared column shoves fresh fish
   * inward through pure separation pressure, and the panic wave can't
   * *move* bodies — fleeing fish stall against personal space instead of
   * scattering. Fish relax their own separation by this × max(column
   * falloff, fear-while-threat-near), so evacuation isn't diffusion-jammed
   * and a strike visibly shatters the crowd ("react hard, return hard").
   */
  predatorSepRelax: 0.8,
  /**
   * Fear-spread compensation for fair neighbor sampling (same §5 family and
   * mechanism as transmissionScale): panic spreads toward 0.92× the
   * *sampled* max neighbor fear, and 16-of-~800 fair samples lag the true
   * front of a moving panic wave — without compensation a fast sweep panics
   * ~4× less of the school than the reference (whose cell-order neighbors
   * hugged the front) and the strike reads as a foreground-only flinch.
   * Scaling the approach rate restores the reference's spread reach; the
   * 0.92-of-max ceiling semantics are untouched.
   *
   * Do NOT trade this for locality-biased sampling: an own-cell quota was
   * tried and any position-quantized bias is static in space — it accreted
   * the school into visible sheets along the grid-cell planes.
   *
   * Back to 1.0 since stratified sampling (sampleCandidates): the sampled
   * max-fear now hugs the front like v3's full scan, and at 2.0 a parked
   * cursor panicked 89% of the school (reference ≈ 0.22, bar ≳ 0.2) and the
   * spread-feared crowd swamped the fountain signature (dot −0.08).
   * Measured at 1.0: panic 0.26–0.39, fountain −0.17…−0.41.
   */
  fearSpreadScale: 1.0,
  /**
   * Collision pushout — the anti-clump force, driven by the fine collision
   * grid below. Fair sampling starves close-range separation at 50k (an
   * overlapped pair-mate is one of ~800 candidates for 16 samples), so fish
   * paired up into blobs: 36% of the school had a nearest neighbor < 0.12 u
   * vs ~7% for random placement. Every fish inside pairPushRange×sepR
   * (clamped to one fine cell) pushes away continuously at up to this many
   * u/s² — the v3 separation-clamp magnitude. Fear damps it (threatened
   * schools pack tighter; collision noise would decohere the fountain), the
   * threat's neighborhood disables it (wall shoves would pump fish into the
   * cleared column), and it bypasses the shear-glow sense (dodging a
   * neighbor is not agitation).
   */
  pairPush: 30,
  pairPushRange: 0.3,
  /**
   * The collision grid: a second, fine counting-sort grid (cells of
   * fineCellSize world units, fineGridDims cells along x, y, z) built each frame beside
   * the perception grid, used ONLY for close-range personal space. Within
   * pairPushRange×sepR (clamped to one fine cell), every real overlap is
   * detected *every frame, symmetrically* — the continuous response v3 got
   * from scanning all ~40 neighbors at 2.6k, which no probabilistic
   * sampling can reproduce at 50k: sampled hard shoves break pairs but
   * alignment re-syncs them and overlap re-accumulates (measured 4.7% at
   * 15 s → 29% at 60 s; the fine grid holds 0% flat). Fine cells hold
   * ~0.5–1.5 fish, so the pass costs ~a dozen position reads per particle
   * and three small dispatches. pairPush is now a continuous force in the
   * v3 separation-clamp family (~21 u/s²), not a rarity-compensated kick.
   *
   * The extent must cover everywhere a visible fish can be: a fish outside
   * is clamped into the edge cells, which then pile up every fish beyond
   * that face. The crowd dim (wgsl-render.ts) reads that pile-up as density.
   * A 64³ cube (±14.4 u) dimmed wander groups to 0.2-0.6× brightness as
   * they crossed x ≈ ±14.4, on screen at 16:9 (visible to ±13.5·aspect).
   * x ±32.4 covers aspects to ~2.4:1, y ±21.6 covers portrait phones and
   * wanderers (farR ≈ 2.1 × containRadius), and z keeps ±14.4 for roamDepth
   * 1 and sheet 0. The CPU engine keeps this dense grid; the GPU hashes
   * its cells instead (fineBuckets).
   */
  fineGridDims: [144, 96, 64] as const,
  fineCellSize: 0.45,
  /**
   * The GPU's collision grid is hashed: each cell's coordinates hash into
   * one of this many buckets (a power of two, a multiple of the 256-cell
   * scan block). The dense 144×96×64 grid cost the same to clear and scan
   * at 1,000 fish as at 100,000: 3.5 ms a frame on an iPhone 11, a third
   * of its frame at 12k (2026-10-15). Cells that share a bucket are told
   * apart by each fish's own cell (the pair push) or corrected for on
   * average (crowd dim), and a fish anywhere hashes to its true cell, so
   * nothing piles up in an edge cell any more.
   */
  fineBuckets: 131072,
  /**
   * The hunter wedge: at speed the danger zone would elongate along the
   * heading (wedgeAhead×) and taper at the flanks (wedgeSide×), relaxing to
   * the reference's sphere at rest. Tried and REVERTED to 0 by the owner:
   * fish reacting ahead of the visible cursor read as *randomness*, not
   * hunting — casual mouse movement triggered reactions with no legible
   * cause. Cause-and-effect legibility beats predator realism; the strike
   * (below) carries the hunter fantasy instead, because it's tied to a
   * deliberate gesture. Machinery kept in the kernel for experimentation;
   * both at 0 the zone is exactly v3's sphere.
   */
  wedgeAhead: 0,
  wedgeSide: 0,
  wedgeSpeedRef: 25,
  /**
   * The strike (owner's ask, round two): a flick — pointer at rest bursting
   * past strikeSpeed (u/s) within strikeFlickWindow (s) — detonates a
   * directional V-blast at the lunge tip: fish inside a forward wedge part
   * hard away from the strike line, take contact-grade fear, and a wake of
   * outward ignitions lights the path. Cooldown keeps it a *move* (stalk →
   * lunge → strike), not a mode; sustained fast circling never triggers it.
   * Magnitudes sit in the click-burst family (blast ≈ 9·fall+2).
   */
  strikeSpeed: 32,
  strikeFlickWindow: 0.35,
  strikeCooldown: 1.2,
  /** Strike wedge: reach ×mouseRadius along the heading; V half-width opens
   * from apexWidth×mouseRadius at the cursor to 1×mouseRadius at the tip. */
  strikeReach: 2.2,
  strikeApexWidth: 0.35,
  /**
   * Neighbor candidates examined per fish per frame, stratified across the
   * 27 perception cells in proportion to each cell's population; accepted
   * neighbors still cap at TUNING.maxNeighbors. The first GPU sweep took the
   * first 16 in-range fish in a hash-rotated cell order — but the first cell
   * with in-range fish usually filled all 16 slots, so the sample averaged
   * over *cells*, not fish, and a fish's cohesion target depended on where
   * it sat inside its cell: a static force field with the grid period
   * (measured ±10% density modulation, visible as sheets along the grid
   * planes once the core's mid-tones show). Population-proportional quotas
   * make every fish in the block equally likely to be examined.
   *
   * Sized to the reference's neighbor count: cells have edge = perception,
   * so only 4π/3 ÷ 27 ≈ 15.5% of a uniformly dense 27-cell block lies inside
   * the perception sphere, and 96 candidates accept ~15 in the core (fewer
   * at the fringe, all of them where the block holds < 96 fish). When the
   * cap binds it trims only a few accepts off the tail of the cell order —
   * a second-order echo of the old bias. Cost is about what the old sweep
   * spent reaching 16 accepts. Lower it and contagion (a sum over accepted
   * neighbors) and the sampled max-fear weaken proportionally.
   */
  sampleCandidates: 96,
  /**
   * Speed (u/s) of the turn wave. Swimming measures from the leading
   * shoulder at launch. The original wave follows its vanguard fish.
   * The director allows 2.4 RMS radii of travel plus time to settle.
   */
  turnWaveSpeed: 3.2,
  /** Seconds for one fish to round a bend once the wave reaches it. */
  turnArcSeconds: 0.85,
  /** Length of the propulsive part of a gait cycle, in gait-clock units.
   * Shorter than the shortest interval (0.35), leaving a free glide. */
  strokeDuration: 0.19,
  /** Keep a hint of direction in the glow without a distinct head and tail. */
  swimTaper: 0.6,
  /**
   * The lure (owner's ask: a click is curiosity, not a scare, and subtle).
   * Each click raises the school's interest (lureGain of what is left to
   * 1; it fades with time constant lureHold s, so it only holds while
   * someone keeps clicking) and sends an unseen notice wave out from the
   * click at lureWaveSpeed u/s. The first fish it reaches whose own
   * curiosity threshold sits below the interest dart over, until lureBase
   * are curious, plus lureStep per further click while the interest holds,
   * so only steady clicking gathers more than a handful (lureInside times
   * as many at the school's core, where a handful is lost). A fish loses
   * interest when the interest fades below lureLeave × its threshold:
   * 1-3 s after the last click.
   */
  lureGain: 0.22,
  lureHold: 1.3,
  lureWaveSpeed: 20,
  /** Chance of recruitment in 1/60 s once the wave reaches a curious fish. */
  lureP: 0.25,
  lureBase: 6,
  lureStep: 0.3,
  lureInside: 3,
  lureLeave: 0.45,
  /** Lured fish hold off the click point by 0.6 + lureStandoff·h u (h a
   * per-fish draw), plus up to lureFar u while the interest is below
   * lureClose: one click brings them part way, steady clicking brings them
   * close, and as the interest fades they drift back before they leave.
   * They swim at lureSpeedStart × maxSpeed after one click (cruise is
   * ~0.6×), rising to lureSpeed × as the interest reaches lureFastAt
   * (~4 steady clicks; steady clicking holds the interest near 0.5). */
  lureStandoff: 0.8,
  /** The standoff's scale at the school's core (1 off it): the cursor
   * keeps a hollow ~0.8 u wide there, and lookers at the usual standoff
   * line its rim, lost in the wall. */
  lureInsideNear: 0.3,
  lureFar: 4,
  lureClose: 0.35,
  lureSpeedStart: 0.45,
  lureSpeed: 1.4,
  lureFastAt: 0.4,
  lurePull: 6,
  /** Lured fish ignore the cursor as a predator until it moves more than
   * this many CSS px from the last click: they came to look at it, and a
   * hand never holds a cursor quite still. Once it moves off, it is a
   * predator again until the next click. */
  lureStillPx: 6,
  /**
   * The click's light: a spark leaves the click toward the school (within
   * ±sparkSpread rad of its center), travels at sparkSpeed u/s with a slow
   * meander, and fish within sparkRadius of it flash with probability
   * sparkP per 1/60 s (about a quarter of the fish it passes): a thin line
   * of single flashes running through the school in one direction. Its
   * flashes don't spread (no bubble, no contagion) and part the fish only
   * sparkDart u/s off its path. It ends
   * sparkBeyond × the school's RMS radius past the school's center. (The
   * first lure seeded the click burst instead, which read as a big ring;
   * a fish-to-fish chain either died within a few fish or flared.)
   */
  sparkSpeed: 9,
  sparkSpread: 0.5,
  sparkRadius: 0.4,
  sparkP: 0.06,
  sparkDart: 0.8,
  sparkBeyond: 1.2,
  /** Compute workgroup size for the per-particle kernels. */
  workgroupSize: 128,
  /** Max host→GPU events applied per frame (burst/startle/vanguard/...). */
  maxEvents: 16,
} as const;

export type StyleName = "glow" | "orb" | "spark" | "firefly";

export const STYLES: StyleName[] = ["glow", "orb", "spark", "firefly"];

export const STYLE_IDS: Record<StyleName, number> = {
  glow: 0,
  orb: 1,
  spark: 2,
  firefly: 3,
};

export interface Palette {
  label: string;
  /** Gradient stops, dark → bright. Particles sample along this. */
  stops: string[];
  /** Rare accent color sprinkled in for depth. */
  accent: string;
  accentChance: number;
  /**
   * Color a particle leans toward when excited. Keep it a saturated version
   * of the palette's own hue — never white, so flashes read as the creature
   * brightening rather than fireworks.
   */
  flash: string;
}

export type PaletteName =
  | "emerald"
  | "reef"
  | "firefly"
  | "abyss"
  | "ghost"
  | "violet";

export const PALETTES: Record<PaletteName, Palette> = {
  emerald: {
    label: "Emerald",
    stops: ["#0a5c3f", "#12b56f", "#41f2a0", "#a5ffd2"],
    accent: "#4fc3ff",
    accentChance: 0.05,
    flash: "#57ffae",
  },
  reef: {
    label: "Cyan Reef",
    stops: ["#083b52", "#0fa3b8", "#39e8e0", "#b7fff4"],
    accent: "#58ffb0",
    accentChance: 0.06,
    flash: "#4fe3f2",
  },
  firefly: {
    label: "Firefly",
    stops: ["#4c5a10", "#96a821", "#e8ff5e", "#fbffc9"],
    accent: "#ffb347",
    accentChance: 0.05,
    flash: "#ffe066",
  },
  abyss: {
    label: "Abyss",
    stops: ["#06253d", "#0b5e66", "#19b39b", "#7dffd9"],
    accent: "#3d7bff",
    accentChance: 0.06,
    flash: "#38dfc0",
  },
  ghost: {
    label: "Ghost",
    stops: ["#22343a", "#5f8d8a", "#aee8d8", "#f2fffa"],
    accent: "#8fd0ff",
    accentChance: 0.04,
    flash: "#bdf2de",
  },
  violet: {
    label: "Violet",
    stops: ["#2a0b52", "#6b2fd6", "#b06bff", "#ead2ff"],
    accent: "#41f2a0",
    accentChance: 0.06,
    flash: "#c894ff",
  },
};

export interface SwarmParams {
  /** Global simulation speed multiplier. */
  timeScale: number;

  // --- Flocking (boids) ---
  cohesion: number;
  alignment: number;
  separation: number;
  /** Neighbor perception radius in world units. */
  perception: number;
  maxSpeed: number;
  drag: number;

  // --- School behavior (the swarm director) ---
  /** Weight of the school's collective will (cruise/turn propulsion). */
  schoolDrive: number;
  /** How often the school changes its mind (mood transition rate). */
  tempo: number;
  /** Rate of spontaneous false alarms sweeping the school. */
  startle: number;
  /** Burst-and-glide swimming intensity (thrust impulses, then coasting). */
  gait: number;
  /** 1 for swimming strokes and banking turns, 0 for the original impulses. */
  swim: number;
  /**
   * Fork lever. How often and how hard the school contracts in on itself, then
   * releases (the director's CONTRACT mood). 0 = the reference FSM exactly;
   * 1 sends ~35% of cruise/mill exits into a contraction.
   */
  collapse: number;
  /**
   * Fork lever. Stretches the school along its heading: anisotropic cohesion
   * (weaker along, stronger across) so it travels as a shoal, not a ball.
   * 0 = the reference's isotropic cohesion.
   */
  shape: number;
  /**
   * Fork lever. Selfish-herd drive: every fish wants deeper into the school,
   * edge fish hardest, so the body pulses against its own crowd pressure.
   * The director swells it during a contraction. 0 = the reference.
   */
  herd: number;
  /**
   * Fork lever. Waves of agitation at rest: on a random clock a pocket of fish
   * takes fear and darts outward; fear contagion carries the shiver through
   * the school and the regroup/alarm machinery re-contracts it. No light.
   * Scales the event rate. 0 = no events (the reference).
   */
  shiver: number;
  /**
   * Fork lever. Flattens the school toward the view plane: a damped z spring
   * toward the school's mean depth plus stronger depth cohesion. 25k fish
   * stacked ~20 deep along the camera axis average density waves away; a
   * school a few fish deep shows them. 0 = the reference.
   */
  sheet: number;

  // --- Ambient motion ---
  flowStrength: number;
  flowScale: number;
  swirl: number;
  jitter: number;
  breathe: number;
  containRadius: number;
  /** How far the swarm's roaming attractor travels — the shoal cruises. */
  roam: number;
  /**
   * How much of that roaming (and of the heading) happens in depth, toward
   * and away from the camera. 1 = v3 (z amplitude 0.45× roam, heading
   * pitch up to ±0.3); 0 = the school stays in the camera plane.
   */
  roamDepth: number;
  /** Rotating-vortex (fish mill) force around the swarm's own center. */
  mill: number;

  // --- Wanderers (drift away & reunite) ---
  wanderRate: number;
  groupSize: number;
  wanderPull: number;
  returnPull: number;

  // --- Pointer (predator) ---
  mouseRadius: number;
  /**
   * Fork lever. Crispness of the danger zone's edge: the escape and fear
   * falloffs ramp over [bite, 1] of the radius instead of [0, 1]. 0 = the
   * reference's soft gravity-like push; high = nothing until a fish is
   * close, then a full-strength bolt (a predator, not a well).
   */
  bite: number;
  /**
   * Fork lever. How far fear carries a fish out of the school before it
   * regroups: fear above 1 - flight keeps it fleeing past the threat band,
   * so with panic spread the hit fish take neighbors with them. 0 = v3.
   */
  flight: number;
  /**
   * Fork lever. How violently frightened fish rush back to the school's
   * center once the threat is gone: they drive for the centroid (not just
   * the edge) and overshoot through it. 0 = v3.
   */
  rally: number;
  /**
   * Fork lever. The school evades a parked predator as a body: its center
   * shifts away and fish slide around the threat instead of holding a
   * static shell. 0 = v3.
   */
  evade: number;
  repelForce: number;
  splash: number;
  /** How hard frightened particles keep swimming away from the cursor. */
  fleeForce: number;
  /** How quickly fear wears off (per second). */
  fearDecay: number;
  /** How strongly panic spreads to neighbors. */
  fearSpread: number;
  /**
   * Post-threat cohesion surge: once the predator is out of range, still-
   * frightened particles rush back to the shoal instead of dispersing.
   */
  regroup: number;

  // --- Chain reactions (excitable medium) ---
  transmission: number;
  spontaneous: number;
  flashDecay: number;
  refractory: number;
  flashBrightness: number;
  kick: number;
  /** Chance a spontaneous cascade collapses inward instead of bursting out. */
  inburst: number;

  // --- Appearance ---
  particleSize: number;
  opacity: number;
  twinkle: number;
  /** Shear-triggered luminescence: agitated particles glow brighter. */
  motionGlow: number;
  /** Velocity stretching: fast particles render as streaks, not dots. */
  stretch: number;
  /**
   * How much a lit (cascade) fish grows: sprite size × (1 + energy ×
   * flashSize). v3 hard-coded 0.45; 0 = light only, no swelling.
   */
  flashSize: number;
  /**
   * Crowd dim (0..1): fish in cores denser than the nominal
   * school fade by (nominal / local)^(0.8 * crowdDim), so additive pile-ups
   * read as a denser school rather than one blown-out glowing spot. 0 = off
   * (bit-identical to before).
   */
  crowdDim: number;
  /**
   * Accent share (appearance only): fraction of fish that take the
   * palette's accent color. 0 removes them. Replaces the palette's own
   * accentChance on both backends.
   */
  accentShare: number;
}

export const DEFAULT_PARAMS: SwarmParams = {
  timeScale: 1.0,

  cohesion: 1.0,
  alignment: 1.3,
  separation: 1.5,
  perception: 2.3,
  maxSpeed: 3.2,
  drag: 0.55,

  schoolDrive: 1.0,
  tempo: 1.0,
  startle: 0.5,
  gait: 0.8,
  swim: 0,
  collapse: 0,
  shape: 0,
  herd: 0,
  shiver: 0,
  sheet: 0,

  flowStrength: 0.9,
  flowScale: 0.09,
  swirl: 0.45,
  jitter: 0.4,
  breathe: 0.06,
  containRadius: 9,
  roam: 0.45,
  roamDepth: 1.0,
  mill: 0.2,

  wanderRate: 0.45,
  groupSize: 12,
  wanderPull: 1.0,
  returnPull: 1.6,

  mouseRadius: 6.5,
  bite: 0,
  flight: 0,
  rally: 0,
  evade: 0,
  repelForce: 38,
  splash: 1.0,
  fleeForce: 30,
  fearDecay: 1.1,
  fearSpread: 1.3,
  regroup: 1.6,

  transmission: 2.8,
  spontaneous: 0.45,
  flashDecay: 2.4,
  refractory: 2.2,
  flashBrightness: 0.9,
  kick: 2.2,
  inburst: 0.35,

  particleSize: 1.6,
  opacity: 0.85,
  twinkle: 0.55,
  motionGlow: 0.9,
  stretch: 1.3,
  flashSize: 0.45,
  crowdDim: 0,
  accentShare: 0.05,
};
