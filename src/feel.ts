import { DEFAULT_PARAMS, type SwarmParams } from "./params";
import { CATEGORY_KEYS, PRESET_REGISTRY, type PresetCategory } from "./presets";
import type { Snapshot, SwarmSystem } from "./system";

export const CPU_CAPACITY = 8000;
const DEFAULT_FEEL = "olle-work";

/** Save a snapshot into snapshots/<name>.json to load with ?feel=<name>. */
export function selectedFeel(): Snapshot {
  const snapshots = import.meta.glob<Snapshot>("../snapshots/*.json", {
    eager: true,
    import: "default",
  });
  const name = new URLSearchParams(location.search).get("feel");
  const selected = name && snapshots[`../snapshots/${name}.json`];
  if (name && !selected) console.warn(`[feel] unknown ?feel=${name}`);
  return selected || snapshots[`../snapshots/${DEFAULT_FEEL}.json`];
}

interface FeelOptions {
  coarse: boolean;
  reducedMotion: boolean;
  countOverride: number;
  carry?: Snapshot;
}

/** Resolve the same settings for the initial spawn, a device loss and Reset.
 * The saved GPU count is for reference. Density follows the device and URL. */
export function resolveFeel(
  feel: Snapshot,
  backend: "gpu" | "cpu",
  { coarse, reducedMotion, countOverride, carry }: FeelOptions,
): Snapshot {
  const defaults = { ...DEFAULT_PARAMS, ...feel.params };
  const params = { ...defaults, ...carry?.params };
  const override = Number.isFinite(countOverride) && countOverride >= 1
    ? Math.max(64, Math.floor(countOverride))
    : 0;
  let count = carry?.count ?? (override || (coarse ? 25000 : 50000));

  if (backend === "cpu") {
    const { count: cpuCount = 4000, ...overrides } = feel.cpu ?? {};
    // A GPU-sized URL should still leave a usable fallback on a slower device.
    count = override && override <= CPU_CAPACITY
      ? override
      : Math.min(cpuCount, coarse ? 2200 : CPU_CAPACITY);
    for (const key of Object.keys(overrides) as (keyof SwarmParams)[]) {
      // Preserve live slider changes across device loss. Only untouched
      // GPU defaults should be replaced by their CPU equivalents.
      if (params[key] === defaults[key]) params[key] = overrides[key]!;
    }
  }

  // A carried snapshot already includes any slowdown.
  if (!carry && reducedMotion) {
    params.timeScale = 0.5;
    params.spontaneous *= 0.4;
  }
  const state = carry ?? feel;
  return { ...state, count, params, accent: state.accent ?? null, base: state.base ?? null };
}

export function applyFeel(system: SwarmSystem, snapshot: Snapshot): void {
  // A reset can resize the existing school without respawning it.
  const { count, ...settings } = snapshot;
  system.applySnapshot(settings);
  if (system.getCount() !== count) {
    if (system.resize) system.resize(count);
    else system.rebuild(count);
  }
  // A tuned snapshot can retain the name of a preset it no longer matches.
  for (const cat of Object.keys(CATEGORY_KEYS) as PresetCategory[]) {
    const preset = PRESET_REGISTRY[cat][system.presetNames[cat]];
    if (!preset) continue;
    const base = { ...DEFAULT_PARAMS, ...preset.params };
    if (CATEGORY_KEYS[cat].some((k) => system.params[k] !== base[k])) {
      system.presetNames[cat] = "";
    }
  }
}
