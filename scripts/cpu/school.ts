import * as THREE from "three";
import { ParticleSystem } from "../../src/cpu/ParticleSystem";
import { applyFeel, CPU_CAPACITY, resolveFeel } from "../../src/feel";
import type { Snapshot } from "../../src/system";
import snap from "../../snapshots/olle-work.json";

/** Match the page's CPU spawn, including settings needed before the first frame. */
export function createSchool(coarse: boolean, camera?: THREE.PerspectiveCamera): ParticleSystem {
  const settings = resolveFeel(snap as Snapshot, "cpu", { coarse, reducedMotion: false, countOverride: 0 });
  const system = new ParticleSystem(new THREE.Scene(), {
    camera, count: settings.count, capacity: CPU_CAPACITY, initial: settings.params,
  });
  applyFeel(system, settings);
  return system;
}
