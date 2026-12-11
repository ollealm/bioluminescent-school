import type { SwarmParams } from "./params";

/** Leave room for the first run on a narrow phone. Subsequent turns
 * have the full circle on any screen. */
export function initialHeading(aspect: number, swim: number): number {
  const a = Math.random() * 2 * Math.PI;
  if (!swim || aspect >= 1) return a;
  const vertical = a < Math.PI ? Math.PI / 2 : 1.5 * Math.PI;
  return vertical + (a - vertical) * aspect * aspect;
}

/** Keep the same sense of rotation if the home or predator steering bends
 * the destination across ±π while the back of the school is still turning. */
export function turnArc(
  oldX: number, oldY: number, x: number, y: number, previous: number,
): number {
  const angle = Math.atan2(oldX * y - oldY * x, oldX * x + oldY * y);
  const tau = 2 * Math.PI;
  return angle + tau * Math.round((previous - angle) / tau);
}

/** Put the vanguard on the inside shoulder of the approaching bend. The
 * center only seeds the wave. It never pulls a fish toward a destination. */
export function turnOrigin(
  x: number, y: number, z: number, radius: number,
  hx: number, hy: number, arc: number,
): [number, number, number] {
  const side = Math.sign(arc) * 0.35;
  return [
    x + radius * (0.85 * hx - side * hy),
    y + radius * (0.85 * hy + side * hx),
    z,
  ];
}

/** Open midway through a bend. Stretch the spawn along the heading,
 * narrow its trailing end and launch each fish along the local tangent.
 * The ordinary forces take over from frame one. The GPU interleaves
 * position and velocity, the CPU keeps two packed arrays. */
export function startSwimming(
  pos: Float32Array, vel: Float32Array, stride: number, velOffset: number,
  params: SwarmParams, hx: number, hy: number,
): void {
  const r = Math.max(0.01, params.containRadius * 0.8);
  const bend = (hx < 0 ? -1 : 1) * 0.58;
  const speed = 0.35 * params.maxSpeed;
  for (let i = 0; i < pos.length; i += stride) {
    const u = pos[i] / r;
    const along = pos[i] * 1.55;
    const across = pos[i + 1] * (0.62 + 0.24 * u) + bend * r * (u * u - 0.2);
    const slope = 2 * bend * u / 1.55;
    const pace = speed / Math.sqrt(1 + slope * slope);
    pos[i] = along * hx - across * hy;
    pos[i + 1] = along * hy + across * hx;
    pos[i + 2] *= 0.55;
    vel[i + velOffset] += pace * (hx - slope * hy);
    vel[i + velOffset + 1] += pace * (hy + slope * hx);
  }
}
