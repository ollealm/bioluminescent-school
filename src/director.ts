import { DEFAULT_PARAMS, GPU_TUNING, type SwarmParams } from "./params";
import { initialHeading, turnArc } from "./swim";

export type Vec3 = { x: number; y: number; z: number };

const M_CRUISE = 0;
const M_TURN = 1;
const M_MILL = 2;
const M_HOVER = 3;
const M_STARTLE = 4;
const M_CONTRACT = 5;

const MOOD_NAMES = ["cruise", "turn", "mill", "hover", "startle", "contract"];

/**
 * Shared, once-per-frame decisions for the school. Each engine supplies
 * its latest measurements and applies events to its own particle storage.
 */
export abstract class SchoolDirector {
  readonly params: SwarmParams;
  protected count = 0;
  protected rmsRadius = 0;
  protected meanFear = 0;

  private mood = M_CRUISE;
  private moodTimer = 6;
  /** Dev test control: pin the director to one mood (index), null = the FSM. */
  private forced: number | null = null;
  protected headX = 1;
  protected headY = 0;
  protected headZ = 0;
  // The original turn follows one leader. Swimming uses a timed arc
  // that propagates from the leading shoulder instead.
  protected turnOldX = 1;
  protected turnOldY = 0;
  protected turnOldZ = 0;
  protected turnIndex = 0;
  protected turnRadius = 0;
  protected turnActive = 0;
  protected arc = 0;
  /** An alarm collapse waiting for a running turn to finish. */
  private alarmPending = false;
  /** Consecutive turns (through cruise) since another mood; capped at 2. */
  private turnsInARow = 0;
  private startleClock = 25;
  /** Countdown to the next resting agitation wave (shiver). */
  private shiverClock = 8;
  // Smoothed mood multipliers (live) and their targets
  protected dirAlign = 1;
  protected dirCoh = 1;
  protected dirMill = 0;
  protected dirDrive = 1;
  protected dirSpeed = 0.6;
  /** Separation gain: 1 except the 1.25 pop released after a contraction. */
  protected dirSep = 1;
  /** Herd-drive gain: swells while contracting, 1 otherwise. */
  protected dirHerd = 1;
  private tgtAlign = 1;
  private tgtCoh = 1;
  private tgtMill = 0;
  private tgtDrive = 1;
  private tgtSpeed = 0.6;
  private tgtSep = 1;
  private tgtHerd = 1;

  // Alarm-triggered collapse: a scare that subsides pulls the whole school
  // into a bait ball.
  /** meanFear smoothed over ~0.15 s. */
  private alarm = 0;
  /** Running max of alarm, decaying back toward it at 1/s. */
  private alarmPeak = 0;
  private alarmCooldown = 0;
  /** Set right before enterMood(M_CONTRACT) to pick the harder contraction. */
  private contractFromAlarm = false;

  protected constructor(aspect: number, initial?: Partial<SwarmParams>) {
    this.params = { ...DEFAULT_PARAMS, ...initial };
    const a = initialHeading(aspect, this.params.swim);
    this.headX = Math.cos(a);
    this.headY = Math.sin(a);
  }

  protected abstract startlePocket(at?: Vec3): void;
  protected abstract spawnShiver(): void;
  protected abstract seedTurnVanguard(leader: number): void;
  protected abstract seedBankingTurn(): void;

  getCount(): number {
    return this.count;
  }

  /** Current director mood, for harnesses and debugging. */
  get moodName(): string {
    return MOOD_NAMES[this.mood];
  }

  get moodNames(): readonly string[] {
    return MOOD_NAMES;
  }

  get forcedMood(): string | null {
    return this.forced === null ? null : MOOD_NAMES[this.forced];
  }

  /**
   * Pin the director to one mood so it can be judged in isolation; null
   * hands control back to the FSM (the current mood runs out its timer).
   */
  forceMood(name: string | null): void {
    const i = name === null ? -1 : MOOD_NAMES.indexOf(name);
    this.forced = i < 0 ? null : i;
    if (this.forced !== null) this.enterForced();
  }

  /** Re-enter the pinned mood; startle goes through startle() so its pocket fires again. */
  private enterForced(): void {
    if (this.forced === M_STARTLE) this.startle();
    else this.enterMood(this.forced!);
  }

  /** RMS radius of a uniform ball filling 0.8 × the tank: R·√(3/5). */
  protected nominalRmsRadius(): number {
    return this.params.containRadius * 0.8 * Math.sqrt(3 / 5);
  }

  startle(at?: Vec3): void {
    this.startlePocket(at);
    // While pinned to another mood a startle is just its pocket, so the
    // forced mood stays isolated.
    if (this.forced === null || this.forced === M_STARTLE) this.enterMood(M_STARTLE);
  }

  private enterMood(mood: number): void {
    const P = this.params;
    const tempo = Math.max(0.25, P.tempo);
    const prev = this.mood;
    this.mood = mood;
    // Released from a contraction, the school pops outward (separation
    // 1.25) whatever mood it enters. The turn wave is not cleared here: it
    // outlives the turn mood so the school never snaps onto the heading.
    const popAfterContract = prev === M_CONTRACT && mood !== M_CONTRACT;
    this.tgtSep = 1;
    this.tgtHerd = 1;

    switch (mood) {
      case M_CRUISE:
        this.moodTimer = (7 + Math.random() * 8) / tempo;
        this.tgtAlign = 1.1;
        this.tgtCoh = 1.0;
        this.tgtMill = 0;
        this.tgtDrive = 1.0;
        this.tgtSpeed = 0.5 + Math.random() * 0.35;
        // Sometimes ease into a slightly new direction.
        if (Math.random() < 0.45) this.pickNewHeading(10, 40);
        break;
      case M_TURN: {
        this.turnsInARow++;
        // The wave's crossing time plus a beat to settle, not a tempo-
        // scaled constant: a turn that ends before the front has crossed
        // snaps the rest of the school and reads as a second turn.
        this.moodTimer =
          (2.4 * this.rmsRadius) / GPU_TUNING.turnWaveSpeed + 0.8 + Math.random() * 0.6;
        this.tgtAlign = 1.6;
        this.tgtCoh = 0.95;
        this.tgtMill = 0;
        // Softer than v3's 1.5: alignment carries the wave, the will
        // doesn't swing the whole school at once.
        this.tgtDrive = 1.2;
        this.tgtSpeed = 0.95;
        this.turnOldX = this.headX;
        this.turnOldY = this.headY;
        this.turnOldZ = this.headZ;
        this.pickNewHeading(70, 155);
        // Preserve the random sequence when switching swimming on.
        const leader = (Math.random() * this.count) | 0;
        this.turnIndex = leader;
        this.turnRadius = 0;
        this.turnActive = P.swim ? 0 : 1;
        this.arc = turnArc(this.turnOldX, this.turnOldY, this.headX, this.headY, 0);
        if (P.swim) this.seedBankingTurn();
        else this.seedTurnVanguard(leader);
        break;
      }
      case M_MILL:
        this.turnsInARow = 0;
        this.moodTimer = (6 + Math.random() * 7) / tempo;
        this.tgtAlign = 1.25;
        this.tgtCoh = 1.05;
        this.tgtMill = 1.1;
        this.tgtDrive = 0.4;
        this.tgtSpeed = 0.5;
        break;
      case M_HOVER:
        this.turnsInARow = 0;
        this.moodTimer = (3.5 + Math.random() * 5) / tempo;
        this.tgtAlign = 0.85;
        this.tgtCoh = 1.15;
        this.tgtMill = 0.08;
        this.tgtDrive = 0.15;
        this.tgtSpeed = 0.14;
        break;
      case M_STARTLE:
        this.moodTimer = 1.3 + Math.random() * 0.5;
        this.tgtAlign = 1.9;
        this.tgtCoh = 1.0;
        this.tgtMill = 0;
        this.tgtDrive = 0.9;
        this.tgtSpeed = 1.0;
        break;
      case M_CONTRACT: {
        // The school draws in on itself: cohesion swells, the shared will
        // slackens, a slight swirl keeps the condensing body alive.
        // Personal space never gives (relaxing it crushed the GPU school
        // into one glowing mass); arrival damping bounds the squeeze.
        const c = P.collapse;
        this.tgtAlign = 0.7;
        this.tgtMill = 0.25;
        this.tgtDrive = 0.25;
        if (this.contractFromAlarm) {
          // After a scare the whole school balls up: shorter, harder, and
          // the herd drive surges.
          this.contractFromAlarm = false;
          this.moodTimer = (1.6 + Math.random() * 1.0) / tempo;
          this.tgtCoh = 1.0 + 1.4 * c;
          this.tgtSpeed = 0.45;
          this.tgtHerd = 1 + 2.5 * c;
        } else {
          this.moodTimer = (2.2 + Math.random() * 1.8) / tempo;
          this.tgtCoh = 1.0 + 0.9 * c;
          this.tgtSpeed = 0.35;
          this.tgtHerd = 1 + 1.2 * c;
        }
        break;
      }
    }
    if (popAfterContract) this.tgtSep = 1.25;
  }

  private pickNextMood(): number {
    // Collapse diverts a share of cruise/mill exits into a contraction.
    // No draw at 0: v3's FSM, untouched.
    const c = this.params.collapse;
    if (
      c > 0 &&
      (this.mood === M_CRUISE || this.mood === M_MILL) &&
      Math.random() < Math.min(0.5, 0.2 * c)
    ) {
      return M_CONTRACT;
    }
    const r = Math.random();
    switch (this.mood) {
      case M_CRUISE:
        // Turns chain through cruise; after two in a row the school does
        // something else first (back-to-back turns read as disruptive).
        if (this.turnsInARow >= 2) {
          this.turnsInARow = 0;
          return r < 0.5 ? M_MILL : M_HOVER;
        }
        return r < 0.5 ? M_TURN : r < 0.72 ? M_MILL : M_HOVER;
      case M_TURN:
        return M_CRUISE;
      case M_MILL:
        return r < 0.55 ? M_TURN : r < 0.75 ? M_HOVER : M_CRUISE;
      case M_HOVER:
        return r < 0.55 ? M_CRUISE : M_TURN;
      case M_CONTRACT:
        // Release into cruise, not a turn: contract → turn → cruise → turn
        // chained into near-continuous turning.
        return M_CRUISE;
      default:
        return M_CRUISE;
    }
  }

  private pickNewHeading(minDeg: number, maxDeg: number): void {
    const ang =
      ((minDeg + Math.random() * (maxDeg - minDeg)) * Math.PI) / 180 *
      (Math.random() < 0.5 ? -1 : 1);
    const c = Math.cos(ang);
    const s = Math.sin(ang);
    const hx = this.headX * c - this.headY * s;
    const hy = this.headX * s + this.headY * c;
    // Pitch scales with roamDepth (1 = v3's ±0.3).
    const zd = Math.max(0, Math.min(1, this.params.roamDepth ?? 1));
    let hz = this.headZ + (Math.random() - 0.5) * 0.4 * zd;
    hz = Math.max(-0.3 * zd, Math.min(0.3 * zd, hz));
    const l = Math.sqrt(hx * hx + hy * hy + hz * hz) || 1;
    this.headX = hx / l;
    this.headY = hy / l;
    this.headZ = hz / l;
  }

  private bendHeading(x: number, y: number, k: number): void {
    const nx = this.headX + (x - this.headX) * k;
    const ny = this.headY + (y - this.headY) * k;
    const nz = this.headZ * (1 - k * 0.5);
    const length = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1;
    this.headX = nx / length;
    this.headY = ny / length;
    this.headZ = nz / length;
  }

  /** One update per frame. Home is an offset from the latest centroid. */
  protected updateDirector(
    dt: number, homeX: number, homeY: number,
    evadeWeight: number, evadeX: number, evadeY: number,
  ): void {
    const P = this.params;

    // Spontaneous false alarms.
    this.startleClock -= dt;
    if (this.startleClock <= 0) {
      this.startleClock = (14 + Math.random() * 26) / Math.max(0.05, P.startle);
      if (P.startle > 0.02 && this.mood !== M_STARTLE) this.startle();
    }

    // Resting shivers: per-fish fear and a dart, never a mood change.
    const shiver = P.shiver ?? 0;
    if (shiver > 0.02) {
      this.shiverClock -= dt;
      if (this.shiverClock <= 0) {
        this.shiverClock = (6 + Math.random() * 6) / Math.max(0.05, shiver);
        // A single pocket rarely raises mean fear enough on its own.
        // Set the peak so its decay can trigger a contraction.
        this.alarm = Math.max(this.alarm, 0.12);
        this.alarmPeak = Math.max(this.alarmPeak, 0.12);
        this.spawnShiver();
      }
    }

    // The front keeps growing after the turn mood ends until it has
    // crossed the school; a new turn re-arms it from zero.
    if (this.turnActive > 0) {
      this.turnRadius += GPU_TUNING.turnWaveSpeed * dt;
      if (this.turnRadius > 3.0 * this.rmsRadius + 2) this.turnActive = 0;
    }
    this.moodTimer -= dt;
    if (this.moodTimer <= 0) {
      // Pinned: re-enter so turn keeps turning and contract keeps contracting.
      if (this.forced !== null) this.enterForced();
      else this.enterMood(this.mood === M_STARTLE ? M_CRUISE : this.pickNextMood());
    }

    // Alarm collapse: once a real scare subsides (alarm under half its
    // recent peak), the school collapses in on itself. Unreachable at
    // collapse 0.
    this.alarm += (this.meanFear - this.alarm) * (1 - Math.exp(-dt / 0.15));
    this.alarmPeak += (this.alarm - this.alarmPeak) * (1 - Math.exp(-dt));
    if (this.alarm > this.alarmPeak) this.alarmPeak = this.alarm;
    this.alarmCooldown -= dt;
    if (
      P.collapse > 0 &&
      this.forced === null &&
      this.alarmPeak > 0.08 &&
      this.alarm < 0.5 * this.alarmPeak &&
      this.mood !== M_CONTRACT &&
      this.mood !== M_STARTLE &&
      this.alarmCooldown <= 0
    ) {
      // A running turn finishes first: a contraction cutting it short read
      // as a new turn starting before the last one ended.
      this.alarmPending = true;
      this.alarmPeak = this.alarm;
      this.alarmCooldown = 4;
    }
    if (
      this.alarmPending &&
      this.mood !== M_TURN &&
      this.mood !== M_CONTRACT &&
      this.mood !== M_STARTLE
    ) {
      this.alarmPending = false;
      this.contractFromAlarm = true;
      this.enterMood(M_CONTRACT);
    }

    const distance = Math.sqrt(homeX * homeX + homeY * homeY);
    const radius = P.containRadius;
    if (distance > radius * 0.4) {
      const weight = ((distance - radius * 0.4) / radius) * dt * 2.8;
      this.bendHeading(homeX / distance, homeY / distance, Math.min(1, weight));
    }
    if (evadeWeight > 0) {
      const length = Math.hypot(evadeX, evadeY);
      if (length > 1e-6) {
        this.bendHeading(evadeX / length, evadeY / length, Math.min(1, evadeWeight * dt * 4));
      }
    }
    this.arc = turnArc(this.turnOldX, this.turnOldY, this.headX, this.headY, this.arc);

    // Ease the live multipliers toward the mood's targets.
    const k = 1 - Math.exp(-dt * 1.6);
    this.dirAlign += (this.tgtAlign - this.dirAlign) * k;
    this.dirCoh += (this.tgtCoh - this.dirCoh) * k;
    this.dirMill += (this.tgtMill - this.dirMill) * k;
    this.dirDrive += (this.tgtDrive - this.dirDrive) * k;
    this.dirSpeed += (this.tgtSpeed - this.dirSpeed) * k;
    // Snap home so an idle lever leaves separation and herd at exactly the
    // user's weight (the ease alone only approaches it).
    this.dirSep += (this.tgtSep - this.dirSep) * k;
    if (Math.abs(this.tgtSep - this.dirSep) < 1e-4) this.dirSep = this.tgtSep;
    this.dirHerd += (this.tgtHerd - this.dirHerd) * k;
    if (Math.abs(this.tgtHerd - this.dirHerd) < 1e-4) this.dirHerd = this.tgtHerd;
  }
}
