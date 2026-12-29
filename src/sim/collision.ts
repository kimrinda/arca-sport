// Lightweight 2D spatial hash collision for roadside assets.
//
// Guardrails are segment capsules, buildings and walls are oriented
// boxes, trees and poles are circles. The car is a two circle capsule
// (front and rear axle circles) resolved with a minimum translation
// vector, tangential sliding, small restitution and impact scrub, so
// a scrape deflects the car instead of pinning it to the barrier.
//
// Coordinates are world x/z metres. Yaw follows the sim convention:
// forward is (cos yaw, sin yaw) in x/z. Heights are ignored; this is
// the ground plane footprint layer that sits beside surfaceHeight.
//
// Allocation contract: registration allocates, queries and resolves do
// not, provided the caller reuses the output objects (create one
// CollisionResult and one id array at startup and pass them in).

/** Spatial hash cell size in metres. */
export const COLLISION_CELL_SIZE = 16;

/** Fraction of inward normal speed returned as separation speed. */
export const COLLISION_RESTITUTION = 0.12;

/** Tangential speed kept after a light impact. */
export const COLLISION_SCRUB_MAX_KEEP = 0.96;

/** Tangential speed kept after a hard impact. */
export const COLLISION_SCRUB_MIN_KEEP = 0.88;

/** Inward speed below this is a resting scrape: no bounce, no scrub. */
export const COLLISION_RESTING_SPEED = 0.25;

/** Clearance every non-guardrail prop must keep beyond the corridor edge. */
export const PROP_PLACEMENT_MARGIN = 0.8;

export type ColliderKind = "segment" | "obb" | "circle";

export interface ColliderOptions {
  /** Overrides COLLISION_RESTITUTION for this collider. */
  restitution?: number;
  /** Free-form label for audio, sparks or debugging. */
  tag?: string;
}

export interface SegmentCapsuleCollider extends ColliderOptions {
  kind: "segment";
  ax: number;
  az: number;
  bx: number;
  bz: number;
  radius: number;
}

export interface ObbCollider extends ColliderOptions {
  kind: "obb";
  x: number;
  z: number;
  halfX: number;
  halfZ: number;
  yaw: number;
}

export interface CircleCollider extends ColliderOptions {
  kind: "circle";
  x: number;
  z: number;
  radius: number;
}

export type ColliderInput = SegmentCapsuleCollider | ObbCollider | CircleCollider;

/** Mutable car footprint and velocity, updated in place by resolveCar. */
export interface CarCapsuleBody {
  x: number;
  z: number;
  vx: number;
  vz: number;
  yaw: number;
  /** Distance from car centre to each axle circle centre. */
  halfWheelbase: number;
  /** Radius of each axle circle. Use spec.width * 0.48. */
  radius: number;
}

/** Mutable single circle body, updated in place by resolveCircle. */
export interface CircleBody {
  x: number;
  z: number;
  vx: number;
  vz: number;
  radius: number;
}

/** Reusable resolve output. Create once, pass in every step. */
export interface CollisionResult {
  hit: boolean;
  /** Number of collider contacts resolved this call. */
  contacts: number;
  /** Deepest penetration found before positional correction, metres. */
  penetration: number;
  /** Unit normal of the strongest contact, pointing away from the collider. */
  normalX: number;
  normalZ: number;
  /** Inward normal speed of the strongest contact before response, m/s. */
  impactSpeed: number;
  /** Id of the strongest contact collider, or -1 when there was no hit. */
  colliderId: number;
  /** Tag of the strongest contact collider, if it has one. */
  tag: string | undefined;
}

export function createCollisionResult(): CollisionResult {
  return {
    hit: false,
    contacts: 0,
    penetration: 0,
    normalX: 0,
    normalZ: 0,
    impactSpeed: 0,
    colliderId: -1,
    tag: undefined
  };
}

/**
 * Tangential speed multiplier for an impact of the given inward speed.
 * Resting scrapes keep all tangential speed; real impacts keep between
 * COLLISION_SCRUB_MAX_KEEP and COLLISION_SCRUB_MIN_KEEP.
 */
export function collisionScrubFactor(impactSpeed: number): number {
  if (!(impactSpeed > COLLISION_RESTING_SPEED)) return 1;
  const keep = COLLISION_SCRUB_MAX_KEEP - impactSpeed * 0.008;
  return keep < COLLISION_SCRUB_MIN_KEEP ? COLLISION_SCRUB_MIN_KEEP : keep;
}

/** Fill a reusable body from car spec dimensions. Radius is width * 0.48. */
export function setCarCapsuleBody(
  body: CarCapsuleBody,
  x: number,
  z: number,
  vx: number,
  vz: number,
  yaw: number,
  wheelbase: number,
  width: number
): CarCapsuleBody {
  body.x = x;
  body.z = z;
  body.vx = vx;
  body.vz = vz;
  body.yaw = yaw;
  body.halfWheelbase = wheelbase * 0.5;
  body.radius = width * 0.48;
  return body;
}

// Placement margin helpers. Guardrails sit flush at corridorHalf and
// register segment capsules there; every other prop (building, tree,
// sign, boulder, pole) must keep its footprint outside
// corridorHalf + PROP_PLACEMENT_MARGIN.

/** Signed clearance of a prop footprint beyond the corridor edge. */
export function placementClearance(
  corridorHalf: number,
  lateral: number,
  propRadius: number = 0
): number {
  return Math.abs(lateral) - propRadius - corridorHalf;
}

/** True when a prop footprint respects the placement margin. */
export function isPlacementClear(
  corridorHalf: number,
  lateral: number,
  propRadius: number = 0,
  margin: number = PROP_PLACEMENT_MARGIN
): boolean {
  // Small epsilon so a prop placed exactly at the margin passes
  // despite floating point subtraction error.
  return placementClearance(corridorHalf, lateral, propRadius) >= margin - 1e-9;
}

/** Smallest absolute lateral a prop centre may use at this corridor width. */
export function minPropLateral(
  corridorHalf: number,
  propRadius: number = 0,
  margin: number = PROP_PLACEMENT_MARGIN
): number {
  return corridorHalf + margin + propRadius;
}

/** Lateral position of a guardrail line on the given side (-1 or 1). */
export function guardrailLateral(corridorHalf: number, side: number): number {
  return (side < 0 ? -1 : 1) * corridorHalf;
}

/**
 * Footprint radius of an OBB along the road lateral axis, for the
 * placement helpers above. relativeYaw is the angle between the
 * box halfX axis and the road tangent: aligned with the road the
 * lateral extent is halfZ, square across it the extent is halfX.
 * Pass the result as propRadius to isPlacementClear or
 * minPropLateral so a rotated building keeps the full margin.
 */
export function obbPlacementRadius(
  halfX: number,
  halfZ: number,
  relativeYaw: number
): number {
  const hx = Math.max(0, Number.isFinite(halfX) ? halfX : 0);
  const hz = Math.max(0, Number.isFinite(halfZ) ? halfZ : 0);
  const yaw = Number.isFinite(relativeYaw) ? relativeYaw : 0;
  return Math.abs(Math.sin(yaw)) * hx + Math.abs(Math.cos(yaw)) * hz;
}

// Internal flat collider record. One shape for every kind keeps the
// narrowphase branch cheap and avoids per-kind object layouts.
interface ColliderRecord {
  kind: ColliderKind;
  // Segment endpoints, or centre for obb and circle in ax/az.
  ax: number;
  az: number;
  bx: number;
  bz: number;
  radius: number;
  halfX: number;
  halfZ: number;
  cos: number;
  sin: number;
  restitution: number;
  tag: string | undefined;
}

const MAX_RESOLVE_PASSES = 4;

export class CollisionWorld {
  private readonly cellSize: number;
  private readonly cells = new Map<number, number[]>();
  private readonly colliders: ColliderRecord[] = [];
  private stamps = new Int32Array(64);
  private stampCounter = 0;
  private readonly candidates: number[] = [];
  // Narrowphase scratch, reused by every test.
  private testNx = 0;
  private testNz = 0;
  private testPenetration = 0;
  // Distinct contact normals for this resolve, reused. A corner hit
  // touches two walls at once and velocity must deflect off both,
  // not only the deepest one, or the car keeps driving into the
  // second wall and judders against it next step.
  private readonly contactNx = new Float64Array(4);
  private readonly contactNz = new Float64Array(4);
  private readonly contactRestitution = new Float64Array(4);
  private contactCount = 0;

  constructor(cellSize: number = COLLISION_CELL_SIZE) {
    this.cellSize = cellSize > 0 ? cellSize : COLLISION_CELL_SIZE;
  }

  get size(): number {
    return this.colliders.length;
  }

  clear(): void {
    this.cells.clear();
    this.colliders.length = 0;
    this.candidates.length = 0;
    this.stampCounter = 0;
  }

  /** Register any collider input. Returns its id. */
  register(input: ColliderInput): number {
    switch (input.kind) {
      case "segment":
        return this.addSegment(input.ax, input.az, input.bx, input.bz, input.radius, input);
      case "obb":
        return this.addObb(input.x, input.z, input.halfX, input.halfZ, input.yaw, input);
      case "circle":
        return this.addCircle(input.x, input.z, input.radius, input);
    }
  }

  /** Alias for register. */
  add(input: ColliderInput): number {
    return this.register(input);
  }

  addSegment(
    ax: number,
    az: number,
    bx: number,
    bz: number,
    radius: number,
    options?: ColliderOptions
  ): number {
    const r = Math.max(0, radius);
    return this.insert(
      {
        kind: "segment", ax, az, bx, bz, radius: r,
        halfX: 0, halfZ: 0, cos: 1, sin: 0,
        restitution: options?.restitution ?? COLLISION_RESTITUTION,
        tag: options?.tag
      },
      Math.min(ax, bx) - r, Math.min(az, bz) - r,
      Math.max(ax, bx) + r, Math.max(az, bz) + r
    );
  }

  addCircle(x: number, z: number, radius: number, options?: ColliderOptions): number {
    const r = Math.max(0, radius);
    return this.insert(
      {
        kind: "circle", ax: x, az: z, bx: x, bz: z, radius: r,
        halfX: 0, halfZ: 0, cos: 1, sin: 0,
        restitution: options?.restitution ?? COLLISION_RESTITUTION,
        tag: options?.tag
      },
      x - r, z - r, x + r, z + r
    );
  }

  addObb(
    x: number,
    z: number,
    halfX: number,
    halfZ: number,
    yaw: number,
    options?: ColliderOptions
  ): number {
    const hx = Math.max(0, halfX);
    const hz = Math.max(0, halfZ);
    const cos = Math.cos(yaw);
    const sin = Math.sin(yaw);
    // World AABB of the rotated box: project both local axes.
    const extentX = Math.abs(cos) * hx + Math.abs(sin) * hz;
    const extentZ = Math.abs(sin) * hx + Math.abs(cos) * hz;
    return this.insert(
      {
        kind: "obb", ax: x, az: z, bx: x, bz: z, radius: 0,
        halfX: hx, halfZ: hz, cos, sin,
        restitution: options?.restitution ?? COLLISION_RESTITUTION,
        tag: options?.tag
      },
      x - extentX, z - extentZ, x + extentX, z + extentZ
    );
  }

  /**
   * Broadphase query: ids of colliders whose cells overlap the query
   * circle. Writes into the caller supplied array and returns the
   * count. Candidates still need a narrowphase test; use
   * overlapsCircle or the resolve methods for exact answers.
   */
  queryIds(x: number, z: number, radius: number, out: number[]): number {
    this.gather(x, z, radius);
    const count = this.candidates.length;
    for (let i = 0; i < count; i++) out[i] = this.candidates[i];
    out.length = count;
    return count;
  }

  /** Exact test: does this circle overlap any collider right now? */
  overlapsCircle(x: number, z: number, radius: number): boolean {
    this.gather(x, z, radius);
    for (let i = 0; i < this.candidates.length; i++) {
      if (this.testCollider(this.colliders[this.candidates[i]], x, z, radius)) {
        return true;
      }
    }
    return false;
  }

  /**
   * Resolve one circle body: push it out along the minimum
   * translation vector and deflect its velocity. Mutates the body,
   * writes the reusable result, returns the result.
   */
  resolveCircle(body: CircleBody, out: CollisionResult = createCollisionResult()): CollisionResult {
    this.resetResult(out);
    this.gather(body.x, body.z, body.radius + 0.5);
    for (let pass = 0; pass < MAX_RESOLVE_PASSES; pass++) {
      let moved = false;
      for (let i = 0; i < this.candidates.length; i++) {
        const id = this.candidates[i];
        const record = this.colliders[id];
        if (!this.testCollider(record, body.x, body.z, body.radius)) continue;
        body.x += this.testNx * this.testPenetration;
        body.z += this.testNz * this.testPenetration;
        moved = true;
        this.noteContact(out, id, record, body.vx, body.vz);
      }
      if (!moved) break;
    }
    this.respondVelocity(body, out);
    return out;
  }

  /**
   * Resolve the two circle car capsule. Both axle circles are pushed
   * out positionally over a few passes (corners can touch two walls),
   * then velocity is deflected once along the strongest contact
   * normal so a scrape is never scrubbed twice. Mutates the body,
   * writes the reusable result, returns the result.
   */
  resolveCar(body: CarCapsuleBody, out: CollisionResult = createCollisionResult()): CollisionResult {
    this.resetResult(out);
    const reach = body.halfWheelbase + body.radius;
    // Small extra reach covers the positional correction itself, so a
    // collider just outside the starting cells is still considered.
    this.gather(body.x, body.z, reach + 0.5);
    const fx = Math.cos(body.yaw);
    const fz = Math.sin(body.yaw);
    for (let pass = 0; pass < MAX_RESOLVE_PASSES; pass++) {
      let moved = false;
      for (let axle = 0; axle < 2; axle++) {
        const sign = axle === 0 ? 1 : -1;
        for (let i = 0; i < this.candidates.length; i++) {
          const id = this.candidates[i];
          const record = this.colliders[id];
          const cx = body.x + fx * body.halfWheelbase * sign;
          const cz = body.z + fz * body.halfWheelbase * sign;
          if (!this.testCollider(record, cx, cz, body.radius)) continue;
          body.x += this.testNx * this.testPenetration;
          body.z += this.testNz * this.testPenetration;
          moved = true;
          this.noteContact(out, id, record, body.vx, body.vz);
        }
      }
      if (!moved) break;
    }
    this.respondVelocity(body, out);
    return out;
  }

  private resetResult(out: CollisionResult): void {
    out.hit = false;
    out.contacts = 0;
    out.penetration = 0;
    out.normalX = 0;
    out.normalZ = 0;
    out.impactSpeed = 0;
    out.colliderId = -1;
    out.tag = undefined;
    this.contactCount = 0;
  }

  // Record one contact from the narrowphase scratch. Strongest
  // means deepest penetration and owns the reported normal, tag
  // and impact speed. Every distinct normal is also kept for the
  // velocity response, so a corner deflects off both walls.
  private noteContact(
    out: CollisionResult,
    id: number,
    record: ColliderRecord,
    vx: number,
    vz: number
  ): void {
    out.hit = true;
    out.contacts++;
    const inward = -(vx * this.testNx + vz * this.testNz);
    if (this.testPenetration > out.penetration || out.colliderId < 0) {
      out.penetration = this.testPenetration;
      out.normalX = this.testNx;
      out.normalZ = this.testNz;
      out.impactSpeed = inward > 0 ? inward : 0;
      out.colliderId = id;
      out.tag = record.tag;
    } else if (inward > out.impactSpeed && this.testPenetration > 0.001) {
      out.impactSpeed = inward;
    }
    for (let i = 0; i < this.contactCount; i++) {
      const dot = this.contactNx[i] * this.testNx
        + this.contactNz[i] * this.testNz;
      if (dot > 0.999) {
        if (record.restitution > this.contactRestitution[i]) {
          this.contactRestitution[i] = record.restitution;
        }
        return;
      }
    }
    if (this.contactCount < this.contactNx.length) {
      const i = this.contactCount++;
      this.contactNx[i] = this.testNx;
      this.contactNz[i] = this.testNz;
      this.contactRestitution[i] = record.restitution;
    }
  }

  // Tangential slide with restitution and scrub. Inward velocity
  // is cancelled along every distinct contact normal, with each
  // collider restitution, then tangential speed is scrubbed once
  // by the hardest impact so a corner is never scrubbed twice.
  // Resting scrapes only cancel inward velocity, so riding a
  // guardrail keeps tangential speed instead of sticking.
  private respondVelocity(
    body: { vx: number; vz: number },
    out: CollisionResult
  ): void {
    if (!out.hit) return;
    let maxImpact = 0;
    for (let i = 0; i < this.contactCount; i++) {
      const nx = this.contactNx[i];
      const nz = this.contactNz[i];
      const vn = body.vx * nx + body.vz * nz;
      if (vn >= 0) continue;
      const impact = -vn;
      if (impact > maxImpact) maxImpact = impact;
      const bounce = impact > COLLISION_RESTING_SPEED
        ? this.contactRestitution[i] : 0;
      body.vx -= (1 + bounce) * vn * nx;
      body.vz -= (1 + bounce) * vn * nz;
    }
    if (maxImpact <= 0) return;
    const keep = collisionScrubFactor(maxImpact);
    if (keep < 1) {
      // Scale only the tangential component along the strongest
      // normal, keep every separation component.
      const tx = -out.normalZ;
      const tz = out.normalX;
      const vt = body.vx * tx + body.vz * tz;
      body.vx -= vt * (1 - keep) * tx;
      body.vz -= vt * (1 - keep) * tz;
    }
  }

  private insert(
    record: ColliderRecord,
    minX: number,
    minZ: number,
    maxX: number,
    maxZ: number
  ): number {
    const id = this.colliders.length;
    this.colliders.push(record);
    if (id >= this.stamps.length) {
      const grown = new Int32Array(this.stamps.length * 2);
      grown.set(this.stamps);
      this.stamps = grown;
    }
    const cellMinX = Math.floor(minX / this.cellSize);
    const cellMaxX = Math.floor(maxX / this.cellSize);
    const cellMinZ = Math.floor(minZ / this.cellSize);
    const cellMaxZ = Math.floor(maxZ / this.cellSize);
    for (let cx = cellMinX; cx <= cellMaxX; cx++) {
      for (let cz = cellMinZ; cz <= cellMaxZ; cz++) {
        const key = this.cellKey(cx, cz);
        let bucket = this.cells.get(key);
        if (bucket === undefined) {
          bucket = [];
          this.cells.set(key, bucket);
        }
        bucket.push(id);
      }
    }
    return id;
  }

  private cellKey(cx: number, cz: number): number {
    // Classic spatial hash. A key collision only merges two distant
    // cells into one bucket, adding broadphase candidates that the
    // narrowphase then rejects, so correctness never depends on it.
    return (cx * 73856093) ^ (cz * 19349663);
  }

  private gather(x: number, z: number, radius: number): void {
    this.candidates.length = 0;
    this.stampCounter++;
    if (this.stampCounter >= 2147483647) {
      this.stamps.fill(0);
      this.stampCounter = 1;
    }
    const stamp = this.stampCounter;
    const cellMinX = Math.floor((x - radius) / this.cellSize);
    const cellMaxX = Math.floor((x + radius) / this.cellSize);
    const cellMinZ = Math.floor((z - radius) / this.cellSize);
    const cellMaxZ = Math.floor((z + radius) / this.cellSize);
    for (let cx = cellMinX; cx <= cellMaxX; cx++) {
      for (let cz = cellMinZ; cz <= cellMaxZ; cz++) {
        const bucket = this.cells.get(this.cellKey(cx, cz));
        if (bucket === undefined) continue;
        for (let i = 0; i < bucket.length; i++) {
          const id = bucket[i];
          if (this.stamps[id] === stamp) continue;
          this.stamps[id] = stamp;
          this.candidates.push(id);
        }
      }
    }
  }

  // Narrowphase: circle against one collider. On overlap, fills the
  // scratch normal (unit, pointing from collider toward circle) and
  // penetration depth, and returns true.
  private testCollider(
    record: ColliderRecord,
    cx: number,
    cz: number,
    radius: number
  ): boolean {
    if (record.kind === "circle") {
      return this.testPoint(record.ax, record.az, record.radius, cx, cz, radius);
    }
    if (record.kind === "segment") {
      const abx = record.bx - record.ax;
      const abz = record.bz - record.az;
      const lengthSq = abx * abx + abz * abz;
      let t = 0;
      if (lengthSq > 0) {
        t = ((cx - record.ax) * abx + (cz - record.az) * abz) / lengthSq;
        t = t < 0 ? 0 : t > 1 ? 1 : t;
      }
      return this.testPoint(
        record.ax + abx * t,
        record.az + abz * t,
        record.radius,
        cx, cz, radius
      );
    }
    // OBB: work in the box local frame, where local x is the yaw
    // forward axis (cos, sin) and local z is (-sin, cos).
    const dx = cx - record.ax;
    const dz = cz - record.az;
    const localX = dx * record.cos + dz * record.sin;
    const localZ = -dx * record.sin + dz * record.cos;
    const clampedX = Math.max(-record.halfX, Math.min(record.halfX, localX));
    const clampedZ = Math.max(-record.halfZ, Math.min(record.halfZ, localZ));
    const diffX = localX - clampedX;
    const diffZ = localZ - clampedZ;
    const distSq = diffX * diffX + diffZ * diffZ;
    // Touching exactly is not a contact, matching the circle test.
    // A centre inside the box has distSq 0 and falls through.
    if (distSq > 0 && distSq >= radius * radius) return false;
    let localNx: number;
    let localNz: number;
    let penetration: number;
    if (distSq > 1e-12) {
      const dist = Math.sqrt(distSq);
      localNx = diffX / dist;
      localNz = diffZ / dist;
      penetration = radius - dist;
    } else {
      // Circle centre inside the box: exit through the nearest face.
      const exitX = record.halfX - Math.abs(localX);
      const exitZ = record.halfZ - Math.abs(localZ);
      if (exitX < exitZ) {
        localNx = localX < 0 ? -1 : 1;
        localNz = 0;
        penetration = radius + exitX;
      } else {
        localNx = 0;
        localNz = localZ < 0 ? -1 : 1;
        penetration = radius + exitZ;
      }
    }
    this.testNx = localNx * record.cos - localNz * record.sin;
    this.testNz = localNx * record.sin + localNz * record.cos;
    this.testPenetration = penetration;
    return true;
  }

  private testPoint(
    px: number,
    pz: number,
    pointRadius: number,
    cx: number,
    cz: number,
    radius: number
  ): boolean {
    const dx = cx - px;
    const dz = cz - pz;
    const reach = radius + pointRadius;
    const distSq = dx * dx + dz * dz;
    if (distSq >= reach * reach) return false;
    if (distSq > 1e-12) {
      const dist = Math.sqrt(distSq);
      this.testNx = dx / dist;
      this.testNz = dz / dist;
      this.testPenetration = reach - dist;
    } else {
      // Coincident centres: pick a deterministic escape direction.
      this.testNx = 1;
      this.testNz = 0;
      this.testPenetration = reach;
    }
    return true;
  }
}
