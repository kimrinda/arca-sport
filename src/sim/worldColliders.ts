import { CollisionWorld, guardrailLateral, type ColliderInput } from "./collision.js";
import { TRACK_SAMPLES } from "./track.js";

// Spatial hash collision registry. Guardrail segment capsules follow
// the corridor line on both sides. Japan world dressing, buildings,
// poles, torii and mirrors register their OBB and circle colliders
// through registerWorldColliders when the world builds. The corridor
// clamp in car.ts stays as a backstop scrape feel layer.
export const worldCollision = new CollisionWorld(16);

let guardrailsBuilt = false;
export function ensureGuardrailColliders(): number {
  if (guardrailsBuilt) return worldCollision.size;
  guardrailsBuilt = true;
  const step = 4;
  for (const side of [-1, 1]) {
    for (let i = 0; i < TRACK_SAMPLES.length; i += step) {
      const a = TRACK_SAMPLES[i];
      const b = TRACK_SAMPLES[(i + step) % TRACK_SAMPLES.length];
      const la = guardrailLateral(a.corridorHalf, side);
      const lb = guardrailLateral(b.corridorHalf, side);
      worldCollision.addSegment(
        a.x + a.nx * la, a.z + a.nz * la,
        b.x + b.nx * lb, b.z + b.nz * lb,
        0.22, { tag: "guardrail" }
      );
    }
  }
  return worldCollision.size;
}

export function registerWorldColliders(colliders: readonly ColliderInput[]): number {
  ensureGuardrailColliders();
  for (const collider of colliders) worldCollision.register(collider);
  return worldCollision.size;
}
