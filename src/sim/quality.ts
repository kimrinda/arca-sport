export type QualityName = "low" | "medium" | "high" | "ultra";

export interface QualityProfile {
  name: QualityName;
  targetWidth: number;
  minWidth: number;
  shadowMap: number;
  shadowDistance: number;
  vegetationScale: number;
  particleScale: number;
  anisotropy: number;
  grassScale: number;
  drawDistance: number;
  reflectionTier: 0 | 1 | 2 | 3;
  postTier: 0 | 1 | 2 | 3;
  maxDpr: number;
}

export const QUALITY_PROFILES: Record<QualityName, QualityProfile> = {
  low: {
    name: "low", targetWidth: 1280, minWidth: 768, shadowMap: 512,
    shadowDistance: 72, vegetationScale: 0.40, particleScale: 0.45,
    anisotropy: 4, grassScale: 0.32, drawDistance: 280,
    reflectionTier: 0, postTier: 0, maxDpr: 1.25
  },
  medium: {
    name: "medium", targetWidth: 1600, minWidth: 960, shadowMap: 1024,
    shadowDistance: 84, vegetationScale: 0.65, particleScale: 0.62,
    anisotropy: 4, grassScale: 0.64, drawDistance: 380,
    reflectionTier: 1, postTier: 1, maxDpr: 1.5
  },
  // High is the default desktop tier, so it is budgeted for a smooth
  // frame first: 2048 shadow map over a tighter distance, unit
  // vegetation and grass density, anisotropy 8 and a 620 m draw
  // distance. The old profile paid a 4096 shadow map, 760 m draw
  // distance and above unit density before the governor ever reacted,
  // which is the heaviness players feel. Ultra keeps the heavy tier.
  // Shadow distance 165 m: the caster gate in world update scales
  // with it, so edge cells stop replaying into the shadow map a
  // little sooner and the 2048 map covers a tighter span, which
  // sharpens contact shadows instead of thinning the frame.
  high: {
    name: "high", targetWidth: 1920, minWidth: 1152, shadowMap: 1024,
    shadowDistance: 92, vegetationScale: 0.85, particleScale: 0.65,
    anisotropy: 4, grassScale: 0.75, drawDistance: 460,
    reflectionTier: 1, postTier: 2, maxDpr: 1.5
  },
  ultra: {
    name: "ultra", targetWidth: 2560, minWidth: 1536, shadowMap: 2048,
    shadowDistance: 150, vegetationScale: 1.1, particleScale: 1.0,
    anisotropy: 8, grassScale: 1.2, drawDistance: 650,
    reflectionTier: 2, postTier: 3, maxDpr: 2.0
  }
};

export function renderScaleForWidth(cssWidth: number, devicePixelRatio: number, profile: QualityProfile, governor = 1): number {
  const safeCss = Math.max(320, cssWidth);
  const nativeWidth = safeCss * Math.max(1, Math.min(profile.maxDpr ?? 1.5, devicePixelRatio || 1));
  const desiredWidth = Math.min(nativeWidth, profile.targetWidth * governor);
  const guardedWidth = Math.max(Math.min(profile.minWidth, nativeWidth), desiredWidth);
  return Math.max(0.35, Math.min(3, guardedWidth / safeCss));
}

export const GOVERNOR_LEVELS = [1, 0.85, 0.7, 0.6] as const;

export class RenderGovernor {
  scale = 1;
  private level = 0;
  private emaFrameMs = 16.7;
  private slowTime = 0;
  private fastTime = 0;
  private cooldown = 0;

  reset(): void {
    this.level = 0;
    this.scale = GOVERNOR_LEVELS[0];
    this.emaFrameMs = 16.7;
    this.slowTime = 0;
    this.fastTime = 0;
    this.cooldown = 0;
  }

  update(frameMs: number, dt: number): boolean {
    if (!Number.isFinite(frameMs) || frameMs <= 0 || frameMs > 250) return false;
    // EMA weight 0.10 instead of 0.06: at a steady 25 ms the
    // average crosses the slow threshold in about 7 frames
    // instead of 12, so the 0.35 s slow gate starts counting
    // sooner and the first resolution step lands roughly a
    // tenth of a second earlier. A single hitch still cannot
    // trip it, because slow time must accumulate past 0.35 s
    // while the average stays high.
    this.emaFrameMs = this.emaFrameMs * 0.90 + frameMs * 0.10;
    this.cooldown = Math.max(0, this.cooldown - dt);
    if (this.emaFrameMs > 17.8) {
      this.slowTime += dt;
      this.fastTime = 0;
    } else if (this.emaFrameMs < 12.4) {
      this.fastTime += dt;
      this.slowTime = 0;
    } else {
      this.slowTime = 0;
      this.fastTime = 0;
    }
    if (this.cooldown > 0) return false;
    if (this.slowTime > 0.25 && this.level < GOVERNOR_LEVELS.length - 1) {
      this.level++;
      this.scale = GOVERNOR_LEVELS[this.level];
      this.slowTime = 0;
      this.cooldown = 0.5;
      return true;
    }
    if (this.fastTime > 6 && this.level > 0) {
      this.level--;
      this.scale = GOVERNOR_LEVELS[this.level];
      this.fastTime = 0;
      this.cooldown = 1.2;
      return true;
    }
    return false;
  }

  get frameEma(): number {
    return this.emaFrameMs;
  }
}
