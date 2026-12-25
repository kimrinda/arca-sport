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
}

export const QUALITY_PROFILES: Record<QualityName, QualityProfile> = {
  low: {
    name: "low", targetWidth: 1280, minWidth: 768, shadowMap: 1024,
    shadowDistance: 90, vegetationScale: 0.42, particleScale: 0.45,
    anisotropy: 4, grassScale: 0.32, drawDistance: 300,
    reflectionTier: 0, postTier: 0
  },
  medium: {
    name: "medium", targetWidth: 1600, minWidth: 960, shadowMap: 2048,
    shadowDistance: 150, vegetationScale: 0.78, particleScale: 0.75,
    anisotropy: 8, grassScale: 0.7, drawDistance: 520,
    reflectionTier: 1, postTier: 1
  },
  high: {
    name: "high", targetWidth: 1920, minWidth: 1152, shadowMap: 4096,
    shadowDistance: 220, vegetationScale: 1.18, particleScale: 1,
    anisotropy: 16, grassScale: 1.25, drawDistance: 760,
    reflectionTier: 2, postTier: 2
  },
  ultra: {
    name: "ultra", targetWidth: 2560, minWidth: 1536, shadowMap: 4096,
    shadowDistance: 300, vegetationScale: 1.55, particleScale: 1.35,
    anisotropy: 16, grassScale: 1.8, drawDistance: 1050,
    reflectionTier: 3, postTier: 3
  }
};

export function renderScaleForWidth(cssWidth: number, devicePixelRatio: number, profile: QualityProfile, governor = 1): number {
  const safeCss = Math.max(320, cssWidth);
  const nativeWidth = safeCss * Math.max(1, Math.min(3, devicePixelRatio || 1));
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
    this.emaFrameMs = this.emaFrameMs * 0.94 + frameMs * 0.06;
    this.cooldown = Math.max(0, this.cooldown - dt);
    if (this.emaFrameMs > 19.5) {
      this.slowTime += dt;
      this.fastTime = 0;
    } else if (this.emaFrameMs < 13.8) {
      this.fastTime += dt;
      this.slowTime = 0;
    } else {
      this.slowTime = 0;
      this.fastTime = 0;
    }
    if (this.cooldown > 0) return false;
    if (this.slowTime > 0.55 && this.level < GOVERNOR_LEVELS.length - 1) {
      this.level++;
      this.scale = GOVERNOR_LEVELS[this.level];
      this.slowTime = 0;
      this.cooldown = 0.8;
      return true;
    }
    if (this.fastTime > 3.5 && this.level > 0) {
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
