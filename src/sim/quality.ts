export type QualityName = "low" | "medium" | "high";

export interface QualityProfile {
  name: QualityName;
  targetWidth: number;
  minWidth: number;
  shadowMap: number;
  shadowDistance: number;
  vegetationScale: number;
  particleScale: number;
  anisotropy: number;
}

export const QUALITY_PROFILES: Record<QualityName, QualityProfile> = {
  low: {
    name: "low",
    targetWidth: 1280,
    minWidth: 960,
    shadowMap: 1024,
    shadowDistance: 85,
    vegetationScale: 0.45,
    particleScale: 0.45,
    anisotropy: 2
  },
  medium: {
    name: "medium",
    targetWidth: 1600,
    minWidth: 1180,
    shadowMap: 1536,
    shadowDistance: 115,
    vegetationScale: 0.72,
    particleScale: 0.72,
    anisotropy: 4
  },
  high: {
    name: "high",
    targetWidth: 1920,
    minWidth: 1440,
    shadowMap: 2048,
    shadowDistance: 145,
    vegetationScale: 1,
    particleScale: 1,
    anisotropy: 8
  }
};

export function renderScaleForWidth(cssWidth: number, devicePixelRatio: number, profile: QualityProfile, governor = 1): number {
  const safeCss = Math.max(320, cssWidth);
  const nativeWidth = safeCss * Math.max(1, Math.min(3, devicePixelRatio || 1));
  const desiredWidth = Math.min(nativeWidth, profile.targetWidth * governor);
  const guardedWidth = Math.max(Math.min(profile.minWidth, nativeWidth), desiredWidth);
  return Math.max(0.35, Math.min(2, guardedWidth / safeCss));
}

export class RenderGovernor {
  scale = 1;
  private emaFrameMs = 16.7;
  private slowTime = 0;
  private fastTime = 0;
  private cooldown = 0;

  reset(): void {
    this.scale = 1;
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
    if (this.slowTime > 0.55 && this.scale > 0.75) {
      this.scale = Math.max(0.75, this.scale - 0.09);
      this.slowTime = 0;
      this.cooldown = 0.8;
      return true;
    }
    if (this.fastTime > 3.5 && this.scale < 1) {
      this.scale = Math.min(1, this.scale + 0.045);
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
