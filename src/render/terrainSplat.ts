import * as THREE from "three";
import type { GroundKind } from "./textures.js";

// Terrain splat grade layer for the authored gate corridor.
//
// The photographic layer stack itself lives in textures.ts
// (applyGroundBlend): six CC0 color layers from
// public/assets/desktop-v4/nature (grass, forest floor leaf litter, dirt,
// scree gravel, cliff strata, concrete; height field in the color
// alpha channel) plus four detail normals, height sharpened
// blending, a triplanar dominant pair for cliff, a second rotated
// scale for grass and forest against tiling, macro noise, moisture,
// road distance, baked AO and layer bias from the vec4 aGround
// attribute. Anisotropy is set by the texture loader in textures.ts
// (applyTextureSampling) and is inherited by every layer here.
//
// This module adds the authored-data grade on top of that stack,
// driven by a second vec4 attribute, aSplat, baked per vertex by
// gateTerrain.ts:
//
//   x  curvature, -1 concave channel or bench inner corner,
//      +1 convex lip, crest or outcrop shoulder
//   y  canopy shade 0..1, baked where authored planting overhangs
//      the corridor; drives dapple, leaf litter and moss registers
//   z  strata phase 0..1, per bench offset so fracture joints and
//      course seams never rule one continuous line down the face
//   w  building clearing 0..1, worn dirt and concrete apron mask
//      around farmhouse pads, feathered by noise in the shader
//
// Two derived registers complete the eight layer read without new
// downloads: moss in fracture joints, concave wet corners and
// canopy shade, and leaf litter under canopy and in gully beds.
// The grade also owns the two frame killers from the brutal
// checkpoint: pale patchy ground (scree, concrete and dry dirt
// luminance is soft clamped and cooled) and orange cliff (the
// warm cliff photograph is desaturated toward cool gray in
// proportion to its blend weight, then fractured with vertical
// joints and strata course seams).
//
// Usage: call applyGroundBlend first, then
// applyTerrainSplatGrade(material, kind). Geometry must carry
// aSplat; GeoBuilder in gateTerrain.ts writes it for every merged
// corridor mesh. Instanced scatter keeps the plain ground blend
// and is not graded here.

export type SplatData = readonly [number, number, number, number];

export const SPLAT_NEUTRAL: SplatData = [0, 0, 0, 0];

/** Layer inventory for reports: file, tile metres, role. */
export const TERRAIN_SPLAT_LAYERS = [
  { layer: "grass", file: "desktop-v4/nature/grass-color.webp", tileMeters: 3.2, source: "Poly Haven leafy_grass, CC0 1.0" },
  { layer: "forest leaf litter", file: "desktop-v4/nature/forest-color.webp", tileMeters: 3.6, source: "Poly Haven forest_leaves_02, CC0 1.0" },
  { layer: "dirt", file: "desktop-v4/nature/dirt-color.webp", tileMeters: 2.8, source: "Poly Haven gravel_road, CC0 1.0" },
  { layer: "scree gravel", file: "desktop-v4/nature/scree-color.webp", tileMeters: 2.4, source: "Poly Haven rocky_gravel, CC0 1.0" },
  { layer: "cliff strata", file: "desktop-v4/nature/cliff-color.webp", tileMeters: 2.9, source: "Poly Haven cliff_side, CC0 1.0" },
  { layer: "concrete", file: "desktop-v4/nature/concrete-color.webp", tileMeters: 3.4, source: "Poly Haven concrete_floor_worn_001, CC0 1.0" },
  { layer: "moss", file: "derived register", tileMeters: 0, source: "shader grade from moisture, curvature and canopy data" },
  { layer: "wet drainage", file: "derived register", tileMeters: 0, source: "shader grade from road distance and moisture data" }
] as const;

const SPLAT_VERTEX_DECL = /* glsl */`
attribute vec4 aSplat;
varying vec4 vSplat;
`;

const SPLAT_VERTEX_MAIN = /* glsl */`
#include <begin_vertex>
vSplat = aSplat;
`;

// Injected in place of the ground blend diffuse assignment, inside
// its block scope, so col, nA (grass, forest, dirt, scree), nB
// (cliff, concrete), moisture, ao, roadDist, steep, cliffness, wp,
// gN, nMacro, nMid, dry, dapple, camDist and arcaRoughness are all
// live. Keep every new name splat prefixed to avoid collisions.
const SPLAT_FRAGMENT_GRADE = /* glsl */`
{
  float splatCurv = clamp(vSplat.x, -1.0, 1.0);
  float splatCanopy = clamp(vSplat.y, 0.0, 1.0);
  float splatClearing = clamp(vSplat.w, 0.0, 1.0);
  float splatLum = dot(col, vec3(0.3333));

  // Cliff de-orange: pull the warm strata photograph toward cool
  // gray in proportion to cliff weight. The face keeps its strata
  // contrast and height blend silhouette, it stops reading as one
  // orange band under the late sun.
  vec3 splatCool = vec3(splatLum) * vec3(0.88, 0.95, 1.06);
  col = mix(col, mix(col, splatCool, 0.68), clamp(nB.x * 1.15, 0.0, 0.88));

  // Fracture joints on cliff and steep riser: vertical cracks at
  // irregular spacing from the per bench strata phase, darkened
  // and mossed where moisture collects. This is the read that
  // breaks a smooth slope into fractured rock at chase distance.
  float splatAxis = abs(gN.x) > abs(gN.z) ? wp.z : wp.x;
  float splatJointCoord = splatAxis / (1.15 + vSplat.z * 0.9)
    + arcaFbm(wp.xz * 0.08 + vSplat.z * 7.0) * 0.85;
  float splatJointD = min(fract(splatJointCoord),
    1.0 - fract(splatJointCoord)) * (1.15 + vSplat.z * 0.9);
  float splatJointFade = 1.0 - smoothstep(55.0, 110.0, camDist) * 0.75;
  float splatJoint = smoothstep(0.09, 0.02, splatJointD)
    * clamp(nB.x + cliffness * 0.55, 0.0, 1.0) * splatJointFade;
  col *= 1.0 - splatJoint * 0.30;
  col = mix(col, col * vec3(0.52, 0.80, 0.46),
    splatJoint * moisture * 0.55);
  // Strata course tone alternation at two scales, phase shifted
  // per bench. The broad 1.85 m course survives distance, the
  // fine 0.62 m course fades before it aliases into shimmer.
  float splatCourse = sin((wp.y + vSplat.z * 3.1) * 3.4
    + arcaNoise(wp.xz * 0.05) * 2.2);
  float splatCourseFine = sin((wp.y + vSplat.z * 1.7) * 10.1
    + arcaNoise(wp.xz * 0.11 + 3.0) * 2.6);
  col *= 1.0 + (splatCourse * 0.085
    + splatCourseFine * 0.045 * splatJointFade)
    * clamp(nB.x + steep * 0.4, 0.0, 1.0);
  // Course seam line at the bench phase, so strata read as
  // stacked beds with a shadowed joint, not a smooth orange face
  // with a tone wobble.
  float splatSeamPhase = fract((wp.y + vSplat.z * 2.7) / 0.85
    + arcaNoise(wp.xz * 0.04 + 8.0) * 0.35);
  float splatSeamD = min(splatSeamPhase, 1.0 - splatSeamPhase) * 0.85;
  col *= 1.0 - smoothstep(0.07, 0.015, splatSeamD)
    * 0.22 * clamp(nB.x + cliffness * 0.5, 0.0, 1.0)
    * splatJointFade;

  // Anti pale patch: scree, concrete, dry dirt and dry grass
  // highlights are soft clamped and cooled so shoulder, talus
  // and sun baked bench registers never blow out to pale tan
  // plates beside the road. The v4 weight missed dry grass,
  // which is where the garage and coffee benches went pale: the
  // base blend straw shift lifts grass exactly where dry peaks.
  // Fog is not the source at hero distance (near plane hundreds
  // of metres out); vertex tint above 1.0 and this weight gap
  // were. Both are fixed at the source.
  float splatPaleWeight = clamp(nA.w + nB.y + nA.z * dry * 0.85
    + nA.x * dry * 0.55 + nA.y * 0.18, 0.0, 1.0);
  float splatPale = smoothstep(0.26, 0.48, splatLum) * splatPaleWeight;
  col *= 1.0 - splatPale * 0.36;
  col = mix(col, col * vec3(0.90, 0.96, 1.03), splatPale * 0.60);
  // Luminance ceiling for ground registers: sunlit soil and
  // litter keep their hue but stop reading brighter than the
  // road surface beside them. Partial, so dapple and convex
  // flecks still model the slope.
  float splatLumAfter = dot(col, vec3(0.3333));
  float splatCeil = smoothstep(0.40, 0.62, splatLumAfter)
    * (1.0 - cliffness * 0.6);
  col *= 1.0 - splatCeil * 0.22;
  // Grass chroma clamp: the pale clamp above only sees luminance,
  // so saturated green at mid luminance passed straight through
  // as neon patches, worst on the harbor foreground. Pull high
  // green to red ratio texels toward a cool olive luminance in
  // proportion to grass and forest layer share.
  float splatGreenRatio = col.g / max(col.r, 0.001);
  float splatNeon = smoothstep(1.35, 1.95, splatGreenRatio)
    * clamp(nA.x + nA.y * 0.7, 0.0, 1.0);
  float splatLumNow = dot(col, vec3(0.3333));
  col = mix(col, vec3(splatLumNow) * vec3(0.94, 1.02, 0.88),
    splatNeon * 0.45);

  // Curvature registers: concave corners collect moisture, moss
  // and leaf litter and sit darker; convex lips dry out, catch a
  // pale scree fleck and read as the worn edge of the bench.
  float splatConcave = clamp(-splatCurv, 0.0, 1.0);
  float splatConvex = clamp(splatCurv, 0.0, 1.0);
  col *= 1.0 - splatConcave * 0.26;
  arcaRoughness = mix(arcaRoughness, 0.42,
    splatConcave * moisture * 0.45);
  col = mix(col, col * vec3(0.55, 0.78, 0.48),
    splatConcave * moisture * 0.45);
  col = mix(col, vec3(0.16, 0.11, 0.06),
    splatConcave * splatCanopy * 0.35);
  float splatFleck = smoothstep(0.62, 0.90,
    arcaNoise(wp.xz * 3.1 + 8.4));
  col = mix(col, vec3(0.30, 0.28, 0.24),
    splatConvex * splatFleck * 0.30 * (1.0 - nA.x));
  col *= 1.0 + splatConvex * 0.05;

  // Slope patch registers, elongated along the contour. The old
  // isotropic 3 to 6 m fbm blobs with hard smoothstep thresholds
  // read as polka dots at distance, and the far contrast boost
  // made the dots pop exactly where the photo layers mip flat.
  // Registers now run 9 to 18 m along the slope and 5 to 9 m
  // across it, feather over a wide threshold band, mix toward a
  // register tint of the base colour instead of an absolute dark
  // plate, and stay registered to curvature, moisture and canopy
  // so soil collects where water and shade agree. The fine octave
  // fades with camera distance; the long register survives.
  vec2 splatAlong = vec2(
    wp.x * 0.052 + wp.z * 0.027,
    wp.z * 0.105 - wp.x * 0.021);
  float splatPatch = arcaFbm(splatAlong + 27.4);
  float splatPatch2 = arcaFbm(splatAlong * 1.9 + 13.8);
  // Litter and damp run on rotated axes so their blobs stop
  // landing on the same spots as soil and crown darkening. One
  // shared field driving four darkening registers was the patch
  // contrast amplifier: every blob got darkened four times.
  vec2 splatAlongRot = vec2(
    wp.z * 0.048 - wp.x * 0.030,
    wp.x * 0.098 + wp.z * 0.024);
  float splatPatchRot = arcaFbm(splatAlongRot + 9.2);
  float splatPatchLarge = arcaFbm(arcaRot(wp.xz) * 0.045 + 4.9);
  float splatFarFade = smoothstep(38.0, 130.0, camDist);
  float splatFeather = 0.62 + splatPatchLarge * 0.55;
  float splatSoil = smoothstep(0.46, 0.88,
    splatPatch2 * (1.0 - splatFarFade * 0.35)
      + splatPatch * splatFarFade * 0.35
      + splatConcave * 0.16 + (0.5 - moisture) * 0.20)
    * (1.0 - cliffness) * splatFeather;
  vec3 splatSoilCol = mix(col * vec3(0.60, 0.52, 0.44),
    vec3(0.19, 0.14, 0.09) * (0.8 + splatPatch * 0.45), 0.45);
  col = mix(col, splatSoilCol, splatSoil * 0.28);
  float splatRockPatch = smoothstep(0.52, 0.90,
    splatPatch + steep * 0.26 + splatConvex * 0.14) * splatFeather;
  vec3 splatRockCol = mix(col * vec3(0.78, 0.80, 0.78),
    vec3(0.26, 0.25, 0.22) * (0.75 + splatPatch2 * 0.5), 0.5);
  col = mix(col, splatRockCol, splatRockPatch * steep * 0.34);
  float splatLitterPatch = smoothstep(0.42, 0.86,
    splatPatchRot + splatCanopy * 0.26 + moisture * 0.16)
    * (1.0 - steep * 0.55) * splatFeather;
  vec3 splatLitterCol = mix(col * vec3(0.52, 0.48, 0.40),
    vec3(0.15, 0.11, 0.06) * (0.8 + splatPatch2 * 0.5), 0.45);
  col = mix(col, splatLitterCol, splatLitterPatch * 0.30);
  // Moisture register: damp ground darkens and cools along the
  // same elongated field, so wet and dry runs read as drainage
  // lines down the bank, not random damp spots.
  float splatDamp = smoothstep(0.55, 0.90,
    moisture * 0.7 + splatPatchRot * 0.45 + splatConcave * 0.25)
    * (1.0 - cliffness);
  col = mix(col, col * vec3(0.70, 0.80, 0.70), splatDamp * 0.24);
  arcaRoughness = mix(arcaRoughness, 0.48, splatDamp * 0.4);
  // Erosion streaks and sediment tails below them, registered to
  // concave runs so water paths read down the bank face. The tail
  // phase runs with height so sediment fans out below the streak
  // instead of ending in a dot.
  float splatStreak = smoothstep(0.62, 0.92,
    arcaNoise(vec2(splatAxis * 1.35, wp.y * 0.16) + 5.7));
  col *= 1.0 - splatStreak * (0.08 + splatConcave * 0.22)
    * clamp(steep + moisture * 0.4, 0.0, 1.0);
  float splatTail = smoothstep(0.58, 0.90,
    arcaNoise(vec2(splatAxis * 1.35 + 2.1, wp.y * 0.10) + 5.7))
    * splatConvex;
  col = mix(col, mix(col * vec3(1.06, 0.96, 0.82),
    vec3(0.30, 0.24, 0.16), 0.4),
    splatTail * 0.16 * (1.0 - splatCanopy));

  // Baked canopy shade: dapple pools and warm sun flecks where
  // authored planting overhangs, leaf litter deepening in shade.
  // The vertex mask carries where, the noise carries the pattern,
  // so shade stays registered to the planting instead of floating
  // as a generic texture.
  float splatDapple = arcaFbm(arcaRot(wp.xz) * 0.42 + 21.3);
  col *= 1.0 - splatCanopy * (0.12 + smoothstep(0.42, 0.78, splatDapple) * 0.18);
  col += splatCanopy * smoothstep(0.72, 0.95, splatDapple)
    * vec3(0.045, 0.042, 0.014) * (1.0 - steep);
  col = mix(col, vec3(0.15, 0.10, 0.055),
    splatCanopy * smoothstep(0.55, 0.85, arcaNoise(wp.xz * 1.7 + 3.9))
    * 0.28 * (1.0 - steep));

  // Building clearing apron: worn dirt and concrete around the
  // farmhouse pads, feathered by macro noise so the pad edge
  // breaks into grass instead of ruling a rectangle.
  float splatApron = splatClearing
    * smoothstep(0.28, 0.72, splatClearing + (nMid - 0.5) * 0.55);
  vec3 splatApronCol = mix(vec3(0.145, 0.115, 0.082),
    vec3(0.20, 0.20, 0.185),
    smoothstep(0.45, 0.75, arcaFbm(wp.xz * 0.11 + 6.2)));
  col = mix(col, splatApronCol * (0.82 + nMid * 0.36),
    splatApron * 0.62 * (1.0 - steep));
  arcaRoughness = mix(arcaRoughness, 0.88, splatApron * 0.5);

  // Wet drainage line at the ditch register: dark, slightly
  // reflective, strongest where the baked moisture agrees.
  float splatDitch = smoothstep(1.15, 0.30, abs(roadDist - 10.15))
    * clamp(moisture * 1.25 - 0.18, 0.0, 1.0);
  col *= 1.0 - splatDitch * 0.34;
  col = mix(col, col * vec3(0.72, 0.88, 0.70), splatDitch * 0.35);
  arcaRoughness = mix(arcaRoughness, 0.30, splatDitch * 0.75);

  // Contact grounding: the first metres behind the guardrail sit
  // in rail and bank shadow, baked so posts and toe read planted
  // even where the shadow map is coarse.
  float splatContact = smoothstep(12.6, 9.4, roadDist)
    * smoothstep(7.6, 9.2, roadDist);
  col *= 1.0 - splatContact * 0.16;

  // Forest floor continuity from the road edge into the canopy:
  // litter and worn soil feather from behind the rail out to
  // about 24 m wherever canopy shade or moisture agrees, broken
  // by patch noise so the transition never rules a parallel band
  // beside the road. This is the ground read that connects the
  // ribbon to the tree line instead of grass meeting asphalt.
  float splatEdgeBand = smoothstep(26.0, 13.0,
      roadDist + (splatPatch - 0.5) * 7.0)
    * smoothstep(8.6, 11.5, roadDist);
  float splatEdgeLitter = splatEdgeBand
    * clamp(splatCanopy * 0.85 + moisture * 0.45 - 0.18, 0.0, 1.0)
    * (0.45 + splatPatch2 * 0.55);
  col = mix(col, vec3(0.14, 0.10, 0.055) * (0.8 + splatPatch * 0.45),
    splatEdgeLitter * 0.60 * (1.0 - steep * 0.5));
  arcaRoughness = mix(arcaRoughness, 0.97, splatEdgeLitter * 0.4);

  // Distance patch contrast: far slope keeps its soil, litter and
  // rock patches readable after the photo layers mip flat.
  float splatFar = splatFarFade;
  col *= 1.0 + (splatPatch - 0.5) * splatFar * 0.07;
  col = mix(col, col * vec3(1.05, 0.99, 0.88),
    splatSoil * splatFar * 0.14);
  col = mix(col, col * vec3(0.93, 1.00, 0.90),
    splatLitterPatch * splatFar * 0.14);

  // Far canopy depth and terrace parcel break, v7. The backdrop
  // ground under authored and branch canopy was one smooth grove
  // wash: crown scale pockets, sky hole light pools and warm
  // backlit flecks give the far mass depth, while a long parcel
  // field along the contour breaks bench stripes at distance.
  // All terms feather wide and fade in with camera distance, so
  // near ground keeps its photographic read.
  float splatCrown = arcaFbm(wp.xz * 0.085 + 6.3);
  float splatCrownFine = arcaNoise(wp.xz * 0.34 - 2.7);
  float splatFarMass = splatFarFade * clamp(splatCanopy * 1.15
    + smoothstep(30.0, 70.0, roadDist) * 0.55, 0.0, 1.0)
    * (1.0 - cliffness);
  // Dark crown pockets between lit tops.
  col *= 1.0 - smoothstep(0.44, 0.22, splatCrown) * splatFarMass * 0.26;
  col = mix(col, col * vec3(0.82, 1.02, 0.84),
    smoothstep(0.44, 0.22, splatCrown) * splatFarMass * 0.35);
  // Lit crown tops catch warm sun, stronger on convex ground.
  float splatCrownTop = smoothstep(0.60, 0.84, splatCrown)
    * (0.55 + splatConvex * 0.45);
  col = mix(col, col * vec3(1.14, 1.07, 0.84),
    splatCrownTop * splatFarMass * 0.34);
  col += splatCrownTop * splatFarMass
    * smoothstep(0.68, 0.92, splatCrownFine)
    * vec3(0.030, 0.028, 0.010);
  // Sky holes: where canopy shade drops out, warm light pools on
  // the litter instead of a flat mid green.
  float splatSkyHole = smoothstep(0.42, 0.14, splatCanopy)
    * smoothstep(0.52, 0.80, splatPatchLarge)
    * splatFarFade * (1.0 - steep) * (1.0 - splatClearing);
  col = mix(col, col * vec3(1.12, 1.05, 0.82), splatSkyHole * 0.30);
  // Backlight rim flecks on convex lips under canopy edge.
  float splatRim = splatConvex * smoothstep(0.25, 0.55, splatCanopy)
    * smoothstep(0.75, 0.45, splatCanopy)
    * smoothstep(0.62, 0.90, splatCrownFine) * splatFarFade;
  col += splatRim * vec3(0.040, 0.036, 0.014);
  // Terrace parcel field: 20 to 34 m parcels along the contour
  // with per parcel hue, so bench bands stop ruling one pattern
  // across the slope at chase distance. Feather is most of the
  // parcel width, no hard field edge, no checker read.
  float splatParcel = arcaFbm(vec2(
    wp.x * 0.030 + wp.z * 0.016, wp.z * 0.052 - wp.x * 0.012) + 19.1);
  float splatParcelAmt = mix(0.35, 1.0, splatFarFade)
    * (1.0 - cliffness)
    * smoothstep(11.0, 20.0, roadDist) * 0.42;
  col = mix(col, col * vec3(0.78, 0.96, 0.76),
    smoothstep(0.40, 0.22, splatParcel) * splatParcelAmt);
  col = mix(col, col * vec3(1.10, 1.02, 0.78),
    smoothstep(0.58, 0.76, splatParcel) * splatParcelAmt * 0.85);
  col *= 1.0 + (splatParcel - 0.5) * splatParcelAmt * 0.22;
  // Far desaturation toward cool aerial tone, matched to the
  // branch grade so ground and canopy sit in one atmosphere.
  float splatAerial = splatFarFade * smoothstep(45.0, 120.0, roadDist);
  float splatLumFar = dot(col, vec3(0.3333));
  col = mix(col, vec3(splatLumFar) * vec3(0.94, 1.00, 1.02),
    splatAerial * 0.20);

  // Large scale anti tiling tint drift, rotated against the macro
  // field the base blend already uses, so grass and forest never
  // repeat as one flat register down the corridor.
  float splatMacro = arcaFbm(arcaRot(wp.xz) * 0.016 + 11.7);
  col *= 0.90 + splatMacro * 0.20;
  col = mix(col, col * vec3(1.07, 1.00, 0.80),
    smoothstep(0.58, 0.86, splatMacro) * 0.22 * nA.x);
  col = mix(col, col * vec3(0.88, 1.02, 0.86),
    smoothstep(0.42, 0.14, splatMacro) * 0.20 * (nA.x + nA.y));

  // Nature batch v9. The audit found the blocky read was seams,
  // flat facets and codec smooth soil, not texel density: the
  // photographic tiles already carry 450 to 700 texels per metre,
  // but dirt and concrete luminance varies by only about 0.02
  // across the tile, so at chase distance they mip to one plate
  // with 8 px codec blocks. Three registers answer that here, all
  // distance faded by screen footprint so they never shimmer.
  //
  // Micro grain at two physical scales, registered to the layer
  // that owns the pixel: aggregate speckle on dirt, scree and
  // concrete, blade fleck on grass and forest, fracture grain on
  // cliff. The footprint term is the derivative sampling guard:
  // when one pixel covers more than the grain cell, the register
  // hands over to the macro fields above instead of aliasing.
  float splatFoot = max(length(dFdx(wp.xz)), length(dFdy(wp.xz)));
  float splatGrainFade = smoothstep(0.55, 0.16, splatFoot)
    * smoothstep(95.0, 34.0, camDist);
  vec2 splatGrainUv = arcaRot(wp.xz);
  float splatGrain = arcaNoise(splatGrainUv * 7.3 + 31.7) * 0.62
    + arcaNoise(splatGrainUv * 19.1 - 8.3) * 0.38;
  float splatGrainAmt = (nA.z * 0.30 + nA.w * 0.26 + nB.y * 0.28
    + nB.x * 0.22 + nA.x * 0.16 + nA.y * 0.18) * splatGrainFade;
  col *= 1.0 + (splatGrain - 0.5) * splatGrainAmt;
  // Cavity darkening in the grain lows, wet soil darker still, so
  // the speckle models relief instead of reading as print noise.
  col *= 1.0 - smoothstep(0.42, 0.12, splatGrain)
    * splatGrainAmt * (0.35 + moisture * 0.45);
  arcaRoughness = clamp(arcaRoughness
    + (splatGrain - 0.5) * splatGrainAmt * 0.35, 0.05, 1.0);
  // Pebble and litter flecks: sparse bright stones on scree and
  // dirt, sparse pale leaves on forest floor, each a few
  // centimetres across and gone past mid distance.
  float splatFleckCell = arcaNoise(wp.xz * 11.7 + 47.1);
  float splatPebble = smoothstep(0.86, 0.97, splatFleckCell)
    * (nA.w + nA.z * 0.7) * splatGrainFade;
  col = mix(col, vec3(0.34, 0.32, 0.28), splatPebble * 0.5);
  float splatLeafFleck = smoothstep(0.88, 0.98,
      arcaNoise(arcaRot(wp.xz) * 9.3 - 19.4))
    * nA.y * splatGrainFade;
  col = mix(col, vec3(0.30, 0.22, 0.10), splatLeafFleck * 0.45);

  // Cliff drip stains and lichen: vertical moisture streaks run
  // down the face from course seams, pale lichen colonies sit on
  // dry convex beds. Together they break the strata photograph
  // into weathered rock instead of one repeating cliff tile.
  float splatDrip = smoothstep(0.60, 0.92,
    arcaNoise(vec2(splatAxis * 2.6, wp.y * 0.07) + 14.9));
  col *= 1.0 - splatDrip * nB.x * (0.10 + moisture * 0.22)
    * splatJointFade;
  arcaRoughness = mix(arcaRoughness, 0.55,
    splatDrip * nB.x * moisture * 0.4);
  float splatLichen = smoothstep(0.74, 0.94,
      arcaFbm(vec2(splatAxis * 1.9, wp.y * 1.9) + 23.6))
    * nB.x * (1.0 - moisture) * (0.4 + splatConvex * 0.6)
    * splatJointFade;
  col = mix(col, vec3(0.42, 0.44, 0.34), splatLichen * 0.38);
  // Per course bed value: each strata bed keeps its own tone from
  // a hash of the bed index, so courses read as stacked sediment
  // with different hardness, not a sine wave over one photograph.
  float splatBed = floor((wp.y + vSplat.z * 2.7) / 0.85);
  float splatBedTone = arcaHash(vec2(splatBed, vSplat.z * 17.0));
  col *= 1.0 + (splatBedTone - 0.5) * 0.13
    * clamp(nB.x + cliffness * 0.5, 0.0, 1.0);
  // Talus apron register: concave ground below steep faces
  // collects angular scree and sediment, lighter and warmer than
  // the planted slope, feathered by the patch field so the apron
  // edge never rules a contour line.
  float splatTalus = splatConcave * clamp(steep + nA.w, 0.0, 1.0)
    * smoothstep(0.35, 0.75, splatPatch2 + splatConvex * 0.2);
  col = mix(col, mix(col * vec3(1.10, 1.02, 0.88),
    vec3(0.30, 0.26, 0.20), 0.45), splatTalus * 0.42);
  col *= 1.0 + (splatGrain - 0.5) * splatTalus * 0.18 * splatGrainFade;

  // Saturation ceiling for the whole ground stack. Grass and
  // forest photographs average 0.59 and 0.66 HSV saturation before
  // sun, grade and vertex tint multiply them; past the ceiling the
  // colour pulls toward its own luminance so no register can go
  // neon while neighbouring soil stays natural.
  float splatSat = (max(col.r, max(col.g, col.b))
    - min(col.r, min(col.g, col.b)))
    / max(max(col.r, max(col.g, col.b)), 0.001);
  float splatLumSat = dot(col, vec3(0.3333));
  col = mix(col, vec3(splatLumSat) * vec3(0.97, 1.01, 0.94),
    smoothstep(0.52, 0.85, splatSat) * 0.42);
  // Ordered dither at one percent: breaks the banding steps left
  // by height alpha quantization and long vertex tint ramps on
  // smooth benches, invisible as noise at gameplay distance.
  float splatDither = arcaHash(gl_FragCoord.xy) - 0.5;
  col *= 1.0 + splatDither * 0.018 * smoothstep(120.0, 30.0, camDist);

  diffuseColor.rgb = col * tintOut;
}
`;

/**
 * Wrap a ground blend material with the authored splat grade.
 * Must be called after applyGroundBlend, which owns the base
 * onBeforeCompile this wraps. Returns false and leaves the
 * material untouched when no ground blend hook is present, so a
 * missing layer pack degrades to the plain material instead of a
 * broken program.
 */
export function applyTerrainSplatGrade(
  material: THREE.MeshStandardMaterial,
  kind: GroundKind
): boolean {
  const baseCompile = material.onBeforeCompile;
  if (!baseCompile) return false;
  material.onBeforeCompile = (shader, renderer) => {
    baseCompile(shader, renderer);
    shader.vertexShader = shader.vertexShader
      .replace("#include <common>", `#include <common>\n${SPLAT_VERTEX_DECL}`)
      .replace("#include <begin_vertex>", SPLAT_VERTEX_MAIN);
    shader.fragmentShader = shader.fragmentShader
      .replace("#include <common>", "#include <common>\nvarying vec4 vSplat;")
      .replace("diffuseColor.rgb = graded;", SPLAT_FRAGMENT_GRADE);
  };
  const baseKey = material.customProgramCacheKey?.bind(material);
  material.customProgramCacheKey = () =>
    `${baseKey ? baseKey() : "standard"}+splat-v9-${kind}`;
  material.needsUpdate = true;
  return true;
}
