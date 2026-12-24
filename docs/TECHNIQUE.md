# Technique notes

How Arca Sport 0.3.0 Fidelity Slice Alpha is built, and which general techniques it uses.
Everything shipped is original code and procedural assets written for this
project. No third party game code, models, textures, audio, track layout,
or brand identity is used.

## Scope discipline

One circuit, one sun direction, one lighting condition, four cars. Version
0.3.0 narrows the fidelity budget further: one hero car, the Kaze GT, and one
600 meter sector, the lighthouse hairpin from track fraction 0.4805 to
0.7295. Cost is moved into authored textures, precomputation, instancing,
and batching instead of spreading triangles over the whole circuit. The
production dist is about 9.5 MB, including 8,555,642 bytes of original
offline generated WebP textures.

## Spline as source of truth

A closed Catmull-Rom spline sampled at 1800 points drives the road ribbon,
terrain cut and fill grading, retaining walls, planting masks, guardrail
and sign placement, sector timing, corridor collision, camera ground
clamping, and the minimap. Surface zones (asphalt, bridge concrete, gravel,
dirt, grass runoff) come from track fraction and lateral offset, shared by
physics and rendering so what you see is what the tires feel.

## Road ribbon

Thirteen columns across road and shoulders carry crown, wheel ruts, subtle
relief, and banking from the simulation. Vertex colors bake edge ambient
occlusion, polish bands, patch tint, and canopy dapple in the forest
section. Canvas painted textures provide color, roughness, and a normal
map derived from a painted height field, with worn edge lines, center
dashes, tar seams, and shoulder gravel. Start checker, grid slots, sector
paint, repair patches, cracks, and reflective puddles are separate decals.

## Vegetation and props

Broadleaf trees use branched trunks with bark texture and multi layer alpha
card canopies. Pines use trunks, branch arms, crossed needle whorl cards,
and skirt cards. Palms use curved trunks with alpha crown cards. Shrubs,
ferns, and grass tufts are alpha cards with wind sway, planting masks,
contact shade, and far impostors matched in brightness and coverage. There
are no plain blob canopies and no plain Christmas tree pines in the slice.
Species geometry is instanced per region chunk. Guardrails use a W beam
profile with posts and reflectors. Tire walls, chevrons, kilometer boards,
signs, rocks, crates, and barrels are instanced or merged. Chunk visibility
follows the car with quality scaled radii, and Low truncates backdrop
vegetation before hero planting near the apex.

## Cars

Each car is a lofted body shell plus a separate greenhouse loft, with detail
parts merged per material. The Kaze GT is the hero build: sculpted fender
flare, haunch, and door scallop fields drive both the loft and attached
panels; layered intake, splitter, projector headlight housings, dark rear
fascia, quad ring taillights, diffuser fins, quad exhausts, swan neck wing,
mirrors, handles, fuel door, wiper, glass seals, and a calmer cockpit are
merged into 39 High draws at 106,770 triangles. Medium is 45,945 triangles,
Low is 23,992, and the ghost is 21,902, with the rear signature kept at
every tier. The other three cars keep their earlier construction and only
receive global material, lighting, smoke, and camera lifts. Paint is a
physical clearcoat material with flake, orange peel, carbon weave, tinted
glass, rubber, exhaust metal, and lamp lens materials. Wheels have tread
blocks, sidewall detail, beveled spokes, drilled or slotted brake discs,
calipers, arch liners, Ackermann steering, camber, and suspension travel.

## Physics

Pure TypeScript, no Three.js imports, fixed 120 Hz with render
interpolation. Single track bicycle model: front and rear axle slip angles,
tanh tire curve with falloff, friction circle coupling longitudinal and
lateral force, steering rack rate with speed sensitive lock and a
countersteer bonus, skid state feeding drive split and surface stiffness,
longitudinal load transfer from center of gravity height, per car torque
curve, gearing with hysteresis, shift cut, rev limiter, aero drag and
downforce, handbrake rear lateral cut, boost with duration and cooldown,
slope and banking projected onto the car axes, and analytic corridor
collision that kills outward velocity instead of all speed.

Four tunes share the model: rear biased AWD stability for the Kaze GT,
balanced rear wheel drive for the Alpen RS, a loose rear axle and big lock
for the Sakura RZ, and high power, strong brakes, and low forgiveness for
the Vulcano V10. An AI pure pursuit driver benchmarks all four over a full
lap in tests.

## Camera, audio, records

The chase camera follows velocity and drift exit, not chassis yaw, with
speed based distance, height, field of view kick, look ahead, ground
clamping, and impact shake. Hood, cockpit, bumper, and far chase complete
the set. Audio is WebAudio synthesis driven by state: firing rate from
cylinder count and rpm, harmonic stack per engine character, turbo whistle
and blow off, exhaust pops on shift and overrun, tire scrub, surface
rumble, wind, collision thuds, and coastal ambience with occasional birds.
Best laps store a transform ghost plus a run length encoded input recording
per car, ready for a future replay verifier.

## Performance budget

High targets 1920 px render width with a stepped governor to 1600 and
1440, Medium 1600, Low 1280. One directional shadow with a texel snapped
camera following the car and a caster whitelist. Staging at the hairpin
apex measures 235 draws and about 701k triangles on High, and 174 draws and
about 336k triangles on Low, in software rendering. Approach High is 231
draws and about 712k triangles; exit High is 228 draws and about 621k.
Quality tiers change car detail, shadow, vegetation, grass, draw distance,
reflection detail, post, particles, alpha to coverage, and anisotropy
together. Slice textures use mipmaps and quality scaled anisotropy, load
asynchronously over canvas fallbacks, and dispose the fallback GPU
allocation before replacing it with a larger authored image. No full screen
temporal post stack and no planar reflection pass, both too expensive for
the target phones. These are budget measurements, not device FPS claims.


## Fidelity slice asset route

`tools/generate_slice_textures.py` paints twenty one original WebP textures
with Python and Pillow: asphalt, cliff, and ground color, normal, and
roughness sets; bark; canopy, pine, palm, shrub, and grass alpha cards;
cottage facade and roof; tire wall; sign atlas; carbon; and lamp lens. The
set totals 8,555,642 bytes and 29.884 megapixels before mipmaps. The
manifest records dimensions, bytes, hashes, and usage, and
`docs/LICENSES.md` records every file. This is deliberately below a desktop
photoreal texture budget: the target is a phone browser at High quality, so
geometry, planting density, cliff faces, and material contrast carry the
frame before raw texture residency.
