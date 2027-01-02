# Technique notes

How Arca Sport 0.20.1 Desktop Alpha is built, and which general techniques
it uses. Code, car and circuit designs, authored models, signs, and audio
synthesis are original to this project. Photographic surface textures and
the sky HDRI are CC0 1.0, recorded per file in
[LICENSES.md](LICENSES.md). No third party game code, models, track
layout, or brand identity is used.

## Scope discipline

One circuit, one sun direction, one lighting condition, one hero car,
desktop browser first. Version 0.19.0 froze three cars as coming
later, 0.19.1 fixes the hero proportions to the researched GT coupe class package, 0.19.2 fixes rear detail, 0.19.3 rebuilds rear fascia proportions against measured class registers, 0.19.4 rebuilds the front fascia registers and greenhouse against the same reference, 0.19.5 rebuilds the side profile mass, 0.20.0 replaces the car
with the Model 1 guide loft after the old silhouette failed its gate,
and 0.20.1 moves the cabin forward and raises the hood registers so
the visual nose matches the blueprint hood length.
The car budget stays on one dense Kaze GT: 230,106 LOD0 triangles,
modelled interior and driver, baked vertex colour AO, and 6.96
megapixels of embedded original finish textures, inside 57 main pass
primitives and a seven draw shadow whitelist. It spends the
remaining asset budget on the Japan
valley identity, authored cars, and photographic ground in the
village, cedar pass, spawn, and hairpin sectors instead of spreading
a thin upgrade over the whole circuit. Cost is moved into offline
authoring, precomputation, instancing, and batching. The production
dist is 27,355,456 bytes, streamed progressively over fallbacks.
Every shipped asset lives under `public/assets/jp-v1/`.

## Spline as source of truth

A closed Catmull-Rom spline sampled at 1800 points drives the road ribbon,
terrain grading, authored placement, planting masks, guardrail and sign
placement, sector timing, corridor collision, camera ground clamping, and
the minimap. Surface zones (asphalt, bridge concrete, gravel, dirt, grass
runoff) come from track fraction and lateral offset, shared by physics
and rendering so what you see is what the tires feel.

## Authored assets and placement

Vegetation species are authored in Blender by the reproducible
scripts in `tools/blender/` and shipped as GLB levels of detail with
matched impostors for trees. The Kaze GT geometry is procedural in
`tools/kaze_model1.py` and integrated by
`tools/integrate_kaze_model1.py`. Wheel steering, spin, camber,
and caliper nodes keep a named contract the runtime drives directly.
`tools/validate_authored_assets.py` checks UVs and normals on every
primitive.

Placement records are generated from the spline with biome, slope, and
moisture rules, then loaded in progressive waves: tree LOD1, ground
singles, and impostors first, hero tree LOD0 after, variant B detail
behind the ready gate. Instances merge per material and
spatial cell, switch level of detail by distance, and drop out by quality
scaled radii. Old procedural dressing is suppressed inside the authored
sectors by an explicit gate mask so two asset generations never stack.
Every authored model has a procedural fallback if its file fails to load.

## Ground and surfaces

Ground uses a six layer photographic blend (grass, forest floor, dirt,
scree, cliff, concrete) in one shader. Layer weights come from slope,
moisture, curvature proxy, and road distance, with macro variation
against tiling, height sharpened transitions, triplanar cliff sampling,
canopy dapple, leaf litter, drainage darkening, and puddle roughness.
Color maps carry a height field in alpha; four detail normals register
with the layers. Road, rock, bark, carbon, and leather use photographic
CC0 color, normal, and roughness sets. All textures load asynchronously
over canvas fallbacks and swap in place, so geometry never waits on the
network and a missing file degrades instead of breaking a material.

The mountain pass is regraded landform, not dressing. One spline
elevation profile climbs from about 2 m to a 118 m crest, with smoothed
grades near 18.7 percent up and 22.8 percent down. Terrain cross
section and a merged corridor skin put fractured cliff, strata ledges,
drip stains, lichen, talus, and selective retaining close to one
shoulder, and a deep gullied ravine with scree, valley forest, and a
river line far below on the other. Sides swap across the crest saddle.
Cedar terraces, village houses, rice paddies, retaining walls, and
curve mirrors sit on ledge shelves, guardrail follows the ravine lip,
and corridor collision scrapes and deflects instead of dropping the
car. AI braking includes slope gravity. Forest carpet instancing
covers backdrop slopes in a single draw.

Scenery value is audited per sector. Backdrop silhouettes sit outside the
gameplay fog range, so they use baked aerial perspective tiers instead of
scene fog. Branch canopy grade is continuous crown noise shared across
near, mid, and far LOD, with far impostor luminance matched to near cards.
Ground registers are decorrelated so soil, litter, damp, and canopy shade
do not stack on one patch field. Building grade is baked per placement
into merged vertex color, so facade, glass, roof, and contact value vary
by house with no new material or draw.

## Cars

The Kaze GT is the Model 1 guide loft. One uncut continuous hull is
lofted through hand set cross section stations with clamped Catmull
Rom interpolation, so register heights never overshoot. Wheel arches
are formed on a circle concentric with the tyre. Hood, carbon roof,
decklid, doors, glass, fascias, and wing are separate panels over the
guide hull with physical shut lines, the same role shrinkwrap panels
play over a guide mesh in box modelling. Body package is 4.60 by
1.785 by 1.36 m, wheelbase 2.665 m, mean track 1.485 m. Overall
bounds with mirrors, splitter, exhaust tips, wing endplates, and
antenna fin are 4.7216 by 1.8575 by 1.380 m. LOD0 is 230,106
triangles and 2,436,492 bytes, LOD1 is 72,625 triangles, LOD2 is
23,494 triangles. LOD1 and LOD2 are simplified per material primitive
with meshoptimizer so paint, glass, carbon, lamp, plate, exhaust,
wheel, and caliper boundaries stay separate. The integrator extracts
calipers from the spinning wheels, localizes wheel, exhaust, steering,
and driver head pivots, adds the seated driver, and writes baked AO,
finish textures, and meshopt compression through the shared writer.
Silhouette IoU against the corrected blueprint side reference is
side 0.9289, front 0.9079, rear 0.9248, top 0.9553, bottom 0.9553.
The earlier analytic side polygon encoded the rejected long nose
registers, so it is kept in the evidence as a disclosed old reference,
not used as the gate. No
badges, copied outlines, CAD data, or manufacturer trade dress are
used. Blueprint material supplied package proportions only.
Sakura RZ, Toro V12, and Mistral W16 are sculpted authored GLBs at
51,244, 51,084, and 53,372 LOD0 triangles with clearcoat paint,
glass, carbon aero, forged rims, drilled rotors, calipers, lamps,
interiors, and rolled exhaust tips. Procedural construction remains
only as a load failure fallback. Wheels steer with
Ackermann geometry, spin, camber, and suspension travel on every car.

## Physics

Pure TypeScript, no Three.js imports, fixed 120 Hz with render
interpolation. Single track bicycle model: front and rear axle slip
angles, tanh tire curve with falloff, friction circle coupling
longitudinal and lateral force, steering rack rate with speed sensitive
lock and a countersteer bonus, a saturating skid state with slow
release feeding traction, stiffness, drive split, and a faster
feedback skid for marks, smoke, spray, and tire audio, longitudinal load transfer, per car torque curve, gearing with
hysteresis, shift cut, rev limiter, aero drag and downforce, handbrake
rear lateral cut, boost with duration and cooldown, slope and banking
projected onto the car axes, and analytic corridor collision that kills
outward velocity instead of all speed. An AI pure pursuit driver
benchmarks all four cars over a full lap in tests.

## Lighting, post, reflection

One fixed late afternoon sun with a texel snapped shadow camera following
the car and a caster whitelist. A CC0 sky HDRI provides the sky dome and
image based lighting, rotated in azimuth to the directional light, with
its low photo sun soft clamped so the authored glow at the true sun
elevation carries the read. Hemisphere and cool fill keep shade sides
readable without washing highlights. Post tiers combine bloom, a custom
grade, SMAA on Medium, and MSAA composer targets on High and Ultra. A
staggered cube reflection probe refreshes one face per frame when the
car moves, feeding paint and glass. Sea reflection is a zenith to horizon
gradient with distance faded ripple, animated foam, and cloud shadow
shared with terrain and road. ACES tone mapping throughout.

## Camera, audio, records

The chase camera follows velocity and drift exit, not chassis yaw, on a
critically damped spring whose follow factor grows with slip depth, with
speed based distance, height, field of view kick, look ahead, ground
clamping, and impact shake. Hood, cockpit, bumper, and far chase complete
the set. Audio is WebAudio synthesis driven by state: firing rate from
cylinder count and rpm, harmonic stack per engine character, turbo
whistle and blow off, exhaust pops, tire scrub, surface rumble, wind,
collision thuds, and coastal ambience. Best laps store a transform ghost
plus a run length encoded input recording per car in local storage.

## Performance budget

Ultra targets 2560 px render width, High 1920 px, Medium 1600 px, Low
1280 px. The governor steps render scale through 1, 0.85, 0.7, and 0.6
with hysteresis. Quality tiers change shadow map and distance,
vegetation and grass density, draw distance, reflection tier, post tier,
particles, alpha to coverage, and anisotropy together. Touch devices
start on Low.

The 0.20.1 hero car keeps the jp-v1 pack. Dist is 27,355,456
bytes, first load critical cold transfer is 6,469,687 bytes, transfer
to ready floor is 8,839,871 bytes, deferred stream is 12,944,412
bytes, and texture residency ceiling is 138,096,785 bytes. Headless proxy draw
and cedar pass triangle targets are still missed, so runtime draw,
submit, startup, GPU percentage, and frame rate are not claimed.
These are budget measurements, not device frame rate claims. Startup
is staged: first open is a light menu shell over a scene image with no
3D world load, Drive lazy loads the game chunk behind a real loading
bar, and the bar stays until textures, authored placement, and the hero
car are truly ready. Heavy dressing, merges, texture uploads, and
shader compiles run under a frame budget scheduler. Color, alpha, and selected roughness maps ship as KTX2 ETC1S where
measured smaller than WebP, with a lazily loaded Basis transcoder.
Normal maps stay WebP where ETC1S banding would show.

## Asset pipeline

- `tools/blender/vegetation_kit.py` authors the vegetation GLB kit.
  `tools/generate_car_glbs.py` authors the three frozen contract cars
  and owns the shared finish texture, baked AO, and meshopt writer.
  `tools/kaze_model1.py` holds the Kaze guide loft geometry and
  `tools/integrate_kaze_model1.py` writes its three LODs into
  `models/`. Blender scene files are working files and are not
  shipped; the scripts regenerate the models.
- `tools/generate_desktop_textures.py` derives the desktop photographic
  composites from CC0 sources. `tools/generate_nature_textures.py`
  derives the seamless nature pack with natural grades, aggregate grain,
  and height fields. `tools/generate_alpha_nature.py` alpha bleeds and
  desaturates the foliage cutouts. `tools/generate_impostor_tiles.py`
  repaints far crown impostors from the photographic leaf atlas.
  `tools/generate_slice_textures.py` paints the original sign atlas and
  the retired slice set.
- `tools/encode_ktx2.mjs` encodes color, alpha, and selected
  roughness maps to KTX2 ETC1S where measured smaller than WebP.
  `tools/texture_tier.py` records texture tier resizing and re-encoding.
- Manifests beside each pack record files, roles, dimensions, and hashes.
  [LICENSES.md](LICENSES.md) is the per file licence ledger, backed by
  `desktop-sources.json` for photographic source provenance.

## Exhaust, smoke, and marks

The simulation owns an exhaust energy state per car. Energy builds
under load at revs and on boost, then discrete events spend it: lift
off, downshift, loaded upshift cut, limiter, launch wheelspin, and
overrun crackle, each gated by a cooldown and scaled by a per car
tune for flame length, bang strength, and crackle density. The render
layer reads the flame and bang pulses for three nested flame tongues
per tip, sparks, and a bounded point light, and the synth audio fires
afterfire on the bang rising edge, so sight and sound share one event.

Drift smoke is two pooled point layers, a dense core and a billow,
with seeded irregular billow shading in the fragment shader. Emission
follows slip angle, feedback skid, wheelspin, handbrake lock, speed,
surface, and per car smoke scale. Hard surfaces smoke thick, loose
surfaces keep dust and mud. Tire marks are pooled ribbons with a
feathered rubber deposit shader, per surface grammar, launch and lock
terms, and a short grace window that keeps ribbons connected through
brief intensity dips.

## Road plane contact

The simulation samples spline height at each tyre contact patch and
fits a road plane through the four points. Body pitch and roll come
from that plane, suspension travel is the residual above it, and the
contact shadow is oriented into the plane. Corridor collision uses
the oriented body rectangle lateral extent, so the flank, not the
center, is what the cliff and ravine edges hold. Dynamic body motion
on top of the plane uses lightly underdamped springs with clamped
overshoot, which keeps weight and settle without lifting a contact
patch for style.

## GPU budget discipline

Quality tiers budget shadow map size and distance, caster radii,
visibility radii, authored and building LOD switch distances,
vegetation and grass density, particle and spray counts, anisotropy,
reflection tier, and post tier as one table. High runs without a
dynamic reflection probe, bloom, or SMAA stacked over MSAA; Ultra
keeps them behind frame time guards. Drift smoke is budgeted by
spawn rate, pool size, billow growth, and maximum point size, with
alpha raised so fewer billows still read thick. A frame cap paces
rendering without touching simulation time, and the adaptive
resolution governor reacts to sustained frame time before the GPU
saturates, recovering only after a stable fast window.
