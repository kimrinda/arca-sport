# Arca Sport

Original browser drift time attack with one hero GT coupe on a modern rural Japan
touge circuit, built with TypeScript and Three.js.

**Play:** https://kimrinda.github.io/arca-sport/

Version 0.20.1 is a desktop alpha. A desktop browser with a discrete or
recent integrated GPU is recommended. High is the default desktop
profile, Ultra is opt in, and Medium and Low remain available for weaker
hardware and touch devices. The production dist is 27,355,456 bytes. First load critical cold
transfer is measured at 6,469,687 bytes and transfer to the ready
button floor at 8,839,871 bytes by `tools/audit_dist.py --budget`. First open is a light menu over a scene image. Pressing Drive shows
a real loading bar that stays until the circuit is truly ready, so a
fast connection helps on first load.

Pick a car in the garage, then attack **Hakone Valley**, a 2.4 km closed
circuit that starts in a modern rural village with a brand free
convenience store and rice paddies, then climbs a steep cedar and
cypress touge mountain pass to a 118 m crest overlook. One side is a
high fractured rock wall close to the shoulder, the other falls into a
deep ravine, before the road drops steeply back to the valley. Curve
mirrors, guardrail reflectors, chevron boards, a torii, stone lanterns,
utility poles, and a snow peak backdrop dress the route.

![Kaze GT drifting the hairpin](docs/images/coffee.jpg)

Staging capture with software rendering at Low quality from the
0.20.1 build.
Device performance is measured separately with the in game performance
overlay.

## The cars

One good car beats four thin ones. The Kaze GT is the single selectable
hero car while its dense build is proven: 230,106 LOD0 triangles, a
modelled interior and driver, baked vertex colour AO on every
primitive, and embedded original finish textures for paint flake and
orange peel, carbon twill, tyre sidewall and tread, lamp optics, glass
frit, and brake wear. Sakura RZ, Toro V12, and Mistral W16 are frozen
in the garage as coming later; their specs, records, and models stay in
the project and their assets are not loaded. A save that selected a
frozen or legacy car migrates to the Kaze and keeps its records under
the old id. All designs are original with no real world badges, and
procedural construction remains only as a load failure fallback.

| Car | Class | Engine | Drive | Power | Character |
| --- | --- | --- | --- | --- | --- |
| Kaze GT | Japanese AWD twin turbo GT coupe | 3.8L twin turbo V6 | Rear biased AWD | 565 hp | Heavy, planted, high grip, hard to unsettle |
| Sakura RZ | FR turbo drift coupe | 3.0L turbo inline six | Front engine RWD | 400 hp | Long hood, loose tail, built to live sideways |
| Toro V12 | Mid engine V12 wedge | 6.5L naturally aspirated V12 | Mid engine RWD | 780 hp | Sharp, loud, unforgiving |
| Mistral W16 | AWD hyper GT | 8.0L quad turbo W16 | All wheel drive | 1180 hp | Heavy artillery, fastest here |

## Modes

- **Time Attack:** three sectors, lap delta against your best pace, best
  lap and ghost stored per car on this device.
- **Drift Score:** points for slip angle, speed, fresh road distance, and
  linked direction changes that raise the combo multiplier. Barrier
  contact breaks the combo.
- **Free Run:** no results screen, just drive the circuit.
- **Practice:** start at the village, mountain pass, or crest descent sector.
- Results after every timed lap: lap and sector times, drift score, top
  speed, offroad time, contacts, and your local records for that car.
- Input recording is stored with your best lap in a compact run length
  encoded format, ready for a future replay verifier.

## Controls

| Action | Keyboard | Gamepad | Touch |
| --- | --- | --- | --- |
| Accelerate | W or Up | Right trigger | GAS |
| Brake and reverse | S or Down | Left trigger | BRAKE |
| Steer | A D or Left Right | Left stick | Left and right buttons |
| Handbrake | Space | Bottom or right face button | DRIFT |
| Boost | Shift | Right bumper | BOOST |
| Horn | H |  |  |
| Free rev | G |  |  |
| Mouse look | Mouse, R recenter | Right stick | Drag |
| Recover | Backspace | Left face button | Pause menu |
| Restart run | Shift + R |  | Pause menu |
| Camera | C | Top face button | Pause menu |
| Pause | Esc or P | Start | Pause button |
| Mute | M |  | Garage button |
| Performance overlay | O or F3 |  | Garage button |
| Garage car and paint | Arrow keys, Q and E | D pad | Tap cards and swatches |

Cameras: chase, far chase, hood, cockpit with a working steering wheel,
and bumper. Drag in the garage to orbit the car, scroll to zoom. Pause
settings cover quality, post processing, reflections, and grass density.

Tip: turn in, tap the handbrake, countersteer against the slide, then feed
the throttle back in as the nose points at the exit. The chase camera
follows velocity and drift exit instead of locking to the chassis.

## Driving model

The simulation core is pure TypeScript with no Three.js imports. It runs at
a fixed 120 Hz with render interpolation and uses a bicycle model with axle
slip, a tanh tire curve, friction circle limits, steering rack rate, speed
sensitive lock, countersteer bonus lock, a skid state that changes drive
split and surface response, longitudinal load transfer, per car torque
curves and gearing with shift cut and exhaust pops, aero drag and
downforce, handbrake rear lateral cut, surface grip and drag for asphalt,
concrete, gravel, dirt, and grass, slope and banking forces, and analytic
spline corridor collision with impact speed loss.

An AI driver on the same physics benchmarks every car over a full lap in
the test suite, so handling changes that break a car fail the build.

## World and rendering

Version 0.20.1 shortens the Model 1 visual nose to the blueprint
read: the cabin moves forward so the hood is 1.50 m instead of
1.69 m, and the hood registers rise. Version 0.20.0 replaces the
Kaze GT with the Model 1 guide loft hero car. One uncut continuous guide hull is lofted through hand set cross
section stations with clamped Catmull Rom interpolation, wheel arches
are cut on a circle concentric with the tyre, and hood, doors,
decklid, glass, fascias, and wing sit as separate panels with physical
shut lines over the hull. The body package is 4.60 by 1.785 by 1.36 m
on a 2.665 m wheelbase and 1.485 m mean track. Overall bounds with
mirrors, splitter, exhaust tips, wing endplates, and antenna fin are
4.7216 by 1.8575 by 1.380 m. Silhouette IoU against the corrected
blueprint side reference is side 0.9289, front 0.9079, rear 0.9248,
top 0.9553, and bottom 0.9553 at LOD0. Indigo Squall blue is the default paint,
with the other garage colours still available. The integration merges
the source parts into 57 contract primitives with a seven draw shadow
whitelist, baked vertex colour AO, embedded original finish textures,
meshopt compression, a seated driver, and LOD1 and LOD2 simplified per
material primitive. It builds on 0.19.5, the side profile mass rebuild: the shipped 0.19.4
side view still blocked the GT coupe read, with a short 0.96 m roof,
a 0.50 m wide triangular C-pillar sail covering the quarter glass, a
wing blade reading as a detached blob because its endplate hid the
pedestals, a door flank stepping only 9 to 16 mm between registers
under a straight black crease ribbon, a black A-pillar bar crossing
the windshield, and a fender vent floating proud of the flank. The
roof is now 1.22 m, rear glass falls to the deck at x -1.40 m, the
C-pillar is a 0.30 m blade leaving the quarter glass open, the wing
sits on visible outboard pedestals under low endplates, the door
valley drops 56 mm below the lower crest with a haunch swell and
sculpted crease, the A-pillar is painted, and the vent is recessed
flush. It builds on 0.19.4, the front fascia and greenhouse rebuild: the same silhouette test that rejected the 0.19.2 rear claim found the nose was still one tall rounded red wall with black rectangles stuck on it, flat wedge headlamps on the fenders, a flat roof slab on thin pillars, floating mirror blocks, and hood vent comb stickers. Measured against the supplied orthographic class reference, the front now reads in registers, hood edge, lamp band with projector depth, grille slot, painted bumper band with crease, recessed intake between wrapped cheeks, corner ducts, and a low splitter, and the greenhouse gains a crowned tapered roof, roof rails and headers, thicker pillars, stronger glass tumblehome and tint, seated mirrors, and recessed hood vents. It builds on 0.19.3, the rear fascia rebuild: measured against the supplied orthographic class reference, the tall red slab and giant black diffuser rectangle are replaced by a crowned bumper band, tucked painted valance, and a small dark diffuser channel. It builds on 0.19.2, the rear bumper detail fix: the Kaze rear fascia gains a wrapped bumper shell with crease and shut lines, a tapered lower valance, a stepped diffuser channel with proportional fins, domed quad tail lamps with reflector depth, a bright readable plate in a recess, physical mufflers with quad tips in the valance, and an airfoil wing on shaped pedestals. It builds on 0.19.1, the hero car proportion fix: the Kaze package moves from 4.71 by 1.90 m with a 2.78 m wheelbase and 1.60 m track to 4.62 by 1.82 m with a 2.68 m wheelbase and 1.52 m track, the greenhouse, fascia, wing, and quad tail are rebuilt to researched GT coupe class proportions, and studio defects are fixed: driver head inside the roof line, no slab band across the side glass, framed twin lamp fascia, and a dark wing on pedestals that meet the deck. It builds on 0.19.0, the hero car release: one dense Kaze GT instead of four thin cars, with the other three frozen as coming later. It builds on 0.18.1, which fixes authored wheel binding: contract GLB wheel groups were attached to a detached spin group, doubling every hub offset and floating all four wheels off the body. The spin group now sits at the hub before attach, so tyres, rotors, and calipers stay in the arches on all four cars. It builds on the 0.18.0 anomaly purge pass: cone and blob trees are
removed from every vegetation source, placement rejects water and
steep cliff faces, the rainbow puddle fan is fixed at its RGBA merge
source, road markings conform to grade and banking per vertex, the
snow peak is a layered ridge instead of a flat triangle, steering at
a standstill turns only the wheels, and the Kaze GT is rebuilt to
researched Japanese GT coupe proportions at 55,184 LOD0 triangles
and 546,024 bytes. It builds on the 0.17.0 audit followup pass: the Japan valley is no
longer dressing over the old tropical sectors, suppressed building,
palm, and coffee assets are deleted, every shipped asset lives under
`assets/jp-v1/`, Sakura RZ, Toro V12, and Mistral W16 are sculpted
51k to 53k triangle authored GLBs, and smoke, skid, exhaust, horn,
free rev, collision margin, and terrain trench checks are covered by
tests. It builds on the 0.16 master overhaul: one road height formula
for physics, ribbon, relief, skid marks, and contact shadow, spatial
hash collision for guardrails and registered props, leaner post and
shadow budgets, crossed plane exhaust flames with one pooled light,
dual tone horn and free rev, the Hakone Valley Japan dressing layer,
FogExp2 with morning, golden hour, and dusk presets, and four authored
multi LOD cars. It builds on the 0.15.0 playtest pass on top of the contact and GPU
budget release: spline height interpolation removes the staircase
judder on grades, edge banks no longer swallow the nose, puddles sit
in the ruts with wet halos, volume sliders cover master, engine,
exhaust, tire, and ambience, the 60 FPS frame cap default actually
applies, brakes glow red and smoke under sustained hard braking,
exhaust explosions hit harder, and the Kaze GT is redesigned as a
boxy muscular Japanese GT coupe with a painted roof, thick C pillar,
four round tail lamp pods, and an integrated ducktail. The car body now rides a road plane fitted to all four tyre
contact patches, so climbs pitch the nose up, descents pitch it down,
and banking rolls the body with the road instead of leaving the front
floating and the rear sunk. Corridor collision holds the whole body
rectangle, not just the car center, so a sideways drift can no longer
bury the flank in the cliff berm. High quality is budgeted for desktop
GPUs instead of saturation: a 60 FPS frame cap by default, tighter
shadow and visibility radii, no dynamic reflection probe or bloom on
High, leaner drift smoke overdraw, and a governor that reacts before
the GPU saturates. The performance overlay reports FPS, frame p95,
render size, governor scale, draw calls, triangles, active smoke, road
pitch, and lateral offset for playtest reports. It builds on the
0.13.1 loading gate fix. The pass sector runs about
1.30 km from the switchbacks through cedar forest, hairpin, crest, and
valley descent. Road elevation rises from about 2 m in the village to 118 m at
the crest. Smoothed grade reaches about 18.7 percent on the climb and
22.8 percent on the descent, and slope force in the simulation follows
the same spline the road ribbon renders. Terrain cross section is now
one sided mountain road: fractured cliff with strata, ledges, drip
stains, lichen, talus, and selective retaining close to one shoulder,
deep ravine with gullies, scree, valley forest, and a river line far
below on the other. Cliff and ravine swap sides across the crest
saddle. Village houses and retaining walls sit on ledge shelves above
the drop, guardrail follows the ravine lip through the pass
and only joins the cliff side at the hairpin and sharp corners, and
corridor collision still scrapes and deflects instead of dropping the
car. AI braking now accounts for slope, so descent braking points move
earlier instead of arriving hot. No new assets, textures, models, or
audio ship with the sector; the merged gate terrain and seamless nature
pack carry the new geometry.

It builds on the 0.12.0 light menu and honest loading pass. First open loads only a small menu shell over a scene capture image, about 12 KB of JavaScript, with no 3D world, models, or texture packs. Pressing Drive lazy loads the game chunk and shows a real loading bar that stays until textures, authored placement, and the hero car are truly ready, then one click starts driving with pointer lock. It builds on the 0.11.0 modified exhaust, drift smoke, and tire mark pass.
Every car now stores exhaust energy under load and spends it as pops,
bangs, and flames on lift off, downshift, loaded upshift cut, limiter,
launch wheelspin, and overrun crackle, with a different tune per engine:
the Toro V12 bangs hardest and flames longest, Sakura RZ crackles
densest and smokes hardest, Kaze GT pops through its turbos, and the
Mistral W16 rumbles deepest. Flames are three nested tongues per exhaust
tip with sparks and a bounded local light flash, synced to layered
synth afterfire. Asphalt drifting builds a thick two layer smoke cloud
from both rear tires, fronts joining at deep slip, while dirt and gravel
keep dust and mud. Tire marks are darker, feathered rubber deposits that
persist about twice as long and now lay down on launch wheelspin,
handbrake lock, hard braking, drift, and donuts without gaps mid slide.

It builds on the 0.10.0 natural elements pass, from playtest feedback that
cliffs, soil, grass, and trees read like blocky game textures. The audit
found the cause was not texture resolution: tile seams ruled a grid every
few metres, smooth soil photographs collapsed to flat color at chase
distance, saturated greens multiplied through texture, tint, and grade,
transparent leaf texels carried near black RGB into every mip edge, and
flat faceted geometry sat under photographic maps. Ground, cliff, soil,
road, shoulder, rock, sand, and bark now share one seamless photographic
nature pack with natural grades, aggregate grain, and a shore sand
register. Terrain, apron, and retaining walls carry road distance,
moisture, and baked shade data into the blend. The road ribbon samples
physical metre tiles instead of a mirrored strip photograph. Grass is
bent blade ribbons with dirt roots and straw tips, shrubs sample
photographic leaf clusters, branch crowns use fitted impostor silhouettes
with sky holes, and Medium no longer plants more vegetation than High.
Superseded texture generations were deleted, so the download and texture
residency ceiling both fall.
It builds on 0.8.0 residual feel fixes, 0.7.0 drift smoothness, 0.6.0
pointer lock mouse look, tire marks, mud, staged startup, and the 0.5.0
anchored chase camera, pedal and brake ramps, rebuilt Kaze GT nose and
rear, and rebalanced synthesized engine. The Kaze GT and vegetation species are authored models made for this
project in Blender and shipped as GLB levels of detail with impostors.
The village, cedar pass, spawn, and hairpin sectors carry the authored
placement: cedar and cypress forest, rice paddies, a brand free
convenience store, houses, curve mirrors, retaining walls, and a
seven layer photographic ground blend (grass, forest floor, dirt, scree,
cliff, concrete, sand) driven by slope, moisture, curvature, and road distance.
Road, rock, bark, carbon, and leather surfaces use photographic CC0
texture sets recorded in [docs/LICENSES.md](docs/LICENSES.md). A CC0 sky
HDRI drives the sky dome and image based lighting, aligned to the fixed
late afternoon sun.

One spline is the source of truth for the road ribbon, terrain grading,
planting masks, barriers, signs, scoring, and the minimap. Authored
instances are placed in progressive waves, merged per material and cell,
and culled by distance and quality. Post processing is tiered: bloom,
color grade, SMAA or MSAA, and a staggered reflection probe for paint and
glass. Every texture and model has a canvas or procedural fallback, so a
failed asset request degrades the frame instead of breaking the game.

Visuals are stylized rather than photoreal. The authored sectors and
the Kaze GT lead; sectors outside the authored gate remain simpler. There is no online leaderboard, traffic, damage
model, or tuning parts yet.

## Performance

Quality profiles change render width, shadow size and distance, vegetation
and grass density, draw distance, reflection detail, post tier, particle
density, and texture anisotropy together. Ultra targets 2560 px render
width, High 1920 px, Medium 1600 px, Low 1280 px. An adaptive governor
steps render scale through 1, 0.85, 0.7, and 0.6 under sustained frame
pressure and recovers when there is headroom. Touch devices start on Low.

The 0.20.1 hero car keeps the jp-v1 pack: dist is 27,355,456
bytes, first load critical cold transfer is 6,469,687 bytes, transfer
to ready floor is 8,839,871 bytes, deferred stream is 12,944,412
bytes, and the environment texture residency ceiling is 138,096,785
bytes, with the hero car finish textures adding about 36 MB if fully
resident. Headless sector proxy draw
calls still miss the 140 target in most sectors and cedar pass proxy
triangles remain above 650k, so draw, triangle, submit, startup, GPU
percentage, and frame rate are not claimed here. Those are budget
measurements, not frame rate claims. Real GPU frame rate, thermals, and driving feel
still need desktop playtesting. Press O or use the garage button for the
performance overlay: FPS, frame p50, p95, p99, simulation and submit
milliseconds, draw calls, triangles, render size, governor scale, car,
surface, speed, and slip angle.

## Development

Requires Node.js 22 or newer.

```sh
npm ci
npm test
npm run dev
npm run build
```

One hundred nine tests cover car spec separation, AI full laps for all four cars,
drift initiation and catch, braking and top speed ordering, rear wheel
drive versus all wheel drive behavior, gear shifts, exhaust bang triggers and per car character, mountain pass elevation and grade, track
query, lap sectors, drift scoring, ghost sampling, input recording round
trip, run record sorting, deterministic simulation, render scale math,
texture manifest and licence ledger coverage, and car triangle and draw
inventory. Authored GLB files can be checked with
`python3 tools/validate_authored_assets.py`.

Deployment uses GitHub Actions to test, build, and publish `dist` to
GitHub Pages with Vite base `/arca-sport/`.

See [docs/TECHNIQUE.md](docs/TECHNIQUE.md) for how the game is built and
[docs/LICENSES.md](docs/LICENSES.md) for the asset and licence ledger.

## Alpha status

Version 0.20.1 is a desktop alpha, not a clean alpha. Known limits:
headless proxy draw calls miss the 140 target in most sectors, cedar
pass proxy triangles remain above 650k, startup time and GPU
percentage still need measurement on the target desktop, Japan tree
triangles rise against the retired cones, and handling and visual
feel are still being playtested.

## Credits

Arca Sport, Hakone Valley, Kaze GT, Sakura RZ, Toro V12, and Mistral W16
are original, with no real world badges, logos, or copied body designs.
Authored models, signs, and audio synthesis were made for this project.
Photographic surface textures and the sky HDRI are CC0 1.0 from Poly
Haven and ambientCG, recorded per file in
[docs/LICENSES.md](docs/LICENSES.md). The only runtime dependency is
Three.js.
