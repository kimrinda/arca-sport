# Changelog

## [0.20.1] - 2027-01-02

Nose proportion fix, desktop alpha. The Model 1 hero car read with a
nose far longer than the blueprint class because the cabin sat too far
back and the hood drooped: cowl at x 0.55 m made a 1.69 m hood.

- Cabin, windshield, doors, mirrors, interior, seats, steering, and
  driver move forward. Cowl is now x 0.74 m and hood length is 1.50 m,
  matching the supplied blueprint side measurement of about 1.49 m.
  Roof front moves from x -0.02 m to 0.10 m and the rear glass foot
  from x -1.55 m to -1.44 m.
- Hood registers rise to the blueprint read: nose top 0.67 m to
  0.72 m, hood over the front axle 0.798 m to 0.855 m, cowl 0.868 m to
  0.915 m. Headlamp centre rises to 0.715 m and grille centre to
  0.63 m. Body package stays 4.60 by 1.785 by 1.36 m on the 2.665 m
  wheelbase, with 0.9075 m front and 1.0275 m rear overhang.
- The locked analytic side reference itself encoded the rejected long
  nose, with cowl x 0.55 m and roof front x -0.02 m. Against a
  corrected blueprint side reference at the same thresholds, LOD0 IoU
  is side 0.9289, front 0.9079, rear 0.9248, top 0.9553, and bottom
  0.9553. The old car measures side 0.9007 on that corrected
  reference. On the old reference the new side reads 0.8903, which is
  recorded rather than hidden.
- LOD0 stays 230,106 triangles at 2,436,492 bytes, LOD1 is 72,625
  triangles at 1,440,176 bytes, and LOD2 is 23,494 triangles at
  348,424 bytes. Blue default paint, baked AO, finish textures, shadow
  whitelist, and the three frozen cars are unchanged.
- Tests: 109 of 109 pass. Build, GLB validator, and dist budget audit
  pass. Dist is 27,355,456 bytes, first load critical cold transfer is
  6,469,687 bytes, and transfer to ready floor is 8,839,871 bytes.
  GPU percentage, frame rate, startup, and driving feel still need
  playtest measurement on the target desktop.

## [0.20.0] - 2027-01-02

Model 1 guide loft hero car, desktop alpha. The 0.19.5 Kaze was
rejected as a rectangular box on four wheels, so the hero car is
replaced by the chosen Model 1 finalist instead of another register
pass on the old loft.

- One uncut continuous guide hull is lofted through 22 hand set cross
  section stations with clamped Catmull Rom interpolation in both
  directions. Wheel arches rise onto a 0.355 m circle concentric with
  the 0.3265 m tyre radius. Hood, carbon roof, decklid, doors, glass,
  fascias, mirrors, and wing are separate panels over the hull with
  physical shut line tubes.
- Body package is 4.60 by 1.785 by 1.36 m, wheelbase 2.665 m, mean
  track 1.485 m, tyre diameter 0.653 m. Overall bounds including
  mirrors, splitter, exhaust tips, wing endplates, and antenna fin
  are 4.7216 by 1.8575 by 1.380 m and are recorded in GLB extras.
  Blueprint material was used for package proportions only. No badge,
  logo, model name, traced outline, CAD data, or exact trade dress.
- Locked silhouette gate still passes after integration. LOD0 IoU is
  side 0.9278, front 0.9087, rear 0.9257, top 0.9549, bottom 0.9549,
  against gates 0.90, 0.88, 0.88, 0.90, and 0.85. The old 0.19.5 car
  measured side 0.8471 on the same reference.
- Indigo Squall blue is the default paint and the GLB paint factor.
  Garage paint choices still recolour the car. Saved colour indices
  keep their meaning.
- Integration classifies source parts into the runtime contract:
  body, glass, carbon aero, interior, steering wheel, driver and
  driver head, headlight DRL, tail lamps, reverse and plate, exhaust
  tips, spinning wheels with rotor markers, and non spinning calipers
  extracted from the wheel geometry. Exhaust flame roots now take the
  same centre of gravity shift as the visual tips.
- Kaze GT LOD0 is 230,106 triangles and 2,441,856 bytes, LOD1 is
  72,624 triangles and 1,444,240 bytes, LOD2 is 23,485 triangles and
  349,516 bytes. Primitives merge to 57 at LOD0 with a seven draw
  shadow whitelist. Baked vertex colour AO, embedded original finish
  textures at 6.96 megapixels, clearcoat paint and glass, and meshopt
  compression stay. Car finish textures remain WebP; KTX2 is already
  used for world textures where it measured smaller.
- Sakura RZ, Toro V12, and Mistral W16 stay frozen as coming later,
  not selectable and not loaded. Save migration and garage selection
  are unchanged.
- Tests: 109 of 109 pass. Build, typecheck, GLB validator, and dist
  budget audit pass. Dist is 27,365,973 bytes, first load critical
  cold transfer is 6,475,048 bytes, transfer to ready floor is
  8,845,232 bytes. Surfacing is still stylized, not Class A or
  photoreal. GPU percentage, frame rate, startup, and driving feel
  still need playtest measurement on the target desktop.

## [0.19.5] - 2027-01-02

Side profile mass rebuild, desktop alpha. The shipped 0.19.4 studio
side view still blocked the GT coupe read: the cabin and roof read
short, a huge triangular red C-pillar sail made the car read targa
or pickup over a long flat rear deck, the black wing read as a
detached blob above the deck, the door flank was one flat red slab
under a straight character line, a black A-pillar bar crossed the
windshield, and the front fender vent was a black slit sticker.

- Roof panel lengthens from 0.96 m to 1.22 m on a 1.00 m glass roof
  plateau. Rear glass now falls to the deck at x -1.40 m instead of
  -1.28 m, so the flat deck behind it shortens from 1.03 m to
  0.91 m, and the rear glass slope flows into the deck.
- The C-pillar sail narrows from 0.50 m wide at the belt (0.107 m2
  of painted triangle) to a 0.30 m blade (0.074 m2) following the
  rear glass edge, leaving the quarter window open. The B-pillar
  moves behind the driver head and slims, and the A-pillar is
  painted so it merges roof rail and fender instead of crossing
  the windshield as a black bar.
- The wing blade drops to 1.04 m on outboard pedestals at z plus or
  minus 0.64 m that intersect the curved deck and stay visible in
  profile, under low endplates that no longer hide the mounts.
- Flank registers deepen: the door valley now sits 56 mm below the
  lower crest and 63 mm below the shoulder, against 16 mm and 9 mm
  before, with a haunch shoulder swell over the rear tyre, a door
  scallop, and one sculpted crease rising over the haunch instead
  of two straight black ribbons.
- The fender extraction vent is recessed flush with the flank with
  louvers inside and a paint lip, instead of floating about 55 mm
  proud as a slit sticker.
- Kaze GT LOD0 is 238,438 triangles and 2,783,616 bytes, LOD1 is
  78,112 triangles, LOD2 is 24,844. Package, front fascia registers,
  rear fascia, finish textures, baked AO, shadow whitelist, and
  frozen cars stay.
- Tests: 109 of 109 pass. Build, typecheck, GLB validator, and dist
  budget audit pass. Dist is 27,722,220 bytes, first load critical
  cold transfer is 6,837,013 bytes, transfer to ready floor is
  9,207,197 bytes. GPU percentage and frame rate still need playtest
  measurement on the target desktop.

## [0.19.4] - 2027-01-01

Front fascia and greenhouse rebuild, desktop alpha. The silhouette
test that rejected the 0.19.2 rear bumper claim was applied to the
front and greenhouse of the shipped 0.19.3 car and found the same
failure class: one tall rounded red wall from lamp line to ground
with intake and grille as black rectangles stuck on it, flat wedge
headlamps with two white dots on top of the fenders, a flat roof
slab on thin pillars with near invisible glass, floating red mirror
blocks, and hood vents reading as black comb stickers.

- Front registers measured in metres against the supplied
  orthographic class reference: hood edge about 0.84 m, lamp centre
  0.71 m, grille slot 0.64 m, bumper crease 0.56 m, painted bumper
  band about 0.30 m, intake centre 0.375 m, splitter 0.11 m. The
  body loft nose registers tuck under the bumper crown, the shell
  wraps corners into the fenders, and the intake is a recessed
  opening between cheeks with corner brake ducts.
- Headlamps are taller housings wrapping the corner with dark
  reflector panels, twin projector barrels, lens discs, and a DRL
  blade, instead of flat wedges above the bumper wall.
- Greenhouse gains a crowned tapered roof panel, painted roof rails
  and headers, thicker A, B, and C pillars, stronger glass
  tumblehome and tint, mirrors seated on door top bases with stalks,
  and recessed hood extraction vents with paint lips. The headliner
  no longer reaches past the windshield header.
- Kaze GT LOD0 is 237,206 triangles and 2,777,744 bytes, LOD1 is
  77,860 triangles, LOD2 is 24,732. Package, finish textures, baked
  AO, shadow whitelist, rear fascia, and frozen cars stay.
- Tests: 109 of 109 pass. Build, typecheck, GLB validator, and dist
  budget audit pass. Dist is 27,713,688 bytes, first load critical
  cold transfer is 6,831,142 bytes, transfer to ready floor is
  9,201,326 bytes. GPU percentage and frame rate still need playtest
  measurement on the target desktop.

## [0.19.3] - 2026-12-31

Rear fascia rebuild, desktop alpha. The 0.19.2 claim of a normal
bumper was an overclaim: plate, lamp, and exhaust detail changed,
but the rear stayed a tall red slab over a giant black diffuser
rectangle. This release rebuilds the proportions measured from the
supplied orthographic class reference.

- Body loft rear registers tuck forward below the bumper crown and
  narrow low, removing the vertical tail wall in profile.
- Painted bumper band is about 0.33 m tall with a crown at 0.52 m,
  upper crease at 0.625 m, wrapped corners, and tucked valance.
- Dark diffuser shrinks from 1.28 m wide and 0.32 m tall to a
  1.05 m wide channel 0.155 m tall with fins and side walls.
- Plate centre moves to 0.44 m and reads ARCA-01 upright. Exhaust
  centre moves to 0.21 m with quad tips clear of the valance.
- Kaze GT LOD0 is 237,238 triangles and 2,761,612 bytes, LOD1 is
  75,828 triangles, LOD2 is 24,688. Package, finish textures,
  baked AO, shadow whitelist, and frozen cars stay.

## [0.19.2] - 2026-12-31

Rear bumper fix, desktop alpha. Playtest and rear close capture showed
the 0.19.1 tail was not a normal car bumper: one tall red slab, flat
brick motif lamps, an unclear mirrored plate, exhaust tips lost in a
black panel, and a black plate register with no readable purpose.

- Wrapped rear bumper shell with corner returns, upper crease, lower
  break, corner shut lines, reflectors, painted lower corners, and a
  tapered dark valance. Rear fascia registers now read deck, lamp
  band, painted bumper, plate, valance, and diffuser instead of one
  giant vertical slab.
- Stepped diffuser channel grows from the flat underbody with side
  walls and four proportional fins aligned with the valance lower
  edge. No flat pasted rectangle and no nail thin fins below it.
- Quad tail lamps are domed round lenses with bezels, reflector
  bowls, inner rings, and bulbs on the painted tail. The flat optics
  motif is removed from the tail lens register.
- Plate sits lower in a bright recess with a thin frame and reads
  ARCA-01 upright from behind. The black plate panel is gone.
- Exhaust moves down to 0.24 m with larger rolled heat tint tips,
  physical muffler cans, and feed pipes. Quad tips protrude through
  the valance, symmetric inside the diffuser walls.
- Wing blade is a thicker airfoil on shaped pedestals with foot pads
  and smaller shaped endplates, dark in rear view.
- Kaze GT LOD0 is 237,302 triangles and 2,751,176 bytes, LOD1 is
  75,868 triangles, LOD2 is 24,696. Package stays 4.62 by 1.82 by
  1.36 m, finish textures, baked AO, shadow whitelist, and the three
  frozen cars are unchanged.
- Tests: 109 of 109 pass. Build, typecheck, GLB validator, and dist
  budget audit pass. Dist is 27,657,207 bytes, first load critical
  cold transfer is 6,804,570 bytes, transfer to ready floor is
  9,174,754 bytes. GPU percentage and frame rate still need playtest
  measurement on the target desktop.

## [0.19.1] - 2026-12-31

Hero car proportion fix, desktop alpha. Studio capture of 0.19.0 at
side and front angles showed the dense Kaze still missed the GT coupe
class read: the package was too wide and long, the driver head crossed
the roof line, a black slab band cut the side glass, the fascia read
as two black slabs, and the wing read grey and detached.

- Package corrected to researched class proportions: 4.62 by 1.82 by
  1.36 m, 2.68 m wheelbase, 1.52 m track, 0.66 m tyre diameter, down
  from 4.71 by 1.90 m, 2.78 m wheelbase, and 1.60 m track. Long hood,
  short deck, narrower greenhouse with more tumblehome, smaller C
  pillar sail, and tighter arch fill. Original design, no badge,
  logo, model name, CAD, outline, or copied trade dress.
- Studio defects fixed: driver head top sits at about 1.30 m inside
  the roof line, door cards end at the beltline so no slab crosses
  the side glass, the fascia gains paint frame breaks with twin
  projector lamps in dark housings, a separate slot grille, and a
  narrower lower intake, and the dark wing sits lower on pedestals
  with foot pads meeting the deck. Quad round tail lamps sit on a
  painted panel.
- Simulation and fallback specs follow the new package: wheelbase,
  track, ride height, wheel radius, axle positions, and exhaust
  nodes are registered to the model.
- Kaze GT LOD0 is 232,608 triangles and 2,718,836 bytes, LOD1 is
  72,398 triangles, LOD2 is 24,252. Finish textures, baked vertex
  colour AO, 60 main pass primitives, 22 materials, and the eight
  draw shadow whitelist are unchanged. Sakura RZ, Toro V12, and
  Mistral W16 stay frozen as coming later and their assets are not
  loaded.
- Tests: 109 of 109 pass, including AI full laps, loading gate,
  contact and collision, zero speed steering, licence ledger, hero
  triangle contract, and freeze migration. Dist is 27,578,363 bytes
  and first load critical cold transfer is 6,772,226 bytes, within
  the 14 MB budget. GPU percentage and frame rate still need
  playtest measurement on the target desktop.

## [0.19.0] - 2026-12-30

Hero car release, desktop alpha. One good car beats four thin ones:
the Kaze GT is now the single selectable car, built dense, and
Sakura RZ, Toro V12, and Mistral W16 are frozen in the garage as
coming later. Their specs, records, and models stay in the project,
their assets are not loaded, and a save that selected a frozen or
legacy car migrates to the Kaze with records kept under the old id.

- Kaze GT LOD0 is 236,580 triangles and 2,757,524 bytes, up from
  55,184 triangles and 546,024 bytes. LOD1 is 73,226 triangles,
  LOD2 is 24,096, same silhouette, arch, and grounding contract.
  Dimensions stay at the researched class package: 4.71 by 1.90 by
  1.36 m, 2.78 m wheelbase, 1.60 m track. Original design, no badge,
  logo, model name, CAD, outline, or copied trade dress.
- Dense body loft with sculpted registers, panel shut lines, grille
  mesh, lamp internals with prism and reflector detail, mirrors,
  handles, wipers, antenna, pedestal wing, diffuser, and rolled
  exhaust tips. Wheel, tyre, and brake corners carry tread blocks,
  sidewall rings, forged spokes, vented drilled rotors, and arc
  calipers at about 16,700 triangles per corner.
- Modelled interior and a seated driver whose head turns toward the
  drift exit. The driver hides in cockpit view.
- Embedded original finish textures, 6.96 megapixels at LOD0: paint
  metallic flake, orange peel normal, roughness and grime gradient,
  carbon twill, tyre sidewall and tread, lamp optics, glass frit and
  heater lines, brake wear, interior weave, and plate face. Baked
  vertex colour AO and contact shading ride on every primitive.
- Draw discipline: 60 main pass primitives, 22 materials, and a
  shadow whitelist of eight silhouette draws. Rotor geometry folds
  into the wheel mesh under the contract Rotor marker node.
- Tests: 109 of 109 pass, including AI full laps, loading gate,
  contact and collision, zero speed steering, licence ledger, hero
  triangle contract, and freeze migration. First load critical cold
  transfer is 6,810,917 bytes, within the 14 MB budget. GPU
  percentage and frame rate still need playtest measurement on the
  target desktop; the hero target is a realistic 7.5 to 8.0 class
  slice, not a claim of reference parity.

## [0.18.1] - 2026-12-29

Wheel binding fix release, desktop alpha. The 0.18.0 after capture
showed all four Kaze wheels detached from the body in Low and
Medium, floating beside and ahead of the car with empty arches.

- Root cause: contract GLBs load each multi-primitive Wheel node as
  a Group at the hub, not a Mesh. The rig attached its primitive
  children to a new spin group while that group was still detached
  at the identity origin, baking the hub offset into every child,
  then added the group under steer and applied the hub a second
  time. Wheels rendered at twice their hub offset.
- Fix: the spin group is added under steer and world matrices are
  updated before attaching wheel children, so attach preserves the
  hub pose. Tyres and rotors spin together, calipers follow steer
  and suspension without spinning, on Kaze GT, Sakura RZ, Toro V12,
  and Mistral W16 at every LOD.
- Greenhouse: contract glass is DoubleSide at 0.40 opacity with a
  lighter tint and authored paint is DoubleSide, so the Kaze
  glasshouse reads as a greenhouse in side view instead of a dark
  box over a body slab. Researched proportions are unchanged.
- Tests: 108 of 108 pass. After capture was recaptured at bridge,
  spawn, coffee pass, hairpin, Kaze side, and Kaze rear. GPU
  percentage and frame rate still need playtest measurement.

## [0.18.0] - 2026-12-29

Anomaly purge release, desktop alpha. Playtest screenshots showed cone
and blob trees, a rainbow stain on the asphalt, floating road
markings on grades, a flat triangle mountain, steering that rotated
the car at a standstill, and a Kaze GT silhouette that read as a
sedan. GPU percentage, startup time, and frame rate still need
playtest measurement.

- Vegetation: every tree source is audited. Japan cedar and cypress
  cones and maple and cherry blob lollipops are replaced by branched
  trunks with photographic leaf cluster cards in one natural palette.
  Placement rejects water, steep cliff faces, floating and sunk
  positions, and road margin violations across Japan, legacy,
  authored, branch, and brutal sources. High Japan cedar count falls
  493 to 140 with float and sink audit counts at zero.
- Rainbow stain: the puddle fan wrote RGBA vertex colours into an RGB
  merge buffer, rotating channels per vertex. The merge is now stride
  aware RGBA, so puddles render as feathered sky tinted water.
- Road markings: white and yellow lines, sector bands, checker,
  cracks, patches, curbs, red braking strips, wear decals, and
  puddles sample the single road height per vertex and conform to
  grade and banking instead of floating as flat yaw only quads.
- Mountain: nine flat snow cones become a three band irregular ridge
  ring with strata, gully shading, patchy snow, and aerial haze. The
  world volcano and north ridge gain spur, forest, and strata detail.
- Steering: front slip angle now uses slip velocity across the wheel
  plane. At a standstill the wheels turn and body yaw stays zero.
  Low speed turn radius follows wheelbase geometry, reverse yaw
  reverses correctly, and drift at speed is unchanged.
- Kaze GT: rebuilt from researched public Japanese GT coupe
  proportions, 4.71 m nominal body, 2.78 m wheelbase, 1.60 m track,
  short raked greenhouse, boxy haunches, quad round tail lamps,
  pedestal wing, and original details with no badges or copied
  design. LOD0 is 55,184 triangles and 546,024 bytes, down from
  207,876 triangles and 2,302,992 bytes. Dead external Kaze textures
  are deleted. Dist is 24,063,514 bytes and first load critical cold
  transfer is 4,599,129 bytes.
- Tests: 108 of 108 pass, including standstill steering, speed radius,
  reverse yaw, RGBA merge, and road decal slope conformity.

## [0.17.0] - 2026-12-29

Audit followup release, desktop alpha. The previous master overhaul
was partial against the audit files, so this pass follows them item
by item before asking for another playtest verdict. GPU percentage,
startup time, draw calls, submit time, and frame rate on the target
desktop still need playtest measurement with the performance overlay.

- First load and asset consolidation: every shipped asset now lives
  under `assets/jp-v1/`. Suppressed authored building, palm, and
  coffee GLBs, the facade texture pack, shared building and palm
  textures, and the duplicate contract Kaze GLB set are deleted after
  a per file reference scan. Dist is 27,993,645 bytes, first load
  critical cold transfer is 6,431,712 bytes, transfer to ready floor
  is 8,801,896 bytes, and texture residency ceiling is 138,096,785
  bytes by `tools/audit_dist.py --budget`.
- KTX2: asphalt, bark, shoulder, grass dirt, leaf cluster atlas,
  vegetation clusters and impostors, road decal and marking, sign
  atlas, ground layers, and suede cabin maps ship as KTX2 ETC1S where
  measured smaller than WebP. Normal maps stay WebP, and maps where
  KTX2 measured larger stay WebP with the measurement recorded.
- World identity: harbor and lighthouse phases, procedural palm and
  coffee planting, and authored building, palm, and coffee placement
  are removed from the main sectors. The valley reads through the
  convenience store, houses, rice paddies, cedar and cypress, curve
  mirrors, guardrail reflectors, retaining walls, torii, snow peak,
  dual scale asphalt, painted markings, triplanar ground splat, and
  FogExp2 time presets.
- Cars: Sakura RZ, Toro V12, and Mistral W16 are sculpted authored
  GLBs at 51,244, 51,084, and 53,372 LOD0 triangles, about 0.51 to
  0.53 MB each, with clearcoat paint, glass, carbon aero, rims,
  drilled rotors, calipers, lamps, interiors, and exhaust tips. The
  Kaze GT hero LOD0 is 2,302,992 bytes at 207,876 triangles after
  quantization and meshopt, still above the 1.2 MB audit target;
  reaching it needs mesh simplification, not compression alone.
- VFX and audio: tire smoke is one instanced flipbook pool, skid
  ribbons sample height at every corner with heat color and width,
  exhaust flames are crossed planes with one pooled light, and horn,
  free rev, engine layers, flutter, blow off, nitro, and slapback
  gates are covered by tests. Legacy smoke and skid emitters are
  retired so there is one smoke authority.
- Collision and grounding: placement margin helpers, terrain trench
  ceiling, corner collision deflection, spatial hash bounds, skid
  grounding error under 5 mm, and full lap ground plane residual
  inside suspension travel are covered by tests. AI drives a full
  clean lap in every car.
- Known limits: headless sector proxy draw calls still miss the 140
  target in most sectors, cedar pass proxy triangles remain above
  650k, and startup, submit, GPU percentage, and frame rate are not
  claimed until measured on the target desktop.

## [0.16.1] - 2026-12-29

- Retired the legacy drift and brake smoke emitters so flipbook smoke
  is the single smoke authority. This was a second push inside the
  same hour as 0.16.0 and should have been folded into that batch.

## [0.16.0] - 2026-12-29

Master overhaul release, desktop alpha. Not a clean alpha claim: GPU
percentage, startup time, and frame rate on the target desktop still
need playtest measurement with the performance overlay.

- Zero sinking pass: `src/sim/surfaceHeight.ts` is the single road
  height formula (crown, ruts, shoulder) for physics, road ribbon,
  relief, skid marks, and contact shadow. Terrain is clamped below
  the road inside the corridor plus margin. Spatial hash collision
  registers guardrail capsules and Japan world prop colliders with
  zero penetration resolve, restitution, and tangential scrub.
- Performance pass: grade shader is one texture fetch with no
  chromatic aberration, sharpen taps, or animated grain. Bloom is
  half resolution and selective. Frame cap defaults to 60 FPS, DPR is
  clamped per quality, shadow map refreshes on alternate frames while
  driving, reflection probe skips under smoke and speed, gate terrain
  and roadside scatter cull per sector and spatial bin, and the sky
  HDRI drops from 6.4 MB to a 1.65 MB 1K downscale.
- VFX pass: legacy exhaust flame cones retired. Crossed additive
  flame planes per tip with one pooled point light, nitro shock
  diamond jet, FOV kick, and speed lines. Tire smoke and skid marks
  read the single road height.
- Audio pass: dual tone horn on H, free rev on G with limiter
  stutter, three layer engine voices per car, turbo flutter and blow
  off, nitro sound, and backfire slapback. Volume sliders unchanged.
- World pass: the circuit is now Hakone Valley, a modern rural Japan
  touge with village convenience store, vending machines, rice
  paddies, cedar and cypress forest, curve mirrors, guardrail
  reflectors, chevrons, torii, stone lanterns, utility poles, red
  braking strips, and a snow peak. FogExp2 with morning, golden hour,
  and dusk presets in pause settings. Mountain pass cliff and ravine
  stay.
- Cars pass: four authored multi LOD GLB cars with a shared node
  contract. Toro V12 replaces Vulcano V10 and Mistral W16 replaces
  Alpen RS, with garage, color, ghost, and record save migration.
  GLB auto grounding snaps tyre contact to the road plane.

All notable changes to Arca Sport are documented here.

## [0.15.0] - 2026-12-29

Playtest pass on judder, edge sink, puddles, volume settings, GPU
load, brake heat, exhaust explosion sound, and the Kaze GT design.

### Fixed

- Track height and banking now interpolate between spline samples.
  Returning the nearest sample height made the road a staircase on
  grades, with contact patches jumping about 0.25 m every 1.34 m,
  which read as tyres sinking and freeing in a repeat judder. The
  driven road relief profile is also halved so the visual crown and
  ruts agree with the physics height at the contact patch.
- Edge sink: corridor margin grows, the terrain cap slope starts
  past the guardrail line, and apron banks cap lower, so grass
  slopes no longer lean into the corridor and swallow the nose.
- Puddles are rebuilt small and elongated along the ruts with a
  dished centre, sky tint, and a dark wet halo feathering into the
  asphalt, replacing pale half round fans that read as floating.
- The frame cap default actually applies now. Parsing a missing
  stored value produced 0, the uncapped value, so fresh players ran
  at full display refresh. The default is 60 FPS, raisable in pause
  settings. High also drops the wasted default framebuffer MSAA,
  tightens shadow and draw distance, and trims vegetation, grass,
  and particle density.

### Added

- Volume settings for master, engine, exhaust, tire, and ambience,
  with sliders in the menu and pause sheets, persisted locally.
  Exhaust afterfire runs on its own bus.
- Brake heat per wheel from braking energy. Discs glow dull red to
  orange, hot brakes smoke through the wheel arch and hiss, and
  everything cools with airflow and time.
- Exhaust explosions are louder: crack transient, chest thump, sub
  drop, and echo tail on big bangs, held by the master limiter and
  owned by the exhaust volume slider.

### Changed

- Kaze GT redesign in original Japanese GT coupe language: blunt
  nose with a higher hood line, narrower and shorter greenhouse
  with a painted roof and thick C pillar sail, longer deck, four
  separate round tail lamp pods with no linking blade, integrated
  ducktail with no pedestal wing, deeper door to haunch
  differential, and calmer paint reflection. No badges or copied
  body design. The authored car also shifts back 0.12 m so its
  visual axles match the simulation axles.

## [0.14.0] - 2026-12-29

Contact and GPU budget pass after playtest found the car sinking into
the cliff, staying level on descents, and saturating a desktop GPU
while drifting.

### Fixed

- The car body rides a road plane fitted to the four tyre contact
  patches sampled on the spline. Grade pitches the body nose up on
  climbs and nose down on descents, banking rolls it with the road,
  and suspension travel is the residual above that plane. The contact
  shadow lies in the road plane. Ghost cars sample the same plane.
- Corridor collision holds the oriented body rectangle against the
  cliff and ravine edges instead of clamping only the car center, so
  a sideways body can no longer reach metres past the corridor into
  the berm. Contact separation and scrub are softened so the wall
  deflects a drift instead of stopping it dead.
- Body pitch, roll, heave, steering wheel, and chase camera settle
  through lightly underdamped springs, so load changes have weight
  and follow-through while contact patches stay on the road plane.

### Performance

- High quality no longer pays for a dynamic reflection cube probe,
  bloom, or stacked SMAA over MSAA. Ultra keeps all three with a
  smaller probe, slower cadence, and frame time guards.
- Shadow maps, shadow distance, caster radii, draw distance,
  vegetation, grass, particle, and spray budgets are cut per tier,
  and authored and building LOD switch closer. Render width targets
  are unchanged, so the image does not drop to a low resolution read.
- Drift smoke spawns fewer, smaller billows with higher alpha, so
  the cloud still reads thick with less transparent overdraw.
- A frame cap setting defaults to 90 FPS on desktop, with 60, 120,
  and uncapped options. Pacing never slows simulation time.
- The governor steps resolution down sooner under sustained load and
  recovers only after a stable fast window.
- The performance overlay adds frame cap, active smoke, spray count,
  road pitch, and lateral offset.

## [0.13.1] - 2026-12-28

Loading gate fix. No new features, assets, or layout changes.

### Fixed

- The loading screen could sit at a full bar with a static Circuit
  ready label and no way into the game, then offer Retry loading in a
  loop. The bar and label were computed from textures and authored
  placement, but the ready transition also waited on wave 4 variant
  refinement and on an authored model dataset that only the Kaze GT
  publishes. Wave 4 merges can run for minutes after the network goes
  idle, and selecting any other car, or a failed Kaze model load,
  never published the dataset at all.
- Ready now means textures done, authored placement final after
  wave 3, and the selected hero car present. Wave 4 refinement keeps
  streaming behind the driving scheduler budget. Hero readiness
  publishes for every car, including the procedural fallback when an
  authored load fails.
- The bar reaches 100 percent and the label says Circuit ready only
  in the ready state, with the Ready button shown, enabled, and
  focused. Before that the bar caps at 99 percent with a stage label.
- Retry loading appears only after 45 seconds with zero progress,
  withdraws when progress resumes or ready lands, and can no longer
  overwrite the ready state.
- Loading state machine tests cover Drive, progress, ready, click,
  driving, the static ready regression, stalled retry, and retry
  recovery.
- The scene no longer renders behind the Drive loading card, so full
  scene frames cannot starve texture upload and authored placement
  on the main thread. Audio startup no longer gates entering the
  game, so a suspended audio context cannot leave the ready click
  dead.

## [0.13.0] - 2026-12-28

Mountain pass sector batch: steep climb, high rock cliff on one side,
ravine on the other, steep descent.

### Changed

- Karang Selatan elevation profile rebuilt around a mountain pass.
  The pass sector runs about 1.30 km from switchbacks through coffee,
  lighthouse hairpin, crest, and coast descent. Road elevation rises
  from about 2 m at the harbor to 118 m at the crest, with smoothed
  grade about 18.7 percent on the climb and 22.8 percent on the
  descent. Slope force, braking zones, ghost, minimap, practice
  sectors, recover, and wrong way all follow the same spline.
- Terrain cross section is now one sided mountain road. One shoulder
  sits under a high fractured rock wall with strata, ledges, drip
  stains, lichen, talus, rockfall, and selective retaining. The other
  shoulder drops into a deep ravine with gullies, scree, valley
  forest, and a river line far below. Cliff and ravine swap sides
  across the crest saddle. Coffee farmhouses sit on ledge shelves
  above the drop and the lighthouse keeps its spur pad.
- Guardrail follows the ravine lip continuously through the pass and
  only joins the cliff side at the hairpin and sharp corners. The
  pass corridor narrows from 8.8 m to 7.65 m, 7.35 m at the hairpin,
  while corridor collision still scrapes and deflects instead of
  dropping the car into the ravine.
- AI braking accounts for slope gravity, so descent braking points
  move earlier and climb braking eases. AI full laps still finish in
  every car.
- Practice sectors renamed S2 Mountain Pass and S3 Crest Descent.
  Staging views added for pass climb, hairpin, crest, descent, and
  cockpit.
- No new assets, textures, models, or audio. Merged gate terrain and
  the existing seamless nature pack carry the cliff and ravine, so
  startup shell, Drive ready gate, and texture residency do not
  regress.

### Known limits

- Desktop alpha, not a clean alpha. Mountain pass read, cliff and
  ravine depth, descent braking feel, frame rate, and audio balance
  still need desktop playtesting. Software rendering captures are
  staging evidence only.

## [0.12.0] - 2026-12-28

Light menu and honest loading batch from playtest feedback that Chrome
lagged on first open.

### Changed

- First open loads only a light menu shell, about 12 KB of JavaScript
  plus CSS and a scene capture background image. No 3D world, authored
  models, texture packs, or audio graph load before Drive.
- Pressing Drive lazy loads the game chunk and shows a real loading
  bar over the same image. The bar stays until circuit textures,
  authored placement, and the hero car are truly ready. No grace lift
  and no fake 100 percent. A stalled load surfaces retry instead.
- When ready, one click starts driving, which is also the user
  gesture pointer lock needs for mouse look.

## [0.11.0] - 2026-12-28

Modified exhaust, drift smoke, and tire mark batch for all four cars.

### Changed

- Exhaust energy model in the simulation: unburnt fuel and exhaust
  heat build under load at revs, faster on boost, and are spent by
  discrete bang events on lift off, downshift, loaded upshift cut,
  limiter, launch wheelspin, and overrun crackle, each with its own
  cooldown. No constant flame, and idle stays quiet. Per car tune:
  Vulcano V10 hardest and longest, Sakura RZ densest crackle, Kaze GT
  turbo pops, Alpen RS sharp and short.
- Flames render as three nested tongues per exhaust tip, near white
  core, amber inner, orange outer, blue on nitro, with sparks, flame
  lick particles, a dark puff, and one bounded local light flash per
  car. Length and opacity follow the sim flame pulse and car tune.
- Afterfire audio fires on the sim bang pulse rising edge, so crack,
  thump, and echo tail land with the visible flame. Thump pitch
  follows cylinder count and crack strength follows the car tune.
- Asphalt drift smoke is a thick two layer cloud: dense core at the
  contact patch plus a larger rising billow, emitted from both rear
  tires with fronts joining at deep slip. Rate follows slip angle,
  feedback skid, wheelspin, handbrake lock, speed, and per car smoke
  scale, up to about 400 core and 300 billow particles per second at
  full drift on High. Irregular seeded billow shading replaces the
  perfect radial disc. Dirt, gravel, and grass keep dust, mud, and
  debris instead of white smoke.
- Tire marks are darker feathered rubber deposits with a hot centre
  sheen, asphalt lifetime up from 30 to 48 seconds, and launch
  wheelspin, handbrake lock, and hard braking now lay marks at low
  speed. Brief intensity dips no longer stamp gaps mid drift. Mark
  segment budgets rise per quality tier.

### Known limits

- Desktop alpha, not a clean alpha. Exhaust, smoke, and mark feel,
  frame rate, and audio balance still need desktop playtesting.
  Software rendering captures are staging evidence only.

## [0.10.0] - 2026-12-28

Natural elements audit and fix batch, from desktop playtest feedback
that cliffs, soil, and other surfaces read like blocky game textures,
especially grass and trees.

### Changed

- One seamless photographic nature pack now carries grass, forest
  floor, dirt, scree, cliff, concrete, asphalt, shoulder, grass dirt,
  rock, bark, and shore sand. Tile seams, codec block grain on smooth
  soil, orange cliff, and neon grass registers are graded out at the
  file level, with aggregate micro grain and a saturation ceiling in
  the ground shader. Superseded texture generations are deleted.
- Terrain, shoulder apron, and retaining walls carry road distance,
  moisture, baked shade, and layer bias into the ground blend, so
  shoulder, drainage, talus, and moisture registers reach the largest
  surfaces instead of only the authored corridor. Retaining walls gain
  a talus toe, battered face, broken top edge, and cap. The road ribbon
  samples physical metre tiles instead of a mirrored strip photograph.
- Grass blades are bent ribbons with dirt roots, olive mids, and straw
  tips, planted denser at the verge with far bunch clumps instead of
  alpha cross cards. Shrubs and coffee sample photographic leaf
  clusters instead of painted ellipse leaves. Branch crowns use smaller
  tapered cards, fitted impostor silhouettes with sky holes, correct
  card tip wind, and nearest chunk level of detail so roadside trees
  never render as far blobs. Medium vegetation density now scales
  below High instead of above it.
- Foliage cutouts are alpha bled and desaturated, green emissive is
  removed, and pine, palm, and shrub alpha join the critical load set.
  The branch and ground grass layers share one leaf atlas upload.
- Dist falls from about 93.3 MB to 86.1 MB and texture residency
  ceiling from about 0.80 GB to 0.62 GB. First load critical estimate
  falls slightly despite the larger critical foliage set.

### Known limits

- Natural element feel, frame rate, startup, drift, cockpit, and audio
  still need desktop playtest on real hardware. Texture proof sheets
  and harness metrics are not a claim of matching any reference game.
  Grass coverage is still corridor based rather than a full planting
  mask field, and far crowns still read as layered cards up close.

## [0.9.0] - 2026-12-28

Scenery audit and fix batch, from desktop playtest feedback that the
scenery still read stiff and not alive.

### Changed

- Backdrop composition: volcano, ridges, and islands were at 65 to 100
  percent gameplay fog on High, so their silhouettes matched the sky haze
  and vanished from garage, harbor, and coast frames. They now carry
  baked aerial perspective tiers with authored vertex color bands at full
  strength. Islands are taller and closer, fog range extends, and sea fog
  runs longer than land fog.
- Sky and light: the photographic sky enters the low frame band, its low
  sun disc is soft clamped so the authored glow at the true sun elevation
  carries the read, procedural cloud drift follows the wind field, and the
  sun models harder against lower hemisphere, fill, and environment lift.
- Water: reflection is a zenith to horizon gradient instead of one flat
  sky color, ripple detail fades with distance, the sun glitter lane is
  tighter, foam laps on the shelf ring, and cloud shadow crosses sea,
  road, and terrain in the same weather.
- Vegetation and terrain: patchwork cells, branch leaf hash squares, and
  far impostor brightness mismatch are replaced with continuous crown
  noise and matched LOD value. Terrace stripes, slope patch contrast,
  neon grass, and orange cliff registers are decorrelated, desaturated,
  and broken at chase distance.
- Buildings and harbor: a double darkening bug on painted trim is fixed,
  glass holds a sky value at distance, facades and roofs lift by material
  class with per house variation, contact grounding strengthens, village
  and warehouse rows gain placement and skyline variation, and the ship,
  cranes, containers, and quay lamps compose earlier in frame.
- Wind life: gust fronts and cloud shadow read stronger, leaves seed in
  frame and ahead of travel, birds fly in real V formations lower and
  closer, and motes read as pollen and salt spray near the camera.

### Known limits

- Scenery feel, frame rate, startup, drift, cockpit, and audio still need
  desktop playtest on real hardware. Staging metrics and parameter audits
  are not a claim of matching any reference game. Props clusters still
  ship as a single level of detail inside building cells.

## [0.8.0] - 2026-12-27

Residual feel fixes after the 0.7.0 drift smoothness rework.

### Changed

- Drift catch settles in one motion: yaw damping and catch assistance
  are gated to the unwind, guardrail contact scrapes and deflects
  instead of sticking, and the shipped keyboard ramp is modelled in
  the drift metrics so tap jerk is measured as played. Held slip rises
  on the AWD and mid engine cars without spins in scripted traces.
- The cockpit eye sits at the authored seat, the roof spare zone keeps
  only the mirror and A pillar trim, and cockpit field of view growth
  is calmer. The Kaze GT rear gains haunch and bumper shelf volume, a
  continuous tail reflector band, and a grille with fewer, deeper fins
  so it reads less like a cage in the garage.
- Building color and ORM textures ship as KTX2 ETC1S with a lazily
  loaded transcoder, texture streaming gates the loading card on a
  small critical set and defers the rest behind a usable garage, and
  duplicate texture sources share one GPU upload. Texture residency
  ceiling falls by about 38 percent; the download grows slightly.
- Audio staging is rebalanced: simulated engine load is no longer
  shaped twice, shift dip is shallower, tire scrub and squeal sit
  under the engine in drift and on gravel, and the mix keeps about
  4 dB of true peak headroom with no clipping in the preview render.

### Known limits

- Drift feel, cockpit framing, startup, audio balance, and frame rate
  still need desktop playtest on real hardware. Headless metrics and
  staging captures are not a claim of matching any reference game.

## [0.7.0] - 2026-12-27

Drift smoothness audit and rework, from desktop playtest feedback that
the reference drift feels far smoother.

### Changed

- The skid state now saturates through a smoothstep band of rear slip
  and releases slowly, so a held drift stays loose through reversals
  instead of the rear axle regaining grip and collapsing the slide.
  Traction, stiffness, and drive split blend through the same state,
  and the rear axle loosens by each car drift character while sliding.
- Throttle in a skid trims rear lateral force, so the pedal adjusts
  drift angle. The handbrake leaves a consistent share of rear bite.
- The steering rack arrives slower with faster return, reversal, and
  countersteer profiles, centre demand is calmer at speed, and
  keyboard countersteer demand arrives faster so catches are not late.
- The chase camera follows drift exit on a critically damped spring
  with a follow factor that grows with slip depth, and speed shrink
  from distance, field of view, and lookahead is halved.
- Tire marks, smoke, spray, and squeal run on a faster feedback skid
  that stops when the car straightens, while physics grip returns
  gently. Startup streaming work runs under a smaller frame budget
  while driving.

### Known limits

- Drift feel, frame rate, and startup still need desktop playtest on
  real hardware. Headless drift metrics improved, but that is not a
  claim of matching any reference game.

## [0.6.0] - 2026-12-27

Mouse look, smooth startup, smoother steering, mud and drift marks,
and a living wind field, from desktop playtest feedback on 0.5.0.

### Added

- Pointer lock mouse look while driving: the cursor hides, the mouse
  orbits the chase camera through a full circle to check the road
  ahead, the flank, and the rear, with pitch limits, sensitivity and
  invert Y settings, R to recenter, idle auto recenter at speed, drag
  fallback when pointer lock is unavailable, gamepad right stick look,
  and touch drag look. Esc pauses with the cursor back. Recover moves
  to Backspace.
- Persistent tire marks: drift and skid ribbons follow each wheel with
  width and opacity from slip, load, speed, and surface, fading over
  tens of seconds instead of vanishing.
- Mud and dirt spray from the wheels on loose surfaces, roostertails
  in dirt drifts, launch spray under wheelspin, and body splatter that
  builds up off road and sheds slowly on asphalt. Surface sound now
  follows the same surface grammar.
- One wind field drives grass, canopy, branch leaves, trunk bend,
  falling leaves, birds, dust motes, sea ripple, cloud shadow, and
  cloud drift, so gusts cross the scenery in one direction.

### Changed

- Startup streams instead of loading everything up front: heavy
  dressing phases run after the garage is usable, authored merges and
  texture uploads run under a frame budget, meshopt decoding uses
  workers, and shaders precompile in stages.
- Steering is smoother: demand shaping calms the centre at speed, the
  rack arrives without overshoot, countersteer lock fades in with slip
  instead of snapping on, and yaw damping eases through a held slide.

### Known limits

- Stylized rather than photoreal, only the Kaze GT has the authored
  hero model, the download is about 91 MB, texture residency is still
  high without GPU compressed textures, and desktop frame rate,
  startup feel, and handling are still being playtested on real
  hardware.

## [0.5.0] - 2026-12-26

Feel rebuild. The chase camera, steering, pedals, engine sound, paint,
and frame cost were reworked around what driving feels like, on top of
the 0.4.0 authored presentation. Desktop browsers remain the target.

### Changed

- Anchored chase camera: distance and field of view grow only slightly
  with speed and the rig no longer lags behind the car under throttle,
  so the car stays large at top speed and in drift.
- Steering rack turns in faster with a calmer high speed lock, and
  pedal, brake, handbrake, boost, and shift cuts now ramp inside the
  simulation. Braking distances shorten, shift cuts dip instead of
  dropping drive, and lift off rotates the car gently.
- Kaze GT nose and rear rebuilt in Blender: fuller nose volume, grille
  cavity with slats and frame, projector headlights with a daytime
  running light blade, wider tail light blade, ducktail, diffuser, and
  a deeper Crimson Gale paint that stays red in sun and shade.
- Synthesized engine rebuilt with harmonic load layers, firing pulse,
  overrun burble, afterfire, turbo spool and flutter, shift cut and
  linkage sounds, separate tire squeal and scrub, wind, and road rumble,
  balanced through a glue compressor and limiter.
- Deeper sky and fog color, contact shadows sit tighter, High uses
  2x MSAA with SMAA, shadow proxies are decimated to shadow texel scale,
  and the quality governor reacts sooner. Coffee sector triangles drop
  below 2.9 million at High.

### Known limits

- Stylized rather than photoreal, only the Kaze GT has the authored
  hero model, the download is about 91 MB, and desktop frame rate and
  handling feel are still being playtested on real hardware.

## [0.4.0] - 2026-12-26

Desktop alpha. The presentation budget moves from the 0.3.0 fidelity
slice to authored models and photographic ground across the harbor,
coffee highland, spawn, and lighthouse hairpin sectors. Desktop browsers
are the target; Medium and Low remain for weaker hardware and touch.

### Added

- Authored Kaze GT model built for this project in Blender, shipped as
  three GLB levels of detail with named steering, spin, camber, caliper,
  and steering wheel nodes. Door valley and haunch curvature, layered
  front intake, dark grille, projector headlights, quad ring taillights,
  diffuser, quad exhausts, wing, detailed wheels and brakes, and a
  rebuilt cockpit with dash, cluster, screen, door cards, and mirrors.
- Authored vegetation kit: broadleaf, pine, and palm species with a second
  variant each, shrub and fern, grass clumps, and groundcover, all with
  levels of detail and matched impostors. Twig spray leaf and needle
  textures carry real sky holes.
- Authored building kit: harbor warehouse, village house, coffee
  farmhouse, keeper cottage, and props cluster with foundations, recessed
  windows, porches, roof detail, signs, and weathering textures.
- Six layer photographic ground blend (grass, forest floor, dirt, scree,
  cliff, concrete) with detail normals, blended by slope, moisture,
  curvature, and road distance, plus photographic CC0 road, rock, bark,
  carbon, and leather texture sets and a CC0 sky HDRI aligned to the sun.
- Coffee corridor regrade: asymmetric terraces, canopy slope, and a
  farmhouse clearing replace the old canyon cut. Forest carpet backdrops,
  harbor street fabric with poles, wires, containers, cranes, and a ship
  on the horizon.
- Desktop quality tiers Ultra, High, Medium, and Low with tiered post
  processing (bloom, grade, SMAA or MSAA), a staggered reflection probe,
  pause settings for post, reflections, and grass density, a loading card
  with texture and placement progress, and a tachometer HUD.
- Progressive authored placement in waves with per material cell merging,
  distance levels of detail, and shadow caster limits. Garage staging on
  High measures about 425 draw calls and 1.9 million triangles in software
  rendering.

### Changed

- Old procedural dressing is suppressed in the authored sectors so two
  asset generations no longer stack in the same frame.
- The 0.3.0 slice texture pack is retired except the sign atlas. The
  desktop photographic pack overrides every other slice role at runtime,
  so the retired files only inflated the download.
- Garage panel is narrower and no longer clips its controls. Loading
  overlay blocks input until the circuit is ready and paints before the
  world build starts.
- Kaze GT wheels now render on every authored level of detail. The loader
  previously orphaned the wheel spin subtree because empty GLB nodes load
  as plain objects rather than groups, leaving calipers floating in empty
  arches.

### Notes

- Desktop alpha, not a clean alpha and not photoreal. Visuals are coherent
  stylized with photographic ground grain. The authored sectors and Kaze
  GT lead; other sectors and the other three cars are simpler.
- The full download is about 86 MB with progressive streaming.
  Startup world construction can pause briefly on slower machines.
  Desktop GPU frame rate, thermals, handling feel, and audio fatigue still
  need playtesting. Staging numbers are budget evidence, not frame rate
  claims.
- No online leaderboard, traffic, damage model, or tuning parts yet.

## [0.3.0] - 2026-12-25

Fidelity slice alpha candidate. This release deliberately spends the asset
budget on one hero car and one 600 meter sector instead of spreading a thin
upgrade over the whole game.

### Added

- Kaze GT hero rebuild: sculpted fender flare and haunch, layered front
  intake and splitter, projector headlight housings, dark rear fascia with
  quad ring taillights, diffuser fins, larger quad exhausts, swan neck wing
  with endplates, detailed wheels and brakes, calmer cockpit, clearcoat
  paint, carbon, glass, rubber, and lamp materials. Inventory is 106,770
  triangles and 39 draws on High, 45,945 on Medium, 23,992 on Low, and
  21,902 as a ghost.
- Lighthouse hairpin fidelity slice from track fraction 0.4805 to 0.7295,
  centered at 0.605, exactly 600 meters of the 2,409 meter circuit. The
  sector gains authored asphalt, gravel, cliff, ground, bark, foliage,
  facade, roof, tire wall, carbon, lamp, and sign textures; near vertical
  cliff cut faces with ledges and talus; alpha card broadleaf, pine, palm,
  shrub, fern, and grass; drainage, curbs, tire marks, puddles, canopy
  shade, guardrail and reflector detail, chevrons, kilometer boards,
  lighthouse path, keeper cottage, layby, crates, and barrels.
- Original offline texture pipeline in `tools/generate_slice_textures.py`.
  Twenty one WebP files total 8,555,642 bytes and 29.884 megapixels before
  mipmaps, with a manifest and a per file licence ledger. Runtime canvas
  fallbacks remain if a file cannot load.
- Garage defaults to the Kaze GT in Crimson Gale with a larger rear three
  quarter frame and a slimmer panel. Chase camera sits closer, cockpit
  steering wheel size and color are corrected, and drift smoke is smaller
  and less opaque.

### Changed

- Vegetation no longer uses plain blob canopies or plain Christmas tree
  pines. Alpha cards, branched trunks, wind sway, planting masks, contact
  shade, and far impostors carry the slice and lift the rest of the circuit.
- Sky, fog, hemisphere fill, cliff, road, guardrail, and foliage colors were
  retuned after five screenshot rounds. A daytime lighthouse beam cone that
  read as a translucent diagonal beam was removed from the daylight frame.
- Staging inventory at the hairpin apex is 235 draws and about 701k
  triangles on High, and 174 draws and about 336k triangles on Low, in
  software rendering. Production dist is about 9.5 MB.
- Tests grow from 27 to 30 with slice range, texture manifest and licence
  ledger, and Kaze GT inventory budget checks. AI full laps and drift catch
  remain covered for every car.

### Notes

- Alpha candidate, not a clean alpha and not photoreal. The Kaze GT and
  lighthouse hairpin sector are the fidelity slice; the other three cars and
  sectors outside the hairpin remain older and simpler. Exit and garage
  environment frames are weaker than approach and apex.
- Poco X6 Pro High 60 FPS, p95 frame time, governor recovery, thermals,
  Infinix Low, touch feel, handling feel, audio fatigue, and Windows feel
  still need device playtesting. Staging numbers are budget evidence, not
  device FPS claims.

## [0.2.0] - 2026-12-25

Alpha candidate. The 0.1.0 prototype car and circuit presentation are
replaced wholesale.

### Added

- Four original hero cars with distinct geometry, paint, sound, and
  handling: Kaze GT rear biased AWD twin turbo GT coupe, Alpen RS German
  RWD performance coupe, Sakura RZ Japanese FR turbo drift coupe, and
  Vulcano V10 Italian mid engine V10 wedge. Seven paint colors each, no
  real world badges.
- Garage showroom over the live circuit: orbit camera, car cards, paint
  swatches, stat bars, mode and practice sector selection, local records.
- Modes: Time Attack, Drift Score, Free Run, and Practice sector starts,
  with a results screen, per car local records, best lap ghost, and run
  length encoded input recording stored with the best lap.
- Five cameras: chase, far chase, hood, cockpit with working steering
  wheel, and bumper.
- Per engine synth audio: cylinder count firing rate, turbo whistle and
  blow off, V10 scream, exhaust pops, shift cut, tire scrub, surface
  rumble, wind, collision, and coastal ambience.
- Rebuilt Karang Selatan: 13 column road ribbon with crown, ruts, worn
  markings, and baked shading; graded terrain with basalt retaining walls
  and cliffs; tied arch estuary bridge; detailed harbor with crane,
  containers, and boats; village and coffee highland houses; lighthouse
  with rotating beams; branched broadleaf, layered pine, and palm
  vegetation with grass tufts, regional instancing, and far canopy LOD;
  guardrails, tire stacks, chevrons, and a readable original sign atlas;
  animated sea, sky gradient with sun and clouds, and environment
  reflections for paint.
- Clean HUD with no boxed panels: lap and delta, drift combo, minimap,
  speed, gear, rpm, and boost bars. Translucent touch controls.
- Documentation: technique notes and an asset and licence ledger.

### Changed

- Physics is now per car: mass, inertia, axle split, torque curve,
  gearing, brakes, aero, grip balance, steering, drive split, and boost
  differ across the roster. Countersteer bonus lock now triggers on the
  correct slip sign, gear selection has hysteresis, and track queries per
  step dropped from seven to two.
- Quality profiles now also scale grass, draw distance, reflection detail,
  and post together with render width, shadow, vegetation, particles, and
  anisotropy. The governor steps 1920 to 1600 to 1440 on High.
- Test suite grows to 27 tests, including AI full lap benchmarks for all
  four cars, drift catch per car, braking and top speed ordering, and
  input recording round trip.

### Notes

- Alpha candidate, not a clean alpha. Visuals are stylized, there is no
  online leaderboard, traffic, damage, or tuning parts, and Poco X6 Pro
  High 60 FPS, Infinix Low, thermals, touch feel, and Windows feel still
  need device playtesting.

## [0.1.0] - 2026-12-25

### Added

- First playable prototype of Karang Selatan, an original 2.4 km coastal
  volcanic circuit with harbor, estuary bridge, basalt switchbacks, coffee
  and pine highland, lighthouse hairpin, and rocky coast.
- Original Arunika S2 rear biased AWD sport coupe built from procedural
  geometry, with steering and spinning wheels, suspension travel, body roll
  and pitch, brake lights, tire smoke, dust, and skid marks.
- Pure TypeScript driving simulation at 120 Hz with render interpolation:
  bicycle model, axle slip, tanh tire curve, friction circle, speed
  sensitive steering lock, countersteer bonus, handbrake drift, surface
  grip and drag, slope, corridor collision, recover, and reverse.
- Time Attack with three sectors, best lap storage, Drift Score with combo
  linking, wrong way detection, and a local best lap ghost.
- Keyboard, gamepad, and landscape touch controls.
- Synthesized engine, wind, tire scrub, loose surface, and UI audio with no
  audio files.
- Low, Medium, and High quality profiles with render width targets,
  adaptive governor, regional instancing, shadow budget, and a performance
  overlay showing frame percentiles, draw calls, triangles, and render size.
- GitHub Pages deployment through GitHub Actions.

### Notes

- Prototype status: one car, one circuit, no online leaderboard, no traffic,
  no damage model, and no tuning garage.
- Performance target is Poco X6 Pro High at 60 FPS and Infinix Low stable
  above 30 FPS. Device results still decide whether that target is met.
