# Changelog

All notable changes to Arca Sport are documented here.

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
