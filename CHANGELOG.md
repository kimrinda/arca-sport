# Changelog

All notable changes to Arca Sport are documented here.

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
