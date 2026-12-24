# Changelog

All notable changes to Arca Sport are documented here.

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
