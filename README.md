# Arca Sport

Original browser drift time attack with four hero cars on a coastal
volcanic circuit, built with TypeScript and Three.js.

**Play:** https://kimrinda.github.io/arca-sport/

Pick a car in the garage, then attack **Karang Selatan**, a 2.4 km closed
circuit that starts at a small harbor, crosses a tied arch estuary bridge,
climbs basalt switchbacks through coffee and pine highland, rounds a
lighthouse hairpin, and drops back to the rocky coast.

![Arca Sport garage with a hero car at the Karang Selatan start line](docs/images/garage.jpg)

Staging capture with software rendering at Low quality. Device performance
is measured separately with the in game performance overlay.

## The cars

All four cars are original designs with no real world badges. Each one has
its own geometry, paint colors, engine sound, gearing, and handling tune.

| Car | Class | Engine | Drive | Power | Character |
| --- | --- | --- | --- | --- | --- |
| Kaze GT | Japanese AWD twin turbo GT coupe | 3.8L twin turbo V6 | Rear biased AWD | 565 hp | Heavy, planted, high grip, hard to unsettle |
| Alpen RS | German RWD performance coupe | 3.0L twin turbo inline six | Rear wheel drive | 510 hp | Balanced and sharp, controlled slides |
| Sakura RZ | Japanese FR turbo drift coupe | 3.0L turbo inline six | Front engine RWD | 400 hp | Long hood, loose tail, built to live sideways |
| Vulcano V10 | Italian mid engine V10 wedge | 5.2L naturally aspirated V10 | Mid engine RWD | 640 hp | Fastest here, strongest brakes, least forgiving |

## Modes

- **Time Attack:** three sectors, lap delta against your best pace, best
  lap and ghost stored per car on this device.
- **Drift Score:** points for slip angle, speed, fresh road distance, and
  linked direction changes that raise the combo multiplier. Barrier
  contact breaks the combo.
- **Free Run:** no results screen, just drive the circuit.
- **Practice:** start at the harbor, highland, or lighthouse sector.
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
| Recover | R | Left face button | Pause menu |
| Restart run | Shift + R |  | Pause menu |
| Camera | C | Top face button | Pause menu |
| Pause | Esc or P | Start | Pause button |
| Mute | M |  | Garage button |
| Performance overlay | O or F3 |  | Garage button |
| Garage car and paint | Arrow keys, Q and E | D pad | Tap cards and swatches |

Cameras: chase, far chase, hood, cockpit with a working steering wheel,
and bumper. Drag in the garage to orbit the car, scroll to zoom.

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

One spline is the source of truth for the road ribbon, terrain grading,
planting masks, barriers, signs, scoring, and the minimap. The road is a
13 column ribbon with crown, ruts, banking, worn markings, and baked edge
shading. Vegetation is branched broadleaf, layered pine, and curved palm
geometry instanced per region chunk with a far canopy level of detail,
grass tufts near the road, and wind sway. The harbor, tied arch bridge,
village, coffee terraces, and lighthouse are merged procedural geometry
with canvas painted PBR textures and a readable sign atlas. Lighting is a
fixed late afternoon sun with a texel snapped shadow camera that follows
the car, baked ambient occlusion in vertex colors, an environment gradient
for paint reflections, animated sea shader, and ACES tone mapping.

No model, texture, or audio files ship with the game. Cars, circuit,
terrain, vegetation, buildings, signs, and sound are generated from
original code at runtime. The production download is under 1 MB.

## Performance

Quality profiles change render width, shadow size and distance, vegetation
and grass density, draw distance, reflection detail, post vignette,
particle density, and texture anisotropy together.

- High targets 1920 px render width. The adaptive governor steps down to
  1600 px under sustained frame pressure and 1440 px in an emergency, then
  recovers when there is headroom. Medium targets 1600 px, Low 1280 px.
- The design target is Poco X6 Pro High at a 60 FPS median with p95 frame
  time at or below 20 ms, Infinix Low stable above 30 FPS, and PC at
  60 FPS. Those are targets to verify on device, not measured claims.
- Staging inventory at spawn is roughly 190 draw calls and 314k triangles
  on Low in software rendering, with the world chunked so distant regions
  and far canopy levels drop out of the frame.
- Press O or use the garage button for the performance overlay: FPS, frame
  p50, p95, p99, simulation and submit milliseconds, draw calls, triangles,
  render size, governor scale, car, surface, speed, and slip angle.

## Development

Requires Node.js 22 or newer.

```sh
npm ci
npm test
npm run dev
npm run build
```

Tests cover car spec separation, AI full laps for all four cars, drift
initiation and catch, braking and top speed ordering, rear wheel drive
versus all wheel drive behavior, gear shifts and exhaust pops, track
query, lap sectors, drift scoring, ghost sampling, input recording round
trip, run record sorting, deterministic simulation, and render scale math.

Deployment uses GitHub Actions to test, build, and publish `dist` to
GitHub Pages with Vite base `/arca-sport/`.

See [docs/TECHNIQUE.md](docs/TECHNIQUE.md) for how the game is built and
[docs/LICENSES.md](docs/LICENSES.md) for the asset and licence ledger.

## Alpha status

Version 0.2.0 is an alpha candidate: four cars, garage, four modes, local
records and ghosts, results, five cameras, synth audio per engine, and a
rebuilt circuit. There is no online leaderboard, traffic, damage model, or
tuning parts yet. Visuals are stylized rather than photoreal, and handling
feel, thermal behavior, and the 60 FPS High target still need Poco X6 Pro,
Infinix, and Windows playtesting before this can be called a clean alpha.

## Credits

Arca Sport, Karang Selatan, Kaze GT, Alpen RS, Sakura RZ, and Vulcano V10
are original. All shipped geometry, textures, signs, and audio are
procedural and generated by this project. The only runtime dependency is
Three.js.
