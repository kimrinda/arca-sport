# Arca Sport

Original browser drift time attack with four hero cars on a coastal
volcanic circuit, built with TypeScript and Three.js.

**Play:** https://kimrinda.github.io/arca-sport/

Version 0.8.0 is a desktop alpha. A desktop browser with a discrete or
recent integrated GPU is recommended. High is the default desktop
profile, Ultra is opt in, and Medium and Low remain available for weaker
hardware and touch devices. The full game download is about 93
MB. Textures and authored models stream in progressively over canvas and
procedural fallbacks, so the garage appears before every asset has
arrived, but a fast connection helps on first load.

Pick a car in the garage, then attack **Karang Selatan**, a 2.4 km closed
circuit that starts at a small harbor, crosses a tied arch estuary bridge,
climbs basalt switchbacks through coffee and pine highland, rounds a
lighthouse hairpin, and drops back to the rocky coast.

![Kaze GT in the coffee highland sector](docs/images/coffee.jpg)

![Kaze GT in the garage](docs/images/garage.jpg)

Staging captures with software rendering. Device performance is measured
separately with the in game performance overlay.

## The cars

All four cars are original designs with no real world badges. Each one has
its own geometry, paint colors, engine sound, gearing, and handling tune.
The Kaze GT carries the authored model budget in this release; the other
three cars use the earlier procedural construction with the same material
and lighting treatment.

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

Version 0.8.0 fixes the residual feel batch: drift catch settles in one motion with less wall ride, keyboard tap jerk falls on the shipped input ramp, the cockpit eye sits at the authored seat with the roof and mirror shapes cleared from the frame edges, the Kaze GT rear and grille read with more volume and less cage, building color and ORM textures ship as KTX2 with priority texture streaming so the loading card gates on a small critical set, and engine, tire, wind, road, shift, and afterfire staging leaves real headroom. It builds on 0.7.0 drift smoothness: the skid state now saturates in a held slide and releases slowly, the rear axle loosens by drift character so throttle can hold and adjust angle, the steering rack arrives slower with faster return and countersteer, keyboard countersteer demand arrives faster, the chase camera follows drift exit on a critically damped spring, and tire marks, smoke, spray, and squeal run on a faster feedback skid that stops when the car straightens. It builds on 0.6.0 pointer lock mouse look with the cursor hidden while driving, smoother steering demand and rack arrival, persistent drift marks, mud spray and body splatter, one wind field across vegetation, leaves, birds, sea, and cloud shadow, and streaming startup that defers heavy dressing until the garage is usable. It builds on the 0.5.0 anchored chase camera, pedal and brake ramps, shallow shift cuts, rebuilt Kaze GT nose and rear, and rebalanced synthesized engine. The Kaze GT,
vegetation species, and building kit are authored models made for this
project in Blender and shipped as GLB levels of detail with impostors.
The harbor, coffee highland, spawn, and lighthouse hairpin sectors carry
the authored placement: a regraded coffee corridor with terraces and a
farmhouse clearing, forest carpet backdrops, harbor street fabric, and a
six layer photographic ground blend (grass, forest floor, dirt, scree,
cliff, concrete) driven by slope, moisture, curvature, and road distance.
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

Visuals are stylized rather than photoreal. The authored sectors and the
Kaze GT lead; sectors outside the authored gate and the other three cars
are visibly simpler. There is no online leaderboard, traffic, damage
model, or tuning parts yet.

## Performance

Quality profiles change render width, shadow size and distance, vegetation
and grass density, draw distance, reflection detail, post tier, particle
density, and texture anisotropy together. Ultra targets 2560 px render
width, High 1920 px, Medium 1600 px, Low 1280 px. An adaptive governor
steps render scale through 1, 0.85, 0.7, and 0.6 under sustained frame
pressure and recovers when there is headroom. Touch devices start on Low.

Staging inventory in software rendering is about 425 draw calls and 1.9
million triangles in the garage on High. Those are budget measurements,
not frame rate claims. Real GPU frame rate, thermals, and driving feel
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

Forty four tests cover car spec separation, AI full laps for all four cars,
drift initiation and catch, braking and top speed ordering, rear wheel
drive versus all wheel drive behavior, gear shifts and exhaust pops, track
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

Version 0.8.0 is a desktop alpha, not a clean alpha. Known limits: the
download is large for a browser game, first load streams tens of megabytes
of textures and models, texture residency is still high without GPU
compressed textures, the authored presentation covers the harbor, coffee,
spawn, and hairpin sectors more deeply than the rest of the circuit, only
the Kaze GT has the authored hero model, and desktop GPU frame rate and
handling feel are still being playtested.

## Credits

Arca Sport, Karang Selatan, Kaze GT, Alpen RS, Sakura RZ, and Vulcano V10
are original, with no real world badges, logos, or copied body designs.
Authored models, signs, and audio synthesis were made for this project.
Photographic surface textures and the sky HDRI are CC0 1.0 from Poly
Haven and ambientCG, recorded per file in
[docs/LICENSES.md](docs/LICENSES.md). The only runtime dependency is
Three.js.
