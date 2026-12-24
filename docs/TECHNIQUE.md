# Technique notes

How Arca Sport 0.2.0 Alpha is built, and which general techniques it uses.
Everything shipped is original code and procedural assets written for this
project. No third party game code, models, textures, audio, track layout,
or brand identity is used.

## Scope discipline

One circuit, one sun direction, one lighting condition, four cars. Cost is
moved into precomputation and batching instead of raw triangle count, so a
phone browser can hold the frame. The whole download is under 1 MB because
geometry and textures are generated at startup from compact parameters.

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

Broadleaf trees are bent trunks with structural branches and clustered
noise displaced canopy masses. Pines are tall trunks with layered drooping
branch whorls. Palms are segmented curved trunks with ribbon fronds. There
are no plain cone trees. Species geometry is merged once and instanced per
region chunk, with a far canopy silhouette level of detail at the same
positions, grass tufts and flowers only in the nearest chunks, and wind
sway in the vertex shader with per instance phase. Guardrails, tire
stacks, cones, signs, containers, and rocks are instanced or merged per
chunk. Chunk visibility follows the car with quality scaled radii.

## Cars

Each car is a lofted body shell (56 sections, 23 point ring with a shoulder
crease) plus a separate greenhouse loft, merged detail parts per material:
splitter, intakes, grille with painted mesh texture, projector headlights
with daytime running light signatures, taillight signatures, diffuser,
exhausts, wing or ducktail, mirrors, door shut lines, and a full interior
with a steering wheel that follows steer angle. Paint is a physical
clearcoat material with a subtle flake normal map and environment
reflection. Wheels have lathe tires with tread texture, distinct spoke
designs per car, brake discs and calipers, Ackermann steering, camber, and
per corner suspension travel. Body roll, pitch, squat, and dive are driven
by simulation state.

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
camera following the car and a caster whitelist. Regional instancing and
chunk culling keep staging near 190 draw calls and 314k triangles on Low
at spawn in software rendering. Quality tiers change shadow, vegetation,
grass, draw distance, reflection detail, post, particles, and anisotropy
together. No full screen temporal post stack and no planar reflection pass,
both too expensive for the target phones.
