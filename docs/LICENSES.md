# Asset and licence ledger

Arca Sport ships no downloaded assets. This ledger records the origin of
everything in the build so the public repository stays clean.

| Category | Origin | Licence |
| --- | --- | --- |
| Game code | Original TypeScript written for this project | Project repository terms |
| Car geometry | Original procedural loft and merged detail code in `src/render/carView.ts` | Project repository terms |
| Circuit, terrain, vegetation, buildings | Original procedural code in `src/render/world.ts` and `src/render/worldGeometry.ts` | Project repository terms |
| Textures and signs | Original canvas painting code in `src/render/textures.ts`, generated at runtime | Project repository terms |
| Audio | Original WebAudio synthesis in `src/audio.ts`, no audio files | Project repository terms |
| Car names and designs | Original fictional cars: Kaze GT, Alpen RS, Sakura RZ, Vulcano V10. No real world badges, logos, model names, or copied body designs | Original |
| Circuit name and layout | Original Karang Selatan layout authored as spline control points | Original |
| Three.js | Runtime dependency from npm | MIT, see the package licence |
| Vite and TypeScript | Build time only dev dependencies | MIT, see the package licences |

Reference games were studied for general techniques only, such as spline
road construction, bicycle model handling, regional instancing, adaptive
resolution, and state driven synth audio. No code, models, textures,
audio, artwork, track layouts, names, or brand identity from any reference
is included in this repository.
