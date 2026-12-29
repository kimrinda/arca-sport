# Asset and licence ledger

Arca Sport 0.17.0 ships original code, authored models, original signs
and audio synthesis, plus photographic surface textures and one sky
HDRI under CC0 1.0 Universal. No attribution is required for CC0
material; sources are recorded here and in the pack manifests so
every shipped file can be traced. No CC BY, CC BY-NC, CC BY-SA, GPL,
paid, or licence conflict assets are shipped. No third party game
code, models, textures, audio, track layout, names, badges, logos,
or brand identity is included. Reference games were studied for
general techniques only.

All shipped game assets live under `public/assets/jp-v1/`. The
suppressed authored building, palm, and coffee GLBs, the facade
texture pack, and the duplicate contract Kaze GLB set were deleted
in 0.17.0 after a per file reference scan. KTX2 files are ETC1S
encodes of the same CC0 based or original sources; encoding changes
bytes and GPU residency, not provenance. Normal maps stay WebP
where ETC1S banding would show in tangent space data, and a few
color or roughness maps stay WebP where KTX2 measured larger.

| Category | Origin | Licence |
| --- | --- | --- |
| Game code | Original TypeScript written for this project | Project repository terms |
| Authored models | Original Blender and generator scripts in `tools/` | Project repository terms, with CC0 bark and leaf derivatives in vegetation textures |
| Photographic textures and sky HDRI | Poly Haven and ambientCG CC0 sources, composited and graded by project tools | CC0 1.0 Universal |
| Signs, menu background, social preview | Original project painting and captures | Project repository terms |
| Audio | Original WebAudio synthesis in `src/audio.ts`, no audio files | Project repository terms |
| Car names and designs | Original fictional cars: Kaze GT, Sakura RZ, Toro V12, Mistral W16 | Original |
| Three.js | Runtime dependency from npm | MIT |
| Vite, TypeScript, ktx2-encoder | Build time only | MIT |
| Basis Universal transcoder | Emitted by Vite from the Three.js package for KTX2 textures | Apache License 2.0 |

## Shipped public files

| File | Dimensions | Bytes | Origin |
| --- | --- | ---: | --- |
| `public/assets/jp-v1/cabin/carbon-fiber-color.webp` | 1024x1024 | 12,334 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/cabin/carbon-fiber-normal.webp` | 1024x1024 | 55,962 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/cabin/carbon-fiber-rough.webp` | 1024x1024 | 68,618 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/cabin/leather-black-color.webp` | 1024x1024 | 52,606 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/cabin/leather-black-normal.webp` | 1024x1024 | 287,608 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/cabin/leather-black-rough.webp` | 1024x1024 | 135,006 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/cabin/leather-suede-color.ktx2` | 1024x1024 | 162,185 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/cabin/leather-suede-normal.webp` | 1024x1024 | 283,926 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/cabin/leather-suede-rough.ktx2` | 1024x1024 | 168,755 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/cabin/sky-coastal-afternoon-1k.hdr` | 1024x512 | 1,654,416 | Poly Haven cape_hill, CC0 1.0 |
| `public/assets/jp-v1/cars/README.md` | data | 5,710 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/cars/mistral-w16-lod0.glb` | data | 532,936 | Original authored model, project repository terms |
| `public/assets/jp-v1/cars/mistral-w16-lod1.glb` | data | 238,020 | Original authored model, project repository terms |
| `public/assets/jp-v1/cars/mistral-w16-lod2.glb` | data | 105,912 | Original authored model, project repository terms |
| `public/assets/jp-v1/cars/sakura-rz-lod0.glb` | data | 507,648 | Original authored model, project repository terms |
| `public/assets/jp-v1/cars/sakura-rz-lod1.glb` | data | 228,448 | Original authored model, project repository terms |
| `public/assets/jp-v1/cars/sakura-rz-lod2.glb` | data | 98,080 | Original authored model, project repository terms |
| `public/assets/jp-v1/cars/toro-v12-lod0.glb` | data | 520,516 | Original authored model, project repository terms |
| `public/assets/jp-v1/cars/toro-v12-lod1.glb` | data | 236,568 | Original authored model, project repository terms |
| `public/assets/jp-v1/cars/toro-v12-lod2.glb` | data | 99,372 | Original authored model, project repository terms |
| `public/assets/jp-v1/final/atlas-color.webp` | 1024x1024 | 163,888 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/final/canopy-alpha.ktx2` | 1024x1024 | 174,121 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/final/grass-alpha.ktx2` | 512x512 | 75,817 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/final/pine-alpha.ktx2` | 1024x1024 | 213,002 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/final/roof-color.webp` | 1024x1024 | 178,364 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/final/shrub-alpha.ktx2` | 1024x1024 | 179,376 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/final/tirewall-color.webp` | 1024x1024 | 127,132 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/manifest.json` | data | 5,321 | Generated pack manifest, project repository terms |
| `public/assets/jp-v1/models/kaze-gt-lod0.glb` | data | 2,302,992 | Original authored model, project repository terms |
| `public/assets/jp-v1/models/kaze-gt-lod1.glb` | data | 1,675,588 | Original authored model, project repository terms |
| `public/assets/jp-v1/models/kaze-gt-lod2.glb` | data | 780,336 | Original authored model, project repository terms |
| `public/assets/jp-v1/models/shared/KazeCarbon-4dccb8d110.webp` | 256x256 | 3,678 | Original generated Kaze texture, project repository terms |
| `public/assets/jp-v1/models/shared/KazeCarbonN-0b5cb4a7cc.webp` | 256x256 | 3,322 | Original generated Kaze texture, project repository terms |
| `public/assets/jp-v1/models/shared/KazeDisc-3d2d4e30c7.webp` | 256x128 | 6,998 | Original generated Kaze texture, project repository terms |
| `public/assets/jp-v1/models/shared/KazeGrille-b10cea3c5a.webp` | 256x256 | 3,188 | Original generated Kaze texture, project repository terms |
| `public/assets/jp-v1/models/shared/KazeLeatherN-355856336e.webp` | 256x256 | 31,284 | Original generated Kaze texture, project repository terms |
| `public/assets/jp-v1/models/shared/KazePlate-c40ede3719.webp` | 512x128 | 2,654 | Original generated Kaze texture, project repository terms |
| `public/assets/jp-v1/models/shared/KazeScreen-b5b61278a5.png` | 512x288 | 12,819 | Original generated Kaze texture, project repository terms |
| `public/assets/jp-v1/models/shared/KazeTire-49eba34d31.webp` | 1024x256 | 3,430 | Original generated Kaze texture, project repository terms |
| `public/assets/jp-v1/models/shared/KazeTireN-75756bcaa9.webp` | 1024x256 | 11,992 | Original generated Kaze texture, project repository terms |
| `public/assets/jp-v1/models/shared/bark-broadleaf-color-1024-4d15d36536.ktx2` | 1024x1024 | 225,600 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/models/shared/bark-broadleaf-color-512-9ead012649.ktx2` | 512x512 | 66,949 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/models/shared/bark-normal-512-bdddf94cc2.webp` | 512x512 | 91,164 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/models/shared/bark-pine-color-512-02f28820bb.webp` | 512x512 | 46,026 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/models/shared/bark-pine-color-ff11315386.ktx2` | 1024x1024 | 201,146 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/models/shared/bark-pine-normal-0cd4be571a.webp` | 512x512 | 106,408 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/models/shared/impostor-pine-6bc5c98ed8.ktx2` | 512x512 | 75,832 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/models/shared/leaf-pine-sprig-512-5e1567247f.ktx2` | 512x512 | 87,385 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/models/shared/leaf-pine-sprig-b1ebaca7e8.ktx2` | 1024x1024 | 268,854 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/models/shared/leaf-shrub-cluster-512-d4f20f523d.webp` | 512x512 | 66,974 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/models/vegetation-broadleaf-b-impostor.glb` | data | 89,372 | Original authored model, project repository terms |
| `public/assets/jp-v1/models/vegetation-broadleaf-b-lod0.glb` | data | 602,616 | Original authored model, project repository terms |
| `public/assets/jp-v1/models/vegetation-broadleaf-b-lod1.glb` | data | 195,696 | Original authored model, project repository terms |
| `public/assets/jp-v1/models/vegetation-broadleaf-impostor.glb` | data | 90,916 | Original authored model, project repository terms |
| `public/assets/jp-v1/models/vegetation-broadleaf-lod0.glb` | data | 637,676 | Original authored model, project repository terms |
| `public/assets/jp-v1/models/vegetation-broadleaf-lod1.glb` | data | 203,836 | Original authored model, project repository terms |
| `public/assets/jp-v1/models/vegetation-grass-clump-b.glb` | data | 39,592 | Original authored model, project repository terms |
| `public/assets/jp-v1/models/vegetation-grass-clump.glb` | data | 39,256 | Original authored model, project repository terms |
| `public/assets/jp-v1/models/vegetation-groundcover-b.glb` | data | 42,304 | Original authored model, project repository terms |
| `public/assets/jp-v1/models/vegetation-groundcover.glb` | data | 42,316 | Original authored model, project repository terms |
| `public/assets/jp-v1/models/vegetation-pine-b-impostor.glb` | data | 6,312 | Original authored model, project repository terms |
| `public/assets/jp-v1/models/vegetation-pine-b-lod0.glb` | data | 667,824 | Original authored model, project repository terms |
| `public/assets/jp-v1/models/vegetation-pine-b-lod1.glb` | data | 144,152 | Original authored model, project repository terms |
| `public/assets/jp-v1/models/vegetation-pine-impostor.glb` | data | 6,200 | Original authored model, project repository terms |
| `public/assets/jp-v1/models/vegetation-pine-lod0.glb` | data | 839,336 | Original authored model, project repository terms |
| `public/assets/jp-v1/models/vegetation-pine-lod1.glb` | data | 171,408 | Original authored model, project repository terms |
| `public/assets/jp-v1/models/vegetation-shrub-fern-b.glb` | data | 139,548 | Original authored model, project repository terms |
| `public/assets/jp-v1/models/vegetation-shrub-fern.glb` | data | 139,720 | Original authored model, project repository terms |
| `public/assets/jp-v1/nature/asphalt-color.ktx2` | 2048x2048 | 726,235 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/nature/asphalt-normal.webp` | 512x512 | 116,754 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/nature/asphalt-rough.webp` | 512x512 | 48,570 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/nature/bark-color.ktx2` | 2048x2048 | 875,623 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/nature/bark-normal.webp` | 512x512 | 139,626 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/nature/cliff-color.ktx2` | 1024x1024 | 358,707 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/nature/cliff-normal.webp` | 512x512 | 109,002 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/nature/concrete-color.ktx2` | 1024x1024 | 323,523 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/nature/concrete-normal.webp` | 512x512 | 6,424 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/nature/dirt-color.ktx2` | 1024x1024 | 342,838 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/nature/dirt-normal.webp` | 512x512 | 123,774 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/nature/forest-color.ktx2` | 1024x1024 | 394,888 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/nature/forest-normal.webp` | 512x512 | 164,330 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/nature/grass-color.ktx2` | 1024x1024 | 388,687 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/nature/grass-normal.webp` | 512x512 | 154,988 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/nature/grassdirt-color.ktx2` | 1024x1024 | 188,205 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/nature/gravel-normal.webp` | 512x512 | 160,736 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/nature/manifest.json` | data | 20,561 | Generated pack manifest, project repository terms |
| `public/assets/jp-v1/nature/rock-color.ktx2` | 1024x1024 | 200,134 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/nature/rock-normal.webp` | 512x512 | 113,880 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/nature/rock-rough.webp` | 512x512 | 49,286 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/nature/sand-color.ktx2` | 1024x1024 | 209,764 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/nature/sand-normal.webp` | 512x512 | 140,700 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/nature/scree-color.ktx2` | 1024x1024 | 379,562 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/nature/shoulder-color.ktx2` | 1024x1024 | 198,496 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/nature/shoulder-normal.webp` | 512x512 | 85,750 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/road/decal-atlas.ktx2` | 1024x1024 | 102,256 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/road/manifest.json` | data | 1,165 | Generated pack manifest, project repository terms |
| `public/assets/jp-v1/road/marking-worn.ktx2` | 256x1024 | 63,128 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/signs/manifest.json` | data | 1,026 | Generated pack manifest, project repository terms |
| `public/assets/jp-v1/signs/sign-atlas.ktx2` | 2048x1024 | 230,314 | Original procedural sign painting, KTX2 ETC1S encode |
| `public/assets/jp-v1/vegetation/bark-pine-color.ktx2` | 1024x1024 | 206,171 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/vegetation/bark-pine-normal.webp` | 512x512 | 106,408 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/vegetation/impostor-broadleaf-b.ktx2` | 512x512 | 73,690 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/vegetation/impostor-broadleaf.ktx2` | 512x512 | 69,605 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/vegetation/impostor-pine.ktx2` | 512x512 | 50,659 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/vegetation/leaf-broadleaf-cluster-b.ktx2` | 1024x1024 | 188,083 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/vegetation/leaf-broadleaf-cluster.ktx2` | 1024x1024 | 205,344 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/vegetation/leaf-cluster-atlas.ktx2` | 2048x2048 | 893,460 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/vegetation/leaf-pine-sprig.ktx2` | 1024x1024 | 268,854 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/vegetation/leaf-shrub-cluster.ktx2` | 1024x1024 | 204,119 | CC0 1.0 photographic derivative or original composite, see pack manifest and docs/desktop-sources.json |
| `public/assets/jp-v1/vegetation/manifest.json` | data | 7,545 | Generated pack manifest, project repository terms |
| `public/favicon.svg` | data | 286 | Original project mark, project repository terms |
| `public/menu-bg.webp` | 1280x720 | 146,716 | Original project capture derivative, project repository terms |
| `public/og.jpg` | 1200x630 | 156,071 | Original project capture derivative, project repository terms |

Total: 25,740,289 bytes across 113 public files.

Pack manifests beside the textures record source asset, tile size,
bytes, hashes, and processing notes where the generator provides
them. `docs/desktop-sources.json` records the original CC0 source
archive; it is provenance for sources, not an inventory of shipped
files. This file is the shipped file ledger.
