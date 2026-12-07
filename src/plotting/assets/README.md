# Vendored plotting assets

## `d3.v7.min.js`

- **Library**: D3.js (Data-Driven Documents)
- **Version**: `7.8.5`
- **Build**: UMD, minified (`d3.min.js`)
- **Upstream URL**: <https://cdnjs.cloudflare.com/ajax/libs/d3/7.8.5/d3.min.js>
  (identical to <https://cdn.jsdelivr.net/npm/d3@7.8.5/dist/d3.min.js>)
- **Size**: 279,633 bytes
- **SHA-256**: `d6b03aefc9f6c44c7bc78713679c78c295028fa914319119e5cc4b4954855b1c`
- **License**: ISC (Copyright 2010-2023 Mike Bostock). ISC is a permissive,
  GPL-compatible license. This file is redistributed verbatim under its own ISC
  terms; it is **not** relicensed under this package's GPL-3.0-only.

## Why vendored?

`PlotOutput` inlines this file into every generated HTML document so that a saved
plot renders **offline** — behind a corporate proxy, on a plane, in archived
supplementary materials, and inside Documenter iframes protected from third-party
CDN outages. This satisfies plotrule **A12** ("A saved plot must render offline.
D3 must be vendored ... not loaded from a CDN `<script src>`").

The blob is read lazily (once, on first plot) via `_d3_source()` in
`src/plotting/types.jl` and cached in a `Ref`. It is inlined once per document
(multi-panel figures share one skeleton), never once per panel.

## Updating

To bump the D3 version: download the matching `d3.min.js`, replace this file,
and update the version / size / SHA-256 above. Verify the new file still defines
`d3` and carries the `// https://d3js.org v<version>` header banner (the inline
self-containment test keys on `d3js.org`).

---

## `fonts/DejaVuSans.ttf` & `fonts/DejaVuSans-Bold.ttf`

- **Family**: DejaVu Sans (Regular & Bold, TrueType `.ttf`)
- **Upstream URL**: <https://dejavu-fonts.github.io/>
- **`DejaVuSans.ttf`**: 756,072 bytes — SHA-256 `3fdf69cabf06049ea70a00b5919340e2ce1e6d02b0cc3c4b44fb6801bd1e0d22`
- **`DejaVuSans-Bold.ttf`**: 704,128 bytes — SHA-256 `b184b89e3c1075f22f6b71575b6fc20d4972b3cfd3b23322ca6fd596dcaef167`
- **License**: **Bitstream Vera Fonts License** (Copyright (c) 2003 by Bitstream, Inc.) + DejaVu modifications in the public domain. Permissive, GPL-3.0-only compatible; not relicensed under GPL-3.0-only.

### Why vendored?

Headless containers and minimal CI images frequently lack system sans-serif fonts
or suffer ~250 ms OS font-directory scan penalties. `src/plotting/types.jl` exposes
`_plot_fonts_dir()` (`src/plotting/assets/fonts/`) for `resvg --skip-system-fonts --use-fonts-dir`
and `_plot_xdg_dir()` (`src/plotting/assets/`, whose `fonts/` subdirectory provides an
`XDG_DATA_HOME`-compatible layout) for `svg2pdf`, guaranteeing deterministic cross-platform
Latin, Greek, arrow, and econometric glyph metrics across `.svg`, `.png`, and `.pdf` exports.
