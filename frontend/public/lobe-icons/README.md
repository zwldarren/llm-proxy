# Bundled brand icons

Local copies of the brand marks from [`@lobehub/icons-static-svg`](https://github.com/lobehub/lobe-icons)
(`MIT`, see `LICENSE.txt`), pinned to release `1.104.0` (593 SVG files).

Serving these files from `public/lobe-icons/` (copied verbatim into `dist/lobe-icons/`)
keeps model and provider logos working offline with zero third-party CDN requests.

Regenerate with the catalog in `src/utils/lobeBrands.generated.ts`:

```bash
bun run icons:sync
```
