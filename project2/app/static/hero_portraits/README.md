# Hero Portrait Assets

These PNGs are served locally by the FastAPI static mount for the Turbo Meta
Picker frontend.

- File naming: `<hero_id>.png`
- Source: Valve Dota CDN image paths from OpenDota hero constants
- Manifest: `manifest.json`

The UI derives portrait paths directly from recommendation `hero_id` values:
`/static/hero_portraits/{hero_id}.png`.
