# Manual manifest

Manuals, photos and page snapshots stay local (gitignored). This file records
each device's sources so the index can be rebuilt. Fetch a missing PDF from
its URL and check the sha256.

| Device id | Source type | Location | URL | Pages | sha256 | Added | Notes |
|---|---|---|---|---|---|---|---|
| govee-ceiling-light | pdf | manuals/govee-ceiling-light/H60A1.pdf | https://cdn.shopify.com/s/files/1/0512/3489/8105/files/H60A1.pdf (Govee's own CDN) | 3-7 of 36 (English) | 956a5b8b66140ec09bc9f77fcc5b19b4a7802456f0d22f42a80cbb658ac077e2 | 2026-12-01 | No text layer: every page is vector outlines, so text comes from the vision model. Model H60A1 assumed, Lance to confirm (D007) |
| sonos-roam-2 | pdf | manuals/sonos-roam-2/roam2.pdf | https://sonos.com/pdfs/quickstart/roam2.pdf (Sonos) | 1 of 2 (page 2 is other languages) | e2f52380bb7012e1add99877179397f104d2824df6de661433b2bb769454cb5f | 2026-12-01 | Text layer is incomplete: has labels and status lights, drops setup steps. Ingested with `vision: true` (D008). Model S54 from the speaker's device description |
