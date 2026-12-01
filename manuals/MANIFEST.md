# Manual manifest

Manuals, photos and page snapshots stay local (gitignored). This file records
each device's sources so the index can be rebuilt. Fetch a missing PDF from
its URL and check the sha256.

| Device id | Source type | Location | URL | Pages | sha256 | Added | Notes |
|---|---|---|---|---|---|---|---|
| govee-ceiling-light | pdf | manuals/govee-ceiling-light/H60A1.pdf | https://cdn.shopify.com/s/files/1/0512/3489/8105/files/H60A1.pdf (Govee's own CDN) | 3-7 of 36 (English) | 956a5b8b66140ec09bc9f77fcc5b19b4a7802456f0d22f42a80cbb658ac077e2 | 2026-12-01 | No text layer: every page is vector outlines, so text comes from the vision model. Model H60A1 assumed, Lance to confirm (D007) |
