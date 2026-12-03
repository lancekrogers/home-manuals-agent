# Manuals

Manual files (PDFs, photos) stay on this machine: everything in this folder
except this note is gitignored.

`registry/home.yaml` is the record of what belongs here. Each PDF or photo
source has the sha256 of its file, and a PDF that was downloaded also has
its URL.

```bash
just devices          # every device, its sources, and whether each is indexed
just fetch-manuals    # download the PDFs that have a URL and are missing here
```

`fetch-manuals` checks each download against the recorded sha256 and refuses
a file that differs. A source with no URL (a PDF someone handed over, photos
of a paper insert) can't be fetched: it is reported as missing and has to be
copied back by hand.

Two sources need a note the registry can't hold:

- **Sonos Roam photos** (`manuals/sonos-roam/photos/`): a stand-in, not a
  real photo. `uv run python scripts/make_photo_standin.py` recreates it from
  Sonos's quick start PDF (rendered, rotated 2.5 degrees, JPEG quality 70).
- **Govee H60A1**: the PDF has 36 pages; pages 3–7 are the English ones.
