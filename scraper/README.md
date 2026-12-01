# Uzbekistan car photo collector

This replaces the supplied 2017 OLX Pakistan electronics scraper with a Python collector for **OLX.uz passenger cars** and **Avtoelon.uz cars**. It downloads photographs, cleans them, and writes an auditable collection log. Only image provenance and quality metadata are stored; seller contact fields, messages, and account pages are not collected.

## Handoff

- `data/raw/`: accepted, full-scene RGB `.jpg` images, with EXIF metadata removed. Images are not enlarged or cropped.
- `logs/collection_report.txt`: before/after counts and removal reasons for the report.
- `logs/summary.json`: the same counts in machine-readable form, including counts by website.
- `logs/collection_log.csv`: one row per unique discovered image URL, including rejected, failed, and pending images.
- `logs/manifest.csv`: provenance and quality measurements for accepted images.
- `logs/collection.sqlite`: resumable state and manual review history.
- `review/`: contact sheets showing the full photograph and an enlarged plate crop for review.

The requested size was revised from approximately 1,500 to **700-800 photos**, with an OLX-only collection approved. The completed handoff contains **745 visually screened OLX photos**: 5,803 downloaded, 5,058 removed, and 745 kept. All kept images were reviewed using full-scene and enlarged-plate contact sheets. Avtoelon listing pages were reachable, but its image CDN reset connections; no Avtoelon images are included. There were 41 failed downloads (23 OLX and 18 Avtoelon), excluded from the before/after totals, and 73 unprocessed Avtoelon URLs. The reusable scraper supports both sites and defaults to a 750-photo collection target. The final audit uses the agreed minimum of 700 and reports whether the result is within 700-800.

## Run on Windows

Use Python 3.12 or 3.13. From this folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe collector.py --target 750
```

If you use `uv` instead:

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\python.exe collector.py --target 750
```

Rerunning resumes using the SQLite log and skips already processed URLs. Models are included; missing models are downloaded to `models/`. Initial setup needs Internet access. You can also run `./run_collection.ps1 -Target 750 -Source olx` from PowerShell. The program stops scheduling a source on access denial/rate limiting or repeated connection failures. It does not bypass challenges. It follows robots rules on listing pages.

```powershell
# Small trial; this limits new download attempts, not accepted images:
.\.venv\Scripts\python.exe collector.py --max-images 100

# OLX only, if Avtoelon's photo host is unavailable:
.\.venv\Scripts\python.exe collector.py --sources olx --target 750 --max-pages 250

# Generate review contact sheets and refresh the report:
.\.venv\Scripts\python.exe review.py
.\.venv\Scripts\python.exe collector.py --report-only
```

For a graceful stop, create an empty `logs/STOP` file. The current requests finish and are logged. Remove that file before resuming. Ctrl+C also preserves committed progress. Avoid running two collectors against the same output folder at the same time.

## Cleaning rules

Checks use a single first-failure reason, so the removal totals do not double-count an image:

1. Reject identical download bytes using SHA-256; decode images and reject corrupt files.
2. Require at least 360 pixels on the short side and 640 on the long side.
3. Reject Laplacian variance below 60, measured after reducing the longest side to at most 800 pixels.
4. Reject near duplicates within 5 bits of an accepted image's 64-bit perceptual hash, across both websites.
5. Require a detected car (COCO class 2, confidence at least 0.45).
6. Require a detected license plate (confidence at least 0.60) whose center lies inside a detected car, with a crop at least 48 × 14 pixels.
7. Require a plausible ordinary Uzbekistan plate structure and visible text: OCR mean character confidence at least 0.65, seven to ten characters, at least three digits, and a two-digit prefix allowing common OCR digit/letter confusions. This intentionally favors ordinary Uzbekistan plates and can exclude valid foreign or unusual plates. Plate strings are not saved; only confidence and bounding boxes are logged. The initial pilot used a stricter 0.85 OCR threshold; visual inspection of a rejection sample showed clear plates being rejected because of OCR errors, so the visibility check was revised. Per-image filter versions and recheck history are logged.
8. Review contact sheets for false detections, covered plates, dealer placeholders, or remaining duplicates. Use `review.py --reject FULL_IMAGE_ID --reason plate_obscured` to exclude a photo. Excluded files move to `data/review_rejected/`, and the reason and review action are logged.

Blur, detection, OCR, and perceptual hashing are heuristics. They are not a guarantee of perfect labels or exhaustive duplicate removal. Multiple genuinely different views of one car may remain. For ML training, split by `listing_id` (and group relistings of the same vehicle) to avoid placing closely related images in both training and test sets.

## Collection details

OLX images come from the `photos` gallery in its server-rendered car listing state. Avtoelon images come from car result cards and their gallery-size URLs. Pagination is explicit. For OLX, each observed car subcategory gets up to 25 pages; the index and source URLs are recorded in `logs/pages` inside the SQLite database and in `olx_category_seeds.json`. `--start-page` can select a later global page index, and `--photos-per-listing 3` samples the first three exposed images instead of the whole gallery. Run arguments are recorded in `logs/runs.jsonl`.

Use `--olx-categories daewoo chevrolet vaz --max-pages 2500` to limit collection to those observed category slugs. Category seeds are frozen when first discovered so page indices remain stable on resume. The collection may be biased toward selected makes, recent advertisements, and visible Uzbekistan-format plates; it is not a representative sample of all cars.

`photos_downloaded_before = photos_removed + photos_kept_after`. Failed downloads are excluded from this equation. Pending URLs are not counted as downloaded. Counts refer to completed, committed records; an interrupted process may have received uncommitted bytes that must be fetched again. Exact repeated URLs are deduplicated before downloading, so they are not counted as downloaded-photo removals.

The target may be exceeded by a small number of images because in-flight requests are completed and logged. A shortfall remains explicit when websites are unavailable or discovery limits are reached. Requests have timeouts, bounded retries, a 25 MiB response cap, and a per-host delay. Failed image records remain in the log rather than being silently retried on every restart.

## Validation and models

```powershell
.\.venv\Scripts\python.exe -m pip install pytest
.\.venv\Scripts\python.exe -m pytest test_collector.py -q
.\.venv\Scripts\python.exe audit.py
```

Tests cover both site parsers, wildcard robots rules, tiny/blurry-image rejection, duplicate removal, failed/corrupt downloads, before/after reconciliation, and resumability. `requirements-lock.txt` records the environment used for the collection.

Models and upstream sources:

- Car detector: [ONNX Community YOLOv10n](https://huggingface.co/onnx-community/yolov10n), AGPL-3.0.
- Plate detector: [MorseTechLab YOLOv11 license-plate detector](https://huggingface.co/morsetechlab/yolov11-license-plate-detection), AGPL-3.0. The model card reports train/test contamination in its upstream data; published metrics are not treated as validation of this collection.
- Visibility OCR: [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr), MIT, using its compact global model.
- Original electronics project attribution: `ORIGINAL_LICENSE` (Adnan Siddiqi, MIT, 2017). The new implementation uses Requests, Beautiful Soup, Pillow, OpenCV, and ONNX Runtime instead of the obsolete Scrapy selectors.

See `models/provenance.json` for model URLs and SHA-256 checksums. Model licenses and original source notices do not grant rights to the listing photographs; retain the image source URLs when handing off the dataset.

`sha256` in the collection log describes the downloaded source bytes. `logs/images.sha256` contains checksums of the delivered JPEG files. Visual-review decisions are in `logs/visual_review.jsonl`; detector boxes and OCR confidence are screening measurements, not ground-truth annotations.
