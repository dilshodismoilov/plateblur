"""Resumable OLX.uz / Avtoelon.uz car photograph collector (Python 3.12+)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sqlite3
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import cv2
import imagehash
import numpy as np
import onnxruntime as ort
import requests
from bs4 import BeautifulSoup
from fast_plate_ocr import LicensePlateRecognizer
from PIL import Image, ImageOps

cv2.setNumThreads(1)

ROOT = Path(__file__).resolve().parent
UA = "CarPhotoResearch/1.0 (educational image collection)"
SOURCES = {"olx": "https://www.olx.uz/transport/legkovye-avtomobili/",
           "avtoelon": "https://avtoelon.uz/avto/"}
MODEL_URLS = {
    "cars.onnx": "https://huggingface.co/onnx-community/yolov10n/resolve/main/onnx/model.onnx",
    "plates.onnx": "https://huggingface.co/morsetechlab/yolov11-license-plate-detection/resolve/main/license-plate-finetune-v1n.onnx",
    "ocr.onnx": "https://github.com/ankandrew/cnn-ocr-lp/releases/download/arg-plates/cct_xs_v2_global.onnx",
    "ocr.yaml": "https://github.com/ankandrew/cnn-ocr-lp/releases/download/arg-plates/cct_xs_v2_global_plate_config.yaml",
}
THRESHOLDS = dict(min_short_side=360, min_long_side=640, blur_laplacian=60,
                  phash_distance=5, car_confidence=.45, plate_confidence=.60,
                  plate_min_width=48, plate_min_height=14, ocr_confidence=.65)


def plausible_plate(text, confidence):
    # OCR confuses digits with O/I/B on oblique plates. Visibility, not exact
    # transcription, is the objective. A visual audit catches remaining covers.
    digit='[0-9OQILBSZ]'
    letter='[A-Z0185]'
    structure=rf'(?:{digit}{{2}}{letter}{digit}{{3}}{letter}{{2}}(?:UZ)?|{digit}{{5}}{letter}{{3}}|{digit}{{2}}{letter}{digit}{{5,6}})'
    return (7 <= len(text) <= 10 and sum(c.isdigit() for c in text) >= 3
            and re.fullmatch(structure,text) is not None
            and confidence >= THRESHOLDS['ocr_confidence'])


def now():
    return datetime.now(timezone.utc).isoformat()


def image_key(url):
    # OLX can serve the same photograph at many dimensions/quality levels.
    key = url.split("/image;")[0] if "olxcdn.com" in url else url.split("?")[0]
    return hashlib.sha256(key.encode()).hexdigest()[:24]


def extract_candidates(source, html):
    """Read only the car result cards, never recommendations or profile data."""
    result = []
    if source == "olx":
        m = re.search(r'window\.__PRERENDERED_STATE__\s*=\s*("(?:[^"\\]|\\.)*")', html)
        if not m:
            raise ValueError("OLX listing state missing: site markup may have changed")
        state = json.loads(json.loads(m.group(1)))
        ads = state["listing"]["listing"]["ads"]
        for ad in ads:
            for photo in ad.get("photos", []):
                if isinstance(photo, str) and "olxcdn.com" in urlsplit(photo).netloc:
                    result.append(dict(source=source, listing_id=str(ad["id"]),
                                       listing_url=urljoin(SOURCES[source], ad["url"]), image_url=photo))
    else:
        soup = BeautifulSoup(html, "html.parser")
        cards = soup.select(".a-elem[data-id]")
        if not cards:
            raise ValueError("Avtoelon car cards missing: site markup may have changed")
        for card in cards:
            listing_id = card["data-id"]
            for img in card.select("img"):
                photo = img.get("data-url") or img.get("src") or ""
                if "kcdn." not in urlsplit(photo).netloc:
                    continue
                # Verified against full-resolution URLs in listing galleries.
                photo = re.sub(r'-\d+x\d+(\.(?:webp|jpg|jpeg))$', r'-full\1', photo)
                result.append(dict(source=source, listing_id=listing_id,
                                   listing_url=f"https://avtoelon.uz/a/show/{listing_id}", image_url=photo))
    return list({image_key(x["image_url"]): x for x in result}.values())


class Robots:
    """Wildcard rules, longest-match precedence, Allow wins ties (RFC 9309)."""
    def __init__(self, text):
        self.rules = []
        active = False
        for line in text.splitlines():
            line = line.split("#", 1)[0].strip()
            if ":" not in line:
                continue
            field, value = (p.strip() for p in line.split(":", 1))
            if field.lower() == "user-agent":
                active = value == "*"
            elif active and field.lower() in ("allow", "disallow") and value:
                pattern = "^" + re.escape(value).replace(r"\*", ".*")
                if value.endswith("$"):
                    pattern = pattern[:-2] + "$"
                self.rules.append((len(value.replace("*", "").rstrip("$")), field.lower() == "allow", re.compile(pattern)))

    def allows(self, url):
        u = urlsplit(url)
        path = u.path + ("?" + u.query if u.query else "")
        hits = [(n, allowed) for n, allowed, rx in self.rules if rx.search(path)]
        return max(hits)[1] if hits else True


class Http:
    def __init__(self, delay=.3):
        self.delay = delay
        self.local = threading.local()
        self.lock = threading.Lock()
        self.next_time = {}
        self.rules = {}

    def get(self, url, image=False):
        if not hasattr(self.local, "session"):
            self.local.session = requests.Session()
            self.local.session.headers.update({"User-Agent": UA})
        host = urlsplit(url).netloc
        for attempt in range(3):
            with self.lock:
                wait = max(0, self.next_time.get(host, 0) - time.monotonic())
                self.next_time[host] = time.monotonic() + wait + (self.delay if image else 2)
            time.sleep(wait)
            try:
                with self.local.session.get(url, timeout=(15, 35), stream=True) as r:
                    if r.status_code in (403, 429):
                        # Do not bypass access challenges or rate limits.
                        raise PermissionError(f"HTTP {r.status_code}: {host}")
                    r.raise_for_status()
                    buf = bytearray()
                    for chunk in r.iter_content(65536):
                        buf.extend(chunk)
                        if len(buf) > 25 * 1024 * 1024:
                            raise ValueError("Response exceeds 25 MiB limit")
                    return bytes(buf)
            except (requests.ConnectionError, requests.Timeout):
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)

    def page(self, url):
        host = urlsplit(url).netloc
        if host not in self.rules:
            self.rules[host] = Robots(self.get(f"https://{host}/robots.txt").decode())
        if not self.rules[host].allows(url):
            raise PermissionError(f"robots.txt disallows {url}")
        return self.get(url).decode("utf-8")


def ensure_models(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, url in MODEL_URLS.items():
        path = folder / name
        if path.exists():
            continue
        print(f"Downloading {name}", flush=True)
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            tmp = path.with_suffix(".partial")
            with tmp.open("wb") as f:
                for chunk in r.iter_content(1024 * 1024):
                    f.write(chunk)
            tmp.replace(path)


def letterbox(rgb, size=640):
    h, w = rgb.shape[:2]
    ratio = min(size / w, size / h)
    rw, rh = round(w * ratio), round(h * ratio)
    left, top = (size-rw)//2, (size-rh)//2
    padded = np.full((size, size, 3), 114, np.uint8)
    padded[top:top+rh, left:left+rw] = cv2.resize(rgb, (rw, rh))
    return np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32) / 255, ratio, left, top


class Vision:
    def __init__(self, folder):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.cars = ort.InferenceSession(str(folder / "cars.onnx"), options, providers=["CPUExecutionProvider"])
        self.plates = ort.InferenceSession(str(folder / "plates.onnx"), options, providers=["CPUExecutionProvider"])
        self.ocr = LicensePlateRecognizer(onnx_model_path=folder / "ocr.onnx", plate_config_path=folder / "ocr.yaml",
                                          device="cpu", sess_options=options)

    def detect(self, rgb, plate=False):
        tensor, ratio, left, top = letterbox(rgb)
        session = self.plates if plate else self.cars
        pred = session.run(None, {session.get_inputs()[0].name: tensor})[0][0]
        detections = []
        if plate:
            pred = pred.T
            pred = pred[pred[:, 4] >= THRESHOLDS["plate_confidence"]]
            if not len(pred):
                return []
            xywh = pred[:, :4].copy()
            xywh[:, :2] -= xywh[:, 2:] / 2
            indexes = cv2.dnn.NMSBoxes(xywh.tolist(), pred[:, 4].tolist(), THRESHOLDS["plate_confidence"], .45)
            rows = [(xywh[i, 0], xywh[i, 1], xywh[i, 0]+xywh[i, 2], xywh[i, 1]+xywh[i, 3], pred[i, 4])
                    for i in np.asarray(indexes).reshape(-1)]
        else:
            # COCO car class = 2. Vans misclassified as trucks are conservatively excluded.
            rows = [x[:5] for x in pred if x[4] >= THRESHOLDS["car_confidence"] and int(x[5]) == 2]
        h, w = rgb.shape[:2]
        for x1, y1, x2, y2, conf in rows:
            box = [int(np.clip((x1-left)/ratio, 0, w)), int(np.clip((y1-top)/ratio, 0, h)),
                   int(np.clip((x2-left)/ratio, 0, w)), int(np.clip((y2-top)/ratio, 0, h))]
            detections.append((box, float(conf)))
        return detections

    def check(self, rgb):
        cars = self.detect(rgb)
        if not cars:
            return "no_car_detected", {}
        plates = self.detect(rgb, plate=True)
        if not plates:
            return "no_plate_detected", {}
        last_reason = "plate_outside_car"
        for box, conf in sorted(plates, key=lambda p:p[1], reverse=True):
            x1, y1, x2, y2 = box
            cx, cy = (x1+x2)/2, (y1+y2)/2
            if not any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b, _ in cars):
                continue
            if x2-x1 < THRESHOLDS["plate_min_width"] or y2-y1 < THRESHOLDS["plate_min_height"]:
                last_reason = "plate_too_small"
                continue
            crop = rgb[y1:y2, x1:x2]
            prediction = self.ocr.run(crop, return_confidence=True)[0]
            text = prediction.plate.strip()
            probs = np.asarray(prediction.char_probs)[:len(text)]
            confidence = float(probs.mean()) if len(probs) else 0
            # OCR is used only as a visibility proxy. Plate strings are never logged.
            if not plausible_plate(text, confidence):
                last_reason = "plate_obscured_or_unreadable"
                continue
            return "accepted", dict(plate_box=box, plate_confidence=round(conf, 4),
                                     ocr_confidence=round(confidence, 4), car_confidence=round(max(c for _, c in cars), 4))
        return last_reason, {}


def quality(image):
    w, h = image.size
    details = dict(width=w, height=h)
    if min(w,h) < THRESHOLDS["min_short_side"] or max(w,h) < THRESHOLDS["min_long_side"]:
        return "tiny_image", details
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    ratio = min(1, 800/max(w,h))
    gray = cv2.resize(gray, (round(w*ratio), round(h*ratio)))
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    details["blur_score"] = round(blur, 2)
    if blur < THRESHOLDS["blur_laplacian"]:
        return "blurry_image", details
    return None, details


class Collection:
    def __init__(self, root):
        self.root = root
        self.raw = root / "data/raw"
        self.logs = root / "logs"
        self.raw.mkdir(parents=True, exist_ok=True)
        self.logs.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.logs / "collection.sqlite")
        self.db.row_factory = sqlite3.Row
        self.db.executescript('''
          CREATE TABLE IF NOT EXISTS images (
            id TEXT PRIMARY KEY, source TEXT, listing_id TEXT, listing_url TEXT, image_url TEXT,
            discovered_at TEXT, processed_at TEXT, downloaded INTEGER DEFAULT 0,
            status TEXT, reason TEXT, filename TEXT, sha256 TEXT, phash TEXT, details TEXT);
          CREATE TABLE IF NOT EXISTS pages (source TEXT, page INTEGER, url TEXT, checked_at TEXT,
            candidates INTEGER, error TEXT, PRIMARY KEY(source,page));
          CREATE TABLE IF NOT EXISTS reviews (id TEXT, reviewed_at TEXT, action TEXT, reason TEXT);
        ''')
        self.sha = {r["sha256"]:r["id"] for r in self.db.execute("SELECT id,sha256 FROM images WHERE sha256 IS NOT NULL")}
        self.hashes = [(int(r["phash"],16), r["id"]) for r in self.db.execute("SELECT id,phash FROM images WHERE status='accepted'")]

    def count(self):
        return self.db.execute("SELECT COUNT(*) FROM images WHERE status='accepted'").fetchone()[0]

    def add_page(self, source, page, url, candidates, error=None):
        with self.db:
            for c in candidates:
                self.db.execute("INSERT OR IGNORE INTO images(id,source,listing_id,listing_url,image_url,discovered_at) VALUES(?,?,?,?,?,?)",
                                (image_key(c["image_url"]), c["source"], c["listing_id"], c["listing_url"], c["image_url"], now()))
            self.db.execute("INSERT OR REPLACE INTO pages VALUES(?,?,?,?,?,?)", (source,page,url,now(),len(candidates),error))

    def process(self, row, payload, error, vision):
        downloaded = payload is not None
        sha = phash = filename = None
        info = {}
        reason = "download_error"
        if error:
            info["error"] = error
        if downloaded:
            sha = hashlib.sha256(payload).hexdigest()
            if sha in self.sha:
                reason, info = "exact_duplicate", {"duplicate_of":self.sha[sha]}
            else:
                self.sha[sha] = row["id"]
                try:
                    with Image.open(io.BytesIO(payload)) as img:
                        if img.width * img.height > 40_000_000:
                            raise ValueError("Image exceeds 40 megapixels")
                        img.load()
                        image = ImageOps.exif_transpose(img).convert("RGB")
                    reason, info = quality(image)
                    if reason is None:
                        phash = str(imagehash.phash(image))
                        match = next((key for h,key in self.hashes if (h ^ int(phash,16)).bit_count() <= THRESHOLDS["phash_distance"]), None)
                        if match:
                            reason = "near_duplicate"
                            info["duplicate_of"] = match
                        else:
                            reason, more = vision.check(np.asarray(image))
                            info.update(more)
                            if reason == "accepted":
                                filename = f"{row['source']}_{row['id']}.jpg"
                                tmp = self.raw / (filename + ".tmp")
                                image.save(tmp, format="JPEG", quality=95, subsampling=0)
                                tmp.replace(self.raw / filename)
                                self.hashes.append((int(phash,16), row["id"]))
                except (OSError, ValueError, Image.DecompressionBombError) as exc:
                    reason = "corrupt_image"
                    info["error"] = str(exc)
        status = "accepted" if reason == "accepted" else "rejected" if downloaded else "failed"
        info['filter_version']='2-visible-plate-ocr'
        with self.db:
            self.db.execute("UPDATE images SET processed_at=?,downloaded=?,status=?,reason=?,filename=?,sha256=?,phash=?,details=? WHERE id=?",
                            (now(), int(downloaded),status,reason,filename,sha,phash,json.dumps(info),row["id"]))

    def report(self, target, requested_range=None):
        rows = [dict(r) for r in self.db.execute("SELECT * FROM images ORDER BY discovered_at,id")]
        counts = Counter(r["reason"] for r in rows if r["status"])
        downloaded = sum(r["downloaded"] for r in rows)
        accepted = counts.get("accepted",0)
        rejected = sum(r["downloaded"] and r["status"] != "accepted" for r in rows)
        report = dict(updated_at_utc=now(), target=target, target_reached=accepted>=target,
                      unique_discovered=len(rows), photos_downloaded_before=downloaded,
                      photos_removed=rejected, photos_kept_after=accepted,
                      download_failures=counts.get("download_error",0),
                      pending=sum(r["status"] is None for r in rows),
                      removal_reasons={k:v for k,v in counts.items() if k not in ("accepted","download_error")},
                      thresholds=THRESHOLDS, sources={},
                      validation="Automated car, plate and OCR visibility checks; see reviews for manual audit. OCR is not ground truth.")
        reviewed_ids={r[0] for r in self.db.execute("SELECT DISTINCT id FROM reviews WHERE action='keep'")}
        accepted_ids={r['id'] for r in rows if r['status']=='accepted'}
        report['visual_reviewed_accepted']=len(reviewed_ids & accepted_ids)
        report['unreviewed_accepted']=len(accepted_ids-reviewed_ids)
        if requested_range:
            low, high = requested_range
            report['requested_range'] = dict(minimum=low, maximum=high)
            report['within_requested_range'] = low <= accepted <= high
        for source in SOURCES:
            subset = [r for r in rows if r["source"] == source]
            report["sources"][source] = dict(downloaded=sum(r["downloaded"] for r in subset),
                                             accepted=sum(r["status"]=="accepted" for r in subset),
                                             removed=sum(r["status"]=="rejected" for r in subset))
        assert downloaded == accepted + rejected
        (self.logs / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        for name, selected in [("collection_log.csv",rows), ("manifest.csv",[r for r in rows if r["status"]=="accepted"])]:
            with (self.logs/name).open("w",newline="",encoding="utf-8-sig") as f:
                writer=csv.DictWriter(f, fieldnames=rows[0].keys() if rows else ["id","source","status"])
                writer.writeheader();writer.writerows(selected)
        lines = ["CAR PHOTO COLLECTION LOG", "", f"Updated (UTC): {report['updated_at_utc']}",
                 f"Target: {target}", f"Downloaded before cleaning: {downloaded}",
                 f"Removed: {rejected}", f"Kept after cleaning: {accepted}",
                 f"Download failures (not included in before): {report['download_failures']}",
                 f"Discovered but not processed: {report['pending']}", "", "Removal reasons (first failing check):"]
        lines += [f"  {k}: {v}" for k,v in report["removal_reasons"].items()]
        lines += ["", "Per source:"] + [f"  {s}: {v}" for s,v in report["sources"].items()]
        lines += ["",report["validation"], "", "Reconciliation: downloaded = removed + kept."]
        lines += [f"Accepted images visually reviewed: {report['visual_reviewed_accepted']}",
                  f"Accepted images awaiting visual review: {report['unreviewed_accepted']}"]
        if requested_range:
            lines += [f"Requested final range: {low}-{high}",
                      f"Within requested range: {report['within_requested_range']}"]
        (self.logs / "collection_report.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
        return report


def collect(args):
    ensure_models(args.root / "models")
    vision = Vision(args.root / "models")
    coll = Collection(args.root)
    http = Http(args.delay)
    processed = 0
    blocked = set()
    with (coll.logs/'runs.jsonl').open('a',encoding='utf-8') as f:
        f.write(json.dumps(dict(started_at_utc=now(),arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}))+'\n')
    def download(row):
        try:
            return row, http.get(row["image_url"],image=True), None
        except Exception as exc:
            return row, None, f"{type(exc).__name__}: {exc}"
    try:
        # OLX limits each result set. Continue through observed car subcategories.
        olx_seeds = [SOURCES['olx']]
        seed_file=coll.logs/'olx_category_seeds.json'
        if seed_file.exists():
            olx_seeds=json.loads(seed_file.read_text(encoding='utf-8'))
        elif 'olx' in args.sources and args.max_pages > 25:
            seed_html = http.page(SOURCES['olx'])
            for anchor in BeautifulSoup(seed_html, 'html.parser').select('a[href]'):
                url = urljoin(SOURCES['olx'], anchor['href'])
                path = urlsplit(url).path
                if urlsplit(url).netloc == 'www.olx.uz' and re.fullmatch(r'/transport/legkovye-avtomobili/[^/]+/',path):
                    if url not in olx_seeds:
                        olx_seeds.append(url)
            seed_file.write_text(json.dumps(olx_seeds,indent=2),encoding='utf-8')
        for page in range(args.start_page, args.max_pages+1):
            for source in args.sources:
                if source in blocked or coll.count() >= args.target:
                    continue
                if source=='olx' and args.olx_categories:
                    seed_index=(page-1)//25
                    if seed_index>=len(olx_seeds) or urlsplit(olx_seeds[seed_index]).path.rstrip('/').split('/')[-1] not in args.olx_categories:
                        continue
                prev = coll.db.execute("SELECT error FROM pages WHERE source=? AND page=?",(source,page)).fetchone()
                if prev is None or prev["error"]:
                    if source == 'olx':
                        seed_index, page_index = divmod(page-1,25)
                        if seed_index >= len(olx_seeds):
                            blocked.add(source)
                            continue
                        url = olx_seeds[seed_index] + (f'?page={page_index+1}' if page_index else '')
                    else:
                        url = SOURCES[source] + (f"?page={page}" if page>1 else "")
                    try:
                        candidates = extract_candidates(source, http.page(url))
                        if args.photos_per_listing:
                            seen = Counter()
                            selected = []
                            for candidate in candidates:
                                seen[candidate['listing_id']] += 1
                                if seen[candidate['listing_id']] <= args.photos_per_listing:
                                    selected.append(candidate)
                            candidates = selected
                        coll.add_page(source,page,url,candidates)
                        print(f"{source} page {page}: {len(candidates)} photo URLs",flush=True)
                    except Exception as exc:
                        coll.add_page(source,page,url,[],f"{type(exc).__name__}: {exc}")
                        print(f"Stopped {source}: {exc}",flush=True)
                        blocked.add(source)
                        continue
                pending = [dict(r) for r in coll.db.execute("SELECT * FROM images WHERE status IS NULL AND source=?",(source,))]
                # Bounded prefetch overlaps network transfer and CPU filtering.
                with ThreadPoolExecutor(max_workers=args.workers) as executor:
                    iterator = iter(pending)
                    futures = set()
                    exhausted = False
                    consecutive_errors = 0
                    while futures or not exhausted:
                        while not exhausted and len(futures)<args.workers*2:
                            if coll.count()>=args.target or processed+len(futures)>=args.max_images or source in blocked or (coll.logs/'STOP').exists():
                                exhausted=True
                                break
                            row = next(iterator,None)
                            if row is None:
                                exhausted=True
                                break
                            futures.add(executor.submit(download,row))
                        if not futures:
                            break
                        done,futures=wait(futures,return_when=FIRST_COMPLETED)
                        for future in done:
                            row,payload,error=future.result()
                            coll.process(row,payload,error,vision)
                            processed += 1
                            consecutive_errors = consecutive_errors+1 if error else 0
                            if error and ("HTTP 403" in error or "HTTP 429" in error):
                                blocked.add(source)
                            if consecutive_errors>=args.workers:
                                blocked.add(source)
                            if processed % 60 == 0:
                                r=coll.report(args.target)
                                print(f"Downloaded {r['photos_downloaded_before']}; kept {r['photos_kept_after']}; removed {r['photos_removed']}",flush=True)
                coll.report(args.target)
            if coll.count() >= args.target or processed >= args.max_images or len(blocked)==len(args.sources) or (coll.logs/'STOP').exists():
                break
    except KeyboardInterrupt:
        print("Interrupted; progress saved. Run the same command to resume.",flush=True)
    finally:
        r=coll.report(args.target)
        print(json.dumps(r,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--target",type=int,default=750)
    parser.add_argument("--sources",nargs="+",choices=list(SOURCES),default=list(SOURCES))
    parser.add_argument("--max-pages",type=int,default=100)
    parser.add_argument("--olx-categories",nargs='+',help="Only selected observed category slugs, e.g. daewoo chevrolet vaz; use --max-pages 2500 to include later seeds")
    parser.add_argument("--start-page",type=int,default=1,help="Resume discovery at this global page index (OLX: 25 pages per observed category)")
    parser.add_argument("--max-images",type=int,default=30000,help="Maximum new downloads this invocation")
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--photos-per-listing",type=int,default=0,help="0 downloads every exposed gallery photo; e.g. 3 samples the first three")
    parser.add_argument("--delay",type=float,default=.3,help="Minimum seconds between requests per image host")
    parser.add_argument("--report-only",action="store_true")
    args=parser.parse_args()
    if args.target<1 or args.workers<1 or args.delay<.1 or args.start_page<1 or args.max_pages<args.start_page or args.max_images<1 or args.photos_per_listing<0:
        parser.error("Positive limits required; minimum delay is 0.1 seconds")
    if args.report_only:
        print(json.dumps(Collection(args.root).report(args.target),indent=2))
    else:
        collect(args)


if __name__=="__main__":
    main()
