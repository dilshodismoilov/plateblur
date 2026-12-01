"""Verify the delivered JPEG folder against the accepted manifest."""
import hashlib
import json
from pathlib import Path

from PIL import Image
from collector import Collection, ROOT, THRESHOLDS, now


def audit(root=ROOT):
    coll=Collection(root)
    rows=list(coll.db.execute("SELECT * FROM images WHERE status='accepted'"))
    expected={r['filename'] for r in rows}
    actual={p.name for p in coll.raw.iterdir() if p.is_file()}
    errors=[]
    if actual != expected:
        errors.append(dict(missing=sorted(expected-actual),unexpected=sorted(actual-expected)))
    hashes={}
    checksums=[]
    for row in rows:
        path=coll.raw/row['filename']
        if not path.exists():
            continue
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in hashes:
            errors.append(dict(duplicate_files=[path.name,hashes[digest]]))
        hashes[digest]=path.name
        checksums.append(f'{digest}  data/raw/{path.name}')
        try:
            with Image.open(path) as img:
                img.load()
                if img.format!='JPEG' or img.mode!='RGB':
                    errors.append(dict(file=path.name,error='Not an RGB JPEG'))
                if min(img.size)<THRESHOLDS['min_short_side'] or max(img.size)<THRESHOLDS['min_long_side']:
                    errors.append(dict(file=path.name,error='Too small'))
                if img.getexif():
                    errors.append(dict(file=path.name,error='EXIF remains'))
                details=json.loads(row['details'])
                if img.size!=(details['width'],details['height']):
                    errors.append(dict(file=path.name,error='Dimensions differ from log'))
        except OSError as exc:
            errors.append(dict(file=path.name,error=str(exc)))
    report=coll.report(700, requested_range=(700,800))
    result=dict(checked_at_utc=now(),accepted_records=len(rows),jpeg_files=len(actual),
                counts_reconcile=report['photos_downloaded_before']==report['photos_removed']+len(rows),
                all_files_valid=not errors,errors=errors)
    (coll.logs/'integrity_audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    (coll.logs/'images.sha256').write_text('\n'.join(checksums)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))
    return not errors


if __name__=='__main__':
    raise SystemExit(0 if audit() else 1)
