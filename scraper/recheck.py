"""Recheck OCR-rejected images after tuning, preserving original decisions."""
import json
from concurrent.futures import ThreadPoolExecutor
from collector import Collection, ROOT, Vision, Http, now


def main():
    coll=Collection(ROOT)
    vision=Vision(ROOT/'models')
    http=Http(.1)
    rows=[dict(r) for r in coll.db.execute("SELECT * FROM images WHERE reason='plate_obscured_or_unreadable'")
          if json.loads(r['details']).get('filter_version')!='2-visible-plate-ocr']
    def download(row):
        try:
            return row,http.get(row['image_url'],image=True),None
        except Exception as e:
            return row,None,str(e)
    recovered=0
    with (coll.logs/'recheck_history.jsonl').open('a',encoding='utf-8') as history:
        with ThreadPoolExecutor(max_workers=24) as pool:
            for i,(row,payload,error) in enumerate(pool.map(download,rows),1):
                history.write(json.dumps(dict(rechecked_at_utc=now(),original_record=row,download_error=error))+'\n')
                history.flush()
                if payload is None:
                    continue
                if coll.sha.get(row['sha256'])==row['id']:
                    del coll.sha[row['sha256']]
                before=coll.count()
                coll.process(row,payload,None,vision)
                recovered+=coll.count()-before
                if i%30==0:
                    print(f'Rechecked {i}/{len(rows)}; recovered {recovered}',flush=True)
    coll.report(750)
    print(f'Rechecked {len(rows)}; recovered {recovered}',flush=True)


if __name__=='__main__':
    main()
