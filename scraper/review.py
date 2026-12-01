"""Build contact sheets; record manual exclusions without deleting originals."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps
from collector import Collection, ROOT, now


def sheets(coll, size=40):
    rows=list(coll.db.execute("SELECT * FROM images WHERE status='accepted' ORDER BY processed_at,id"))
    folder=coll.root/'review'
    folder.mkdir(exist_ok=True)
    old_index=json.loads((folder/'index.json').read_text(encoding='utf-8')) if (folder/'index.json').exists() else []
    index=[]
    for start in range(0,len(rows),size):
        segment=rows[start:start+size]
        old_segment=old_index[start:start+size]
        if len(segment)==size and [r['id'] for r in segment]==[r['id'] for r in old_segment] and (folder/f'sheet_{start//size+1:03}.jpg').exists():
            index.extend(old_segment)
            continue
        page=Image.new('RGB',(1500,((size+4)//5)*210),'#f1f4f7')
        draw=ImageDraw.Draw(page)
        for offset,row in enumerate(segment):
            x,y=(offset%5)*300,(offset//5)*210
            with Image.open(coll.raw/row['filename']) as original:
                thumb=ImageOps.contain(original,(294,145))
                page.paste(thumb,(x+(300-thumb.width)//2,y))
                box=json.loads(row['details']).get('plate_box')
                if box:
                    plate=ImageOps.contain(original.crop(box),(270,40))
                    page.paste(plate,(x+(300-plate.width)//2,y+146))
            draw.text((x+5,y+190),f"{start+offset+1:04} {row['source']} {row['id'][:12]}",fill='#14263a')
            index.append(dict(number=start+offset+1,id=row['id'],filename=row['filename']))
        page.save(folder/f'sheet_{start//size+1:03}.jpg',quality=94)
    (folder/'index.json').write_text(json.dumps(index,indent=2),encoding='utf-8')
    expected_sheets={f'sheet_{i:03}.jpg' for i in range(1,(len(rows)+size-1)//size+1)}
    for stale in folder.glob('sheet_*.jpg'):
        if stale.name not in expected_sheets:
            stale.unlink()
    print(f"Built {(len(rows)+size-1)//size} sheets for {len(rows)} images in {folder}")


def reject(coll, ids, reason):
    folder=coll.root/'data/review_rejected'
    folder.mkdir(exist_ok=True)
    for key in ids:
        row=coll.db.execute("SELECT * FROM images WHERE id=? AND status='accepted'",(key,)).fetchone()
        if row is None:
            raise ValueError(f'Not an accepted image: {key}')
        src=coll.raw/row['filename']
        src.replace(folder/row['filename'])
        with coll.db:
            coll.db.execute("UPDATE images SET status='rejected',reason=? WHERE id=?",('manual_'+reason,key))
            coll.db.execute("INSERT INTO reviews VALUES(?,?,?,?)",(key,now(),'reject',reason))
    coll.report(750)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--reject',nargs='+',help='Full image IDs from review/index.json')
    p.add_argument('--reason',default='plate_obscured')
    args=p.parse_args()
    coll=Collection(args.root)
    if args.reject:
        reject(coll,args.reject,args.reason)
    sheets(coll)
