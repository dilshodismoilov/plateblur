import cv2, glob, os, json, sys
from combo import label2
from concurrent.futures import ProcessPoolExecutor
ROOT = 'C:/Users/User/Desktop/inha/AI/project/label_batches'
def work(f):
    img = cv2.imread(f)
    if img is None: return f, None
    H, W = img.shape[:2]
    return f, {'W': W, 'H': H, 'boxes': [[round(float(v), 1) for v in b] + [s, c] for b, s, c in label2(img)]}
if __name__ == '__main__':
    files = sorted(glob.glob(ROOT + '/member*/*.jpg'))
    res = {}
    with ProcessPoolExecutor(6) as ex:
        for f, r in ex.map(work, files, chunksize=4):
            res[os.path.relpath(f, ROOT).replace('\\', '/')] = r
    json.dump(res, open('all.json', 'w'))
    n0 = sum(1 for r in res.values() if r and not r['boxes'])
    print(len(res), 'images,', n0, 'with no plate found,', sum(len(r['boxes']) for r in res.values() if r), 'boxes')
