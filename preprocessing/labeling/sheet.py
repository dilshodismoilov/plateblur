"""Contact sheet: crop around box(es), red=pred, green=gt(optional). usage: sheet(items,out) items=[(img_path, [pred boxes], [gt boxes], label)]"""
import cv2, numpy as np
def tile(path, preds, gts, label, tw=240, th=110):
    im = cv2.imread(path); H, W = im.shape[:2]
    allb = preds + gts
    if allb:
        x1 = min(b[0] for b in allb); y1 = min(b[1] for b in allb); x2 = max(b[2] for b in allb); y2 = max(b[3] for b in allb)
        bw, bh = x2 - x1, y2 - y1
        px, py = 0.5 * bw + 10, max(1.2 * bh, 0.25 * bw) + 10
        cx1, cy1, cx2, cy2 = int(max(0, x1 - px)), int(max(0, y1 - py)), int(min(W, x2 + px)), int(min(H, y2 + py))
    else:
        cx1, cy1, cx2, cy2 = 0, 0, W, H
    for b in gts: cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 0), max(1, W // 400))
    for b in preds: cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255), max(1, W // 400))
    c = im[cy1:cy2, cx1:cx2]
    s = min(tw / c.shape[1], th / c.shape[0]); c = cv2.resize(c, (max(1, int(c.shape[1] * s)), max(1, int(c.shape[0] * s))))
    t = np.full((th + 16, tw, 3), 255, np.uint8); t[16:16 + c.shape[0], :c.shape[1]] = c
    cv2.putText(t, label, (2, 12), 0, 0.4, (200, 0, 200), 1)
    return t
def sheet(items, out, cols=6):
    tiles = [tile(*it) for it in items]
    while len(tiles) % cols: tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(out, np.vstack(rows))
