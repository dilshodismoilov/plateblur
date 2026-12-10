"""View and edit plate boxes on every photo.

Mouse:
  drag a corner or edge      resize the box
  drag inside a box          move the box
  drag on empty space        draw a new box
  right-click a box          delete it
Keys:
  D / Right arrow   next photo (saves changes)
  A / Left arrow    previous photo (saves changes)
  X / Delete        delete the selected box
  R                 undo all changes on this photo
  Q / Esc           save and quit

Run from the AI/project folder:
  py view_labels.py          start at photo 1
  py view_labels.py 120      start at photo 120

The first time you run it, a copy of all labels is saved to labels_backup/.
"""
import glob
import os
import shutil
import sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
IMAGES = sorted(glob.glob(os.path.join(HERE, "label_batches", "member*", "*.jpg")))
LABELS = os.path.join(HERE, "labels")
BACKUP = os.path.join(HERE, "labels_backup")
WIN = "PlateBlur labels"
MAX_SIDE = 900
GRAB = 8  # pixels on screen for grabbing a corner/edge


class Editor:
    def __init__(self):
        self.i = 0
        self.boxes = []      # [x1, y1, x2, y2] in original-image pixels
        self.sel = -1
        self.drag = None     # (mode, box index, start point, original box)
        self.dirty = False

    # ---------- files ----------
    def label_path(self):
        name = os.path.splitext(os.path.basename(IMAGES[self.i]))[0]
        return os.path.join(LABELS, name + ".txt")

    def load(self, i):
        self.i = i % len(IMAGES)
        self.img = cv2.imread(IMAGES[self.i])
        self.H, self.W = self.img.shape[:2]
        self.s = MAX_SIDE / max(self.H, self.W)
        self.boxes, self.sel, self.drag, self.dirty = [], -1, None, False
        p = self.label_path()
        if os.path.exists(p):
            for line in open(p):
                t = line.split()
                if len(t) != 5:
                    continue
                _, x, y, w, h = map(float, t)
                self.boxes.append([(x - w / 2) * self.W, (y - h / 2) * self.H,
                                   (x + w / 2) * self.W, (y + h / 2) * self.H])

    def save(self):
        if not self.dirty:
            return
        lines = []
        for x1, y1, x2, y2 in self.boxes:
            x1, x2 = sorted((max(0, min(self.W, x1)), max(0, min(self.W, x2))))
            y1, y2 = sorted((max(0, min(self.H, y1)), max(0, min(self.H, y2))))
            if x2 - x1 < 3 or y2 - y1 < 3:
                continue
            lines.append(f"0 {(x1 + x2) / 2 / self.W:.6f} {(y1 + y2) / 2 / self.H:.6f} "
                         f"{(x2 - x1) / self.W:.6f} {(y2 - y1) / self.H:.6f}")
        with open(self.label_path(), "w") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
        self.dirty = False

    # ---------- mouse ----------
    def hit(self, px, py):
        """Return (mode, index): mode is a corner/edge code, 'move', or None."""
        g = GRAB / self.s
        for k in range(len(self.boxes) - 1, -1, -1):
            x1, y1, x2, y2 = self.boxes[k]
            nl, nr = abs(px - x1) < g, abs(px - x2) < g
            nt, nb = abs(py - y1) < g, abs(py - y2) < g
            iny = y1 - g < py < y2 + g
            inx = x1 - g < px < x2 + g
            mode = ""
            if nt and inx: mode += "t"
            if nb and inx: mode += "b"
            if nl and iny: mode += "l"
            if nr and iny: mode += "r"
            if mode:
                return mode, k
            if x1 < px < x2 and y1 < py < y2:
                return "move", k
        return None, -1

    def on_mouse(self, ev, x, y, flags, _):
        px, py = x / self.s, y / self.s
        if ev == cv2.EVENT_LBUTTONDOWN:
            mode, k = self.hit(px, py)
            if mode is None:
                self.boxes.append([px, py, px, py])
                k, mode = len(self.boxes) - 1, "br"
            self.sel = k
            self.drag = (mode, k, (px, py), list(self.boxes[k]))
        elif ev == cv2.EVENT_MOUSEMOVE and self.drag:
            mode, k, (sx, sy), ob = self.drag
            b = self.boxes[k]
            if mode == "move":
                dx, dy = px - sx, py - sy
                b[:] = [ob[0] + dx, ob[1] + dy, ob[2] + dx, ob[3] + dy]
            else:
                if "l" in mode: b[0] = px
                if "r" in mode: b[2] = px
                if "t" in mode: b[1] = py
                if "b" in mode: b[3] = py
            self.dirty = True
        elif ev == cv2.EVENT_LBUTTONUP and self.drag:
            k = self.drag[1]
            b = self.boxes[k]
            b[0], b[2] = sorted((b[0], b[2]))
            b[1], b[3] = sorted((b[1], b[3]))
            if (b[2] - b[0]) * self.s < 4 or (b[3] - b[1]) * self.s < 4:
                self.boxes.pop(k)    # a click without dragging: no tiny box
                self.sel = -1
            self.drag = None
        elif ev == cv2.EVENT_RBUTTONDOWN:
            mode, k = self.hit(px, py)
            if k >= 0:
                self.boxes.pop(k)
                self.sel, self.dirty = -1, True

    # ---------- drawing ----------
    def render(self):
        s = self.s
        img = cv2.resize(self.img, (int(self.W * s), int(self.H * s)))
        for k, (x1, y1, x2, y2) in enumerate(self.boxes):
            col = (0, 255, 0) if k == self.sel else (0, 0, 255)
            p1, p2 = (int(x1 * s), int(y1 * s)), (int(x2 * s), int(y2 * s))
            cv2.rectangle(img, p1, p2, col, 2)
            for cx, cy in ((p1[0], p1[1]), (p2[0], p1[1]), (p1[0], p2[1]), (p2[0], p2[1])):
                cv2.rectangle(img, (cx - 3, cy - 3), (cx + 3, cy + 3), col, -1)
        name = os.path.basename(IMAGES[self.i])
        text = f"{self.i + 1}/{len(IMAGES)}  {name}  plates: {len(self.boxes)}" + ("  *unsaved*" if self.dirty else "")
        cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
        cv2.putText(img, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        return img


def main():
    if not os.path.exists(BACKUP):
        shutil.copytree(LABELS, BACKUP)
        print("Backup of original labels saved to", BACKUP)
    ed = Editor()
    ed.load(int(sys.argv[1]) - 1 if len(sys.argv) > 1 else 0)
    cv2.namedWindow(WIN)
    cv2.setMouseCallback(WIN, ed.on_mouse)
    while True:
        cv2.imshow(WIN, ed.render())
        k = cv2.waitKeyEx(20)
        if k == -1:
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                ed.save()
                break
            continue
        if k in (ord("q"), 27):
            ed.save()
            break
        if k in (ord("d"), 2555904):          # D or right arrow
            ed.save(); ed.load(ed.i + 1)
        elif k in (ord("a"), 2424832):        # A or left arrow
            ed.save(); ed.load(ed.i - 1)
        elif k in (ord("x"), 3014656) and ed.sel >= 0:   # X or Delete
            ed.boxes.pop(ed.sel); ed.sel, ed.dirty = -1, True
        elif k == ord("r"):
            ed.load(ed.i)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
