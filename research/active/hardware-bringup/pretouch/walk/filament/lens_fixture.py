"""Generate unlabelled VGA pixel fixtures, compress each once, crop locally.
Coordinates in cm. No photos, recordings, vendor calibration or hardware.
Each emitted line holds a synthetic frame with separate judging metadata.
"""
import base64
import io
import json
import sys

import numpy as np
from PIL import Image, ImageFilter

WIDTH, HEIGHT = 640, 480
CX, CY = 320, 240
CP, SP = np.cos(np.deg2rad(105)), np.sin(np.deg2rad(105))
Y, Z = np.cos(np.deg2rad(10)), 16 - np.sin(np.deg2rad(10))
FOCUS = 160 / np.tan(np.deg2rad(42))


def project(x, z, focal, fish):
    x0, t = x, 27.5 - Y
    y0 = CP * t - SP * (z - Z)
    depth = SP * t + CP * (z - Z)
    x0, y0 = x0 / depth, y0 / depth
    r = np.hypot(x0, y0)
    f = focal * np.arctan(r) / r if fish and r > 0 else focal
    return float(CX + f * x0), float(CY - f * y0)


def paint(image, focal, fish, x, z, diameter):
    u, v = project(x, z, focal, fish)
    a, b = max(0, int(u) - 48), min(WIDTH, int(u) + 49)
    c, d = max(0, int(v) - 48), min(HEIGHT, int(v) + 49)
    if a >= b or c >= d:
        return
    # Integrate the physical disk and backing over the pixel footprint,
    # including oblique viewing. Each patch lies on the horizontal plate.
    h, w = d - c, b - a
    i = (a + (np.arange(w * 3) + .5) / 3 - CX) / focal
    j = (CY - c - (np.arange(h * 3) + .5) / 3)[:, None] / focal
    if fish:
        theta = np.maximum(1e-9, np.hypot(i, j))
        scale = np.tan(theta) / theta
        i, j = i * scale, j * scale
    reach = (27.5 - Y) / (SP + CP * j)
    dsq = (reach * i - x) ** 2 + (Z + reach * (CP - SP * j) - z) ** 2
    bright = (dsq <= (.5 * diameter) ** 2).reshape(h, 3, w, 3).mean((1, 3))
    ink = (dsq <= diameter ** 2).reshape(h, 3, w, 3).mean((1, 3))
    image[c:d, a:b] = image[c:d, a:b] * (1 - ink) + ink * 22 + bright * 210


def source():
    rng = np.random.default_rng(77351)
    lens = [('horizontal', 320 / np.sqrt(3), False),
            ('diagonal', 400 / np.sqrt(3), False),
            ('equidistant', 400 / np.deg2rad(60), True)]
    for name, f, fish in lens:
        # Fixed before scoring. Geometric calibration of pixel density in
        # the central field. Never change crop based on current movement.
        calibrated = min(640, max(320, 8 * round(320 * f / FOCUS / 8)))
        for mm in (6, 9, 12, 15):
            for x in (-8, -4, 0, 4, 8):
                for yaw in (-25, 0, 25):
                    for k in range(6):
                        angle = np.deg2rad(yaw + rng.uniform(-1.5, 1.5))
                        centre = x + rng.uniform(-.24, .24)
                        points = [(centre + dx * np.cos(angle) + 10.5 * np.sin(angle),
                                   10.5 * np.cos(angle) - dx * np.sin(angle))
                                  for dx in (-7.5, 7.5)]
                        # One of every six frames has only one real marker.
                        visible = points[:1] if k == 5 else points
                        truth = [project(u, v, f, fish) for u, v in visible]
                        image = np.full((HEIGHT, WIDTH), 182, dtype=np.float32)
                        for u, v in visible:
                            paint(image, f, fish, u, v, mm / 10)
                        image += rng.normal(0, 6, image.shape)
                        frame = Image.fromarray(np.uint8(np.clip(image, 0, 255)))
                        frame = frame.filter(ImageFilter.GaussianBlur(.55 if k % 2 == 0 else 1.05))
                        jpg = io.BytesIO()
                        # These are illustrative Pillow JPEG settings. No
                        # numeric conversion from a camera quality flag.
                        frame.save(jpg, format='JPEG', quality=78 if k % 2 == 0 else 50)
                        jpg.seek(0)
                        gray = Image.open(jpg).convert('L')
                        for mode, width in [('full', 640), ('centre', 320), ('calibrated', calibrated)]:
                            w, h = width // 2, 3 * width // 8
                            a = gray.crop((CX - w, CY - h, CX + w, CY + h))
                            if width != 320:
                                a = a.resize((320, 240), Image.Resampling.BOX)
                            data = base64.b64encode(a.tobytes()).decode('ascii')
                            yield dict(lens=name, focal=f, fish=fish, mm=mm, cm=centre, width=width,
                                       mode=mode, truth=truth, pixels=data)


if __name__ == '__main__':
    for row in source():
        sys.stdout.write(json.dumps(row) + '\n')
