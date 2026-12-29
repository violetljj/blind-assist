"""Offline geometry for the two-dot VGA JPEG bench. No device access.
Inputs are bytes or paths to images. The fitting step alone takes a ruler
reading and a known yaw per calibration image. No lens metadata is read.
"""
import argparse
import io
import json
import math
import os
import sys
from pathlib import Path

for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
from PIL import Image

# Nominal paper fixture, cm. The pivot lies 10.5 cm BEHIND the midpoint.
# Upward lens sits 1 cm above the chest lens on the same tilted bracket.
HALF, ARM = 7.5, 10.5
CP, SP = math.cos(math.radians(105)), math.sin(math.radians(105))
HEIGHT = 27.5 - math.cos(math.radians(10))
CAM_Z = 16 - math.sin(math.radians(10))


def dark_boxes(gray):
    """4-connected components as overlapping horizontal runs."""
    dark = np.pad(gray < 103, ((0, 0), (1, 1)))
    rows, edges = np.where(dark[:, 1:] != dark[:, :-1])
    if len(edges) > 48000:
        return  # texture with too many transitions for a plain paper bench
    parent, boxes = [], []
    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    prev, cur, row, index = [], [], -2, 0
    for j in range(0, len(edges), 2):
        y, x, stop = int(rows[j]), int(edges[j]), int(edges[j + 1])
        if y != row:
            prev, cur, row, index = cur if y == row+1 else [], [], y, 0
        while index < len(prev) and prev[index][1] <= x:
            index += 1
        i, k = len(parent), index
        parent.append(i)
        boxes.append((x, y, stop, y+1, stop-x))
        while k < len(prev) and prev[k][0] < stop:
            parent[root(prev[k][2])] = i
            k += 1
        cur.append((x, stop, i))
    groups = {}
    for j, (x, y, x1, y1, n) in enumerate(boxes):
        k = root(j)
        a,b,c,d,s = groups.get(k,(x,y,x1,y1,0))
        groups[k] = min(a,x), min(b,y), max(c,x1), max(d,y1), s+n
    yield from groups.values()


def dots(source):
    """Find black annuli with a clear bright core. No scale from a lens."""
    with Image.open(io.BytesIO(source) if isinstance(source, bytes) else source) as im:
        if im.size != (640,480) or im.format != 'JPEG':
            raise ValueError('Expected one unrotated 640x480 JPEG')
        a = np.asarray(im.convert('L'))
    points = []
    for x,y,b,d,n in dark_boxes(a):
        w,h = b-x,d-y
        if not (5 <= min(w,h) and max(w,h) <= 62 and .47 < w/h < 2.1
                and x > 0 and y > 0 and b < 640 and d < 480 and .31 < n/(w*h) < .77):
            continue
        patch = a[y:d,x:b].astype(float)
        dx,dy = np.arange(w)+.5-w/2,(np.arange(h)+.5-h/2)[:,None]
        r2 = (2*dx/w)**2 + (2*dy/h)**2
        rim = np.mean(patch[(r2>=.39)&(r2<.82)])
        core = np.mean(patch[r2<=.14])
        if not (rim < 103 and core-rim > 53):
            continue
        weight = np.maximum(patch-(91+rim*.3),0)*(r2<.52)
        if weight.sum() <= 65:
            continue
        u = x+w/2 + np.sum(weight*dx)/weight.sum()
        v = y+h/2 + np.sum(weight*dy)/weight.sum()
        points.append((float(u),float(v)))
    return sorted(points)


def target(cm, yaw):
    angle = math.radians(yaw)
    return [(cm+dx*math.cos(angle)+ARM*math.sin(angle),
             ARM*math.cos(angle)-dx*math.sin(angle)) for dx in (-HALF,HALF)]


def ideal(x,z):
    d = SP*HEIGHT+CP*(z-CAM_Z)
    return complex(x, SP*(z-CAM_Z)-CP*HEIGHT) / d

def estimate(shots, force_flat=False):
    """Match known plate points to pixels via a 2-D similarity and a
    bounded radial term. Collinear slides alone cannot identify full intrinsics.
    """
    samples, rejected, coords = [], [], set()
    for index,(x,yaw,frame) in enumerate(shots):
        x, yaw = float(x), float(yaw)
        if not (abs(x)<=12 and abs(yaw)<=32):
            raise ValueError('Bad calibration pose in cm, degrees')
        pair = dots(frame)
        if len(pair) != 2:
            rejected.append(index)
            continue
        coords.add((x,yaw))
        samples.extend((ideal(*q),complex(*p)) for q,p in zip(target(x,yaw),pair))
    if (0,0) not in coords:
        raise ValueError('Need a usable centred, unturned pair')
    multi = len(coords)>1
    slides = [x for x,yaw in coords if yaw==0]
    if multi and (min(slides)>-4 or max(slides)<4):
        raise ValueError('Need matched left and right slides of 4 cm or more')
    if not multi and len(shots)>1 and rejected:
        raise ValueError('Insufficient valid calibration coverage')
    z, pixels = (np.asarray(v) for v in zip(*samples))
    fish = z*np.arctan(abs(z))/np.maximum(1e-9,abs(z))
    # At least three distinct placements and both sides are needed before
    # attempting to separate central scale from radial compression.
    candidates=[0] if force_flat or not multi else np.linspace(0,1,101)
    best=None
    for mix in candidates:
        a=z+mix*(fish-z)
        u=a-a.mean()
        scale=np.vdot(u,pixels)/np.vdot(u,u)
        origin=pixels.mean()-scale*a.mean()
        err=abs(scale*a+origin-pixels)
        loss=np.mean(err*err)
        if best is None or loss < best[0]:
            best=loss,scale,origin,float(mix),float(err.max())
    loss,scale,o,mix,worst=best
    focal=abs(scale)
    roll=math.degrees(np.angle(scale))
    if not (95<=focal<=760 and abs(roll)<15 and abs(o-320-240j)<98
            and math.sqrt(loss)<3 and worst<6):
        raise ValueError('Inconsistent paper fit. Check poses, mirror, framing, and dot spacing')
    return dict(version=1,fit='slide' if multi else 'one-position',
        focal_px=float(focal),centre_px=[float(o.real),float(o.imag)],roll_deg=roll,
        radial=mix,rms_px=math.sqrt(loss),worst_px=worst,accepted=len(samples)//2,
        rejected=rejected,limits_cm=[min(slides),max(slides)])


def unproject(model, point):
    o=complex(*model['centre_px'])
    f,q=model['focal_px'],model['radial']
    angle=math.radians(model['roll_deg'])
    if (model['version']!=1 or not 95<=f<=760 or not 0<=q<=1 or
            not abs(angle)<.27 or not abs(o-320-240j)<98):
        raise ValueError('Bad calibration')
    z=(complex(*point)-o)/complex(f*math.cos(angle),f*math.sin(angle))
    # Invert (1-q)*r + q*atan(r), monotonic on the valid calibration plane.
    r=d=abs(z)
    for _ in range(7):
        if r>1.45:
            return None
        r-=((1-q)*r+q*math.atan(r)-d)/(1-q+q/(1+r*r))
    z*=r/d if d else 1
    t=HEIGHT/(SP-CP*z.imag)
    return z.real*t, CAM_Z+(CP+SP*z.imag)*t


def pose(model, pixels):
    if len(pixels)!=2:
        return dict(ok=False,reason='need-two',count=len(pixels))
    a,b=[unproject(model,p) for p in sorted(pixels)]
    if a is None or b is None:
        return dict(ok=False,reason='outside')
    dx,dz=b[0]-a[0],b[1]-a[1]
    yaw=math.atan2(-dz,dx)
    cm=(a[0]+b[0])/2-ARM*math.sin(yaw)
    residual=(a[1]+b[1])/2-ARM*math.cos(yaw)
    span=math.hypot(dx,dz)
    if abs(span-2*HALF)>2 or abs(residual)>2 or abs(cm)>12 or abs(yaw)>math.radians(40):
        return dict(ok=False,reason='geometry',span_cm=span,front_error_cm=residual)
    return dict(ok=True,cm=cm,yaw_deg=math.degrees(yaw),span_cm=span,
                front_error_cm=residual)

def main(argv):
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='cmd',required=True)
    train=commands.add_parser('fit',help='Fit once on known paper positions')
    train.add_argument('--shot',action='append',nargs=3,required=True,metavar=('CM','DEG','JPEG'))
    for task in ('read','inspect'):
        read=commands.add_parser(task)
        if task=='read':
            read.add_argument('model',type=Path)
        read.add_argument('jpeg',nargs='+',type=Path)
    opt=parser.parse_args(argv)
    if opt.cmd=='fit':
        print(json.dumps(estimate(opt.shot),allow_nan=False))
        return
    model=json.loads(opt.model.read_text(encoding='utf-8-sig')) if opt.cmd=='read' else None
    for path in opt.jpeg:
        try:
            pixels=dots(path)
            value=pose(model,pixels) if model is not None else dict(ok=len(pixels)==2)
            value.update(pixels=pixels)
        except (ValueError,OSError) as err:
            value=dict(ok=False,reason=str(err))
        print(json.dumps(dict(file=str(path),**value),allow_nan=False))


if __name__=='__main__':
    try:
        main(sys.argv[1:])
    except (ValueError,KeyError,TypeError,OSError) as err:
        sys.exit('fit-lens: '+str(err))
