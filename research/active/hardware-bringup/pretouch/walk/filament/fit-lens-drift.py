"""What happens if a setup changes AFTER paper calibration?
Synthetic static JPEGs only. A paired disturbance study, no fitting on checks.
"""
import copy
import importlib.util
import json
import math
from pathlib import Path

spec=importlib.util.spec_from_file_location('bench',Path(__file__).with_name('fit-lens-bench.py'))
bench=importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)
fit,np=bench.fit,bench.np


def altered(cam,x,yaw,kind):
    other=copy.copy(cam)
    if kind=='lateral1':
        other.dx+=1
    elif kind=='closer2':
        other.height-=2
    elif kind=='zoom8':
        other.fx*=1.08
        other.fy*=1.08
    elif kind=='roll4':
        t=math.radians(4)
        c,s=math.cos(t),math.sin(t)
        other.basis=cam.basis @ np.array([[c,-s,0],[s,c,0],[0,0,1]])
    elif kind=='yaw5':
        t=math.radians(5)
        c,s=math.cos(t),math.sin(t)
        other.basis=np.array([[c,0,s],[0,1,0],[-s,0,c]]) @ cam.basis
    elif kind=='pivot':
        # Wrongly rotate around the midpoint of the two dots. The midpoint
        # stays at [x, 10.5], instead of [x + arm*sin, arm*cos].
        t=math.radians(yaw)
        other.cz-=10.5*(1-math.cos(t))
        x-=10.5*math.sin(t)
    elif kind!='same':
        raise ValueError(kind)
    return other,x


def drift():
    labels=['same','lateral1','closer2','zoom8','roll4','yaw5','pivot']
    data={k:bench.blank() for k in labels}
    angled={k:bench.blank() for k in labels}
    for tag,f in [('pin',183),('pin',248),('fish',372),('solid',401)]:
        seed=3026041+111*f
        cam=bench.Camera(tag,f,np.random.default_rng(seed),1)
        shots=bench.calibration(cam,seed+1,9)
        model=fit.estimate(shots[:5])
        rng=np.random.default_rng(seed+2)
        for x0 in [-6,0,6]:
            for yaw0 in [-25,0,25]:
                for _ in range(4):
                    x=x0+rng.uniform(-.24,.24)
                    yaw=yaw0+rng.uniform(-1,1)
                    image_seed=rng.integers(2**32)
                    for kind in labels:
                        camera,z=altered(cam,x,yaw,kind)
                        jpg=camera.jpeg(np.random.default_rng(image_seed),z,yaw)
                        out=fit.pose(model,fit.dots(jpg))
                        bench.score(data[kind],out,'pair',x,yaw)
                        if yaw0:
                            bench.score(angled[kind],out,'pair',x,yaw)
    return dict(calibrationGenerated=28,calibrationUsed=20,tests=1008,
                all={k:bench.digest(v) for k,v in data.items()},
                turns={k:bench.digest(v) for k,v in angled.items()})


if __name__=='__main__':
    print(json.dumps(drift(),allow_nan=False))
