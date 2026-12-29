"""Independent synthetic 640x480 JPEG bench for fit-lens.py. No devices.
The hidden simulator settings are scoped to rendering and scoring.
A new camera gets its own small set of paper calibration shots.
"""
import importlib.util
import io
import json
import math
import os
import sys
from pathlib import Path

for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'

import numpy as np
from PIL import Image, ImageFilter

tool=importlib.util.spec_from_file_location('paper_fit',Path(__file__).with_name('fit-lens.py'))
fit=importlib.util.module_from_spec(tool)
tool.loader.exec_module(fit)


class Camera:
    def __init__(self, tag, f, rng, amplitude):
        def err(n):
            return n*amplitude*rng.uniform(-1,1)
        self.tag=tag
        self.f=f
        self.fx,self.fy=f,f*(1+err(.012))
        self.u,self.v=320+err(12),240+err(12)
        self.dx=err(.45)
        self.height=27.5-np.cos(np.deg2rad(10))+err(.55)
        self.cz=16-np.sin(np.deg2rad(10))+err(.5)
        tilt,roll,yaw=np.deg2rad([105+err(2.5),err(3),err(2)])
        a,b=np.cos(tilt),np.sin(tilt)
        p,q=np.cos(yaw),np.sin(yaw)
        s,t=np.cos(roll),np.sin(roll)
        # World vectors of pixel right, down and optical axis.
        self.basis=(np.array([[p,0,q],[0,1,0],[-q,0,p]]) @
                    np.array([[1,0,0],[0,-a,b],[0,b,a]]) @
                    np.array([[s,-t,0],[t,s,0],[0,0,1]]))

    def project(self,x,z):
        a,b,c=self.basis.T @ [x-self.dx,self.height,z-self.cz]
        length=np.hypot(a,b)
        angle=np.arctan2(length,c)
        r={'pin':np.tan(angle),'fish':angle,'solid':2*np.sin(angle/2)}[self.tag]
        k=r/max(length,1e-10)
        return self.u+self.fx*k*a,self.v+self.fy*k*b

    def stamp(self,a,x,z,mm):
        # Inverse ray-plane intersections, 3 x 3 samples per pixel.
        u,v=self.project(x,z)
        left,right=max(0,int(u)-36),min(640,int(u)+37)
        top,bottom=max(0,int(v)-36),min(480,int(v)+37)
        if left>=right or top>=bottom:
            return
        w,h=right-left,bottom-top
        i=(left+(np.arange(w*3)+.5)/3-self.u)/self.fx
        j=((top+(np.arange(h*3)+.5)/3-self.v)/self.fy)[:,None]
        if self.tag!='pin':
            r=np.maximum(1e-10,np.hypot(i,j))
            theta=r if self.tag=='fish' else 2*np.arcsin(np.minimum(1,r/2))
            g=np.tan(theta)/r
            i,j=i*g,j*g
        dx,dy,ds=[p*i+q*j+r for p,q,r in self.basis]
        t=self.height/dy
        r2=(self.dx+dx*t-x)**2+(self.cz+ds*t-z)**2
        dot=(r2<=(mm/20)**2).reshape(h,3,w,3).mean((1,3))
        ink=(r2<=(mm/10)**2).reshape(h,3,w,3).mean((1,3))
        p=a[top:bottom,left:right]
        p[:]=p*(1-ink)+ink*23+dot*210

    def jpeg(self,rng,x,angle,mm=9,kind='pair'):
        # Forward rigid rotation around a pivot, NOT around the dot midpoint.
        c,s=math.cos(math.radians(angle)),math.sin(math.radians(angle))
        points=[(x+7.5*c*k+10.5*s,10.5*c-7.5*s*k) for k in (-1,1)]
        if kind=='single':
            points=[points[int(rng.integers(0,2))]]
        elif kind=='empty':
            points=[]
        elif kind=='third':
            points.append((x,2))
        elif kind=='imitation':
            points[1]=(points[1][0]+1.2,points[1][1])
        a=np.broadcast_to(np.linspace(169,207,640,dtype=np.float32),(480,640)).copy()
        for u,v in points:
            self.stamp(a,u,v,mm)
        a*=rng.uniform(.84,1.05)
        a+=rng.uniform(-3,5)
        a+=rng.normal(0,rng.uniform(4,9),a.shape)
        image=Image.fromarray(np.clip(a,0,255).astype('uint8'))
        image=image.filter(ImageFilter.GaussianBlur(rng.uniform(.48,1.13)))
        jpg=io.BytesIO()
        image.save(jpg,format='JPEG',quality=int(rng.integers(50,86)))
        return jpg.getvalue()


def blank():
    return dict(n=0,seen=0,good=0,errors=[],turn=[],single=0,empty=0,third=0,imitation=0)


def score(values,out,kind,x,yaw):
    if kind!='pair':
        values[kind]+=int(out['ok'])
        return
    values['n']+=1
    if out['ok']:
        err=abs(out['cm']-x)
        values['seen']+=1
        values['good']+=int(err<=1)
        values['errors'].append(err)
        values['turn'].append(abs(out['yaw_deg']-yaw))


def digest(item):
    for name in ['errors','turn']:
        a=item.pop(name)
        item[name]=[float(np.mean(a)),float(np.quantile(a,.9)),float(np.max(a))] if a else None
    return item


def calibration(cam,seed,mm):
    rng=np.random.default_rng(seed)
    shots=[]
    for x,a in [(0,0),(-8,0),(8,0),(-4,0),(4,0),(0,-25),(0,25)]:
        png=cam.jpeg(rng,x+rng.uniform(-.1,.1),a+rng.uniform(-.6,.6),mm)
        shots.append((x,a,png))
    return shots


def solve(shots):
    # Same inputs to all fitted alternatives. No Camera passed here.
    methods={'label120':dict(version=1,centre_px=[320,240],roll_deg=0,
                             focal_px=320/math.sqrt(3),radial=0)}
    jobs={'centre':(1,False),'three':(3,False),'flat':(5,True),
          'slides':(5,False),'seven':(7,False)}
    for name,(n,flat) in jobs.items():
        try:
            methods[name]=fit.estimate(shots[:n],flat)
        except ValueError as error:
            methods[name]={'rejected':str(error)}
    return methods

def study(stage='dev'):
    if stage=='dev':
        lenses=[('pin',213.),('fish',343.)]
        scales,mmset,seed,reps=[1],[9],5719203,1
    elif stage=='check':
        lenses=[('pin',179.),('pin',244.),('fish',371.),('solid',405.)]
        scales,mmset,seed,reps=[0,1],[9],80831426,4
    elif stage=='size':
        lenses=[('pin',179.),('pin',244.),('fish',371.),('solid',405.)]
        scales,mmset,seed,reps=[1],[6,12,15],5117028,1
    else:
        raise ValueError('Expected dev, check or size')
    report={'stage':stage,'seed':seed,'training':0,'test':0,'rows':[]}
    for tag,f in lenses:
        for scale in scales:
            camseed=seed+int(f)*193+scale
            cam=Camera(tag,f,np.random.default_rng(camseed),scale)
            for mm in mmset:
                shots=calibration(cam,camseed+1000037,mm)
                methods=solve(shots)
                report['training']+=len(shots)
                results={k:blank() for k in methods}
                rng=np.random.default_rng(camseed+2000033)
                cases=[('pair',x,yaw) for x in (-8,-6,-3,0,3,6,8)
                       for yaw in (-27,-12,0,12,27) for _ in range(reps)]
                for kind in ('single','empty','third','imitation'):
                    for _ in range(4*reps):
                        cases.append((kind,rng.uniform(-8,8),rng.uniform(-27,27)))
                for kind,x,yaw in cases:
                    x+=rng.uniform(-.25,.25)
                    yaw+=rng.uniform(-1.5,1.5)
                    raw=cam.jpeg(rng,x,yaw,mm,kind)
                    report['test']+=1
                    pts=fit.dots(raw)
                    for k,model in methods.items():
                        out=fit.pose(model,pts) if 'version' in model else {'ok':False}
                        score(results[k],out,kind,x,yaw)
                report['rows'].append(dict(lens=tag,f=f,scale=scale,mm=mm,models=methods,
                                           scores={k:digest(v) for k,v in results.items()}))
    return report


if __name__=='__main__':
    print(json.dumps(study(sys.argv[1]),allow_nan=False))
