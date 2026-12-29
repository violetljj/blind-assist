"""Regression checks and an optional, explicitly synthetic CLI sample set."""
import importlib.util
import io
import math
import sys
import unittest
from pathlib import Path

spec=importlib.util.spec_from_file_location('paper_bench',Path(__file__).with_name('fit-lens-bench.py'))
bench=importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)
fit,np=bench.fit,bench.np
from PIL import Image


def examples():
    cam=bench.Camera('fish',347,np.random.default_rng(1176),1)
    train=bench.calibration(cam,111519,9)
    rng=np.random.default_rng(210734)
    return train, {k:cam.jpeg(rng,x,a,9,kind) for k,(x,a,kind) in {
        'turn':(0,25,'pair'),'mixed':(-5.2,-21,'pair'),'incomplete':(5,0,'single'),
        'empty':(0,0,'empty'),'extra':(0,0,'third')}.items()}


class TestPaper(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train,cls.check=examples()

    def test_jpeg_only_after_fit(self):
        model=fit.estimate(self.train[:5])
        self.assertTrue(325<model['focal_px']<370)
        self.assertEqual(model['accepted'],5)
        for name,x,yaw in [('turn',0,25),('mixed',-5.2,-21)]:
            z=fit.pose(model,fit.dots(self.check[name]))
            self.assertTrue(z['ok'])
            self.assertLess(abs(z['cm']-x),.5)
            self.assertLess(abs(z['yaw_deg']-yaw),2)

    def test_missing_and_ambiguous(self):
        model=fit.estimate(self.train[:3])
        for name in ['incomplete','empty','extra']:
            self.assertFalse(fit.pose(model,fit.dots(self.check[name]))['ok'])
        invalid=(0,0,self.check['empty'])
        with self.assertRaises(ValueError):
            fit.estimate([invalid,*self.train[1:5]])
        with self.assertRaises(ValueError):
            fit.estimate(self.train[:2])
        part=fit.estimate([*self.train[:3],(-4,0,self.check['incomplete'])])
        self.assertEqual(part['rejected'],[3])

    def test_one_pose_is_explicitly_limited(self):
        model=fit.estimate(self.train[:1])
        self.assertEqual(model['fit'],'one-position')
        self.assertEqual(model['radial'],0)
        self.assertTrue(fit.pose(model,fit.dots(self.check['turn']))['ok'])

    def test_no_resize_and_no_mirrored_calibration(self):
        for size,fmt in [((320,240),'JPEG'),((640,480),'PNG')]:
            stream=io.BytesIO()
            Image.new('L',size).save(stream,format=fmt)
            with self.assertRaises(ValueError):
                fit.dots(stream.getvalue())
        with self.assertRaises(ValueError):
            fit.estimate([(-x,0,im) for x,_,im in self.train[:5]])

    def test_nominal_projection_inverse_and_pivot(self):
        for q in [0,.43,1]:
            f=209
            model=dict(version=1,centre_px=[330,234],roll_deg=0,focal_px=f,radial=q)
            pixels=[]
            for x,z in fit.target(-6,24):
                r=fit.ideal(x,z)
                p=r*((1-q)+q*math.atan(abs(r))/abs(r))*f
                pixels.append((330+p.real,234+p.imag))
            result=fit.pose(model,pixels)
            self.assertAlmostEqual(result['cm'],-6)
            self.assertAlmostEqual(result['yaw_deg'],24)


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--samples':
        target=Path(sys.argv[2])
        target.mkdir(parents=True,exist_ok=False)
        train,check=examples()
        for x,a,jpeg in train:
            with (target/f'cal-{x}-{a}.jpg').open('xb') as file:
                file.write(jpeg)
        for stem,jpeg in check.items():
            with (target/(stem+'.jpg')).open('xb') as file:
                file.write(jpeg)
    else:
        unittest.main()
