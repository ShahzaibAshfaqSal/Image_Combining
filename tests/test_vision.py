import unittest
import numpy as np
from PIL import Image
from vision import crop_subject, color_match, render

class VisionTests(unittest.TestCase):
    def setUp(self):
        self.bg = Image.new("RGBA", (100, 80), (90, 110, 130, 255))
        self.p = Image.new("RGBA", (20, 30), (180, 140, 120, 255))
        self.coords = (10, 20, 20, 30, 60, 20, 20, 30)

    def test_background_unchanged(self):
        image, method = render(self.p, self.p, self.bg, self.coords, mode="color")
        self.assertEqual(method, "color")
        self.assertEqual(image.getpixel((0,0)), self.bg.getpixel((0,0)))
        self.assertEqual(image.getpixel((45,40)), self.bg.getpixel((45,40)))

    def test_zero_strength(self):
        plain, _ = render(self.p,self.p,self.bg,self.coords)
        corrected, _ = render(self.p,self.p,self.bg,self.coords,mode="color",strength=0)
        self.assertTrue(np.array_equal(np.asarray(plain),np.asarray(corrected)))

    def test_empty_subject(self):
        with self.assertRaises(ValueError):
            crop_subject(Image.new("RGBA",(20,20)))

    def test_soft_alpha(self):
        p = self.p.copy()
        p.putpixel((0,0),(180,140,120,70))
        self.assertEqual(crop_subject(p).getpixel((0,0))[3],70)

    def test_off_canvas(self):
        image,_ = render(self.p,self.p,self.bg,(-100,0,20,30,200,0,20,30),mode="color")
        self.assertTrue(np.array_equal(np.asarray(image),np.asarray(self.bg)))

    def test_shadow_opt_in(self):
        plain,_ = render(self.p,self.p,self.bg,self.coords,mode="color",strength=0)
        shadow,_ = render(self.p,self.p,self.bg,self.coords,mode="color",strength=0,shadows=True)
        self.assertFalse(np.array_equal(np.asarray(plain),np.asarray(shadow)))

if __name__ == "__main__":
    unittest.main()
