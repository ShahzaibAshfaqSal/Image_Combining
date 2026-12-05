"""Identity-preserving image composition; no generative reconstruction."""
import logging
import os

import numpy as np
from PIL import Image, ImageFilter, ImageOps

log = logging.getLogger(__name__)


def apply_source_mask(source, mask):
    """Use the segmentation result as alpha, retaining the source RGB detail."""
    source = source.convert("RGBA")
    mask = mask.convert("L")
    if mask.size != source.size:
        mask = mask.resize(source.size, Image.Resampling.LANCZOS)
    from PIL import ImageChops
    source.putalpha(ImageChops.multiply(source.getchannel("A"), mask))
    return crop_subject(source)


def export_geometry(bg, coords, requested=1, max_side=4096):
    """Scale the canvas and all placements together, without exceeding the pixel budget."""
    factor = min(requested, max_side / max(bg.size))
    for i in (0,4):
        factor = min(factor, max_side / max(coords[i+2:i+4]))
    factor = max(1.0, factor)
    size = tuple(max(1, round(v*factor)) for v in bg.size)
    scaled = [round(v*factor) for v in coords]
    for i in (2,3,6,7):
        scaled[i] = max(1,scaled[i])
    return size, scaled


def crop_subject(image):
    """Remove low-confidence isolated haze but retain a soft alpha boundary."""
    image = image.convert("RGBA")
    a = np.asarray(image.getchannel("A")).copy()
    a[a < 8] = 0
    if np.count_nonzero(a >= 128) < max(4, a.size // 10000):
        raise ValueError("No reliable foreground detected. Try another photo.")
    alpha = Image.fromarray(a)
    image.putalpha(alpha)
    return image.crop(alpha.getbbox())


def color_match(person, background, x, y, strength=.65):
    """Bounded, local color/exposure adjustment; preserve texture and alpha."""
    if not 0 <= strength <= 1:
        raise ValueError("Strength must be between 0 and 1")
    if strength == 0:
        return person.copy()
    w, h = person.size
    margin = max(8, min(w,h)//5)
    region = background.crop((max(0,x-margin), max(0,y-margin),
                              min(background.width,x+w+margin), min(background.height,y+h+margin)))
    if region.width == 0 or region.height == 0:
        return person.copy()
    region.thumbnail((128,128))
    ref = np.asarray(region.convert("RGB"),dtype=np.float32).reshape(-1,3)
    rgba = np.array(person)
    # Sample pixels from the foreground interior, never transparent RGB values.
    sample = rgba[::max(1,h//256), ::max(1,w//256)]
    fg = sample[sample[:,:,3] >= 224,:3].astype(np.float32)
    if len(fg) < 8:
        return person.copy()
    src, dst = np.median(fg,axis=0), np.median(ref,axis=0)
    rgb = rgba[:,:,:3].astype(np.float32)
    # Keep skin/clothing colors recognizable: bounded exposure and chroma shift.
    luma = np.array([.2126,.7152,.0722],dtype=np.float32)
    gain = np.clip((np.dot(dst,luma)+24)/(np.dot(src,luma)+24),.82,1.20)
    shift = np.clip((dst-np.dot(dst,luma))-(src-np.dot(src,luma)),-18,18)
    corrected = rgb * (1+(gain-1)*strength) + shift * (.35*strength)
    rgba[:,:,:3] = np.clip(np.rint(corrected),0,255).astype(np.uint8)
    return Image.fromarray(rgba)


def contact_shadow(person, canvas_size, x, y, strength=.3):
    """Small optional soft contact shadow; intended only for standing subjects."""
    from PIL import ImageDraw
    shadow = Image.new("L",canvas_size,0)
    if strength <= 0:
        return Image.new("RGBA",canvas_size,(0,0,0,0))
    w,h = person.size
    bottom = y+h
    if bottom < 0 or bottom >= canvas_size[1]:
        return Image.new("RGBA",canvas_size,(0,0,0,0))
    # Inspect the bottom opaque portion rather than the entire bounding box.
    alpha = person.getchannel("A")
    foot = alpha.crop((0,max(0,h-max(2,h//12)),w,h)).point(lambda v:255 if v>=128 else 0).getbbox()
    if not foot:
        return Image.new("RGBA",canvas_size,(0,0,0,0))
    left,right = x+foot[0],x+foot[2]
    depth = max(2, min(30, h//35))
    ImageDraw.Draw(shadow).ellipse((left,bottom-depth,right,bottom+depth),fill=round(255*strength))
    shadow = shadow.filter(ImageFilter.GaussianBlur(max(1,depth/2)))
    layer = Image.new("RGBA",canvas_size,(0,0,0,0))
    layer.putalpha(shadow)
    return layer


def render(p1,p2,bg,coords, *, mode="plain", strength=.65, shadows=False, transforms=None):
    """Return a composite and the actual harmonization method used."""
    if mode not in ("plain","color","neural"):
        raise ValueError("Unknown harmonization mode")
    layers = []
    transforms = transforms or [(0,False),(0,False)]
    for person,(x,y,w,h),(angle,flip) in zip((p1,p2),(coords[:4],coords[4:]),transforms):
        person = person.resize((w,h),Image.Resampling.LANCZOS)
        if flip:
            person = ImageOps.mirror(person)
        if angle:
            person = person.rotate(-angle, resample=Image.Resampling.BICUBIC, expand=True)
            x += round((w-person.width)/2)
            y += round((h-person.height)/2)
        if x+person.width<=0 or y+person.height<=0 or x>=bg.width or y>=bg.height:
            continue
        layers.append((person,x,y))
    result = bg.convert("RGBA").copy()
    if shadows and mode != "plain":
        for person,x,y in layers:
            result.alpha_composite(contact_shadow(person,bg.size,x,y))
    if mode == "neural":
        try:
            from harmonization import neural_harmonize
            # Correct each subject against the original scene independently.
            for person,x,y in layers:
                solo = bg.convert("RGBA").copy()
                solo.alpha_composite(person,dest=(x,y))
                mask = Image.new("L",bg.size)
                mask.paste(person.getchannel("A"),(x,y))
                corrected = neural_harmonize(solo,mask,strength=strength)
                # Recover foreground RGB from the corrected composite delta,
                # avoiding double alpha blending or alteration of the background.
                l,t,r,b=max(0,x),max(0,y),min(bg.width,x+person.width),min(bg.height,y+person.height)
                part = np.array(person.crop((l-x,t-y,r-x,b-y)))
                delta = np.asarray(corrected.crop((l,t,r,b)),dtype=np.float32)[:,:,:3]-np.asarray(solo.crop((l,t,r,b)),dtype=np.float32)[:,:,:3]
                alpha = part[:,:,3:4].astype(np.float32)/255
                part[:,:,:3] = np.clip(np.rint(part[:,:,:3].astype(np.float32)+delta/np.maximum(alpha,.1)),0,255).astype(np.uint8)
                result.alpha_composite(Image.fromarray(part),dest=(l,t))
            return result,"neural"
        except Exception:
            log.exception("Neural harmonization unavailable; using bounded local color matching")
            return render(p1,p2,bg,coords,mode="color",strength=strength,shadows=shadows,transforms=transforms)
    for person,x,y in layers:
        if mode == "color":
            person = color_match(person,bg,x,y,strength)
        result.alpha_composite(person,dest=(x,y))
    return result,mode
