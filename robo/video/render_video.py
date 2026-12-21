#!/usr/bin/env python3
"""Render the 60s vertical anime-fight short (1080x1920 @30fps).
Ken Burns motion, shake, impact frames, speed lines, flashes,
Arabic kinetic titles, color grades, vignette + grain.
Usage: render_video.py [--t0 S] [--t1 S] [--out FILE]
"""
import argparse
import math
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import arabic_reshaper
from bidi.algorithm import get_display
import imageio_ffmpeg

# ------------------------------------------------------------------ config
FPS = 30
W, H = 1080, 1920
DUR = 60.0
N_FRAMES = int(DUR * FPS)
ROOT = '/home/user/robo/robo/video'
SC = f'{ROOT}/scenes'
FONTS = f'{ROOT}/fonts'
OUT = f'{ROOT}/out'
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

AR = W / H

SCENES = [
    dict(img='01_city.png', t0=0.0,  t1=4.0,  grade='normal',   ease='smooth',
         zoom=(1.00, 1.07), c0=(0.50, 0.55), c1=(0.50, 0.45), lines=None),
    dict(img='02_hero.png', t0=4.0,  t1=8.0,  grade='normal',   ease='smooth',
         zoom=(1.14, 1.02), c0=(0.47, 0.42), c1=(0.50, 0.50), lines=None),
    dict(img='03_villain.png', t0=8.0, t1=12.0, grade='normal', ease='smooth',
         zoom=(1.00, 1.13), c0=(0.50, 0.45), c1=(0.50, 0.40), lines=None),
    dict(img='04_dash.png', t0=12.0, t1=16.5, grade='normal',   ease='in',
         zoom=(1.18, 1.02), c0=(0.50, 0.50), c1=(0.50, 0.50), lines=(0.0, 0.45, 'dark')),
    dict(img='05_impact.png', t0=16.5, t1=21.0, grade='normal', ease='out',
         zoom=(1.22, 1.02), c0=(0.50, 0.50), c1=(0.50, 0.48), lines=(0.9, 0.0, 'light')),
    dict(img='06_exchange.png', t0=21.0, t1=25.5, grade='normal', ease='smooth',
         zoom=(1.00, 1.10), c0=(0.48, 0.50), c1=(0.53, 0.48), lines=None),
    dict(img='07_down.png', t0=25.5, t1=30.5, grade='cold',    ease='smooth',
         zoom=(1.00, 1.08), c0=(0.42, 0.50), c1=(0.40, 0.42), lines=None),
    dict(img='08_powerup.png', t0=30.5, t1=36.5, grade='boost', ease='out',
         zoom=(1.14, 1.00), c0=(0.50, 0.44), c1=(0.50, 0.50), lines=(0.28, 0.06, 'light')),
    dict(img='09_fist.png', t0=36.5, t1=41.5, grade='boost',   ease='in',
         zoom=(1.00, 1.20), c0=(0.50, 0.52), c1=(0.50, 0.47), lines=(0.0, 0.38, 'light')),
    dict(img='10_explosion.png', t0=41.5, t1=47.5, grade='boost', ease='out',
         zoom=(1.18, 1.00), c0=(0.50, 0.50), c1=(0.50, 0.53), lines=(0.5, 0.0, 'light')),
    dict(img='02_hero.png', t0=47.5, t1=53.5, grade='soft',    ease='smooth',
         zoom=(1.12, 1.03), c0=(0.50, 0.36), c1=(0.47, 0.44), lines=None),
    dict(img='ENDCARD',    t0=53.5, t1=60.0, grade='none',     ease='smooth',
         zoom=(1.00, 1.03), c0=(0.50, 0.50), c1=(0.50, 0.50), lines=(0.10, 0.16, 'light')),
]

# cut time -> extra zoom punch
PUNCH = [(4.0, 0.030), (8.0, 0.025), (12.0, 0.035), (16.5, 0.055),
         (21.0, 0.030), (30.5, 0.045), (36.5, 0.035), (41.5, 0.065)]
# (time, seconds, peak) white flashes
FLASH = [(4.0, 0.10, 0.45), (8.0, 0.08, 0.30), (12.0, 0.10, 0.45),
         (16.62, 0.20, 0.85), (21.0, 0.10, 0.40), (30.5, 0.18, 0.75),
         (36.5, 0.10, 0.45), (41.66, 0.26, 1.00), (47.6, 0.35, 0.35)]
# (time, half-width) dips through black
BLACK = [(25.5, 0.30), (47.5, 0.38), (53.5, 0.40)]
# (time, seconds, peak dx) chromatic aberration bursts
CA = [(16.5, 0.35, 10), (21.0, 0.15, 5), (30.5, 0.30, 7),
      (36.5, 0.20, 4), (41.5, 0.45, 14), (47.5, 0.20, 5)]
# (time, frames) inverted impact frames
INVERT = [(16.5, 2), (30.5, 1), (41.5, 3)]
# (time, amplitude px, decay) camera shake
SHAKE = [(12.0, 6, 12.0), (16.5, 30, 7.0), (21.0, 10, 8.0),
         (30.5, 16, 6.0), (41.5, 45, 4.0), (47.5, 7, 7.0)]

RESHAPER = arabic_reshaper.Reshaper() if hasattr(arabic_reshaper, 'Reshaper') else None

def shape_ar(text):
    if RESHAPER is not None:
        return get_display(RESHAPER.reshape(text))
    return get_display(arabic_reshaper.reshape(text))

# ------------------------------------------------------------------ grading
def apply_grade(x, kind):
    x = x.astype(np.float32)
    if kind == 'none':
        return x
    lum = x.mean(axis=2, keepdims=True)
    if kind == 'normal':
        shadow = np.clip(1.0 - lum / 128.0, 0, 1)
        x = x + shadow * np.array([0, 6, 14], np.float32)
        x = x + np.clip((lum - 180) / 75.0, 0, 1) * np.array([8, 4, 0], np.float32)
        x = (x - 128) * 1.06 + 128
    elif kind == 'cold':
        x = lum + (x - lum) * 0.50
        x = x + np.array([-2, 0, 9], np.float32)
        x = (x - 128) * 1.03 + 130
    elif kind == 'boost':
        x = lum + (x - lum) * 1.28
        x = (x - 128) * 1.12 + 128
        x = x + np.array([0, 3, 7], np.float32)
    elif kind == 'soft':
        x = lum + (x - lum) * 0.36
        x = (x - 128) * 0.97 + 133
        x = x + np.array([7, 2, 1], np.float32)
    return np.clip(x, 0, 255)

# ------------------------------------------------------------------ assets
def load_scene(sc):
    if sc['img'] == 'ENDCARD':
        return build_endcard().astype(np.uint8)
    path = f"{SC}/{sc['img']}"
    if not os.path.exists(path):
        path = path.replace('.png', '.jpg')
    im = Image.open(path).convert('RGB')
    arr = np.asarray(im)
    return apply_grade(arr, sc['grade']).astype(np.uint8)

def build_endcard():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    base = np.zeros((H, W, 3), np.float32)
    base[..., 0] = 7
    base[..., 1] = 9
    base[..., 2] = 20
    grad = (yy / H)[..., None]
    base[..., 2] += 16 * (1 - grad[..., 0])
    g1 = np.exp(-(((xx - 0.20 * W) ** 2) / (2 * (0.34 * W) ** 2) +
                  ((yy - 0.80 * H) ** 2) / (2 * (0.26 * H) ** 2)))
    base += g1[..., None] * np.array([4, 24, 42], np.float32)
    g2 = np.exp(-(((xx - 0.82 * W) ** 2) / (2 * (0.30 * W) ** 2) +
                  ((yy - 0.16 * H) ** 2) / (2 * (0.22 * H) ** 2)))
    base += g2[..., None] * np.array([30, 7, 13], np.float32)
    # faint diagonal speed lines
    ang = math.radians(-58)
    s = xx * math.cos(ang) + yy * math.sin(ang)
    streaks = ((s * 0.16) % 1.0 < 0.045).astype(np.float32)
    rng = np.random.default_rng(3)
    mask = rng.random((H, W)) > 0.55
    base += (streaks * mask * 7)[..., None]
    # vignette
    cx, cy = W / 2, H / 2
    r = np.sqrt(((xx - cx) / (W / 2)) ** 2 + ((yy - cy) / (H / 2)) ** 2)
    base *= (1 - 0.30 * np.clip(r, 0, 1.4) ** 2.2)[..., None]
    return np.clip(base, 0, 255)

def base_rect(sw, sh):
    if sw / sh >= AR:
        bh = sh
        bw = sh * AR
    else:
        bw = sw
        bh = sw / AR
    return bw, bh

def smooth_noise(n, seed, k=4):
    r = np.random.default_rng(seed).standard_normal(n)
    ker = np.ones(2 * k + 1) / (2 * k + 1)
    s = np.convolve(r, ker, mode='same')
    return s / (s.std() + 1e-9)

def make_vignette():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
    v = 1 - 0.30 * np.clip(r, 0, 1.4) ** 2.2
    return np.clip(v, 0.55, 1.0).astype(np.float32)[:, :, None]

def make_grain(seed):
    rng = np.random.default_rng(seed)
    return rng.integers(-5, 6, size=(H, W, 3)).astype(np.int16)

# ------------------------------------------------------------------ text
FONT_FILES = {
    'bold': f'{FONTS}/Almarai-XB-fixed.ttf',
    'reg': f'{FONTS}/Almarai-R-fixed.ttf',
    'latin': f'{FONTS}/BebasNeue-Regular.ttf',
}
_font_cache = {}

def get_font(kind, size):
    key = (kind, size)
    if key not in _font_cache:
        _font_cache[key] = ImageFont.truetype(FONT_FILES[kind], size)
    return _font_cache[key]

def text_layer(text, kind, size, fill, glow=None, glow_alpha=160, stroke=4,
               latin=False, maxw=940):
    font = get_font(kind, size)
    s = text if latin else shape_ar(text)
    # auto-shrink
    tmp = Image.new('RGBA', (10, 10))
    d = ImageDraw.Draw(tmp)
    bb = d.textbbox((0, 0), s, font=font, stroke_width=stroke)
    while bb[2] - bb[0] > maxw and size > 24:
        size -= 6
        font = get_font(kind, size)
        bb = d.textbbox((0, 0), s, font=font, stroke_width=stroke)
    pw = stroke + 6
    w = bb[2] - bb[0] + 2 * pw
    h = bb[3] - bb[1] + 2 * pw
    layer = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    dl = ImageDraw.Draw(layer)
    dl.text((pw - bb[0], pw - bb[1]), s, font=font, fill=fill,
            stroke_width=stroke, stroke_fill=(0, 0, 0, 235))
    if glow is not None:
        alpha = layer.split()[3]
        blur = alpha.filter(ImageFilter.GaussianBlur(size * 0.10))
        gl = Image.new('RGBA', (w, h), glow + (0,))
        ga = blur.point(lambda p: int(p * glow_alpha / 255))
        gl.putalpha(ga)
        out = Image.new('RGBA', (w, h), (0, 0, 0, 0))
        out.alpha_composite(gl)
        out.alpha_composite(layer)
        layer = out
    return layer

TEXT_EVENTS = [
    # title block
    dict(t0=1.00, t1=3.75, text='EP.01', kind='latin', size=46,
         fill=(130, 235, 255, 255), pos=(0.5, 0.255), anim='fade', glow=None),
    dict(t0=1.00, t1=3.75, text='ظل القمر', kind='bold', size=168,
         fill=(255, 255, 255, 255), glow=(90, 220, 255), glow_alpha=190,
         pos=(0.5, 0.345), anim='punch'),
    dict(t0=1.35, t1=3.75, text='الفصل الأول · الاشتباك', kind='reg', size=54,
         fill=(225, 232, 240, 255), pos=(0.5, 0.435), anim='fade', glow=None),
    # impact
    dict(t0=16.55, t1=17.45, text='اصطدام!', kind='bold', size=150,
         fill=(255, 255, 255, 255), glow=(255, 90, 90), glow_alpha=210,
         pos=(0.5, 0.42), anim='punch'),
    # dialogue
    dict(t0=25.80, t1=27.20, text='استسلم…', kind='bold', size=110,
         fill=(255, 120, 120, 255), glow=(255, 60, 60), glow_alpha=170,
         pos=(0.5, 0.30), anim='fade'),
    dict(t0=27.95, t1=30.30, text='لا أستسلم', kind='bold', size=124,
         fill=(160, 245, 255, 255), glow=(60, 220, 255), glow_alpha=190,
         pos=(0.5, 0.63), anim='punch'),
    # power-up
    dict(t0=30.70, t1=32.40, text='الآن!', kind='bold', size=178,
         fill=(255, 255, 255, 255), glow=(90, 230, 255), glow_alpha=220,
         pos=(0.5, 0.40), anim='punch'),
    # wind-up
    dict(t0=37.00, t1=38.70, text='الضربة الأخيرة', kind='bold', size=108,
         fill=(255, 255, 255, 255), glow=(255, 200, 90), glow_alpha=180,
         pos=(0.5, 0.30), anim='punch'),
    # aftermath
    dict(t0=48.70, t1=51.70, text='انتهت المعركة…', kind='reg', size=98,
         fill=(225, 230, 238, 255), pos=(0.5, 0.73), anim='fade', glow=None),
    # endcard
    dict(t0=54.20, t1=59.20, text='EPISODE 01', kind='latin', size=46,
         fill=(140, 235, 255, 255), pos=(0.5, 0.30), anim='fade', glow=None),
    dict(t0=54.50, t1=59.20, text='يتبع…', kind='bold', size=155,
         fill=(255, 255, 255, 255), glow=(90, 220, 255), glow_alpha=200,
         pos=(0.5, 0.42), anim='punch'),
    dict(t0=55.20, t1=59.20, text='المزيد قادم قريبًا', kind='reg', size=54,
         fill=(215, 222, 232, 255), pos=(0.5, 0.515), anim='fade', glow=None),
    dict(t0=56.00, t1=59.20, text='اشترك · شارك', kind='bold', size=62,
         fill=(150, 240, 255, 255), glow=(60, 220, 255), glow_alpha=150,
         pos=(0.5, 0.605), anim='punch'),
]

def text_alpha(ev, t):
    fi, fo = 0.14, 0.22
    a = 1.0
    if t < ev['t0'] + fi:
        a = (t - ev['t0']) / fi
    if t > ev['t1'] - fo:
        a = min(a, (ev['t1'] - t) / fo)
    return float(np.clip(a, 0, 1))

def draw_texts(frame, t):
    for ev in TEXT_EVENTS:
        if not (ev['t0'] <= t <= ev['t1']):
            continue
        a = text_alpha(ev, t)
        if a <= 0.01:
            continue
        layer = ev.get('_layer')
        if layer is None:
            layer = text_layer(ev['text'], ev['kind'], ev['size'], ev['fill'],
                               glow=ev.get('glow'), glow_alpha=ev.get('glow_alpha', 160),
                               latin=(ev['kind'] == 'latin'))
            ev['_layer'] = layer
        scale = 1.0
        dy = 0
        if ev['anim'] == 'punch':
            dt = t - ev['t0']
            scale = 1.0 + 0.22 * math.exp(-dt / 0.07) if dt < 1.5 else 1.0
        elif ev['anim'] == 'fade':
            dy = int(10 * (1 - a))
        lw, lh = layer.size
        if scale != 1.0:
            nw, nh = max(1, int(lw * scale)), max(1, int(lh * scale))
            lay = layer.resize((nw, nh), Image.Resampling.BILINEAR)
        else:
            lay = layer
        lw, lh = lay.size
        cx = int(ev['pos'][0] * W - lw / 2)
        cy = int(ev['pos'][1] * H - lh / 2) + dy
        if a < 0.999:
            alpha = lay.split()[3].point(lambda p: int(p * a))
            tmp = lay.copy()
            tmp.putalpha(alpha)
            lay = tmp
        frame.alpha_composite(lay, (cx, cy))
    return frame

# ------------------------------------------------------------------ overlays
def draw_speed_lines(img, t, amount, kind, seed_base):
    if amount <= 0.01:
        return img
    rng = np.random.default_rng(seed_base + int(t * FPS))
    ov = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    n = int(40 + 220 * amount)
    fx = W / 2 + rng.uniform(-60, 60)
    fy = H / 2 + rng.uniform(-90, 90)
    R = math.hypot(W, H) * 0.75
    if kind == 'dark':
        col = (8, 8, 14)
    else:
        col = (255, 255, 255)
    for _ in range(n):
        a = rng.uniform(0, 2 * math.pi)
        r0 = R * rng.uniform(0.16, 0.6)
        wdt = int(rng.uniform(1, 5))
        al = int(rng.uniform(70, 235) * min(1.0, amount + 0.25))
        x0 = fx + math.cos(a) * r0
        y0 = fy + math.sin(a) * r0
        x1 = fx + math.cos(a) * R
        y1 = fy + math.sin(a) * R
        d.line([x0, y0, x1, y1], fill=col + (al,), width=wdt)
    return Image.alpha_composite(img, ov)

PARTICLES = {}

def init_particles():
    rng = np.random.default_rng(11)
    def gen(n, cols, vy_rng, size_rng):
        return dict(
            x0=rng.uniform(0, W, n), y0=rng.uniform(0, H, n),
            vx=rng.uniform(-18, 18, n), vy=rng.uniform(*vy_rng, n),
            sz=rng.uniform(*size_rng, n), ph=rng.uniform(0, 6.28, n),
            col=[cols[rng.integers(0, len(cols))] for _ in range(n)])
    PARTICLES['8'] = gen(46, [(140, 245, 255), (255, 255, 255), (90, 220, 255)],
                         (90, 240), (1.5, 4.0))
    PARTICLES['10'] = gen(54, [(255, 170, 70), (255, 110, 40), (255, 220, 140)],
                          (40, 150), (1.5, 4.5))
    PARTICLES['11'] = gen(40, [(255, 170, 70), (255, 120, 50), (255, 230, 160)],
                          (25, 90), (1.2, 3.2))
    PARTICLES['end'] = gen(46, [(150, 235, 255), (255, 255, 255), (255, 160, 160)],
                           (18, 70), (1.2, 3.0))

def draw_particles(img, key, scene_t, t):
    p = PARTICLES.get(key)
    if p is None:
        return img
    ov = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    for i in range(len(p['x0'])):
        y = (p['y0'][i] - p['vy'][i] * scene_t) % (H + 40) - 20
        x = p['x0'][i] + p['vx'][i] * scene_t + 14 * math.sin(t * 1.7 + p['ph'][i])
        x %= W
        s = p['sz'][i]
        flick = 0.55 + 0.45 * math.sin(t * 6 + p['ph'][i] * 3)
        al = int(210 * flick)
        c = p['col'][i]
        d.ellipse([x - s, y - s, x + s, y + s], fill=c + (al,))
        if s > 2.6:
            d.ellipse([x - s * 2.4, y - s * 2.4, x + s * 2.4, y + s * 2.4],
                      fill=c + (int(al * 0.22),))
    return Image.alpha_composite(img, ov)

# ------------------------------------------------------------------ motion
SH_N1 = smooth_noise(N_FRAMES + 90, 101)
SH_N2 = smooth_noise(N_FRAMES + 90, 202)

def shake_at(i, t):
    amp = 0.0
    for tc, A, dec in SHAKE:
        if t >= tc:
            amp += A * math.exp(-(t - tc) * dec)
    # base jitter during combat sections
    if 21.0 <= t < 25.5:
        amp += 3.5
    elif 30.5 <= t < 47.5:
        amp += 3.0
    return amp * SH_N1[i], amp * SH_N2[i]

def punch_at(t):
    p = 0.0
    for tc, P in PUNCH:
        if t >= tc:
            p += P * math.exp(-(t - tc) / 0.11)
    return p

def flash_at(t):
    f = 0.0
    for tc, dur, peak in FLASH:
        if tc <= t < tc + dur:
            f = max(f, peak * (1 - (t - tc) / dur) ** 1.5)
    return f

def black_at(t):
    b = 0.0
    for tc, hw in BLACK:
        if abs(t - tc) < hw:
            b = max(b, 1.0 * (1 - abs(t - tc) / hw))
    if t < 0.45:
        b = max(b, 1 - t / 0.45)
    if t > 59.3:
        b = max(b, (t - 59.3) / 0.7)
    return float(np.clip(b, 0, 1))

def ca_at(t):
    dx = 0.0
    for tc, dur, peak in CA:
        if tc <= t < tc + dur:
            dx = max(dx, peak * math.exp(-(t - tc) / (dur * 0.35)))
    return int(round(dx))

def invert_frames():
    s = set()
    for tc, cnt in INVERT:
        for k in range(cnt):
            s.add(int(round(tc * FPS)) + k)
    return s

INV = invert_frames()

def ease(u, kind):
    if kind == 'in':
        return u * u * (3 - 2 * u) * 0.35 + u ** 2.2 * 0.65
    if kind == 'out':
        return 1 - (1 - u) ** 2.4
    return u * u * (3 - 2 * u)

# ------------------------------------------------------------------ render
def scene_for(t):
    for idx, sc in enumerate(SCENES):
        if sc['t0'] <= t < sc['t1']:
            return idx, sc
    return len(SCENES) - 1, SCENES[-1]

def crop_resize(src, bw, bh, cx, cy, zoom, dx_out=0.0, dy_out=0.0):
    sh, sw = src.shape[:2]
    cw = bw / zoom
    ch = bh / zoom
    dxs = dx_out * (cw / W)
    dys = dy_out * (ch / H)
    x = cx * sw - cw / 2 + dxs
    y = cy * sh - ch / 2 + dys
    x = np.clip(x, 0, sw - cw)
    y = np.clip(y, 0, sh - ch)
    box = (x, y, x + cw, y + ch)
    im = Image.fromarray(src)
    im = im.resize((W, H), box=box, resample=Image.Resampling.LANCZOS)
    return im

def render_frame(i, srcs, vignette, grains):
    t = i / FPS
    idx, sc = scene_for(t)
    lt = t - sc['t0']
    span = sc['t1'] - sc['t0']
    u = np.clip(lt / span, 0, 1)
    e = ease(u, sc['ease'])
    z0, z1 = sc['zoom']
    zoom = (z0 + (z1 - z0) * e) * (1 + punch_at(t))
    c0, c1 = sc['c0'], sc['c1']
    cx = c0[0] + (c1[0] - c0[0]) * e
    cy = c0[1] + (c1[1] - c0[1]) * e
    sx, sy = shake_at(i, t)

    src = srcs[idx]
    sh, sw = src.shape[:2]
    bw, bh = base_rect(sw, sh)
    pil = crop_resize(src, bw, bh, cx, cy, zoom, sx, sy)

    # chromatic aberration
    dxca = ca_at(t)
    if dxca > 0:
        arr = np.asarray(pil).copy()
        arr[..., 0] = np.roll(arr[..., 0], dxca, axis=1)
        arr[..., 2] = np.roll(arr[..., 2], -dxca, axis=1)
        pil = Image.fromarray(arr)

    # impact invert frame
    if i in INV:
        arr = 255 - np.asarray(pil.convert('RGB'))
        arr = np.clip((arr.astype(np.float32) - 128) * 1.25 + 128, 0, 255)
        pil = Image.fromarray(arr.astype(np.uint8))

    # vignette + grain
    arr = np.asarray(pil).astype(np.float32) * vignette
    arr = np.clip(arr + grains[i % len(grains)], 0, 255).astype(np.uint8)
    pil = Image.fromarray(arr).convert('RGBA')

    # speed lines
    if sc['lines']:
        a0, a1, kind = sc['lines']
        amt = a0 + (a1 - a0) * u
        if idx == 4:  # impact burst
            amt = max(amt, 0.9 * math.exp(-lt / 0.35))
        amt += 0.25 * flash_at(t) if kind == 'light' else 0
        pil = draw_speed_lines(pil, t, min(amt, 1.0), kind, seed_base=idx * 1000)

    # particles
    if idx in (7, 9, 10):
        pil = draw_particles(pil, {7: '8', 9: '10', 10: '11'}[idx], lt, t)
    elif idx == 11:
        pil = draw_particles(pil, 'end', lt, t)

    arr = np.asarray(pil).astype(np.int16)

    # white flash
    f = flash_at(t)
    if f > 0:
        arr += ((255 - arr) * f).astype(np.int16)

    # black dips
    b = black_at(t)
    if b > 0:
        arr = (arr * (1 - b)).astype(np.int16)

    arr[..., 3] = 255
    frame = Image.fromarray(np.clip(arr[..., :3], 0, 255).astype(np.uint8), 'RGB')
    frame = frame.convert('RGBA')
    frame = draw_texts(frame, t)
    return frame.convert('RGB')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--t0', type=float, default=0.0)
    ap.add_argument('--t1', type=float, default=DUR)
    ap.add_argument('--out', default=f'{OUT}/video_silent.mp4')
    args = ap.parse_args()

    i0 = int(round(args.t0 * FPS))
    i1 = int(round(args.t1 * FPS))

    print('loading scenes…')
    srcs = [load_scene(sc) for sc in SCENES]
    for s, a in zip(SCENES, srcs):
        print(' ', s['img'], a.shape)
    vignette = make_vignette()
    grains = [make_grain(g) for g in range(8)]
    init_particles()

    cmd = [FFMPEG, '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
           '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
           '-c:v', 'libx264', '-preset', 'medium', '-crf', '18',
           '-pix_fmt', 'yuv420p', '-movflags', '+faststart', args.out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    import time
    t_start = time.time()
    for i in range(i0, i1):
        frame = render_frame(i, srcs, vignette, grains)
        proc.stdin.write(frame.tobytes())
        if (i - i0) % 150 == 0:
            el = time.time() - t_start
            print(f'  frame {i}/{i1}  ({el:.0f}s)', flush=True)
    proc.stdin.close()
    err = proc.stderr.read().decode()[-800:]
    proc.wait()
    if proc.returncode != 0:
        print('ffmpeg error:', err)
        sys.exit(1)
    print('done:', args.out, f'{time.time() - t_start:.0f}s')

if __name__ == '__main__':
    main()
