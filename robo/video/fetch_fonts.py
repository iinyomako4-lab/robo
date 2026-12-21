#!/usr/bin/env python3
"""Download the project fonts from google/fonts and patch them.

Why the patch? PIL cannot shape Arabic (no raqm in this build), so we shape
with arabic-reshaper, which emits Arabic Presentation Forms. Modern Google
Arabic fonts (Almarai, Tajawal, ...) omit the *isolated* presentation forms
from their cmap (they rely on HarfBuzz), which renders as .notdef boxes.
This script maps every missing isolated form back to its base-letter glyph
(the base glyph *is* the isolated shape).

Requires: fonttools  (pip install fonttools)
"""
import base64
import json
import os
import unicodedata
import urllib.request
from fontTools.ttLib import TTFont

API = 'https://api.github.com/repos/google/fonts/contents/'
HERE = os.path.dirname(os.path.abspath(__file__))
FONTS_DIR = os.path.join(HERE, 'fonts')

WANTED = {
    'Almarai-ExtraBold.ttf': 'ofl/almarai/Almarai-ExtraBold.ttf',
    'Almarai-Regular.ttf': 'ofl/almarai/Almarai-Regular.ttf',
    'BebasNeue-Regular.ttf': 'ofl/bebasneue/BebasNeue-Regular.ttf',
}
FIXED = {
    'Almarai-ExtraBold.ttf': 'Almarai-XB-fixed.ttf',
    'Almarai-Regular.ttf': 'Almarai-R-fixed.ttf',
}


def download(name, relpath):
    req = urllib.request.Request(API + relpath,
                                 headers={'User-Agent': 'robo-font-fetch'})
    with urllib.request.urlopen(req, timeout=30) as r:
        meta = json.load(r)
    raw = base64.b64decode(meta['content'])
    path = os.path.join(FONTS_DIR, name)
    with open(path, 'wb') as f:
        f.write(raw)
    print(f'downloaded {name} ({len(raw)} bytes)')
    return path


def build_base_lookup():
    """ARABIC LETTER <X> -> base codepoint (no FORM/LIGATURE in name)."""
    lookup = {}
    for cp in range(0x600, 0x700):
        try:
            n = unicodedata.name(chr(cp))
        except ValueError:
            continue
        if n.startswith('ARABIC LETTER ') and 'FORM' not in n and 'LIGATURE' not in n:
            lookup[n] = cp
    return lookup


def patch(path, out_path):
    """Add missing isolated presentation forms -> base letter glyphs."""
    font = TTFont(path)
    unicode_tables = [t for t in font['cmap'].tables if t.isUnicode()]
    have = font.getBestCmap()
    base_names = build_base_lookup()
    added = 0
    for cp in range(0xFE70, 0xFF00):
        if cp in have:
            continue
        try:
            name = unicodedata.name(chr(cp))
        except ValueError:
            continue
        if not name.startswith('ARABIC LETTER ') or 'ISOLATED FORM' not in name:
            continue
        base = base_names.get(name) or base_names.get(name.replace(' ISOLATED FORM', ''))
        if base is None or base not in have:
            print(f'  WARNING: cannot map {cp:#x} {name}')
            continue
        glyph = have[base]
        for t in unicode_tables:
            t.cmap[cp] = glyph
        added += 1
    font.save(out_path)
    print(f'patched {os.path.basename(out_path)} (+{added} codepoints)')


def main():
    os.makedirs(FONTS_DIR, exist_ok=True)
    for name, rel in WANTED.items():
        download(name, rel)
    for src, dst in FIXED.items():
        patch(os.path.join(FONTS_DIR, src), os.path.join(FONTS_DIR, dst))
    print('done — fonts ready in', FONTS_DIR)


if __name__ == '__main__':
    main()
