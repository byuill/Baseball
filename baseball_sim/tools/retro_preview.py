"""Headless renderer, frame-purity check and full-game benchmark."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import sys
from time import perf_counter
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
from bbsim.data.synthetic import synthetic_league
from bbsim.engine.season import simulate_game
from bbsim.engine.settings import SimSettings
from bbsim.gui.retro_viewer import RetroViewer, W, H
from bbsim.gui.retro_art import PALETTE

def rgb_array(img):
    a=np.frombuffer(img.constBits(),dtype=np.uint8).reshape(img.height(),img.bytesPerLine())
    # RGB32 native byte order: BGRA on little-endian platforms, ARGB on big-endian.
    rgba=a[:,:img.width()*4].reshape(img.height(),img.width(),4)
    return rgba[:,:,[2,1,0]] if sys.byteorder=='little' else rgba[:,:,[1,2,3]]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('retro_previews'))
    ap.add_argument('--strict',action='store_true',help='Fail if palette or 3 ms frame-time target fails')
    ap.add_argument('--all-colors',action='store_true',help='Audit palette on every frame, outside the timed pass')
    args=ap.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    app=QApplication.instance() or QApplication([])
    lg=synthetic_league(6,seed=13); game=simulate_game(lg,SimSettings(),'T01','T02',seed=11)
    v=RetroViewer(game,lg); v.sound_on=False
    seen=set(); colors=set(); frames=0; elapsed=0.; deterministic=True
    def audit(img):
        colors.update(map(tuple,np.unique(rgb_array(img).reshape(-1,3),axis=0).tolist()))
    for i,e in enumerate(v.events):
        v.jump(i); pl=v.play
        key=e['type']+('_'+e['res'] if e.get('res') else '')
        f=min(pl.length-1, max(pl.t_result+8,pl.length//3))
        first=bytes(v.render_frame(f).constBits())
        v.render_frame(max(0,f-3)); deterministic &= first==bytes(v.render_frame(f).constBits())
        if key not in seen:
            seen.add(key)
            for lab,fr in [('result',f),('action',max(0,min(pl.length-1,getattr(pl,'t_contact',f)+3)))]:
                im=v.render_frame(fr); audit(im)
                if not im.scaled(W*3,H*3,Qt.IgnoreAspectRatio,Qt.FastTransformation).save(str(args.out/f'{key}_{lab}.png')):
                    raise RuntimeError(f'PNG export failed for {key}')
        t=perf_counter()
        for fr in range(pl.length): v.render_frame(fr)
        elapsed+=perf_counter()-t; frames+=pl.length
        if args.all_colors:
            for fr in range(pl.length): audit(v.render_frame(fr))
    # Explicit seek across events, including reverse order.
    for i in (len(v.events)-1,0,len(v.events)//2):
        v.jump(i); f=v.play.length//2; a=bytes(v.render_frame(f).constBits()); v.jump((i+1)%len(v.events)); v.jump(i)
        deterministic &= a==bytes(v.render_frame(f).constBits())
    ms=elapsed*1000/max(1,frames); unknown=colors-set(PALETTE)
    print(f'{frames:,} frames, {len(v.events)} events; {ms:.3f} ms/frame')
    print('Observed event/result types:',', '.join(sorted(seen)))
    print(f'Palette: {len(colors)} observed; {len(PALETTE)} declared; {len(unknown)} out of palette')
    if unknown: print('Unexpected RGB:',sorted(unknown))
    print('Frame-pure seek checks:', 'PASS' if deterministic else 'FAIL')
    if not deterministic or (args.strict and (ms>3 or unknown or len(PALETTE)>64)): raise SystemExit(1)
    v.close()
if __name__=='__main__': main()
