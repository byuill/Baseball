# Pixel Park visual upgrade

The previously distributed upgrade package is now integrated into the viewer,
rather than requiring an installer. The original 320 x 224 framebuffer, projection,
game-event interpretation, Play timelines, scoreboard accounting and bitmap font
are retained.

- Original 62-color pixel-art palette and 19 pose-frame entries; 15-, 12- and
  9-pixel character heights with cached sprites and deterministic skin tones.
- Day/night stadium backgrounds, crowd cheering, wall padding, dugouts, bullpens,
  lighting and roof details; live stadium run display.
- Curved visual base paths, fielding poses, larger ball and shadow/trails,
  animated result cards and final pitcher decisions.
- Pixel-scale selector, frame progress indicator and enhanced optional audio.
- No external assets or changes to simulated outcomes.

## Preview and benchmark

From baseball_sim:

    QT_QPA_PLATFORM=offscreen python -m pytest -q
    python tools/retro_preview.py --strict --out retro_previews

On PowerShell set $env:QT_QPA_PLATFORM = 'offscreen' before running pytest.
The strict preview checks sampled-frame palette, deterministic seeking and the
3 ms/frame performance target; --all-colors additionally audits every day frame.
Timing is hardware-dependent. Day/night palette and controls are also checked
in tests/test_retro_art.py.

The visual design remains an initial upgrade: portrait cutaways, overhead
camera, bespoke display font, manager sequence, backstop netting and additional
cinematic transitions are not included. The stadium display shows runs and
inning; the HUD retains the line score.
