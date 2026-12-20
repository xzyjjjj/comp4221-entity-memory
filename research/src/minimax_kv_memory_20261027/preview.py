from PIL import Image, ImageDraw
from report import HOME, DATA, label

variants = [('baseline_replay', '无注入'), ('mid_24_28', '中期 24-28'), ('late_44_48', '末期 44-48')]
frames = [60, 110, 191]
canvas = Image.new('RGB', (448*len(variants), 286*len(frames)), 'white')
draw = ImageDraw.Draw(canvas)
for row, frame in enumerate(frames):
    for col, (name, title) in enumerate(variants):
        pic = Image.open(DATA / name / 'frames' / f'f{frame:03d}.png').convert('RGB')
        label(draw, (col*448+4, row*286+3), f'f{frame:03d} {title}')
        canvas.paste(pic.resize((448, 256)), (col*448, row*286+28))
canvas.save(HOME / 'figures/first_two_variants.png')
