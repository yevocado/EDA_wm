import sys, glob
from PIL import Image, ImageDraw
out = sys.argv[1]; files = sys.argv[2:]
w, h = 960, 540; cols = 2
rows = (len(files) + cols - 1) // cols
S = Image.new('RGB', (w * cols, h * rows), (0, 0, 0))
for i, f in enumerate(files):
    im = Image.open(f).convert('RGB').resize((w, h), Image.LANCZOS)
    d = ImageDraw.Draw(im); d.rectangle([0, 0, 260, 26], fill=(0, 0, 0)); d.text((6, 6), f.split('/')[-1], fill=(255, 255, 0))
    S.paste(im, ((i % cols) * w, (i // cols) * h))
S.save(out)
