# EP01 롱폼 v3 — 장면 영상 위에 실제 녹화(터미널) 클립을 얹고, 장면을 이어 붙이고, v2 내레이션을 그대로 깐다
import json, os, re, shutil, subprocess, sys
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
FF = os.path.join(HERE, '..', 'bin', 'ffmpeg.exe')
REC = os.path.join(HERE, '..', 'rec')
V2 = os.path.join(HERE, 'v2')
OUT = os.path.join(HERE, 'out'); os.makedirs(OUT, exist_ok=True)
SEG, SEGR = os.path.join(HERE, 'seg'), os.path.join(HERE, 'segr'); os.makedirs(SEGR, exist_ok=True)
SRC_V2 = os.path.join(HERE, '..', 'EDA_wm', 'episodes', 'EP01-portfolio-5min', 'video', 'EP01-롱폼-완성본-v2.mp4')
FPS, XF, FADE = 30, 0.4, 0.35
ov = json.load(open(os.path.join(HERE, 'overlay.json')))
P = ov['panel']

def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace')
    if r.returncode: print(r.stderr[-3000:]); sys.exit(1)
    return r

# 1) 둥근 모서리 마스크 (4배로 그려 줄여서 가장자리를 부드럽게)
mask = os.path.join(HERE, 'mask.png')
k = 4
im = Image.new('L', (P['w'] * k, P['h'] * k), 0)
ImageDraw.Draw(im).rounded_rectangle([0, 0, P['w'] * k - 1, P['h'] * k - 1], radius=22 * k, fill=255)
im.resize((P['w'], P['h']), Image.LANCZOS).save(mask)

# 2) 장면마다 녹화 클립 얹기
jobs = json.load(open(os.path.join(V2, 'jobs.json')))
ONLY = os.environ.get('ONLY')
MARKS = {'s17': [(15.0, 23.5)], 's29': [(11.6, 13.45)]}
for j in jobs:
    if ONLY and not re.fullmatch(ONLY, j['id']): continue
    sid = j['id']; src = os.path.join(SEG, sid + '.mp4'); dst = os.path.join(SEGR, sid + '.mp4')
    wins = ov['wins'].get(sid)
    if not wins:
        shutil.copyfile(src, dst)
        continue
    ins = ['-i', src]
    fg = []; prev = '0:v'
    for n, (a, b, fi, fo, cid) in enumerate(wins):
        ins += ['-i', os.path.join(REC, 'clips', cid + '.mp4')]
        ins += ['-loop', '1', '-i', mask]
        ci, mi = 1 + 2 * n, 2 + 2 * n
        d = b - a
        fades = ''
        if fi: fades += f',fade=t=in:st=0:d={FADE}:alpha=1'
        if fo: fades += f',fade=t=out:st={d - FADE:.3f}:d={FADE}:alpha=1'
        fg.append(f'[{mi}:v]format=gray,scale={P["w"]}:{P["h"]}[m{n}]')
        fg.append(f'[{ci}:v]scale={P["w"]}:{P["h"]},format=yuva420p[c{n}]')
        fg.append(f'[c{n}][m{n}]alphamerge=shortest=1{fades},setpts=PTS-STARTPTS+{a}/TB[a{n}]')
        fg.append(f'[{prev}][a{n}]overlay={P["x"]}:{P["y"]}:enable=\'between(t,{a},{b})\':eof_action=pass[o{n}]')
        prev = f'o{n}'
    # 폴더 신뢰 화면에서 커서가 놓인 '❯ No, exit' 줄에 코랄 형광펜 상자 (↓ 누르기 직전까지)
    for n, (a, b) in enumerate(MARKS.get(sid, [])):
        fg.append(f'[{prev}]drawbox=x=310:y=638:w=156:h=36:color=0xE2825A@0.95:t=4:enable=\'between(t,{a},{b})\','
                  f'drawbox=x=310:y=638:w=156:h=36:color=0xE2825A@0.18:t=fill:enable=\'between(t,{a},{b})\'[k{n}]')
        prev = f'k{n}'
    fg.append(f'[{prev}]format=yuv420p[v]')
    run([FF, '-v', 'error', '-y'] + ins + ['-filter_complex', ';'.join(fg), '-map', '[v]', '-frames:v', str(j['frames']),
         '-r', str(FPS), '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '14', '-pix_fmt', 'yuv420p', dst])
    print('overlay', sid, len(wins))

if ONLY: sys.exit(0)

# 3) 이어 붙이기(장면 사이 0.4초 크로스페이드) + v2 내레이션
TL = json.load(open(os.path.join(V2, 'timeline.json'), encoding='utf-8'))
total = TL['total_f'] / FPS
aud = os.path.join(OUT, 'narration.m4a')
run([FF, '-v', 'error', '-y', '-i', SRC_V2, '-vn', '-c:a', 'copy', aud])
ins, fg = [], []
for j in jobs:
    ins += ['-i', os.path.join(SEGR, j['id'] + '.mp4')]
prev = '0:v'
for k in range(1, len(jobs)):
    off = jobs[k]['start_f'] / FPS
    fg.append(f'[{prev}][{k}:v]xfade=transition=fade:duration={XF}:offset={off:.4f}[x{k}]'); prev = f'x{k}'
fg.append(f'[{prev}]trim=duration={total:.4f},setpts=PTS-STARTPTS,format=yuv420p[v]')
master = os.path.join(OUT, 'EP01-롱폼-완성본-v3-master.mp4')
run([FF, '-v', 'error', '-y'] + ins + ['-i', aud, '-filter_complex', ';'.join(fg), '-map', '[v]', '-map', f'{len(jobs)}:a',
     '-r', '30', '-c:v', 'libx264', '-preset', 'medium', '-crf', '17', '-pix_fmt', 'yuv420p', '-profile:v', 'high', '-g', '60',
     '-c:a', 'copy', '-movflags', '+faststart', '-t', f'{total:.4f}', master])
# 공유용(저장소에 올릴 크기)
share = os.path.join(OUT, 'EP01-롱폼-완성본-v3.mp4')
# 장면이 JPEG 프레임이라 원본이 풀레인지(yuvj420p)로 표시된다 → 일반 TV 범위로 바꿔 플레이어마다 색이 달라지지 않게
run([FF, '-v', 'error', '-y', '-i', master, '-vf', 'scale=in_range=pc:out_range=tv,format=yuv420p', '-color_range', 'tv',
     '-c:v', 'libx264', '-preset', 'slow', '-crf', '28', '-maxrate', '1000k', '-bufsize', '2000k', '-profile:v', 'high', '-g', '60', '-c:a', 'aac', '-b:a', '128k', '-movflags', '+faststart', share])
for f in (master, share):
    print(os.path.basename(f), round(os.path.getsize(f) / 1e6, 1), 'MB')
