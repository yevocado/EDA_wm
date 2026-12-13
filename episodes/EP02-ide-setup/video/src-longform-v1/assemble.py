# EP02 롱폼 v1 — 장면 영상을 0.4초 크로스페이드로 이어 붙이고, 무음 오디오 트랙을 깐다(내레이션은 크리에이터가 녹음)
import json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
FF = os.path.join(HERE, '..', 'bin', 'ffmpeg.exe')
OUT = os.path.join(HERE, 'out'); os.makedirs(OUT, exist_ok=True)
FPS, XF = 30, 0.4
def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace')
    if r.returncode: print(r.stderr[-3000:]); sys.exit(1)
jobs = json.load(open(os.path.join(HERE, 'jobs.json')))
TL = json.load(open(os.path.join(HERE, 'timeline.json'), encoding='utf-8'))
total = TL['total_f'] / FPS
ins, fg = [], []
for j in jobs: ins += ['-i', j['out']]
prev = '0:v'
for k in range(1, len(jobs)):
    fg.append(f'[{prev}][{k}:v]xfade=transition=fade:duration={XF}:offset={jobs[k]["start_f"] / FPS:.4f}[x{k}]'); prev = f'x{k}'
fg.append(f'[{prev}]trim=duration={total:.4f},setpts=PTS-STARTPTS,format=yuv420p[v]')
master = os.path.join(OUT, 'EP02-롱폼-완성본-v1-master.mp4')
run([FF, '-v', 'error', '-y'] + ins + ['-f', 'lavfi', '-i', 'anullsrc=r=48000:cl=stereo', '-filter_complex', ';'.join(fg),
     '-map', '[v]', '-map', f'{len(jobs)}:a', '-r', '30', '-c:v', 'libx264', '-preset', 'medium', '-crf', '17', '-pix_fmt', 'yuv420p', '-profile:v', 'high', '-g', '60',
     '-c:a', 'aac', '-b:a', '64k', '-shortest', '-movflags', '+faststart', '-t', f'{total:.4f}', master])
# 공유용(저장소에 올릴 크기). 장면이 JPEG 프레임이라 풀레인지로 표시돼서 일반 TV 범위로 바꾼다(EP01 v3와 같은 설정)
share = os.path.join(OUT, 'EP02-롱폼-완성본-v1.mp4')
run([FF, '-v', 'error', '-y', '-i', master, '-vf', 'scale=in_range=pc:out_range=tv,format=yuv420p', '-color_range', 'tv',
     '-c:v', 'libx264', '-preset', 'slow', '-crf', '28', '-maxrate', '1000k', '-bufsize', '2000k', '-profile:v', 'high', '-g', '60',
     '-c:a', 'aac', '-b:a', '64k', '-movflags', '+faststart', share])
for f in (master, share): print(os.path.basename(f), round(os.path.getsize(f) / 1e6, 1), 'MB')
