# v2 자막 큐(cues.tsv, 영상 기준 시각)를 SRT로 바꾼다. 영상에는 자막을 넣지 않고 이 파일만 따로 준다.
import os
HERE = os.path.dirname(os.path.abspath(__file__))
def ts(t):
    ms = int(round(t * 1000)); h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); s, ms = divmod(ms, 1000)
    return f'{h:02d}:{m:02d}:{s:02d},{ms:03d}'
rows = [l.rstrip('\n').split('\t') for l in open(os.path.join(HERE, 'v2', 'cues.tsv'), encoding='utf-8') if l.strip()]
os.makedirs(os.path.join(HERE, 'out'), exist_ok=True)
with open(os.path.join(HERE, 'out', 'EP01-롱폼-v3-자막.srt'), 'w', encoding='utf-8') as f:
    for i, (a, b, t) in enumerate(rows, 1):
        f.write(f'{i}\n{ts(float(a))} --> {ts(float(b))}\n' + t.replace(' / ', '\n') + '\n\n')
print(len(rows), 'cues')
