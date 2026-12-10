# EP01 롱폼 v2 — 타임라인·내레이션·자막 큐·장면 HTML 생성
import json, os, sys, subprocess, re, wave
import numpy as np
LF = '/tmp/claude-0/s/873724833975/scratchpad/longform'
V2 = LF + '/v2'
sys.path.insert(0, LF)
from segments import SEGS, key

FPS, SR = 30, 44100
GAP, PRE0, TAIL = 0.62, 0.65, 0.55      # v1: 0.5 / 0.55 / 0.45 — 말 사이 숨을 조금 더
XF = 0.4                                  # 장면 사이 크로스페이드
XFF = int(round(XF * FPS))
REF = '/home/user/EDA_wm/episodes/EP01-portfolio-5min/motion/longform'
REFS = {'ep01-01-restaurant-hall.mp4': ('01-restaurant-hall', 8.0), 'ep01-02-roadmap.mp4': ('02-roadmap', 10.0), 'ep01-03-terminal.mp4': ('03-terminal', 13.0)}

def load(t):
    a = np.frombuffer(subprocess.run(['ffmpeg', '-v', 'error', '-i', f'{V2}/vo/{key(t)}.mp3', '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-'],
                                     capture_output=True, check=True).stdout, np.float32)
    nz = np.where(np.abs(a) > 0.012)[0]
    s = max(0, nz[0] - int(0.03 * SR)); e = min(len(a), nz[-1] + int(0.10 * SR))
    return a[s:e]

# ---------- 장면별 연출 설정
REC = {'s08', 's15', 's16', 's17', 's18', 's19', 's20', 's21', 's22', 's23', 's24', 's25', 's26', 's27', 's29', 's30', 's31'}
PIP = {'s02', 's03', 's13', 's28', 's34'}
ENTER = {'s01': 'blur', 's02': 'rise', 's03': 'push', 's04': 'blur', 's05': 'blur', 's06': 'blur', 's07': 'push', 's08': 'push', 's09': 'blur', 's10': 'blur',
         's11': 'push', 's12': 'push', 's13': 'rise', 's14': 'blur', 's15': 'push', 's16': 'push', 's17': 'blur', 's18': 'none', 's19': 'none', 's20': 'none',
         's21': 'push', 's22': 'blur', 's23': 'push', 's24': 'none', 's25': 'push', 's26': 'none', 's27': 'blur', 's28': 'rise', 's29': 'push', 's30': 'push',
         's31': 'push', 's32': 'blur', 's33': 'blur', 's34': 'rise'}
COOL = {'s01': .55, 's12': .4, 's22': .35, 's24': .35, 's26': .8, 's30': .45, 's32': .8, 's33': .45}
TIMER = {**{s: 'run' for s in ['s15', 's16', 's17', 's18', 's19', 's21', 's22', 's23', 's24', 's25', 's26']}, 's20': 'ff'}

# ---------- 1) 타임라인
audio_parts = []
seg_start_f = 0
TL = []
for si, s in enumerate(SEGS):
    t = 0.0; lines = []
    for li, l in enumerate(s['lines']):
        t += max(l['pre'] * 1.1, PRE0 if li == 0 else GAP)
        if l['at'] is not None: t = max(t, l['at'])
        if 'parts' in l:
            a1, a2 = load(l['parts'][0]), load(l['parts'][1])
            arrs = [(0.0, a1), (len(a1) / SR + l['gap'], a2)]
            d = len(a1) / SR + l['gap'] + len(a2) / SR
        else:
            a = load(l['tts']); arrs = [(0.0, a)]; d = len(a) / SR
        lines.append(dict(text=l['text'], start=t, end=t + d, arrs=arrs, gap_at=(len(arrs[0][1]) / SR if 'parts' in l else None)))
        t += d + l['post'] * 1.1
    dur = t + TAIL
    if s['kind'] == 'clip': dur = max(dur, REFS[s['clip']][1])
    dur = max(dur, s.get('min_dur', 0))
    nf = int(round(dur * FPS))
    T0 = seg_start_f / FPS
    for l in lines:
        for off, arr in l['arrs']: audio_parts.append((T0 + l['start'] + off, arr))
    TL.append(dict(id=s['id'], start_f=seg_start_f, nf=nf, lines=[{k: v for k, v in l.items() if k != 'arrs'} for l in lines]))
    seg_start_f += nf
TOTAL_F = seg_start_f
total = TOTAL_F / FPS
print('total', total, f'{int(total//60)}:{total%60:05.2f}')

# ---------- 2) 오디오 (배경음악 없음, loudnorm I=-14)
buf = np.zeros(int(total * SR) + SR, np.float32)
for t0, arr in audio_parts:
    i = int(round(t0 * SR)); buf[i:i + len(arr)] += arr
buf = buf[:int(round(total * SR))]
if '--noaudio' not in sys.argv:
    pcm = (np.clip(buf, -1, 1) * 32767).astype('<i2')
    with wave.open(f'{V2}/vo_raw.wav', 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(pcm.tobytes())
    r = subprocess.run(['ffmpeg', '-v', 'info', '-y', '-i', f'{V2}/vo_raw.wav', '-af', 'loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json', '-f', 'null', '-'], capture_output=True, text=True)
    m = json.loads(r.stderr[r.stderr.rindex('{'):r.stderr.rindex('}') + 1])
    af = (f"loudnorm=I=-14:TP=-1.5:LRA=11:measured_I={m['input_i']}:measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}:"
          f"measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true,aresample=48000")
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', f'{V2}/vo_raw.wav', '-af', af, '-ar', '48000', '-ac', '2', '-t', f'{total:.4f}', f'{V2}/narration.wav'], check=True)
    print('loudnorm measured', m['input_i'])

# 프레임별 음량(얼굴 캠 PiP 파형용)
hop = SR // FPS
nfr = len(buf) // hop
rms = np.sqrt(np.mean(buf[:nfr * hop].reshape(nfr, hop) ** 2, axis=1))
rms = np.clip(rms / (np.percentile(rms[rms > 1e-4], 95) + 1e-9), 0, 1)
env = np.convolve(rms, np.ones(3) / 3, mode='same')

# ---------- 3) 자막 줄바꿈
def wrap(text, maxc=28):
    if len(text) <= maxc: return [text]
    best = None
    for i, ch in enumerate(text):
        if ch != ' ': continue
        a, b = text[:i], text[i + 1:]
        score = abs(len(a) - len(b)) - (12 if a[-1] in ',.?!”' else 0)
        if max(len(a), len(b)) > 30: score += 50
        if best is None or score < best[0]: best = (score, [a, b])
    return best[1]

BOXES = json.load(open(f'{V2}/pages/boxes.json'))
chapters = []; cue_log = []; jobs = []
chap_no = 0
nseg = len(SEGS)
for k, (s, tl) in enumerate(zip(SEGS, TL)):
    sid = s['id']; D = tl['nf'] / FPS; T0 = tl['start_f'] / FPS
    tail = XF if k < nseg - 1 else 0.0
    cues = []
    for i, l in enumerate(tl['lines']):
        nxt = tl['lines'][i + 1]['start'] if i + 1 < len(tl['lines']) else D
        end = min(nxt, l['end'] + 0.45) if nxt - l['end'] > 0.7 else nxt - 0.02
        txt = l['text']
        cues.append([round(l['start'], 3), round(end, 3), wrap(txt)])
        cue_log.append((T0 + l['start'], T0 + end, ' / '.join(wrap(txt))))
    chap = None
    if s.get('chapter'):
        chap_no += 1; chapters.append((T0, s['chapter'])); chap = dict(no=chap_no, title=s['chapter'])
    f0 = tl['start_f']; f1 = f0 + tl['nf'] + int(round(tail * FPS))
    spec = dict(id=sid, D=round(D, 4), tail=tail, t0=round(T0, 3), lines=[dict(s=round(l['start'], 3), e=round(l['end'], 3), text=l['text'], g=l['gap_at']) for l in tl['lines']],
                cues=cues, chapter=chap, rec=sid in REC, pip=sid in PIP, enter=ENTER.get(sid, 'push'), exit='push', cool=COOL.get(sid, .3),
                env=[round(float(x), 3) for x in env[f0:f1]] if sid in PIP else [])
    if sid in TIMER:
        spec['timer'] = dict(mode=TIMER[sid], digits='--:--', rot0=round(T0 * 14, 1), fadeIn=(sid == 's15'))
    nxt_enter = ENTER.get(SEGS[k + 1]['id'], 'push') if k + 1 < nseg else 'none'
    spec['exit'] = {'none': 'none', 'blur': 'blur', 'rise': 'rise'}.get(nxt_enter, 'push')
    nfr_all = tl['nf'] + int(round(tail * FPS))
    if s['kind'] == 'clip':
        ref, rdur = REFS[s['clip']]
        src = open(f'{REF}/{ref}/index.html').read()
        src = re.sub(r'<link rel="preconnect"[^>]*>\n?', '', src)
        src = re.sub(r'<link href="https://fonts.googleapis.com[^>]*>', '<link rel="stylesheet" href="fonts-ref.css">', src)
        src = src.replace('https://cdn.jsdelivr.net/npm/gsap@3.12.5/dist/gsap.min.js', 'gsap.min.js')
        if ref == '03-terminal':   # 자막과 같은 말 → 화면 강조는 짧게
            src = src.replace('<span class="w k">터미널이</span><span class="w">뭐냐고요?</span>', '<span class="w k">터미널</span><span class="w" style="margin-left:-.22em">?</span>')
        anchors = {'01-restaurant-hall': [0.1, 1.5], '02-roadmap': [0.1, 4.6], '03-terminal': [0.1, 2.8, 4.8, 7.7, 10.2]}[ref]
        L = tl['lines']
        if ref == '01-restaurant-hall':
            pts = [(L[0]['start'], 0.1), (L[0]['start'] + 0.42 * (L[0]['end'] - L[0]['start']), 1.5)]
        else:
            pts = [(L[i]['start'], a) for i, a in enumerate(anchors)]
        warp = [(0.0, 0.0)] + [(round(a, 3), b) for a, b in pts] + [(round(max(D, pts[-1][0] + rdur - pts[-1][1]), 3), rdur)]
        spec['warp'] = warp
        spec['exit'] = 'blur' if spec['exit'] != 'none' else 'none'
        src = src.replace('</body>', f'<script>window.SPEC={json.dumps(spec, ensure_ascii=False)};</script>\n<script src="ref-overlay.js"></script>\n</body>')
        open(f'{V2}/html/{sid}.html', 'w').write(src)
    else:
        html = f'''<!DOCTYPE html><html lang="ko"><head><meta charset="UTF-8"><title>EP01 v2 {sid}</title>
<link rel="stylesheet" href="style.css"><script src="gsap.min.js"></script></head>
<body><div id="stage"></div>
<script>window.SPEC={json.dumps(spec, ensure_ascii=False)};window.BOXES={json.dumps(BOXES)};</script>
<script src="engine.js"></script><script src="scenes.js"></script><script>boot();</script></body></html>'''
        open(f'{V2}/html/{sid}.html', 'w').write(html)
    jobs.append(dict(id=sid, html=f'{V2}/html/{sid}.html', out=f'{V2}/seg/{sid}.mp4', frames=nfr_all, start_f=tl['start_f'], nf=tl['nf']))

json.dump(jobs, open(f'{V2}/jobs.json', 'w'), indent=0)
json.dump(dict(TL=TL, total_f=TOTAL_F), open(f'{V2}/timeline.json', 'w'), ensure_ascii=False, indent=0)
def ts(t): return f'{int(t//60)}:{int(t%60):02d}'
with open(f'{V2}/chapters.txt', 'w') as f:
    f.write('# EP01 롱폼 완성본 시안 v2 — EP01-롱폼-완성본-v2.mp4 기준 챕터\n')
    for t, c in chapters: f.write(f'{ts(t)} {c}\n')
    f.write(f'\n# 전체 길이 {ts(total)} ({total:.2f}초)\n')
with open(f'{V2}/cues.tsv', 'w') as f:
    for a, b, t in cue_log: f.write(f'{a:.2f}\t{b:.2f}\t{t}\n')
print(open(f'{V2}/chapters.txt').read())
for j, tl in zip(jobs, TL):
    print(j['id'], j['frames'], ' | '.join(f"{l['start']:.2f}-{l['end']:.2f}" for l in tl['lines']))
