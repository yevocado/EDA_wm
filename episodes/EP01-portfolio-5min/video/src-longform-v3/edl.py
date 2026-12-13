# EP01 롱폼 v3 — 실제 녹화(터미널) 편집 결정표
#  - 장면 안 시각(초) → 녹화 원본 시각(초) 대응점을 직선으로 이어서 프레임마다 어느 순간을 보여줄지 정한다.
#  - 기울기 1 = 실제 속도, 1보다 크면 빨리감기(패널에 ×N 표시), 0에 가까우면 그 화면에 머무름.
#  - 결과: ../rec/clips_take.json·clips_take2.json(터미널 영상 렌더용), v2/html/s*.html의 SPEC(자막 제거·녹화 구간·실측 타이머)
import json, re, glob, os

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.join(HERE, 'v2')
REC = os.path.join(HERE, '..', 'rec')
FPS, TAIL = 30, 0.4
T0 = 4.107            # take: claude 엔터 친 순간 = 타이머 0
DONE3 = 196.58        # take: 세 번째 부탁(파스텔) 끝난 순간
PANEL = dict(x=284, y=118, w=1352, h=908)

TL = {s['id']: s for s in json.load(open(os.path.join(V2, 'timeline.json'), encoding='utf-8'))['TL']}
D = {k: v['nf'] / FPS for k, v in TL.items()}

# 장면: [(시작, 끝, 원본, [(장면 시각, 원본 시각), ...]), ...]  끝이 None이면 장면 끝(+크로스페이드 꼬리)까지
EDL = {
    's08': [(0.0, None, 'take', [(0.0, 46.6), (None, 57.3)])],                       # Write(index.html)가 뜨는 순간
    's17': [(0.0, 3.9, 'take', [(0.0, 1.6), (0.5, 2.3), (2.5, 4.4), (3.9, 5.6)]),      # claude 치고 엔터
            # 3.9~13.5: 화면 색·로그인 안내(처음 한 번만 나오는 화면)는 원래 모션그래픽 그대로
            (13.5, None, 'take', [(13.5, 5.6), (15.2, 6.5), (21.9, 6.6), (23.5, 8.6), (24.9, 10.3), (26.5, 14.4), (None, 15.6)])],  # 폴더 신뢰 → ↓ → 엔터
    's18': [(0.0, None, 'take', [(0.0, 15.6), (7.1, 15.75), (13.2, 21.5), (14.4, 21.9), (None, 24.1)])],   # 프롬프트 1 타이핑·엔터
    's19': [(0.0, None, 'take', [(0.0, 24.1), (None, 42.7)])],                         # 오토 모드로 일하는 중(실제 속도)
    's20': [(0.0, None, 'take', [(0.0, 42.7), (None, 80.3)])],                         # 빨리감기
    's21': [(0.0, None, 'take', [(0.0, 80.3), (1.2, 81.5), (None, 86.4)])],            # 완료 요약(파일 3개, 홍길동)
    's23': [(0.0, None, 'take', [(0.0, 86.8), (2.6, 89.6), (7.6, 89.8), (8.6, 92.4), (None, 112.0)])],      # 프롬프트 2 붙여넣기·엔터
    's24': [(0.0, 3.4, 'take', [(0.0, 112.0), (3.4, 147.2)])],                         # 빨리감기 → 브라우저
    's25': [(0.0, None, 'take', [(0.0, 147.3), (7.3, 148.8), (9.9, 151.6), (10.6, 152.4), (None, 196.8)])], # 프롬프트 3 → 빨리감기
    's29': [(11.3, None, 'take', [(11.3, 6.5), (13.3, 8.53), (14.9, 10.13), (16.5, 13.0), (None, 14.8)])],  # 신뢰 화면 다시: ↓ → 엔터
    's30': [(9.8, None, 'take2', [(9.8, 8.9), (13.4, 12.5), (15.2, 12.7), (18.0, 16.4), (18.9, 17.3), (None, 27.0)])],  # /undo → Restore code 메뉴
    's31': [(5.4, None, 'take', [(5.4, 208.5), (9.7, 212.6), (10.3, 213.3), (None, 224.0)])],               # 프롬프트 4: 파일 어디 있어?
}
TIMER_SCENES = ['s15', 's16', 's17', 's18', 's19', 's20', 's21', 's22', 's23', 's24', 's25', 's26']


def lin(pts, t):
    if t <= pts[0][0]: return pts[0][1]
    for (a, va), (b, vb) in zip(pts, pts[1:]):
        if t <= b: return va + (vb - va) * (t - a) / max(b - a, 1e-9)
    return pts[-1][1]


def mmss(s):
    s = max(0, int(s + 1e-6)); return f'{s // 60:02d}:{s % 60:02d}'


clips = {'take': [], 'take2': []}
spec_add = {}
clock_prev = 0.0
for sid in sorted(D, key=lambda k: TL[k]['start_f']):
    end = D[sid] + TAIL
    wins, clock = [], []
    for k, (a, b, cast, pts) in enumerate(EDL.get(sid, [])):
        b = end if b is None else b
        pts = [(b if t is None else t, v) for t, v in pts]
        n = int(round((b - a) * FPS))
        frames = []
        for i in range(n):
            t = a + i / FPS
            s = lin(pts, t)
            slope = (lin(pts, t + 0.5) - lin(pts, t - 0.5))
            ff = int(round(slope)) if slope > 1.6 else 1
            frames.append([round(s, 4), ff])
        cid = f'{sid}_{k}'
        clips[cast].append(dict(id=cid, out=os.path.join(REC, 'clips', cid + '.mp4').replace('\\', '/'), frames=frames))
        wins.append([round(a, 3), round(b, 3), int(a > 0.01), int(b < end - 0.01), cid])
        if cast == 'take':
            clock += [(round(t, 3), round(max(0.0, v - T0), 3)) for t, v in pts]
    if sid in TIMER_SCENES:
        if sid in ('s15', 's16'):
            clock = [(0.0, 0.0)]
        elif not clock:
            clock = [(0.0, clock_prev)]
        clock_prev = clock[-1][1]
    spec_add[sid] = dict(wins=wins, clock=clock)

for k, v in clips.items():
    json.dump(v, open(os.path.join(REC, f'clips_{k}.json'), 'w'))
    print(k, len(v), 'clips', sum(len(c['frames']) for c in v), 'frames')

final_time = mmss(DONE3 - T0)
print('final timer', final_time)

# ---- 장면 HTML의 SPEC 고치기: 자막 빼기, '실제 녹화로 교체' 표시 빼기, 녹화 구간·타이머·페이지 상자
BOXES = json.load(open(os.path.join(V2, 'pages', 'boxes.json')))
for f in sorted(glob.glob(os.path.join(V2, 'html', 's*.html'))):
    src = open(f, encoding='utf-8').read()
    m = re.search(r'window\.SPEC=(\{.*?\});(?=window\.BOXES|</script>)', src)
    sp = json.loads(m.group(1))
    sid = sp['id']
    sp['cues'] = []
    sp['rec'] = False
    add = spec_add.get(sid, {})
    if add.get('wins'):
        sp['recWin'] = [w[:4] for w in add['wins']]
        sp['recPanel'] = PANEL
    if sp.get('timer'):
        sp['timer']['clock'] = add.get('clock') or [(0.0, 0.0)]
        if sid in ('s15', 's16'): sp['timer']['mode'] = 'stop'
    if sid == 's27':
        sp['finalTime'] = final_time
    new = src[:m.start(1)] + json.dumps(sp, ensure_ascii=False) + src[m.end(1):]
    new = re.sub(r'window\.BOXES=\{.*?\};', lambda _: 'window.BOXES=' + json.dumps(BOXES) + ';', new)
    open(f, 'w', encoding='utf-8').write(new)

json.dump(dict(panel=PANEL, wins={k: v['wins'] for k, v in spec_add.items() if v['wins']}, final_time=final_time),
          open(os.path.join(HERE, 'overlay.json'), 'w'), indent=1)
print(json.dumps({k: v['clock'] for k, v in spec_add.items() if v['clock']}, ensure_ascii=False)[:1500])
