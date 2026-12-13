# EP02 롱폼 v1 — 장면표·멘트 시각(낭독 속도 기준)·장면 HTML·렌더 작업표·내레이션 안내 SRT·챕터를 만든다
# 내레이션 음성은 없다(크리에이터가 녹음). 멘트 시각은 초당 7자(공백 포함, 분당 420자)로 잡은 자리다. EP01 v2 TTS는 초당 8.4자였다.
import json, os, math, re
HERE = os.path.dirname(os.path.abspath(__file__))
FPS, XF = 30, 0.4
CPS, PRE0, GAP, POST = 7.0, 0.55, 0.5, 0.7

def dur(t):           # 낭독 길이(초)
    return max(1.0, len(t) / CPS)

# 장면: id, 챕터(번호, 제목), 멘트 [(문장, 앞에 더 쉴 초)], 종류, 옵션
# kind: 'scene' = scenes.js 장면, 'motion' = 저장소 모션그래픽(길이 고정, 멘트 시작 시각 고정)
S = []
def sc(id, lines, chapter=None, kind='scene', **o):
    S.append(dict(id=id, lines=[l if isinstance(l, tuple) else (l, 0) for l in lines], chapter=chapter, kind=kind, **o))

sc('e01', [('위쪽은 제가 직접 고치고요.', 0.4), ('아래쪽은 AI한테 부탁했어요.', 2.2), ('한 화면 안에서요.', 3.2)], (1, '내 손으로 한 줄, AI가 한 줄'), post=2.4, enter='blur')
sc('e02', ['IDE가 뭔데? 뭐부터 깔아야 해?', '1편 보고 설치에서 멈추셨다면, 오늘 이 화면까지 같이 가요.', '설치도 처음부터 해요.'], pip=True, enter='rise')
sc('e03', ['지난 시간엔 말로만 부탁해서 이 포트폴리오를 만들었어요.', ('HTML 파일 하나짜리였죠.', 0.6)], (2, '오늘 배울 것'), post=1.4)
sc('e04', ['오늘은 세 가지예요.', '하나, IDE랑 터미널은 뭐가 다른지.', '둘, 폴더와 파일.', '셋, 설치하고 내 손으로 직접 고치기.'], pip=True, enter='rise')
sc('e05', [(0.0, '식당으로 치면 오늘도 홀이에요.'), (2.8, '다만 오늘은 직원한테 말만 하지 않고,'), (5.4, '제가 직접 홀 설계도를 펼쳐 볼 거예요.')], kind='motion', src='01-hall-blueprint', D=10.0)
sc('e06', [(0.0, '1편에서 까만 창, 기억나세요?'), (2.8, '터미널이에요. 컴퓨터한테 글자로 말을 거는 창구죠.'), (7.6, '창구라서 글자만 오가요.'), (10.0, '파일을 펼쳐 놓고 한눈에 보기는 어려워요.')],
   (3, '터미널은 창구, IDE는 작업실'), kind='motion', src='02-terminal-window', D=14.0)
sc('e07', [(0.0, '그래서 오늘은 작업실을 하나 차려요.'), (3.3, '설계도를 펼쳐 보는 책상이 있고요.'), (6.5, '파일을 꽂아 두는 선반이 있고요.'), (9.6, '벽에는 아까 그 창구까지 붙어 있어요.'),
           (13.1, '보고, 고치고, 저장하고, 직원한테 말 걸기까지 한 방에서 해요.'), (19.3, '이런 작업실을 IDE라고 불러요.'), (21.8, '통합 개발 환경이라는 뜻인데, 이름만 어려워요.'), (25.0, '그냥 작업실이에요.')],
   kind='motion', src='03-workshop', D=28.0)
sc('e08', ['오늘 설치할 VS Code가 그런 작업실 중 하나예요.', ('보세요. 왼쪽이 선반, 가운데가 책상, 아래가 창구예요.', 0.3)], post=2.6)
sc('e09', [(0.0, '참고로 작업실은'), (1.4, '식당 안의 한 구역이 아니에요.'), (4.3, '가게를 고칠 때 들어가는 곳이에요.')], kind='motion', src='04-workshop-outside', D=9.0)
sc('e10', [(0.0, '두 번째, 폴더와 파일.'), (2.2, '파일은 종이 한 장이에요.'), (4.6, '설계도 한 장,'), (5.8, '사진 한 장.'), (7.2, '폴더는 그 종이를 모아 두는 파일철이고요.')],
   (4, '폴더와 파일: 종이와 파일철'), kind='motion', src='05-file-folder', D=12.0)
sc('e11', ['1편에서 만든 index.html이 종이 한 장, my-portfolio가 파일철이에요.', ('뒤에 붙은 점 html은 꼬리표예요. 브라우저용 설계도라는 표시죠.', 0.4)], post=1.0)
sc('e12', ['그리고 오늘 제일 중요한 한 문장.', ('Claude Code는 내가 켠 폴더 안에서 일해요.', 0.3), '그래서 어느 파일철에서 켜는지 꼭 봐야 해요.'], post=1.0)
sc('e13', [(0.0, '여기서 길이 둘로 나뉘어요.'), (2.6, '1편 따라 하신 분은 터미널에 이 버전 확인 명령을 쳐 보세요.'), (8.6, '숫자가 나오면 설치 끝.'), (10.2, '{JUMP} 건너뛰세요.'), (12.6, '처음 오신 분은 저랑 설치부터 해요.')],
   (5, '갈림길: 1편 보신 분은 {JUMPC}'), kind='motion', src='06-ab-split', D=16.0)
sc('e14', ['먼저 준비물.', 'Claude Code는 무료 플랜으로는 못 써요.', '유료 구독이나, 쓴 만큼 내는 Console 계정이 있어야 해요.'], (6, '[처음 오신 분] Claude Code 설치'), pip=True, post=1.6)
sc('e15', ['이제 창구, 터미널을 열어요.', '맥은 커맨드랑 스페이스를 같이 누르고, Terminal 치고 엔터.', '윈도우는 윈도우 키랑 X를 같이 누르고, PowerShell을 골라요.'], post=1.0)
sc('e16', ['설명란 공식 문서에서 설치 명령 한 줄을 복사해 붙여 넣고, 엔터.', '꼭 공식 문서에서만 복사하세요.', '인터넷에서 받은 걸 바로 실행하는 거라, 출처가 중요하거든요.'], post=0.8)
sc('e17', [('멈춘 것 같아도 기다리세요.', 0.8), ('설치 완료 문구가 나오면, 터미널 창을 닫고 새로 열어요.', 1.4), ('새 창에서 버전 확인 명령을 치고, 숫자랑 Claude Code가 나오면 성공이에요.', 0.4), '로그인은 조금 이따 VS Code 안에서 할게요.'], post=1.2)
sc('e18', ['1편 따라 하신 분, 여기서 만나요.', '이제 작업실, VS Code를 깔아요.', '공식 사이트에서 내 컴퓨터에 맞는 파일을 받아서 설치하면 돼요.',
           ('처음 켜면 로그인하라는 창이 떠요. 오늘은 필요 없으니까 아래 Continue without Signing In.', 0.6), ('화면이 영어여도 괜찮아요. 자막 달아 드릴게요.', 1.6)], (7, 'VS Code 설치 (1편 보신 분 여기서 합류)'), post=1.6)
sc('e19', ['파일철도 준비해요.', '1편 하신 분은 바탕화면의 my-portfolio 그대로 쓰시면 돼요.', '처음 오신 분은 설명란 자료에서 index.html을 받아요. 바탕화면 my-portfolio 폴더에 한 장만 넣어 주세요.', '더블클릭해서 브라우저에 열어 두고요.'], post=1.4)
sc('e20', ['여기서부터는 다 같이 해요.', ('위쪽 메뉴에서 File, Open Folder.', 0.2), ('파일이 아니라 폴더를 열어요. my-portfolio 파일철 통째로요.', 0.6)], (8, '폴더 열고 내 손으로 고치기'), post=1.2)
sc('e21', ['왼쪽 선반에 index.html 한 장이 보여요.', '지금 내 포트폴리오는 설계도 딱 한 장이에요.', ('꺾쇠 안쪽은 브라우저용 기호라 오늘은 안 건드려요. 읽는 법은 4편에서요.', 0.6)], post=1.0)
sc('e22', ["먼저 '프로젝트 보기'를 찾아요. 컨트롤 F, 맥은 커맨드 F.", ("'보기'를 '구경하기'로 바꿔요. 꺾쇠 바깥 한글만요.", 1.0)], post=1.8)
sc('e23', ['이름 탭에 동그라미가 생겼죠. 아직 저장 안 했다는 표시예요.', '그리고 저장. 컨트롤 S, 맥은 커맨드 S.', '저장은 고친 종이를 파일철에 다시 꽂는 거예요.', ('브라우저로 가서 새로고침.', 0.4), ("버튼이 '프로젝트 구경하기'로 바뀌었어요.", 0.6), '제 손으로 고쳤어요.'], post=1.4)
sc('e24', ['이제 같은 화면에서 직원을 불러요.', '위쪽 메뉴 Terminal, New Terminal.', ('아래에 창구가 열렸죠. 창구는 위로 끌어서 키워도 돼요.', 1.0), ('claude 치고 엔터.', 0.8)], (9, 'VS Code 안에서 Claude Code 켜기'), post=0.6)
sc('e25', ['1편 하신 분은 이 폴더를 이미 믿는다고 골랐죠.', '그래서 바로 입력칸이 떠요.', ('처음 오신 분은요.', 0.6), '화면 색은 그냥 엔터, 로그인은 1번 구독 계정, 안내는 읽고 엔터.',
           ('그리고 이 화면. Claude Code가 이 폴더를 믿냐고 물어요.', 0.8), '여기서 그냥 엔터 치면 꺼져요. 처음 선택이 No, exit거든요.', ('화살표로 한 칸 내려서 Yes, 엔터.', 0.4)], post=1.4)
sc('e26', ['켜지면 맨 위에 폴더 위치가 나와요. 끝이 my-portfolio면 맞아요.'], post=1.4)
sc('e27', ['이제 부탁해요. 자기소개 끝에 문장 하나만 넣어 달라고요.', ("뒤에 '다른 데는 건드리지 마'를 붙였죠.", 0.4), '범위를 정해 주면, 엉뚱한 데를 덜 건드려요.'], post=0.8)
sc('e28', [('위쪽 설계도에 문장이 생겼어요.', 4.6), ('새로고침하면 자기소개 끝에 새 문장.', 0.6), '제가 고친 버튼 글자도 그대로예요.'], post=1.4)
sc('e29', ['오늘 포트폴리오에 생긴 것.', '제 손으로 고친 버튼 글자, Claude가 넣은 자기소개 한 줄이에요.'], post=2.0)
sc('e30', ['처음엔 막히는 게 정상이에요.', '자주 막히는 세 군데만 볼게요.'], (10, '막히는 곳 3가지'), pip=True, post=1.0)
sc('e31', ['하나. claude를 켰더니 바로 꺼졌어요.', '범인은 이 화면이에요.', '처음 선택이 끝내기인데, 그냥 엔터를 친 거예요.', '다시 claude를 켜고, 화살표로 Yes를 고르고 엔터.'], post=1.4)
sc('e32', ['둘. 고쳤는데 브라우저가 그대로예요.', '아마 저장을 안 하셨을 거예요.', '파일 이름 탭에 동그라미가 있으면, 컨트롤 S, 맥은 커맨드 S.', ('저장하고 새로고침.', 0.3)], post=1.6)
sc('e33', ['셋. Claude가 내 파일을 못 찾아요.', 'VS Code에서 파일만 열었을 수 있어요. 그러면 창구가 엉뚱한 폴더에서 열려요.', ('File, Open Folder로 my-portfolio 폴더를 다시 열어요. 터미널도 새로 열어서 claude를 켜세요.', 0.6)], post=1.2)
sc('e34', ['참고로 VS Code 안에서 버튼으로 쓰는 방법도 있어요.', '자세한 건 18편에서 볼게요. 그 전까진 터미널로 갈게요.'], post=1.0)
sc('e35', ['나머지 막히는 곳은 설명란 실습 안내에 더 적어 뒀어요.'], pip=True, post=1.0)
sc('e36', ['오늘 한 문장 정리.', '작업실을 차리면, 내 포트폴리오를 내 눈으로 보고 내 손으로 고칠 수 있어요.'], (11, '정리와 다음 편 예고'), post=1.2)
sc('e37', ['다음 편, 웹사이트는 식당이에요.', '오늘 본 설계도 한 장으로, 내 포트폴리오가 식당 어디까지 왔는지 지도를 그려 봐요.'], post=1.0)
sc('e38', ['3편 놓치지 않게 구독해 두세요.'], pip=True, post=1.6)

# ---------- 시각 계산 (2번: 갈림길 멘트가 실제 VS Code 설치 챕터 시각을 가리키게)
def layout(jump):
    out, f = [], 0
    for s in S:
        lines = []
        if s['kind'] == 'motion':
            for st, text in [(l[0], l[1]) if isinstance(l[0], (int, float)) else (l[1], l[0]) for l in s['lines']]:
                text = text.replace('{JUMP}', jump[0])
                lines.append(dict(s=st, e=st + dur(text), text=text))
            D = s['D']
        else:
            t = 0.0
            for i, (text, pre) in enumerate(s['lines']):
                t += (PRE0 if i == 0 else GAP) + pre
                lines.append(dict(s=round(t, 3), e=round(t + dur(text), 3), text=text)); t += dur(text)
            D = t + s.get('post', POST)
        nf = int(round(D * FPS))
        ch = s['chapter']
        if ch: ch = (ch[0], ch[1].replace('{JUMPC}', jump[1]))
        out.append(dict(id=s['id'], kind=s['kind'], start_f=f, nf=nf, frames=nf + int(round(XF * FPS)), D=round(nf / FPS, 4), lines=lines, chapter=ch,
                        pip=s.get('pip', False), enter=s.get('enter'), src=s.get('src')))
        f += nf
    return out, f
def mmss(sec): sec = int(sec + .5); return f'{sec // 60}:{sec % 60:02d}'
def kor(sec): sec = int(sec + .5); m, s = divmod(sec, 60); return f'{m}분' + (f' {s}초' if s else '')
def ro(spoken, last):      # 조사: 받침이 있으면(영·삼·육·십·분) '으로', 없거나 ㄹ이면 '로'
    return spoken + ('으로' if last in '036' or spoken.endswith('분') else '로')
TL, total = layout(('?', '?'))
for _ in range(3):
    js = next(x for x in TL if x['id'] == 'e18')['start_f'] / FPS
    TL, total = layout((ro(kor(js), mmss(js)[-1]), ro(mmss(js), mmss(js)[-1])))
JUMP = next(x for x in TL if x['id'] == 'e18')['start_f'] / FPS

# ---------- 장면 HTML
BOX = json.load(open(os.path.join(HERE, 'pages', 'boxes.json')))
HTML = '''<!DOCTYPE html><html lang="ko"><head><meta charset="UTF-8"><title>EP02 {id}</title>
<link rel="stylesheet" href="style.css"><link rel="stylesheet" href="ep2.css"><script src="gsap.min.js"></script></head>
<body><div id="stage"></div>
<script>window.SPEC={spec};window.BOXES={boxes};</script>
<script src="frames.js"></script><script src="engine.js"></script><script src="rec.js"></script><script src="scenes.js"></script><script>boot();</script></body></html>'''
def env(lines, nf):     # 얼굴 캠 자리 파형: 멘트 자리에서만 움직인다(소리 없음, 녹음 자리 표시)
    a = []
    for f in range(nf + 15):
        t = f / FPS; v = 0
        for l in lines:
            if l['s'] <= t <= l['e']: v = .45 + .35 * abs(math.sin(t * 7.3)) * abs(math.cos(t * 2.1))
        a.append(round(v, 3))
    return a
jobs = []
for x in TL:
    if x['kind'] == 'motion':
        jobs.append(dict(id=x['id'], html=os.path.join(HERE, 'motion', x['src'], 'index.html'), out=os.path.join(HERE, 'seg', x['id'] + '.mp4'), frames=x['frames'], start_f=x['start_f'], nf=x['nf'], motion=True))
        continue
    spec = dict(id=x['id'], D=x['D'], tail=XF, t0=round(x['start_f'] / FPS, 3), lines=[dict(s=l['s'], e=l['e'], text=l['text']) for l in x['lines']], cues=[],
                chapter=dict(no=x['chapter'][0], title=x['chapter'][1]) if x['chapter'] else None, pip=x['pip'], enter=x['enter'] or 'push', exit='blur', cool=.3,
                jump=mmss(JUMP))
    if x['pip']: spec['env'] = env(x['lines'], x['nf'])
    open(os.path.join(HERE, 'html', x['id'] + '.html'), 'w', encoding='utf-8').write(
        HTML.format(id=x['id'], spec=json.dumps(spec, ensure_ascii=False), boxes=json.dumps(BOX)))
    jobs.append(dict(id=x['id'], html=os.path.join(HERE, 'html', x['id'] + '.html'), out=os.path.join(HERE, 'seg', x['id'] + '.mp4'), frames=x['frames'], start_f=x['start_f'], nf=x['nf']))
json.dump(jobs, open(os.path.join(HERE, 'jobs.json'), 'w'), indent=1)
json.dump(dict(TL=TL, total_f=total, jump=JUMP), open(os.path.join(HERE, 'timeline.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

# ---------- 내레이션 안내(SRT = 자막 시작점) · 챕터
def ts(sec):
    ms = int(round(sec * 1000)); h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); s, ms = divmod(ms, 1000)
    return f'{h:02d}:{m:02d}:{s:02d},{ms:03d}'
srt, n, chap = [], 1, []
for x in TL:
    T0 = x['start_f'] / FPS
    for l in x['lines']:
        srt.append(f"{n}\n{ts(T0 + l['s'])} --> {ts(T0 + l['e'])}\n{l['text']}\n"); n += 1
    if x['chapter']: chap.append(f"{mmss(T0)} {x['chapter'][1]}")
os.makedirs(os.path.join(HERE, 'out'), exist_ok=True)
open(os.path.join(HERE, 'out', 'EP02-롱폼-v1-내레이션.srt'), 'w', encoding='utf-8').write('\n'.join(srt))
open(os.path.join(HERE, 'out', 'chapters.txt'), 'w', encoding='utf-8').write('\n'.join(chap) + '\n')
print('total', mmss(total / FPS), round(total / FPS, 2), 's  scenes', len(TL), ' VS Code 챕터', mmss(JUMP))
print('\n'.join(chap))

# ---------- 갈림길 모션그래픽(06): 챕터 시각·버전 숫자를 실제 값으로 (저장소 원본은 그대로 두고 복사본만 고친다)
REPO06 = os.path.join(HERE, '..', 'EDA_wm', 'episodes', 'EP02-ide-setup', 'motion', 'longform', '06-ab-split', 'index.html')
h = open(REPO06, encoding='utf-8').read()
cs = [mmss(x['start_f'] / FPS) for x in TL if x['chapter']]
now = mmss(next(x for x in TL if x['id'] == 'e13')['start_f'] / FPS); nxt = mmss(next(x for x in TL if x['id'] == 'e14')['start_f'] / FPS); skip = mmss(JUMP)
h = re.sub(r"const CH = \{[\s\S]*?\n\};", "const CH = {\n  all: %s,\n  end: '%s',\n  now: '%s',\n  next: '%s',\n  skip: '%s',\n};" % (json.dumps(cs).replace('"', "'"), mmss(total / FPS), now, nxt, skip), h)
h = h.replace('<span class="tc" id="tcSkip">4:30</span>', f'<span class="tc" id="tcSkip">{skip}</span>').replace('2.1.339', '2.1.346').replace("READY 3:00 4:30", f"READY {now} {skip}")
open(os.path.join(HERE, 'motion', '06-ab-split', 'index.html'), 'w', encoding='utf-8').write(h)
print('06:', now, nxt, skip, cs)
