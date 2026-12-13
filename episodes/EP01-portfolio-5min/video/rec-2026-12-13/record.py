# EP01 실습 실제 녹화: 바탕화면 my-portfolio 폴더에서 claude를 켜고 대본 순서대로 부탁한다.
# 출력은 session.cast(asciicast v2), 시점 표시는 events.json, 단계별 폴더 사본은 snaps/
import os, sys, time, json, shutil
from ptylib import Session

HERE = os.path.dirname(os.path.abspath(__file__))
DESK = sys.argv[1]
FOLDER = os.path.join(DESK, 'my-portfolio')
OUT = os.path.join(HERE, 'take')
os.makedirs(OUT, exist_ok=True)
os.makedirs(FOLDER, exist_ok=True)
assert not os.listdir(FOLDER), 'my-portfolio 폴더가 비어 있지 않음'

P1 = '내 포트폴리오 홈페이지 만들어줘. 자기소개랑 프로젝트 3개 넣어서 깔끔하게!'
P2 = '''내 정보로 바꿔줘.
이름은 김하늘이고 데이터 분석가야. 한 줄 소개는 "숫자 속에서 이야기를 찾는 데이터 분석가"로 해줘. 이메일은 hello@example.com이야.
프로젝트 3개는 이거야.
1. 매출 대시보드: 동네 카페 1년 치 매출로 요일·시간대별 인기 메뉴를 찾았어. 엑셀, 피벗 테이블 사용.
2. 고객 이탈 분석: 온라인 쇼핑몰 주문 기록에서 발길이 끊기기 쉬운 고객 특징을 찾아서 쿠폰 대상을 정했어. SQL 사용.
3. 설문 리포트: 고객 설문 500건에서 만족도에 영향을 주는 요인 3가지를 찾았어. 구글 시트, 파이썬 사용.
그리고 파일 하나로 만들어줘. 더블클릭하면 바로 열리게.'''
P3 = '색을 파스텔톤으로 바꿔줘'
P4 = '방금 만든 파일 어디 있어? 어떻게 열어?'

ps = 'powershell.exe -NoLogo -NoProfile -NoExit -ExecutionPolicy Bypass -File ' + os.path.join(HERE, 'init.ps1')
s = Session(ps, FOLDER, 100, 27, os.path.join(OUT, 'session.cast'))


def save():
    json.dump(s.events, open(os.path.join(OUT, 'events.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=0)


def snap(name):
    d = os.path.join(OUT, 'snaps', name)
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(FOLDER, d)
    open(os.path.join(OUT, 'snaps', name + '.screen.txt'), 'w', encoding='utf-8').write(s.text())
    s.mark(f'{name}_files:' + ','.join(sorted(os.listdir(FOLDER))))


BUSY = ('esc to interrupt',)
ASK = ('Enter to select', 'to navigate')
PERM = ('Do you want to',)


def ask(prompt, name, paste=False, min_wait=8, timeout=900):
    s.mark(f'{name}_typing')
    if paste:
        s.paste(prompt); time.sleep(3.5)
    else:
        s.type(prompt, cps=9); time.sleep(1.2)
    s.send('\r'); t_sent = time.time(); s.mark(f'{name}_sent')
    end = time.time() + timeout
    while time.time() < end:
        t = s.text()
        if any(k in t for k in PERM):
            time.sleep(1.8); s.mark(f'{name}_permission'); s.send('\r'); time.sleep(1.5); continue
        busy = any(k in t for k in BUSY)
        if not busy and any(k in t for k in ASK) and s.quiet_for() > 1.5:
            time.sleep(2.0); s.mark(f'{name}_question'); s.send('\r'); time.sleep(1.5); continue
        if not busy and s.quiet_for() >= 5 and time.time() - t_sent > min_wait:
            break
        time.sleep(0.25)
    s.mark(f'{name}_done'); save()


try:
    time.sleep(2.5); s.mark('shell_ready')
    s.type('claude', cps=6); time.sleep(0.6); s.send('\r'); s.mark('claude_enter')
    if s.wait_for(lambda t: 'trust this folder' in t, timeout=40):
        s.wait_quiet(1.0, 10); s.mark('trust_shown'); time.sleep(3.0)
        s.send('\x1b[B'); s.mark('trust_down'); time.sleep(1.4)
        s.send('\r'); s.mark('trust_yes')
    else:
        s.mark('trust_not_shown')
    s.wait_quiet(3.0, 40); s.mark('ready'); time.sleep(1.5)
    ask(P1, 'p1'); snap('p1'); time.sleep(2)
    ask(P2, 'p2', paste=True); snap('p2'); time.sleep(2)
    ask(P3, 'p3'); snap('p3'); time.sleep(2)

    # 되돌리기 메뉴만 보여주고 실제로 되돌리지는 않는다
    s.mark('undo_typing'); s.type('/undo', cps=6); time.sleep(1.0); s.send('\r'); s.mark('undo_sent')
    s.wait_quiet(1.5, 15); s.mark('undo_menu'); time.sleep(3.0)
    open(os.path.join(OUT, 'undo1.screen.txt'), 'w', encoding='utf-8').write(s.text())
    if 'Restore' not in s.text():
        s.send('\x1b[A'); time.sleep(1.2); s.mark('undo_up')
        s.send('\r'); s.wait_quiet(1.5, 10); s.mark('undo_options'); time.sleep(3.5)
    open(os.path.join(OUT, 'undo2.screen.txt'), 'w', encoding='utf-8').write(s.text())
    for _ in range(6):
        t = s.text()
        if '❯ Never mind' in t or '❯ 4. Never mind' in t or ('Never mind' in t and '❯' in t.split('Never mind')[0][-6:]):
            break
        if 'Never mind' not in t:
            break
        s.send('\x1b[B'); time.sleep(0.7)
    if 'Never mind' in s.text():
        s.mark('undo_nevermind'); time.sleep(1.0); s.send('\r')
    else:
        s.mark('undo_esc'); s.send('\x1b')
    time.sleep(2.0)
    t = s.text()
    if 'Restore' in t or 'Rewind' in t:
        s.send('\x1b'); time.sleep(1.5); s.mark('undo_esc2')
    s.wait_quiet(2.0, 15)
    snap('after_undo'); time.sleep(1.5)

    ask(P4, 'p4'); time.sleep(2.5)
    s.type('/exit', cps=6); time.sleep(0.8); s.send('\r'); s.mark('exit')
    time.sleep(4)
finally:
    save()
    s.close()
    print('DONE')
