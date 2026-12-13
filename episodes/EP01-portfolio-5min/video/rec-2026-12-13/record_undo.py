# 보충 녹화: 같은 대화를 이어서(--continue) 되돌리기 메뉴의 두 번째 화면(Restore code 등)까지 보여주고 Never mind로 나온다
import os, sys, time, json, hashlib, shutil
from ptylib import Session
HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.join(sys.argv[1], 'my-portfolio')
OUT = os.path.join(HERE, 'take2'); os.makedirs(OUT, exist_ok=True)
ESC, UP, DOWN, CR = chr(27), chr(27) + '[A', chr(27) + '[B', chr(13)
h = lambda: hashlib.md5(open(os.path.join(FOLDER, 'index.html'), 'rb').read()).hexdigest()
h0 = h()
ps = 'powershell.exe -NoLogo -NoProfile -NoExit -ExecutionPolicy Bypass -File ' + os.path.join(HERE, 'init.ps1')
s = Session(ps, FOLDER, 100, 27, os.path.join(OUT, 'session.cast'))
def dump(n): open(os.path.join(OUT, n + '.txt'), 'w', encoding='utf-8').write(s.text())
try:
    time.sleep(2.5); s.type('claude --continue', cps=12); s.send(CR); s.mark('claude_enter')
    s.wait_quiet(3.0, 40); s.mark('ready'); dump('ready'); time.sleep(1.5)
    s.mark('undo_typing'); s.type('/undo', cps=6); time.sleep(1.0); s.send(CR); s.mark('undo_sent')
    s.wait_for(lambda t: 'Rewind' in t, 15); s.wait_quiet(1.0, 10); s.mark('undo_menu'); dump('menu'); time.sleep(2.5)
    # 목록 맨 아래 (current)에서 두 칸 위 = "색을 파스텔톤으로 바꿔줘"
    s.send(UP); time.sleep(0.9); s.send(UP); s.mark('undo_up'); time.sleep(1.5)
    s.send(CR); s.mark('undo_pick'); s.wait_for(lambda t: 'Never mind' in t, 10); time.sleep(0.6); dump('options'); s.mark('undo_options'); time.sleep(4.0)
    ok = False
    for _ in range(8):
        lines = s.text().split('\n')
        cur = [i for i, l in enumerate(lines) if '❯' in l]
        nm = [i for i, l in enumerate(lines) if 'Never mind' in l]
        if not nm or not cur: break
        if cur[-1] == nm[0]: ok = True; break
        s.send(DOWN if cur[-1] < nm[0] else UP); time.sleep(0.8)
    dump('nevermind')
    if ok:
        s.mark('undo_nevermind'); time.sleep(1.0); s.send(CR)
    else:
        s.mark('undo_esc'); s.send(ESC); time.sleep(1); s.send(ESC)
    time.sleep(2.0)
    if 'Rewind' in s.text(): s.send(ESC); s.mark('esc_list'); time.sleep(1.5)
    s.wait_quiet(1.5, 10); s.mark('back'); dump('back')
    s.type('/exit', cps=6); time.sleep(0.6); s.send(CR); s.mark('exit'); time.sleep(3)
finally:
    json.dump(s.events, open(os.path.join(OUT, 'events.json'), 'w'), indent=0)
    s.close()
    print('index.html same:', h() == h0)
    if h() != h0:
        shutil.copy(os.path.join(HERE, 'take', 'snaps', 'p3', 'index.html'), os.path.join(FOLDER, 'index.html')); print('restored from p3 snapshot')
