# 새 PowerShell 창에서 버전 확인 명령 한 줄(1편 따라 한 분 확인 / 설치 뒤 확인)
import os, sys, time, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'rec'))
from ptylib import Session
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'ver')
REC = os.path.join(HERE, '..', 'rec')
ps = 'powershell.exe -NoLogo -NoProfile -NoExit -ExecutionPolicy Bypass -File ' + os.path.join(REC, 'init.ps1')
s = Session(ps, os.path.expanduser('~'), 72, 10, os.path.join(OUT, 'session.cast'))
try:
    time.sleep(2.5); s.mark('typing'); s.type('claude --version', cps=9); time.sleep(0.6); s.send(chr(13)); s.mark('enter')
    s.wait_for(lambda t: '(Claude Code)' in t, 30); s.mark('shown'); time.sleep(4.0); s.mark('end')
    open(os.path.join(OUT, 'screen.txt'), 'w', encoding='utf-8').write(s.text())
finally:
    s.close()
