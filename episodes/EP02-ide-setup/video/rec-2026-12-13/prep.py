# 녹화 전 준비: 바탕화면 my-portfolio = EP02 시작 파일 한 장, Claude Code 폴더 신뢰 기록을 '처음' 상태로
import json, os, shutil, sys, time
DESK = r'C:\Users\yenini\OneDrive\바탕 화면'
START = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'EDA_wm', 'episodes', 'EP02-ide-setup', 'demo', 'start', 'index.html')
p = os.path.join(DESK, 'my-portfolio')
keep = os.path.join(DESK, 'my-portfolio-1편결과')
if os.path.exists(p) and not os.path.exists(keep):
    with open(os.path.join(p, 'index.html'), encoding='utf-8') as f: assert '김하늘' in f.read()   # 1편 녹화 결과인지 확인하고 옮김
    shutil.move(p, keep)
if os.path.exists(p): shutil.rmtree(p)
os.makedirs(p); shutil.copyfile(START, os.path.join(p, 'index.html'))
cfg = os.path.expanduser('~/.claude.json')
shutil.copyfile(cfg, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'claude.json.bak'))
d = json.load(open(cfg, encoding='utf-8'))
for k, v in d.get('projects', {}).items():
    if k.lower() == 'c:/users/yenini/onedrive/바탕 화면/my-portfolio': v['hasTrustDialogAccepted'] = False; print('reset', k)
tmp = cfg + '.ep02tmp'; json.dump(d, open(tmp, 'w', encoding='utf-8'), indent=2, ensure_ascii=False); os.replace(tmp, cfg)
print(os.listdir(p), os.listdir(DESK))
