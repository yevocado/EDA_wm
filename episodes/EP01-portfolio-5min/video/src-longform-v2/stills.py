import json, subprocess
V2 = '/tmp/claude-0/s/873724833975/scratchpad/longform/v2'
jobs = {j['id']: j for j in json.load(open(f'{V2}/jobs.json'))}
TL = {t['id']: t for t in json.load(open(f'{V2}/timeline.json'))['TL']}
def at(sid, li, frac=None, plus=0.0):
    t = TL[sid]; l = t['lines'][li]
    x = l['start'] + (frac * (l['end'] - l['start']) if frac is not None else 0) + plus
    return t['start_f'] / 30 + x
S = [('01-hook', at('s01', 1, .7)), ('02-concept', at('s07', 1, .75)), ('03-practice-start', at('s13', 0, .8)),
     ('04-jjan', at('s22', 0, None, .55)), ('05-stuck', at('s29', 3, .75)), ('06-next', at('s33', 0, .95)), ('07-hack-fix', at('s16', 3, None, 1.2)),
     ('08-new-make-see-say', at('s12', 3, .85)), ('09-new-trust-folder', at('s17', 3, .8)), ('10-new-undo-menu', at('s30', 4, .6))]
for name, t in S:
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', f'{t:.3f}', '-i', f'{V2}/EP01-롱폼-완성본-v2.mp4', '-frames:v', '1', '-vf', 'scale=960:-2:flags=lanczos', f'{V2}/stills/{name}.png'], check=True)
    print(name, f'{int(t//60)}:{t%60:05.2f}')
