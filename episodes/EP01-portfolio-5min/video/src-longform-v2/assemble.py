import json, subprocess, sys
V2 = '/tmp/claude-0/s/873724833975/scratchpad/longform/v2'
jobs = json.load(open(f'{V2}/jobs.json')); TL = json.load(open(f'{V2}/timeline.json'))
XF = 0.4
ins, fg = [], []
for j in jobs: ins += ['-i', j['out']]
prev = '0:v'
for k in range(1, len(jobs)):
    off = jobs[k]['start_f'] / 30
    out = f'x{k}'
    fg.append(f'[{prev}][{k}:v]xfade=transition=fade:duration={XF}:offset={off:.4f}[{out}]')
    prev = out
total = TL['total_f'] / 30
fg.append(f'[{prev}]trim=duration={total:.4f},setpts=PTS-STARTPTS,format=yuv420p[v]')
OUT = f'{V2}/EP01-롱폼-완성본-v2.mp4'
cmd = ['ffmpeg', '-v', 'error', '-y'] + ins + ['-i', f'{V2}/narration.wav', '-filter_complex', ';'.join(fg),
       '-map', '[v]', '-map', f'{len(jobs)}:a', '-r', '30', '-c:v', 'libx264', '-preset', 'medium', '-crf', '18', '-pix_fmt', 'yuv420p',
       '-profile:v', 'high', '-g', '60', '-c:a', 'aac', '-b:a', '192k', '-ar', '48000', '-movflags', '+faststart', '-t', f'{total:.4f}', OUT]
subprocess.run(cmd, check=True)
print(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration,size:stream=codec_name,width,height,pix_fmt,r_frame_rate,sample_rate,channels', '-of', 'compact', OUT]).decode())
