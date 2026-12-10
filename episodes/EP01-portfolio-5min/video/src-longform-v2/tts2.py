import json, os, sys, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
LF = '/tmp/claude-0/s/873724833975/scratchpad/longform'
sys.path.insert(0, LF)
from segments import all_tts, key
VOICE = 'QPFsEL6IBxlT15xfiD6C'
KEY = os.environ['ELEVENLABS_API_KEY']
OUT = LF + '/v2/vo'
def gen(text):
    path = f'{OUT}/{key(text)}.mp3'
    if os.path.exists(path) and os.path.getsize(path) > 1000: return 'cached'
    body = json.dumps({"text": text, "model_id": "eleven_multilingual_v2",
        "voice_settings": {"stability": 0.45, "similarity_boost": 0.8, "style": 0.3, "use_speaker_boost": True, "speed": 0.9}}).encode()
    for attempt in range(6):
        try:
            req = urllib.request.Request(f"https://api.elevenlabs.io/v1/text-to-speech/{VOICE}?output_format=mp3_44100_128",
                data=body, headers={"xi-api-key": KEY, "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=90) as r: data = r.read()
            if len(data) < 1000: raise RuntimeError('short response')
            open(path + '.tmp', 'wb').write(data); os.replace(path + '.tmp', path)
            return 'ok'
        except urllib.error.HTTPError as e:
            print('retry', attempt, e.code, e.read()[:200], flush=True)
        except Exception as e:
            print('retry', attempt, repr(e)[:200], flush=True)
        time.sleep(2 + attempt * 3)
    return 'FAIL'
texts = list(dict.fromkeys(all_tts()))
with ThreadPoolExecutor(3) as ex:
    for t, r in zip(texts, ex.map(gen, texts)):
        print(r, key(t), t, flush=True)
print('ALLDONE', flush=True)
