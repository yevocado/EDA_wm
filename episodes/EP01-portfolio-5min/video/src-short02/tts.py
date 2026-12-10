import json, os, sys, urllib.request
R = sys.argv[1]; voice = sys.argv[2]
key = os.environ['ELEVENLABS_API_KEY']
for i, line in enumerate(open(f'{R}/lines.tsv', encoding='utf-8')):
    t, text = line.rstrip('\n').split('\t')
    body = json.dumps({"text": text, "model_id": "eleven_multilingual_v2",
        "voice_settings": {"stability": 0.45, "similarity_boost": 0.8, "style": 0.3, "use_speaker_boost": True}}).encode()
    req = urllib.request.Request(f"https://api.elevenlabs.io/v1/text-to-speech/{voice}?output_format=mp3_44100_128",
        data=body, headers={"xi-api-key": key, "Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r, open(f'{R}/vo/{i:02d}.mp3', 'wb') as f:
        f.write(r.read())
    print(i, 'ok')
