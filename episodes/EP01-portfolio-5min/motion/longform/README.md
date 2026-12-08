# EP01 롱폼 모션그래픽 (16:9, 1920×1080)

- 대본: `../../script.md` [0:30~1:00] 81행·86행, [1:50~2:30] 120행의 `[화면]` 지시
- 방식: `short02-color`와 같음 — bang-motion(HTML + CSS + GSAP 3.12.5 CDN), Noto Sans KR + JetBrains Mono, 모든 움직임은 타임라인 시간 t의 함수, `window.OPENER = { tl, DURATION, seek(t), ready }`
- 룩: 배경 #1C1517 + 코랄·퍼리윙클 빛 + 그레인, 크림 #F6EEE7 글자, 유리 질감 카드·칩
- 공통 배치: 아래 15%(y 918~1080)는 롱폼 자막 자리라 비워 둠. 로고·마스코트·실제 Claude Code 화면 없음(아이콘·터미널 카드 모두 오리지널 선 그림)

## 장면표

| 폴더 | 길이 | 대본 위치 | 멘트(시작 기준 초) | 화면 |
|---|---|---|---|---|
| `01-restaurant-hall/` | 8초 | 81행 → 84행 | 0.0 "웹사이트를 식당에 비유하면," → 약 1.5 "오늘은 손님이 보는 홀을 차려요." | 0~1.1 식당 단면(홀·주방·창고)이 선으로 그려지며 전부 흐리게 등장 → 1.5~2.5 홀 조명 두 개가 한 번 부드럽게 켜지고 홀만 밝아짐, 주방·창고는 더 흐려짐 → 2.2 라벨 **"홀"** 하나 → 2.6~4.4 카메라가 홀 쪽으로(주방·창고는 오른쪽에 흐리게 남음) → 2.9 테이블에 접시·꽃("차려요") → 3.3 문으로 손님 한 명 입장 → 끝까지 천천히 숨 고르기 |
| `02-roadmap/` | 10초 | 86행 → 89~90행 | 0.0 "이 포트폴리오는 18편 동안 계속 자라요." → 약 4.6 "마지막엔 AI 챗봇까지 달려요." | 0~1 **탄생(EP01)** 가까이 + `지금 여기` 칩(코랄) → 1.0~4.4 빛나는 점이 EP.1→EP.18 트랙을 따라가며 꾸미기(EP04~08)·공개(EP09~10)·기능(EP11~15)·완성(EP16~18)이 차례로 돋아남, 카메라는 전체로 → 4.9~7.4 완성 단계로 다가가 말풍선 아이콘이 입력 중(점 3개), `AI 챗봇` 칩 → 7.4~10 다시 전체, 지금 위치(탄생) 한 번 더 강조 |
| `03-terminal/` | 13초 | 120행 → 123~127행 | 0.0 "그럼 이 직원한테는 어디서 말을 걸까요?" → 2.8 "터미널이 뭐냐고요?" → 4.8 "컴퓨터한테 글자로 말을 거는 창구예요." → 7.7 "까만 창이 떠서 놀라실 수 있는데요." → 10.2 "해킹하는 거 아니에요." | 0~1.2 까만 터미널 카드(`my-portfolio $` + 커서)가 떠오르고 오른쪽에 컴퓨터, 연결선 → 2.8 카드 위 큰 자막 **"터미널이 뭐냐고요?"**(96px, 끝까지 유지) → 4.8~7.4 `가` `A` `?` 글자 타일이 커서로 빨려 들어가고 신호가 컴퓨터로, 화면에 줄이 하나씩 생김 → 7.6~10.1 카드로 다가가고 주변이 어두워짐 → 10.2~ 다시 넓게, 창이 따뜻해지고 제목줄에 체크 표시 |

- 길이는 멘트 글자 수(초당 약 6자)에 앞뒤 여백을 더해 정했다. 장면 2는 대본 지시대로 10초. 실제 녹음과 어긋나면 각 `index.html`의 시각 숫자(주석에 멘트를 적어 둠)만 옮기면 된다.
- 장면 3의 끝 상태(빈 프롬프트 + 커서)는 바로 다음 `[화면]`(129행 `claude` 타이핑 + 엔터)의 시작 상태로 쓰도록 맞춰 두었다. 이 장면은 이번 범위가 아니라 만들지 않았다.
- 장면 2는 글자와 아이콘만 쓴다(파일+새싹, 붓, 지구본, 톱니, 말풍선). 아직 없는 완성본 화면은 그리지 않았다. 단계·회차는 `curriculum.md` "포트폴리오가 자라는 모습" 표 그대로. EP02~03은 어느 단계에도 속하지 않아 눈금만 있다.
- 깜빡임: 커서 1초에 1번(부드럽게), 지금 위치 고리 2.5초에 1번, 입력 중 점 1초에 1바퀴. 번쩍이는 효과 없음.
- 글자 크기: 가장 작은 글자 30px(회차 번호·경로), 단계 이름 48px, 칩 32px, 라벨 "홀" 64px, 장면 3 자막 96px.

## 파일

| 파일 | 내용 |
|---|---|
| `01-restaurant-hall/index.html` · `02-roadmap/index.html` · `03-terminal/index.html` | 장면 본체. 더블클릭하면 바로 재생, 끝나면 반복 |
| `*/screens/mid-*.png`, `*/screens/end-*.png` | 장면마다 스틸 2장(중간·끝), 1920×1080, deviceScaleFactor 1 |
| `tools/snap.mjs` | 스틸 찍기 + 콘솔 에러 검사 (`node tools/snap.mjs all`, `node tools/snap.mjs 02 3.5 7.25`) |
| `tools/export-frames.mjs` | 프레임 단위 PNG 내보내기 (MP4용) |
| `tools/_browser.mjs` | 위 두 스크립트가 같이 쓰는 Playwright 열기 코드(1920×1080) |

## 재생 옵션
- `Space` 일시정지 · `R` 처음부터 · `H` 스크럽 막대 켜고 끄기
- `?debug=1` 스크럽 막대 · `?t=5.5` 그 시점에서 멈춤 · `?clean=1` 자동 재생 안 함(내보내기용)

## 확인 결과 (2026-12-08)
- Playwright(Chromium)로 세 장면을 열어 콘솔 에러·경고·요청 실패 0건.
- 이 환경에서는 GSAP CDN 대신 npm 패키지 `gsap@3.12.5`의 `dist/gsap.min.js`를 `GSAP_LOCAL`로 끼워 검수했다(`index.html`은 그대로 CDN을 쓴다). 글꼴은 Google Fonts에서 정상 로드.
- `Date.now()` / `Math.random()` 사용 없음 → 같은 t는 늘 같은 그림.

```bash
cd episodes/EP01-portfolio-5min/motion/longform
GSAP_LOCAL=/경로/gsap.min.js node tools/snap.mjs all     # CDN이 열려 있으면 GSAP_LOCAL 생략
```

## MP4 내보내기 (이번에는 만들지 않음 — puppeteer 없음)
준비: Node 18+, `npm i -D playwright && npx playwright install chromium`, ffmpeg.

```bash
cd episodes/EP01-portfolio-5min/motion/longform
SCENE=01-restaurant-hall FPS=30 node tools/export-frames.mjs     # → 01-restaurant-hall/frames/f00000.png ~ (1920×1080)
ffmpeg -framerate 30 -i 01-restaurant-hall/frames/f%05d.png -c:v libx264 -pix_fmt yuv420p -crf 16 -movflags +faststart 01-restaurant-hall.mp4
# 02-roadmap(10초 = 300장), 03-terminal(13초 = 390장)도 SCENE만 바꿔 같은 방법
```
- 스크립트가 `window.OPENER.seek(t)`로 시간을 맞춘 뒤 찍어서 프레임이 빠지지 않는다. 일부만: `FROM=4 TO=7`. 60fps는 `FPS=60` + ffmpeg `-framerate 60`.
- 편집기에서 위에 얹을 거면 배경째 그대로 쓰면 된다(장면 자체가 전체 화면 그래픽). 아래 15%는 비어 있어 롱폼 자막을 그대로 올릴 수 있다.
- `frames/`는 용량이 크니 커밋하지 않는다.
- bang-motion 스킬의 `scripts/export-frames.mjs`(puppeteer, 60fps)를 쓰려면 `npm i -D puppeteer` 후 `W=1920 H=1080`으로 실행한다.
