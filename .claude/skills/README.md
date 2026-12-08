# 스킬 목록

이 폴더의 스킬은 이 프로젝트에서 Claude Code를 열면 자동으로 불러와진다(`/yt-script`처럼 호출하거나, 에이전트가 필요할 때 사용).

## 외부에서 가져온 스킬 (MIT 라이선스, 원문은 `LICENSES/`)

| 스킬 | 출처 | 하는 일 |
|---|---|---|
| `yt-script` | Jakeschincariol/youtube-agent-skill | 아이디어 → 훅 5개(21가지 공식, 점수) → 리텐션 비트가 표시된 대본 |
| `yt-package` | 〃 | 제목과 썸네일을 한 쌍으로 점검(잘림, 중복, 모호함) |
| `yt-seo` | 〃 | 설명란, 태그, 검색 최적화 |
| `yt-chapters` | 〃 | 대본·자막으로 챕터 타임스탬프 |
| `yt-shorts` | 〃 | 롱폼 안에 숨은 숏폼 후보 찾기 |
| `yt-edit` | 〃 | 자막 파일로 편집 목록(무음, 군말, 재촬영 구간) |
| `yt-retention` | 〃 | 유튜브 스튜디오 시청 지속 데이터 해석 |
| `yt-plan` | 〃 | 가용 시간에 맞춘 주간 업로드 계획 |
| `yt-viral` | 〃 | 니치에서 잘 되는 영상 분석 |
| `yt-comment` | 〃 | 댓글 분류와 답글 초안 |
| `yt-audit` | 〃 | 채널 전체 점검 |
| `bang-motion` | bangtutorial/bang-motion | HTML + GSAP 모션그래픽(오프너, 키네틱 타이포, 9:16/16:9), 프레임 단위 MP4 내보내기 |

## 가져오면서 바꾼 것
- `yt-*`: 목소리 프로필 경로를 홈 폴더(`~/.claude/youtube/voice.md`)에서 프로젝트의 `channel/voice.md`로 바꿨다. **`channel/voice.md`를 먼저 채워야** 대본이 내 말투로 나온다.
- `bang-motion`: After Effects·Higgsfield 연동 파일과 설명을 뺐고, 9:16 내보내기 크기 지정(`W`, `H` 환경변수)을 추가했고, 저작권이 불분명한 밈 이미지 사용 지침을 고쳤고, 한국어 사용 메모를 덧붙였다. 갤러리 이미지 등 문서용 파일은 가져오지 않았다.

## 알아둘 점
- `yt-*`의 보조 파이썬 스크립트(`hookscore.py`, `title.py`, `chapters.py`, `deadair.py`)는 영어 단어 기준이라 **한국어 대본에서는 점수·챕터 제목이 부정확**하다. 조언(공식, 체크리스트)은 그대로 쓰고, 스크립트 결과는 참고만 한다. `retention.py`와 무음 구간 감지는 언어와 무관하게 동작한다.
- `yt-viral`이 제안하는 `yt-dlp` 수집은 네트워크가 필요하고 유튜브 약관상 회색지대라, 쓰지 말고 직접 고른 영상 목록으로 대신한다.
- `bang-motion` 결과물은 CDN(GSAP, Three.js, Google Fonts)을 불러오므로 인터넷이 필요하다. MP4로 뽑으려면 Node, puppeteer, ffmpeg가 필요하다.
- Remotion 공식 스킬(`remotion-dev/skills`)도 좋지만 저장소에 라이선스 파일이 없어 복사하지 않았다. 쓰려면 `npx skills add remotion-dev/skills`로 직접 설치하고, Remotion은 회사 규모에 따라 유료 라이선스가 필요할 수 있으니 확인한다.
