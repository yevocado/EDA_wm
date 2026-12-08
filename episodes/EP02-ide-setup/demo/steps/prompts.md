# EP.2에서 입력하는 것 모음 (그대로 복사해서 쓰세요)

영상에서 키보드로 치거나 붙여 넣는 건 이 파일에 전부 있어요.
글자 하나까지 영상과 똑같아요. 자세한 설명은 `demo/README.md`를 보세요.

| 단계 | 어디에 입력? | 이 단계가 끝난 모습 |
|---|---|---|
| 0. 설치 확인 (1편 따라 한 분) | 터미널 | 버전 번호가 나와요 |
| 1. Claude Code 설치 (2편부터 온 분) | 터미널 (Mac) / PowerShell (Windows) | 버전 번호가 나와요 |
| 2. 직접 고치기 | VS Code 편집 화면 | `steps/01-hand-edit/index.html` |
| 3. Claude Code 켜기 | VS Code 안의 터미널 | 부탁을 적는 입력칸이 나와요 |
| 4. Claude에게 부탁하기 | Claude Code 입력칸 | `final/index.html` |

---

## 0. 설치 확인 (1편을 따라 한 분)

터미널에 입력하고 엔터.

```
claude --version
```

`2.1.339 (Claude Code)`처럼 **숫자 + (Claude Code)**가 나오면 설치돼 있어요. 숫자는 사람마다 달라도 괜찮아요.

---

## 1. Claude Code 설치 (2편부터 온 분)

이 줄은 **공식 문서에서 복사한 것**이에요. 다른 사이트에서 본 설치 명령어는 붙여 넣지 마세요.
공식 문서: https://code.claude.com/docs/ko/terminal-guide

**Mac** — `Cmd + Space` → `Terminal` 입력 → 엔터로 터미널을 연 다음 붙여 넣고 엔터.

```
curl -fsSL https://claude.ai/install.sh | bash
```

**Windows** — `Win + X` → Windows PowerShell(또는 Terminal)을 연 다음 붙여 넣고 엔터.

```
irm https://claude.ai/install.ps1 | iex
```

설치 중엔 아무것도 안 움직여 보여도 기다리세요. 설치가 끝나면(`Claude Code successfully installed!`) 터미널 창을 새로 열고 확인.

```
claude --version
```

---

## 2. 직접 고치기 (VS Code 편집 화면, 내 손으로)

찾기(Windows `Ctrl + F`, Mac `Cmd + F`)에 아래 글자를 넣어요.

```
프로젝트 보기
```

찾은 글자를 아래처럼 고쳐요. **꺾쇠(`< >`) 안은 건드리지 않고 한글만** 바꿔요.

```
프로젝트 구경하기
```

저장(Windows `Ctrl + S`, Mac `Cmd + S`) → 브라우저 새로고침.

- 고치기 전 줄: `<a class="btn" href="#projects">프로젝트 보기</a>`
- 고친 뒤 줄: `<a class="btn" href="#projects">프로젝트 구경하기</a>`
- 이 단계가 끝난 파일: `steps/01-hand-edit/index.html`

---

## 3. Claude Code 켜기 (VS Code 안의 터미널)

```
claude
```

- **1편을 따라 한 분:** 1편에서 이 폴더를 이미 믿는다고 골랐다면 아래 화면 없이 바로 입력칸이 떠요.
- **처음 켜는 분:** 화면 색 고르기 → 로그인 → 보안 안내 → 터미널 설정(그냥 엔터) → **"이 폴더를 믿나요?"**가 차례로 나와요. [확인 필요: 터미널 설정 화면(`Use Claude Code's terminal setup?`)이 실제 VS Code에서 나오는지]
  마지막 화면은 그냥 엔터 치면 꺼져요. **화살표 ↓ 한 번 → `Yes, I trust this folder` → 엔터.**

켜지면 맨 위에 지금 폴더 위치가 나와요. 끝이 `my-portfolio`면 맞게 켠 거예요.

---

## 4. Claude에게 부탁하기 (Claude Code 입력칸)

```
자기소개 맨 끝에 "요즘은 AI와 함께 이 포트폴리오를 조금씩 키우고 있습니다." 한 문장만 추가해줘. 다른 데는 건드리지 마.
```

- 결과: 자기소개 문단 맨 끝에 `요즘은 AI와 함께 이 포트폴리오를 조금씩 키우고 있습니다.`가 붙어요.
- 이 단계가 끝난 파일: `final/index.html` (3편은 이 파일에서 시작해요)

다 했으면 Claude Code 입력칸에 `/exit` 치고 엔터로 끝내요.
