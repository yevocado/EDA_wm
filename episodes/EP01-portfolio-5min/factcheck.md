# EP01 검수 기록 — 포트폴리오 5분 컷

- 검수일: 2026-12-08
- 대상: `script.md`, `plan.md`, `demo/README.md` (참고: `demo/start/README.md`, `demo/data/profile.md`)
- 근거: Claude Code 공식 문서(code.claude.com/docs, 영문·한국어), Anthropic 공식 도움말(support.claude.com), 샌드박스 직접 실행(Claude Code **v2.1.339**, Linux)
- 원본 파일은 고치지 않았다. 아래 "수정안"을 반영할지는 사용자가 정한다.
- **반영(2026-12-08, script-writer):** "수정 필요" 9개(#1, 2, 9~14, 16)와 확인된 사실 3개(#3, 7, 8)를 `script.md`·`shorts.md`·`demo/README.md`에 반영했다. 반영한 항목은 판정 칸에 **[반영됨]**을 붙였고, 위치는 맨 아래 "반영 기록" 표에 적었다. `plan.md`·`packaging.md`는 이번 반영 범위가 아니라 그대로다.

## 요약 판정: **수정 후 촬영**

| 구분 | 개수 |
|---|---|
| 정확 | 11 (#3, 4, 7, 8, 15, 17~22) |
| 수정 필요 | 9 (#1, 2, 9~14, 16) |
| 확인 불가 | 10 (#5, 6, 23~30) |
| 합계 | 30 |

**촬영 전에 꼭 고칠 것 (우선순위 순)**

1. **허락 화면 전제가 현재 기본값과 다르다 (#10~#12).** Claude Code v2.1.283 이상은 터미널 세션이 **auto 모드**로 시작하고, auto 모드에서는 **작업 폴더 안 파일 만들기·고치기를 묻지 않고 바로 한다.** 대본 3단계 "허락 화면" 멘트와 막히는 곳 1번, README Q&A가 "파일 만들기 전에 허락을 받는다"를 전제로 쓰여 있어 시청자 화면과 어긋날 가능성이 크다.
2. **폴더 신뢰 화면의 기본 선택이 "No, exit"이다 (#9).** 샌드박스 v2.1.339에서 커서가 "No, exit"에 놓여 있었다. 안내 없이 엔터를 누르면 Claude Code가 그냥 꺼진다. 초보자가 가장 먼저 막힐 곳이라 멘트·자막에 넣어야 한다.
3. **빈칸 채우기:** 공식 설치 문서 링크(#1), 요금제 문장(#2), 종료 방법(#14), 되돌리기 기능 이름(#13).
4. **README "인터넷이 끊겨도 똑같이 열려요" (#16)**는 기준본에만 맞는 말이라 범위를 좁혀야 한다.

**촬영 현장에서 크리에이터가 직접 확인할 것 (문서로 확인 못 함)**

- Windows "터미널에서 열기", macOS "서비스 → 폴더에서 새로운 터미널 열기" 메뉴 이름 (#5, #6): Apple·Microsoft 공식 문서 호스트가 이 세션에서 차단돼 확인하지 못했다. 녹화하는 Mac·Windows 화면에 실제로 보이는 이름으로 자막을 맞춘다.
- 리허설 항목(임시 이름, 파일 개수, 걸린 시간 등, #26): `demo/README.md`의 리허설 체크리스트를 채운다.
- 실제 구독 계정으로 켰을 때 상태 표시줄이 `⏵⏵ auto mode on`인지 (#10).

**웹 접속 기록**

- 접속됨: `code.claude.com`, `support.claude.com`
- 차단됨(DNS `ENOTFOUND`, 세션 허용 도메인 밖): **`support.apple.com`**, **`learn.microsoft.com`**
- 위 두 호스트가 차단된 뒤에는 다른 외부 호스트(support.google.com 등)를 더 시도하지 않았다. 해당 항목은 "확인 불가"로 남겼다.

---

## 샌드박스 실행 기록 (2026-12-08, Claude Code v2.1.339, Linux)

계정 정보가 섞이지 않도록 빈 HOME·빈 환경변수(`env -i`)로 새 폴더에서 `claude`를 켰다. 실제 로그인은 하지 않았고, 프롬프트(부탁)는 한 번도 보내지 않았다.

| 명령·조작 | 화면에 나온 것 (원문) |
|---|---|
| `claude --version` | `2.1.339 (Claude Code)` |
| `claude` (첫 실행, 1번째 화면) | `Welcome to Claude Code v2.1.339` / `Let's get started.` / `Choose the text style that looks best with your terminal` (테마 고르기: `Auto (match terminal)`, `Dark mode`, `Light mode` …) |
| 엔터 (2번째 화면) | `Claude Code can be used with your Claude subscription or billed based on API usage through your Console account.` / `Select login method:` / `1. Claude account with subscription · Individual, Team, or Enterprise` / `2. Anthropic Console account · API usage billing` / `3. 3rd-party platform · Bedrock, Microsoft Foundry, Google Vertex AI` |
| 1번 선택 | `Browser didn't open? Use the URL below to sign in (c to copy)` + 로그인 URL + `Paste code here if prompted` (여기서 중단) |
| (가짜 API 키로 로그인 단계를 건너뛴 별도 실행) 보안 안내 | `Security notes:` / `1. Claude can make mistakes. You're responsible for Claude's actions and should always review them, especially when running code.` / `2. Due to prompt injection risks, only use it with code you trust` / `Press Enter to continue` |
| 폴더 신뢰 화면 | `Accessing workspace:` + 폴더 경로 / `Quick safety check: Is this a project you created or one you trust? (Like your own code, a well-known open source project, or work from your team). If not, take a moment to review what's in this folder first.` / `Claude Code'll be able to read, edit, and execute files here.` / **`❯ No, exit`** / `Yes, I trust this folder` / `Enter to confirm · Esc to cancel` |
| 신뢰 후 첫 세션 화면 | `Auto mode is now Claude Code's default permission mode.` / `Auto mode lets Claude handle permission prompts automatically. Claude checks each tool call for risky actions and prompt injection before executing, runs the ones it assesses as lower-risk, and blocks the rest.` |
| 상태 표시줄 | `⏸ manual mode on · ? for shortcuts` — **주의:** 가짜 키라 인증이 실패해서 auto 모드를 못 쓰는 세션이었고, 문서상 이때는 Manual로 시작한다. 실제 구독 계정에서는 `⏵⏵ auto mode on`이 예상되지만 직접 확인하지 못했다. |
| `/rew` 입력(자동완성만) | `/rewind   Restore earlier code, conversation, or both` |
| `/undo` 입력(자동완성만) | `/rewind (undo)   Restore earlier code, conversation, or both` |
| `/exi` 입력 → `/exit` 엔터 | 자동완성 `/exit   Exit the CLI` → 세션 종료됨 |

- 실제 사용자는 로그인 후 "Security notes" → 폴더 신뢰 화면 순서로 볼 것으로 보이나, 구독 계정 로그인 경로는 끝까지 따라가지 못했다(로그인 미실시).
- 화면 문구는 영어로 나온다. 자막은 한국어 번역을 붙이는 게 좋다.

---

## 항목별 검수표

약어: S = `script.md`, R = `demo/README.md`, P = `plan.md`, 숫자 = 줄 번호

### A. 설치·요금제·지원 OS

| # | 위치 | 원문 | 판정 | 근거 URL·확인일 | 수정안 |
|---|---|---|---|---|---|
| 1 | S166, R29, P78 | `[확인 필요: 공식 설치 문서 링크 — fact-checker 확인 후 설명란 기입]` | **수정 필요** (빈칸 채우기)<br>**[반영됨]** S·R | https://code.claude.com/docs/ko/terminal-guide , https://code.claude.com/docs/ko/setup (2026-12-08). 한국어 공식 문서가 있다. 터미널 가이드는 "처음 터미널을 사용하는 사용자를 위한" 설치 안내다. | **설명란·README:** `처음이면 → 공식 터미널 가이드(한국어): https://code.claude.com/docs/ko/terminal-guide` / `설치 옵션 전체 → https://code.claude.com/docs/ko/setup`<br>**대본 S166:** "지금 해 보실 분은 설명란에 있는 공식 터미널 가이드를 보세요." (`[확인 필요]` 삭제) |
| 2 | S167, R30, P79 | `[확인 필요: 필요한 요금제·계정 조건, 무료 플랜 가능 여부]` | **수정 필요** (빈칸 채우기)<br>**[반영됨]** S·R | https://code.claude.com/docs/ko/setup "인증" 절: "Claude Code는 Pro, Max, Ultra, Team, Enterprise 또는 Console 계정이 필요합니다. 무료 claude.ai 플랜에는 Claude Code 액세스가 포함되지 않습니다." / https://support.claude.com/en/articles/11145838-using-claude-code-with-your-pro-or-max-plan "These limits are shared across Claude and Claude Code." (2026-12-08) | **대본 S167:** "그리고 Claude Code는 무료 플랜으로는 못 써요. Pro 같은 유료 구독이나 Console 계정이 있어야 해요."<br>**README 준비물:** `**요금제 조건:** 무료 플랜으로는 쓸 수 없어요. Claude 유료 구독(Pro, Max, Ultra, Team, Enterprise) 또는 Anthropic Console(API 사용량 과금) 계정이 필요해요. 구독으로 쓰면 사용량 한도를 채팅 Claude와 함께 써요.`<br>가격(원·달러 금액)은 확인하지 않았으니 넣지 않는다. |
| 3 | P79 | `Windows/Mac 지원 방식 [확인 필요]` | **정확** (확인됨, README에 추가 권장)<br>**[반영됨]** R | https://code.claude.com/docs/ko/setup "시스템 요구사항": macOS 13.0+, Windows 10 1809+ 또는 Windows Server 2019+, 4GB 이상 RAM, 인터넷 연결 필수. Windows는 PowerShell 또는 CMD에서 설치하고 관리자 권한은 필요 없다. Git for Windows는 선택 사항이다. (2026-12-08) | **README 준비물에 한 줄 추가:** `지원 환경: Mac은 macOS 13 이상, Windows는 Windows 10(1809 버전) 이상이에요.` |
| 4 | (설명란용, 대본에는 없음) | 설치 명령어 | **정확** (참고 정보) | https://code.claude.com/docs/ko/setup , https://code.claude.com/docs/ko/terminal-guide (2026-12-08). 샌드박스 `claude --version` → `2.1.339 (Claude Code)` (문서가 말한 "버전 번호 + (Claude Code)" 형식과 같음) | 설명란에 명령어를 직접 쓸 경우: Mac `curl -fsSL https://claude.ai/install.sh \| bash` / Windows PowerShell `irm https://claude.ai/install.ps1 \| iex`. 설치 확인 `claude --version`. 단, EP01은 "설치는 2편"이므로 링크만 두는 쪽을 권장한다. |

### B. 터미널 열기

| # | 위치 | 원문 | 판정 | 근거 URL·확인일 | 수정안 |
|---|---|---|---|---|---|
| 5 | S191, S197, R53 | Windows: 폴더 안 빈 곳 오른쪽 클릭 → "터미널에서 열기" `[확인 필요: Windows 10/11 메뉴 이름]` | **확인 불가** | learn.microsoft.com 접속 차단(2026-12-08). Claude Code 공식 문서가 안내하는 Windows 방법은 "`Win + X`를 누르고 메뉴에서 **Windows PowerShell**(또는 **Terminal**)을 선택"뿐이다(https://code.claude.com/docs/ko/terminal-guide). 이 방법은 폴더 위치에서 열리지 않는다. | `[확인 필요]`를 유지하고, **녹화하는 Windows 화면에 실제로 보이는 메뉴 이름으로 자막을 맞춘다.** Windows 10에서는 이 메뉴가 기본으로 없을 수 있다는 점(Windows Terminal 설치 여부에 따라 다름)은 공식 출처로 확인하지 못했으므로, 리허설 때 Windows 10 PC가 있으면 함께 확인한다. 메뉴가 없을 때 대안을 2편으로 넘기는 한 줄("메뉴가 안 보이면 2편에서 같이 해요")을 README에 넣어 두면 안전하다. |
| 6 | S192, S198, R54 | Mac: Finder에서 폴더 오른쪽 클릭 → "서비스" → "폴더에서 새로운 터미널 열기" `[확인 필요: macOS 버전별 메뉴 이름]` | **확인 불가** | support.apple.com 접속 차단(2026-12-08). Claude Code 공식 문서는 Mac 터미널 여는 법으로 "`Cmd + Space`로 Spotlight를 열고 `Terminal` 입력 후 `Enter`"만 안내한다(https://code.claude.com/docs/ko/terminal-guide). 이 방법도 폴더 위치에서 열리지 않는다. | `[확인 필요]`를 유지하고, **녹화하는 Mac 화면에 보이는 메뉴 이름 그대로 자막을 단다.** 리허설 때 확인할 점: ① 폴더 **안 빈 곳**이 아니라 **폴더 아이콘 자체**를 오른쪽 클릭해야 하는지 ② "서비스" 안에 항목이 보이는지(설정에서 켜야 보이는 경우가 있는지). 공식 출처로 확인하지 못한 내용이라 대본에는 넣지 않는다. |

### C. `claude` 실행과 첫 화면

| # | 위치 | 원문 | 판정 | 근거 URL·확인일 | 수정안 |
|---|---|---|---|---|---|
| 7 | S134, S206, S210, R61, P146 | `claude` 치고 엔터 `[확인 필요: 실행 명령어 claude]` | **정확**<br>**[반영됨]** S·Sh (`[확인 필요]` 삭제) | https://code.claude.com/docs/ko/terminal-guide "`claude`를 입력하고 `Enter`를 누릅니다" / https://code.claude.com/docs/en/quickstart 명령표 "`claude` Start interactive mode" / 샌드박스 실행 확인 (2026-12-08) | `[확인 필요]` 삭제. 문구는 그대로 둔다. |
| 8 | S203, S211~213, R65, P148 | "처음 켜면 로그인 화면이나, 이 폴더를 믿어도 되는지 묻는 확인이 나올 수 있어요." | **정확** (보완 권장)<br>**[반영됨]** S·R | https://code.claude.com/docs/ko/terminal-guide "Claude 계정으로 로그인하라는 메시지가 표시됩니다 … 로그인할 수 있도록 브라우저 창이 열립니다." / https://code.claude.com/docs/en/security "Claude Code shows the workspace trust dialog when you start it in a folder you haven't trusted." / 샌드박스: 테마 선택 → 로그인 방법 선택 → (로그인) → Security notes → 폴더 신뢰 순서 (2026-12-08) | **대본 S211~213 교체안:**<br>"여기에 claude 치고 엔터.<br>처음 켜면 몇 가지를 물어봐요. 화면 색 고르기는 그냥 엔터.<br>로그인 방법은 1번, 구독 계정이에요. 브라우저가 열리면 로그인하면 돼요.<br>이 폴더를 믿어도 되냐고 물으면, 내가 방금 만든 폴더니까 '믿는다'를 고르세요.<br>부탁을 적는 입력칸이 보이면 준비 끝이에요."<br>**자막:** `Select login method → 1. Claude account with subscription` / `Yes, I trust this folder = 네, 이 폴더를 믿어요`<br>**README R65:** `처음 켤 때는 ① 화면 색 고르기(엔터) ② 로그인 방법 고르기(구독 계정이면 1번, 브라우저에서 로그인) ③ "이 폴더를 믿나요?" 확인이 차례로 나와요.` (`[확인 필요]` 삭제) |
| 9 | (신규) S211 뒤, R65 | (없음) | **수정 필요** (안내 추가)<br>**[반영됨]** S·R | 샌드박스 v2.1.339 폴더 신뢰 화면: 선택지 `❯ No, exit` / `Yes, I trust this folder`, 커서 기본 위치가 **No, exit** (2026-12-08). 공식 문서에는 이 화면의 문구·기본 선택이 나와 있지 않다(https://code.claude.com/docs/en/security 에는 화면이 있다는 사실만 있음). | **대본에 한 줄 추가(S212 자리):** "그냥 엔터 치면 꺼져요. 화살표 아래로 한 칸 내려서 'Yes, I trust this folder'를 고르고 엔터."<br>**자막:** `↓ 한 번 → Yes, I trust this folder → 엔터`<br>**README "자주 막히는 곳"에 추가:** `Q. claude를 켰는데 바로 꺼졌어요. A. "이 폴더를 믿나요?" 화면에서 기본 선택이 "No, exit"(아니요, 종료)라서 그냥 엔터를 누르면 꺼져요. 다시 claude를 켜고 화살표 ↓로 "Yes, I trust this folder"를 고른 뒤 엔터.`<br>버전마다 기본 선택이 바뀔 수 있으니 녹화 화면으로 한 번 더 확인한다. |

### D. 허락 화면(권한)

| # | 위치 | 원문 | 판정 | 근거 URL·확인일 | 수정안 |
|---|---|---|---|---|---|
| 10 | S229~234, R76, P198 | "중간에 '만들어도 될까요?' 같은 확인이 나올 수 있어요. 직원이 내 폴더에 손대기 전에 허락을 받는 거예요." | **수정 필요**<br>**[반영됨]** S·R | https://code.claude.com/docs/en/permission-modes : "With Claude Code v2.1.283 or later, auto mode is the built-in starting permission mode for interactive terminal and VS Code sessions on every plan and provider." / auto 모드에서 "Read-only actions and file edits in your working directory are auto-approved" / 처음 auto 모드로 시작할 때 터미널 맨 위에 안내가 한 번 나온다. / https://code.claude.com/docs/en/security : "Auto mode: A separate classifier model reviews actions instead of you and blocks the ones it judges unsafe." / 샌드박스 첫 세션에 `Auto mode is now Claude Code's default permission mode.` 표시 (2026-12-08) | 현재 버전 기본값에서는 `my-portfolio` 안에 `index.html`을 만들 때 **허락 화면이 나오지 않을 가능성이 높다.** "허락을 받는다"는 설명이 틀린 이해를 심을 수 있다.<br>**대본 S229 [화면] 교체:** "작업이 시작되면 화면 아래 상태 표시줄(`⏵⏵ auto mode on`)을 형광펜으로 1초 표시. 허락 화면이 나오면 그대로 보여준다."<br>**대본 S232~234 교체안:**<br>"지금은 '오토 모드'라서, 이 폴더 안에서 파일 만드는 건 묻지 않고 바로 해요.<br>대신 위험해 보이는 일은 스스로 멈추거나 저한테 물어봐요.<br>확인 창이 뜨면, 뭘 하려는지 읽어 보고 괜찮으면 허락하면 돼요."<br>**README R76 교체:** `- 지금 Claude Code는 처음 켜면 "오토 모드"예요. 내 폴더 안에서 파일을 만들고 고치는 건 묻지 않고 바로 해요. 위험해 보이는 일이 있으면 멈추거나 물어봐요. 확인 창이 뜨면 무엇을 하려는지 읽어 보고 허락하면 돼요.`<br>실제 구독 계정에서 상태 표시줄 문구가 `⏵⏵ auto mode on`인지는 녹화로 확인한다(샌드박스는 인증 실패로 Manual이었음). |
| 11 | S335~343 (막히는 곳 1) | "확인 창이 떠서 멈칫할 때 … 직원이 내 폴더에 파일을 만들기 전에 허락을 받는 거예요." | **수정 필요**<br>**[반영됨]** S | #10과 같은 근거. 추가로 https://code.claude.com/docs/ko/terminal-guide "Claude가 파일을 만들거나 변경하기 전에 권한을 요청하면 `Enter`를 눌러 **Yes**를 선택하고 승인합니다." (확인 창이 뜨는 경우의 조작은 이것이 공식 안내) | 막히는 곳 1을 **#9 "엔터 쳤더니 꺼졌어요"(폴더 신뢰 화면)**로 바꾸는 것을 권장한다. 실제로 첫 실행 때 누구나 만나는 화면이다.<br>확인 창 설명을 남기려면: "확인 창이 뜨면 고장 난 거 아니에요. 뭘 하려는지 읽어 보고, 괜찮으면 엔터로 Yes를 고르면 돼요. 화살표로 움직이고 엔터로 골라요. 터미널에선 마우스 클릭이 안 되거든요."(마우스 클릭 불가·화살표 이동은 terminal-guide "터미널에서 항목을 클릭할 수 없습니다. 화살표 키를 사용하여 이동합니다." 근거)<br>[화면] 지시의 "실습 3단계에서 녹화한 허락 화면"은 녹화에 없을 수 있으니 "녹화에 확인 창이 있으면 다시 보여준다"로 바꾼다. |
| 12 | R191~192, P211 | "Q. '파일 만들어도 될까요?' 같은 확인이 떠요. A. Claude Code가 내 폴더에 파일을 만들기 전에 물어보는 거예요." | **수정 필요**<br>**[반영됨]** R | #10, #11과 같음 | **README 교체안:** `Q. 확인 창이 떠요. A. 고장 아니에요. Claude Code가 무언가 하기 전에 물어보는 거예요(처음 설정인 오토 모드에서는 내 폴더 안 파일 만들기는 보통 묻지 않고, 위험해 보이는 일만 물어봐요). 무엇을 하려는지 읽어 보고, 괜찮으면 화살표로 Yes를 고르고 엔터.` |

### E. 되돌리기·종료

| # | 위치 | 원문 | 판정 | 근거 URL·확인일 | 수정안 |
|---|---|---|---|---|---|
| 13 | S349~358, R182, R209~210, P214 | "망친 것 같으면 '원래대로 돌려줘'라고 말해 보세요. `[확인 필요: Claude Code의 되돌리기 기능 유무와 이름]`" | **수정 필요**<br>**[반영됨]** S·R·Sh | https://code.claude.com/docs/ko/checkpointing (영문 https://code.claude.com/docs/en/checkpointing): "To undo edits, run `/rewind` or its alias `/undo`" / "press `Esc` twice when the prompt input is empty, to open the rewind menu" / 메뉴 항목 "Restore code and conversation", "Restore conversation", "Restore code", "Never mind" / "Not a replacement for version control" / 샌드박스 자동완성 `/rewind (undo)  Restore earlier code, conversation, or both` (2026-12-08) | 공식 되돌리기 기능은 **`/rewind`(별칭 `/undo`), 또는 입력칸이 비어 있을 때 `Esc` 두 번**이다. "원래대로 돌려줘"라는 말로 부탁하는 것은 Claude가 다시 고쳐 주는 것일 뿐, 정확히 되돌린다는 보장은 문서에 없다(→ 이 부분은 확인 불가).<br>**대본 S358 교체안:** "망친 것 같으면 되돌리기 기능이 있어요. 입력칸에 /undo 치고 엔터. 되돌리고 싶은 부탁을 고르고 'Restore code'를 고르면 그때 파일로 돌아가요."<br>**자막:** `/undo (= /rewind) → 되돌릴 부탁 고르기 → Restore code`<br>**README R210 교체:** `A. 입력칸에 /undo(또는 /rewind)를 치거나, 입력칸이 비어 있을 때 Esc를 두 번 누르면 되돌리기 메뉴가 열려요. 되돌리고 싶은 부탁을 고르고 "Restore code"를 고르면 그 부탁 전 파일로 돌아가요. 이건 잠깐 쓰는 되돌리기라서, 확실한 "세이브 포인트"는 9편(Git)에서 배워요.`<br>**README 오늘의 숙제(R182) "원래대로 돌려줘"**: 숙제로 남겨도 되지만 "/undo와 결과를 비교해 보기"로 바꾸거나 삭제를 권장한다. 이 줄을 지우면 S436 "줄일 곳" 메모도 함께 정리한다. |
| 14 | R216, P235 | "Q. Claude Code를 끄고 싶어요. A. `[확인 필요: Claude Code 종료 방법]` 터미널 창을 닫아도 만든 `index.html`은 폴더에 그대로 남아 있어요." | **수정 필요** (빈칸 채우기)<br>**[반영됨]** R | https://code.claude.com/docs/ko/terminal-guide "`exit`를 입력하거나 빈 프롬프트에서 `Ctrl + D`를 두 번 눌러 Claude Code를 종료합니다." / https://code.claude.com/docs/en/quickstart "`/exit` or Ctrl+D twice — Exit Claude Code" / 샌드박스 `/exit` 실행 → 종료 확인 (2026-12-08) | `A. 입력칸에 /exit 치고 엔터(또는 빈 입력칸에서 Ctrl + D를 두 번). 터미널 창을 닫아도 만든 index.html은 폴더에 그대로 남아 있어요.` 뒷문장은 파일이 디스크에 저장된다는 점에서 정확하다. |

### F. 기타 사실 주장·개념 설명

| # | 위치 | 원문 | 판정 | 근거 URL·확인일 | 수정안 |
|---|---|---|---|---|---|
| 15 | R35 | "인터넷 연결은 Claude Code를 쓰는 동안 필요해요." | **정확** | https://code.claude.com/docs/ko/setup "네트워크: 인터넷 연결 필수" (2026-12-08) | 없음 |
| 16 | R35 | "만들어진 `index.html`은 인터넷이 끊겨도 똑같이 열려요." | **수정 필요**<br>**[반영됨]** R | `demo/README.md` 검증 기록은 **기준본**(`steps/`, `final/`)만 오프라인 검증했다. 시청자가 Claude Code로 만든 파일은 웹폰트·외부 라이브러리를 불러올 수 있어 보장할 수 없다(리허설 미실시). | `영상 완성본(final/index.html)은 인터넷이 끊겨도 똑같이 열려요. 직접 만든 파일은 글꼴 같은 걸 인터넷에서 불러오면 오프라인에서 조금 달라 보일 수 있어요.` |
| 17 | S106, S110, P30 | "말로 부탁하면, 내 컴퓨터 폴더 안에 진짜 파일을 직접 만들고 고쳐 주는 AI 직원" | **정확** (단순화 허용) | https://code.claude.com/docs/en/overview "Claude Code is an agentic coding tool that reads your codebase, edits files, runs commands …" / terminal-guide "Claude는 설명에서 프로젝트를 만들 수 있습니다 … HTML 파일을 두 번 클릭하여 브라우저에서 엽니다" (2026-12-08) | 없음 |
| 18 | S126, R51, P33 | "터미널 = 컴퓨터한테 글자로 말을 거는 창구" | **정확** (단순화 허용) | https://code.claude.com/docs/ko/terminal-guide "이것이 명령을 입력하는 터미널입니다." "Claude Code는 완전히 텍스트로 실행됩니다." (2026-12-08) | 없음 |
| 19 | S246, P34 | "HTML 파일은 브라우저가 읽어서 화면으로 그려 주는, 웹페이지 설계도예요." | **정확** (개념 비유 검토, 단순화 허용) | 개념 설명 검토(공식 문서 URL 해당 없음). 브라우저가 HTML을 읽어 화면을 그린다는 핵심이 맞고, 틀린 이해를 심지 않는다. | 없음 |
| 20 | S143~145, P32 | "프롬프트 = 직원한테 건네는 부탁 한마디" ("주문서" 비유 안 씀) | **정확** (단순화 허용) | 개념 비유 검토. quickstart "Describe what you want in natural language" 흐름과 맞음(https://code.claude.com/docs/en/quickstart, 2026-12-08). "주문서 = API" 예약어를 피한 점도 CLAUDE.md 규칙과 맞음. | 없음 |
| 21 | P236 | 터미널 없이 쓸 수 있는 다른 방법(데스크톱 앱 등) `[확인 필요]` | **정확** (확인됨, 안내 추가 권장) | https://code.claude.com/docs/ko/setup "Desktop 앱을 사용하면 터미널 없이 Claude Code를 사용할 수 있습니다." / https://code.claude.com/docs/en/overview Desktop 탭 "launch Claude, sign in, and click the **Code** tab … A paid subscription is required." 다운로드: macOS(Intel·Apple Silicon), Windows(x64·ARM64) (2026-12-08) | **README 준비물에 한 줄(선택):** `터미널이 부담되면 Claude 데스크톱 앱의 "Code" 탭에서도 Claude Code를 쓸 수 있어요(유료 구독 필요). 이 시리즈는 터미널로 진행해요.` 대본에는 넣지 않아도 된다(2편 소재). |
| 22 | S177 | "AI가 일하는 동안 기다리는 장면만 빨리 감을게요." | **정확** (보완 선택) | 연출 멘트. 참고로 terminal-guide "Claude가 실행 중일 때 `Esc`를 눌러 중단합니다." (2026-12-08) | 선택: 막히는 곳에 "멈추고 싶으면 Esc" 한 줄을 넣을 수 있다. |
| 23 | S14, P40, P226 | 채팅 Claude와의 차이 = "Claude Code는 내 컴퓨터 폴더 안에 진짜 파일을 만들어 둔다" `[확인 필요]` | **확인 불가** (Claude Code 쪽 설명은 정확) | Claude Code 쪽: #17 근거로 정확. 채팅 Claude 쪽 기능(파일 생성·미리보기 범위)은 공식 도움말을 대조하지 않았다. | 대본처럼 비교 멘트 없이 Claude Code 자체 설명만 쓰는 현재 방식을 유지한다. 숏폼 4번 "채팅 Claude랑 뭐가 달라요?"는 별도 검수가 필요하다. |
| 24 | S294 (S152 포함) | "처음부터 다시 만든 게 아니에요. 있던 파일을 고친 거예요." | **확인 불가** | 리허설 미실시. Claude Code가 파일을 고칠 때 부분 수정할지 파일 전체를 새로 쓸지는 그때그때 다르며 문서로 보장되지 않는다. 다만 폴더에는 같은 이름의 파일 하나가 남는다. | 녹화에서 확인되기 전까지는 "같은 파일에 고쳐 넣었어요. 새 파일이 생긴 게 아니에요."처럼 **결과(파일이 하나 그대로)** 기준으로 말하는 쪽이 안전하다. 개념 S152 "처음부터 다시 짓지 않아요"는 "다시 말하면 고쳐 준다"는 비유라 그대로 둬도 된다. |
| 25 | S287, S291, R98, R207 | 새로고침: Windows `F5` / Mac `Cmd + R` | **확인 불가** (저위험) | 브라우저 공식 도움말을 대조하지 않았다(차단 호스트가 나온 뒤 추가 외부 호스트를 시도하지 않음). 일반적으로 쓰이는 단축키라 수정 필요성은 낮다. | 없음(녹화 때 실제 키로 동작 확인) |
| 26 | S55, S250~261, S318, S322, R16, R81, P83 | 실측 시간, 임시 이름 "홍길동"·`your-email@example.com`, 파일 개수 | **확인 불가** | 리허설 미실시(`demo/README.md` 검증 기록 2절). 문서로 확인할 수 있는 성격이 아니다. | 리허설 체크리스트를 채운 뒤 A/B 멘트 선택. 5분을 넘으면 `packaging-writer`와 조정. |
| 27 | S355, R41, R195 | "AI는 매번 조금씩 다르게 만들어요." | **확인 불가** (저위험) | 해당 문장을 직접 뒷받침하는 공식 문서 문장을 찾지 않았다. 생성형 AI의 일반적 특성이고 시청자를 안심시키는 맥락이라 틀린 이해를 심지는 않는다. | 없음 |
| 28 | S404 | YouTube 챕터 규칙(첫 챕터 0:00, 3개 이상, 각 10초 이상, 오름차순) | **확인 불가** | YouTube 공식 도움말을 대조하지 않았다(추가 외부 호스트 미시도). | `packaging-writer` 단계에서 확인 |
| 29 | S28, P241 | 숏폼 미리보기 원본과 순서·화면 일치 여부 | **확인 불가** | 숏폼 파일이 저장소에 없다. | 사용자에게 숏폼 원본 위치 확인 |
| 30 | R150 | 글꼴: Mac은 애플 SD 고딕 네오, Windows는 맑은 고딕 | **확인 불가** | 검증 환경에 해당 글꼴이 없어 대체 글꼴로 찍혔다(README 검증 기록). OS 기본 글꼴 이름은 Apple·Microsoft 공식 문서(차단)로 확인하지 못했다. | 녹화 화면에서 확인. 시청자가 따라 하는 데 영향이 없어 수정 우선순위는 낮다. |

---

## 반영 시 정리할 `[확인 필요]` 표시

| 파일·줄 | 처리 |
|---|---|
| S134, S206 근처, R65, P146~148 (`claude` 명령어, 첫 실행 화면) | #7, #8 수정안 반영 후 삭제 |
| S166, R29, P78 (설치 문서 링크) | #1 반영 후 삭제 |
| S167, R30, P79 (요금제) | #2 반영 후 삭제 |
| S229, S337, R76, R192, P198, P211 (허락 화면) | #10~#12 반영. 녹화에서 실제 확인 창이 나오면 그 문구로 자막만 보완 |
| S358, R210, P214 (되돌리기) | #13 반영 후 삭제 |
| R216, P235 (종료 방법) | #14 반영 후 삭제 |
| S191·S192, R53·R54 (Windows·Mac 메뉴 이름) | **유지**. 녹화 화면 기준으로 크리에이터가 채운 뒤 삭제 |
| S55, S250, S318 등 (실측·리허설) | **유지**. 리허설 후 삭제 |
| P40 (채팅 Claude 비교) | **유지**. 숏폼 4번 제작 시 별도 검수 |

---

## 반영 기록 (2026-12-08, script-writer)

약어: S = `script.md`, R = `demo/README.md`, Sh = `shorts.md`. 위치는 반영 후 파일의 구간·제목 기준.

| # | 반영 | 반영 위치 | 비고 |
|---|---|---|---|
| 1 | 반영됨 | S 실습 [3:00~3:25] 설치 안내(멘트·자막·설명란 링크 메모) / R 준비물 1 | 링크 2개(terminal-guide, setup) |
| 2 | 반영됨 | S 실습 [3:00~3:25] 멘트·자막 / R 준비물 1 "요금제 조건" | 금액은 넣지 않음. 대본 멘트는 "Console 계정"을 "쓴 만큼 내는"으로 풀어 씀 |
| 3 | 반영됨 | R 준비물 1 "지원 환경" | |
| 7 | 반영됨 | S 개념 [1:50~2:30] / Sh 숏폼 1 launch 줄·공통 메모 | `[확인 필요]` 삭제 |
| 8 | 반영됨 | S 실습 2단계 [4:10~4:50] 화면 순서·멘트 / R 2단계 | `Security notes` 화면은 [화면] 지시·README에만 넣음 |
| 9 | 반영됨 | S 실습 2단계 멘트·자막, S 막히는 곳 1 / R 2단계 주의, R Q&A "바로 꺼졌어요" | 녹화 버전 기본 선택 재확인 항목을 R 리허설 체크리스트에 추가 |
| 10 | 반영됨 | S 실습 3단계 [화면]·멘트(오토 모드) / R 3단계 | "계정·버전에 따라 확인 창이 뜰 수도" 한 줄 유지. 상태 표시줄 문구는 `[확인 필요]`로 남김(샌드박스 미확인) |
| 11 | 반영됨 | S 막히는 곳 1을 "claude를 켰는데 바로 꺼졌어요"로 교체, 확인 창 한 줄 유지 | "마우스 클릭 안 됨, 화살표+엔터" 포함 |
| 12 | 반영됨 | R Q&A "확인 창이 떠요" | |
| 13 | 반영됨 | S 막히는 곳 2(`/undo` 멘트·자막, Esc 두 번은 자막) / R Q&A "망친 것 같아요", R 오늘의 숙제(→ `/undo` 연습) / Sh 숏폼 2 칩 `원래대로 돌려줘` 삭제 | 메뉴 문구는 녹화 화면으로 자막 맞춤 |
| 14 | 반영됨 | R Q&A "끄고 싶어요" | |
| 16 | 반영됨 | R 준비물 아래 인터넷 문단 | 기준본(`final/`)에만 해당하도록 범위 축소 |

- 확인 불가 항목(#5, 6, 23~30)은 손대지 않았다. 남은 `[확인 필요]`는 그대로다.
- 분량: 반영으로 늘어난 멘트만큼 겹치는 말을 덜어 대본 예상 길이 약 9분 56초(낭독 약 8분 36초 + 무음 화면 약 1분 20초). 실습 안쪽 챕터 시간이 바뀌었으니 `packaging.md` 챕터도 맞춰야 한다.
- 미반영: `plan.md`(P 줄들), `packaging.md` 설명란의 링크·요금제 `[확인 필요]`(#1·#2 수정안 문구 그대로 옮기면 됨).
