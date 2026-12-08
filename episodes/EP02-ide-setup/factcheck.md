# EP02 검수 기록 — IDE가 뭔데? 뭐부터 깔아야 해?

- 검수일: 2026-12-08
- 대상: `script.md`, `demo/README.md`, `demo/steps/prompts.md` (참고: `demo/start/index.html`, `demo/final/index.html`, EP01 `factcheck.md`)
- 근거: Claude Code 공식 문서(code.claude.com/docs, 한국어·영문), Anthropic 공식 도움말(support.claude.com), 샌드박스 직접 실행(Claude Code **v2.1.339**, Linux)
- 원본 파일은 고치지 않았다. 아래 "수정안"을 반영할지는 사용자가 정한다.
- **반영(2026-12-08, script-writer):** "수정 필요" 7개(#7, 8, 11, 12, 34, 36, 44)와 확인·확인 방법 관련 4개(#14 `[확인 필요]` 삭제, #27 Mac 단축키 녹화 확인 표시, #28 맨 위 폴더 경로로 확인, #29 확인 항목에서 뺌)를 `script.md`·`demo/README.md`·`demo/steps/prompts.md`에 반영했다. 반영한 항목은 판정 칸에 **[반영됨]**을 붙였고, 위치는 맨 아래 "반영 기록" 표에 적었다. 확인 불가 항목(#18~33 등 VS Code 메뉴·단축키·신뢰 창·시작 위치)의 `[확인 필요]`는 그대로 뒀다. `plan.md`·`packaging.md`는 이번 반영 범위가 아니라 그대로다.
- **VS Code 재검수(2026-12-08, fact-checker):** `code.visualstudio.com` 접속이 열려 VS Code 항목 6개(#18, 21, 22, 25, 27, 28)를 공식 문서로 다시 판정하고, 확인된 `[확인 필요]`를 S·R에서 바꿨다. 자세한 내용은 맨 아래 "재검수 기록".
- EP01에서 확인한 항목(설치 명령, 요금제, 지원 OS, 첫 실행 순서, `No, exit` 기본값, auto 모드, `/rewind`·`/undo`, `/exit`)은 공식 문서를 오늘 다시 읽고 샌드박스에서 다시 돌려 봤다. **문서 내용은 바뀌지 않았다.** 다만 **VS Code 안 터미널에서 처음 켤 때 화면 하나가 더 나온다**는 점은 이번에 새로 찾았다(#11).

## 요약 판정: **수정 후 촬영** (VS Code 재검수 후: "수정 필요" 8개 모두 반영됨. 남은 것은 리허설·녹화로 확인할 항목)

| 구분 | 개수 |
|---|---|
| 정확 | 28 (#1~6, 9, 10, 13~18, 21, 25, 27, 28, 35, 37, 39~43, 45~47) |
| 수정 필요 | 8 (#7, 8, 11, 12, 22, 34, 36, 44) |
| 확인 불가 | 13 (#19, 20, 23, 24, 26, 29~33, 38, 48, 49) |
| 합계 | 49 |

**촬영 전에 꼭 고칠 것 (우선순위 순)**

1. **VS Code 터미널에서 처음 켜면 화면이 하나 더 나온다 (#11).** VS Code 통합 터미널 환경을 흉내 내 실행하자 `Security notes` 다음, 폴더 신뢰 화면 전에 `Use Claude Code's terminal setup?` 화면이 나왔다. 일반 터미널에서는 나오지 않았다. 대본·README·prompts.md의 첫 실행 순서에 한 단계를 넣어야 한다.
2. **1편을 따라 한 분(A)에게는 폴더 신뢰 화면이 다시 안 나온다 (#12).** 신뢰는 폴더마다 저장된다(공식 문서, 샌드박스 재실행으로 확인). 실습 ④ 멘트가 모든 시청자에게 "이 화면이 나온다"고 말하고 있어 A 시청자는 화면이 달라 헷갈린다.
3. **설치 직후엔 "새 터미널 창"에서 확인하는 게 공식 절차다 (#7, #8).** 공식 문서는 "설치 프로그램이 완료되면 새 터미널 창을 열고 `claude --version`을 실행"하라고 한다. 대본은 같은 창에서 바로 확인하는 흐름이다. 리허설 #2를 기다릴 필요 없이 공식 절차로 고치면 된다.
4. **VS Code 확장은 공식으로 있다 (#34).** 메모 5의 "존재·이름·설치법 미확인" 전제는 틀렸다. 공식 문서는 VS Code 확장(이름 "Claude Code")을 "VS Code에서 Claude Code를 사용하는 권장 방법"이라고 부른다. 메모 5에 준비해 둔 한 줄을 넣는 것을 권장한다.
5. **표현 두 곳 (#36, #44):** "터미널에서는 내 파일이 어떻게 생겼는지 안 보여요", "범위를 정해 주면 원하는 곳만 바뀌어요"는 너무 단정적이다.

**VS Code 항목 (#18~33): 재검수에서 6개를 공식 문서로 판정했다.** 첫 검수 때는 `code.visualstudio.com`이 차단돼 전부 "확인 불가"였다. 재검수(맨 아래 "재검수 기록")에서 #18·21·25·27·28은 **정확**, #22는 **수정 필요**(VS Code는 폴더를 열 때가 아니라 **터미널을 열 때** 신뢰를 묻는다)로 바꾸고 S·R에 반영했다. **Mac 터미널 단축키는 `` Ctrl + ` ``(⌃`)다.** Claude Code 문서의 "Mac에서는 `` Cmd+` ``"는 VS Code 공식 문서·단축키표와 다르다.

**촬영 현장에서 크리에이터가 직접 확인할 것**

- VS Code 폴더 신뢰 창(터미널을 열 때 뜸)의 문구·버튼 이름. 공식 문서엔 문구가 없고, VS Code 1.149 소스 기준 `Do you trust the authors of the files in this folder?` / `Trust Folder & Continue` · `Manage` · `Cancel` (#22)
- `Use Claude Code's terminal setup?` 화면이 실제 VS Code에서 나오는지와 문구 (#11)
- Claude가 고친 내용이 열린 편집 화면에 바로 반영되는지 (#30, 리허설 #8)
- 파일만 열었을 때 터미널 시작 위치 (#31)

**웹 접속 기록**

- 접속됨: `code.claude.com`(setup, terminal-guide, quickstart, vs-code, permission-modes, checkpointing, security, overview, terminal-config), `support.claude.com`
- 차단됨: **`code.visualstudio.com`** (DNS `ENOTFOUND`, 세션 허용 도메인 밖), **GitHub `microsoft/vscode-docs`** (`gh`: 이 세션에서 저장소 접근 미허용)
- 두 경로가 막힌 뒤에는 다른 외부 호스트를 더 시도하지 않았다. VS Code 항목은 "확인 불가"로 남겼다.
- **재검수(2026-12-08):** `code.visualstudio.com` 접속됨(download, docs/setup/*, docs/supporting/requirements·faq, docs/terminal/basics·getting-started·shell-integration, docs/editing/codebasics, docs/editing/workspaces/workspaces·workspace-trust, shortcuts PDF, updates). `raw.githubusercontent.com`의 `microsoft/vscode` 1.149.0 태그 소스도 읽힘(버튼 문구 참고용). GitHub API(`api.github.com`)는 여전히 이 세션에 저장소 접근 미허용.

---

## 샌드박스 실행 기록 (2026-12-08, Claude Code v2.1.339, Linux)

EP01과 같이 빈 HOME·빈 환경변수(`env -i`)로 새 `my-portfolio` 폴더(`demo/start/index.html` 한 장)에서 `claude`를 켰다. 로그인 단계는 가짜 API 키로 건너뛰었고 프롬프트(부탁)는 보내지 않았다. **실제 VS Code는 없다.** VS Code 통합 터미널은 환경변수 `TERM_PROGRAM=vscode`를 넣어 흉내 냈다(첫 검수 때는 VS Code 문서가 차단돼 확인하지 못했다. 재검수: VS Code 문서 https://code.visualstudio.com/docs/terminal/shell-integration 이 통합 터미널인지 가리는 조건으로 `"$TERM_PROGRAM" == "vscode"`를 쓴다 → 흉내 방식의 간접 근거. 실제 화면은 여전히 녹화로 확인).

| 실행 | 명령·조작 | 화면에 나온 것 (원문) |
|---|---|---|
| — | `claude --version` | `2.1.339 (Claude Code)` |
| ① VS Code 흉내, 첫 실행 | `claude` | `Welcome to Claude Code v2.1.339` / `Let's get started.` / `Choose the text style that looks best with your terminal` (테마 고르기) |
| | 엔터 | (가짜 키 때문에) `Detected a custom API key in your environment` → 기본 `❯ No (recommended)` 엔터. 실제 시청자는 여기서 EP01 #8의 `Select login method:` 화면을 본다 |
| | 엔터 | `Security notes:` / `1. Claude can make mistakes. …` / `2. Due to prompt injection risks, only use it with code you trust` / `Press Enter to continue` |
| | 엔터 | **`Use Claude Code's terminal setup?`** / `This changes your terminal's settings, outside Claude Code too:` / `● Shift+Enter for newlines` / `● Faster scrolling` / `● GPU acceleration off to prevent garbled text` / **`❯ 1. Yes, use recommended settings`** / `2. No, maybe later with /terminal-setup` / `Enter to confirm · Esc to skip` |
| | ↓ 엔터(2번) | `Accessing workspace:` + 폴더 경로(`…/my-portfolio`) / `Quick safety check: Is this a project you created or one you trust? …` / `Claude Code'll be able to read, edit, and execute files here.` / `Security guide` / **`❯ No, exit`** / `Yes, I trust this folder` / `Enter to confirm · Esc to cancel` |
| | ↓ 엔터(Yes) | 맨 위 머리글: `Claude Code v2.1.339` / 모델 이름 / **작업 폴더 경로 `…/my-portfolio`** / 안내 `Auto mode is now Claude Code's default permission mode.` / 상태 표시줄 **`⏵⏵ auto mode on (shift+tab to cycle)`** |
| | `/ide` 엔터 | `Connect to an IDE` / `No available IDEs detected` / `Make sure your IDE has the Claude Code extension installed and is running.` / `To install it yourself, see https://code.claude.com/docs/en/vs-code#install-the-extension` (VS Code가 없으니 당연한 결과) |
| | `/exit` 엔터 | 종료 |
| ② 일반 터미널, 첫 실행 | `claude` → 엔터 3번 | 테마 → API 키 → `Security notes` → **바로 폴더 신뢰 화면**(`❯ No, exit`). `terminal setup` 화면은 **나오지 않았다** |
| ③ ①과 같은 폴더, 다시 켜기 | `claude` | 신뢰 화면·설정 화면 없이 **바로 입력칸**. 상태 표시줄 `⏵⏵ auto mode on` |
| ④ 일반 터미널에서 처음 설정·신뢰를 끝낸 뒤, 같은 폴더를 VS Code 흉내로 다시 켜기 (= 1편 따라 한 A 시청자 상황) | `claude` | `terminal setup` 화면도 신뢰 화면도 없이 **바로 입력칸** |

- EP01 기록에서는 가짜 키 인증 실패로 상태 표시줄이 `⏸ manual mode on`이었는데, 오늘은 `⏵⏵ auto mode on (shift+tab to cycle)`이 나왔다. 공식 문서의 표시 문구(`⏵⏵ auto mode on`)와 같다.
- `terminal setup` 화면은 ①에서만 나왔다. 실제 VS Code에서도 나오는지는 녹화로 확인해야 한다.

---

## 항목별 검수표

약어: S = `script.md`, R = `demo/README.md`, P = `demo/steps/prompts.md`, 숫자 = 줄 번호

### A. EP01에서 확인한 Claude Code 항목 (공식 문서 재확인)

| # | 위치 | 원문 | 판정 | 근거 URL·확인일 | 수정안 |
|---|---|---|---|---|---|
| 1 | S181, S188~189, R44, R243 | "무료 플랜 X · 유료 구독(Pro, Max, Ultra, Team, Enterprise) 또는 Console 계정" / "구독으로 쓰면 사용량 한도를 채팅 Claude와 함께 써요" | **정확** | EP01 #2. 재확인: https://code.claude.com/docs/ko/setup "인증": "Claude Code는 Pro, Max, Ultra, Team, Enterprise 또는 Console 계정이 필요합니다. 무료 claude.ai 플랜에는 Claude Code 액세스가 포함되지 않습니다." / https://support.claude.com/en/articles/11145838-using-claude-code-with-your-pro-or-max-plan "These limits are shared across Claude and Claude Code" (2026-12-08) | 없음. 참고: 대본 S189 "쓴 만큼 내는 Console 계정"은 로그인 화면 `API usage billing`과 맞는다(quickstart는 "pre-paid credits"라고도 씀). 그대로 둬도 된다. |
| 2 | S182, R43 | macOS 13 이상 · Windows 10(1809) 이상 · RAM 4GB 이상 · 인터넷 필요 | **정확** | EP01 #3. 재확인: https://code.claude.com/docs/ko/setup "시스템 요구사항": macOS 13.0+, Windows 10 1809+, 4GB 이상 RAM, "인터넷 연결 필수" (2026-12-08) | 없음 |
| 3 | S193~200, R82, R93, P33, P39 | Mac `Cmd + Space` → `Terminal` → 엔터 / Windows `Win + X` → Windows PowerShell(또는 Terminal), "관리자 권한 필요 없어요" | **정확** | https://code.claude.com/docs/ko/terminal-guide "`Cmd + Space`를 눌러 Spotlight 검색을 열고, `Terminal`을 입력한 후 `Enter`" / "`Win + X`를 누르고 메뉴에서 **Windows PowerShell**(또는 **Terminal**)을 선택" / setup "관리자로 실행할 필요가 없습니다" (2026-12-08) | 없음 |
| 4 | S204~211, R85, R96, P36, P42 | `curl -fsSL https://claude.ai/install.sh \| bash` / `irm https://claude.ai/install.ps1 \| iex` | **정확** | EP01 #4. 재확인: setup·terminal-guide·quickstart 세 곳 모두 같은 명령 (2026-12-08) | 없음 |
| 5 | S216~217, R55 | "꼭 공식 문서에서만 복사하세요. 인터넷에서 받은 걸 바로 실행하는 거라, 출처가 중요하거든요." | **정확** | terminal-guide "이 명령은 claude.ai에서 Claude Code 설치 프로그램을 다운로드하고 실행합니다" / "`irm`은 파일을 가져오고 `iex`는 실행합니다" (2026-12-08) | 없음 |
| 6 | S166, S169, S222, R70~73, R103, P21~24, P48 | `claude --version` → `2.1.339 (Claude Code)`처럼 숫자 + (Claude Code), "숫자는 사람마다 달라요" | **정확** | quickstart "The command prints a version number followed by `(Claude Code)`." / 샌드박스 `2.1.339 (Claude Code)` (2026-12-08) | 없음 |
| 7 | S219 [화면] `[확인 필요: 설치 직후 같은 터미널에서 claude가 바로 인식되는지]`, S226~227, R87~90, R98~101, P45~49 | "끝나면 확인 한 번. 아까 그 버전 확인 명령을 치고…" (같은 창에서 바로 확인하는 흐름) | **수정 필요**<br>**[반영됨]** S·R·P | https://code.claude.com/docs/ko/setup "설치 명령은 Claude Code를 다운로드하는 동안 진행 상황을 표시하지 않습니다. 설치 프로그램이 완료되면 **새 터미널 창을 열고** `claude --version`을 실행하십시오." / terminal-guide "설치 프로그램이 완료되면 "Claude Code successfully installed!"가 표시됩니다." (2026-12-08) | 공식 절차가 "새 창에서 확인"이므로 리허설 #2 결과와 상관없이 고친다.<br>**대본 S226~227 교체:** "설치 중엔 멈춘 것처럼 보여도 기다리세요. 'successfully installed'가 나오면 끝이에요. 터미널 창을 닫고 새로 연 다음, 버전 확인 명령을 쳐 보세요. 숫자랑 Claude Code가 나오면 성공이에요."<br>**S219 [화면]:** 리허설 #2 `[확인 필요]` 삭제. "설치 완료 문구 확대 → 창 닫기 → 새 창 → `claude --version`" 장면. 자막 "설치 끝 → 새 창에서 확인".<br>**R 1단계 Mac·Windows 3번:** `끝나면("Claude Code successfully installed!") 터미널 창을 닫고 새로 열어서 확인해요.` + 2번 아래 `설치 중엔 아무것도 안 움직여 보여도 기다리세요.`<br>**P45:** `설치가 끝나면 터미널 창을 새로 열고 확인.`<br>약 5초 늘어난다. |
| 8 | R240 (자주 막히는 곳 4) | "설치 직후라면 터미널(또는 VS Code)을 완전히 닫았다가 다시 열어 보세요. [확인 필요] … 공식 터미널 가이드의 문제 해결 안내를 보세요. [확인 필요: 문제 해결 절 이름·주소]" | **수정 필요** (빈칸 채우기, 일부 확인 불가)<br>**[반영됨]** R | terminal-guide "문제 해결" 절: macOS·Linux는 `'command not found: claude'`, Windows는 `'claude is not recognized'` 항목. 해결 후 "새 터미널을 열고 `claude`를 다시 실행" / 전체 안내 https://code.claude.com/docs/ko/troubleshoot-install / https://code.claude.com/docs/ko/vs-code "확장 프로그램을 설치해도 `claude`가 셸 PATH에 추가되지는 않습니다." (2026-12-08). "VS Code를 껐다 켜면 된다"는 공식 근거를 찾지 못했다. | **R240 교체:** `**4. claude를 쳤는데 "찾을 수 없다"(command not found / is not recognized)고 나와요.** 설치가 끝난 뒤 터미널 창을 새로 열었는지 확인하세요. VS Code 안 터미널이라면 VS Code를 껐다 켜 보세요. [확인 필요: VS Code 재시작으로 해결되는지] 그래도 안 되면 공식 터미널 가이드 맨 아래 "문제 해결"을 보세요: https://code.claude.com/docs/ko/terminal-guide (전체 안내: https://code.claude.com/docs/ko/troubleshoot-install). VS Code에서 "Claude Code" 확장만 설치한 경우에도 claude 명령은 생기지 않아요. 1단계 설치를 꼭 해 주세요.` |
| 9 | S219, S228, R104 | "로그인은 조금 이따 VS Code 안에서 할게요." | **정확** | terminal-guide: `claude` 실행 후 "Claude 계정으로 로그인하라는 메시지가 표시됩니다 … 브라우저 창이 열립니다." / setup "설치 후 `claude`를 실행하고 브라우저 프롬프트를 따라 로그인하세요." 어느 터미널이든 첫 `claude` 실행 때 로그인한다 (2026-12-08) | 없음 |
| 10 | S219, R52 | "터미널이 부담되면: Claude 데스크톱 앱 'Code' 탭(유료 구독)" | **정확** | EP01 #21. 재확인: https://code.claude.com/docs/en/overview Desktop 탭 "launch Claude, sign in, and click the **Code** tab … A paid subscription is required." (2026-12-08) | 없음 |
| 11 | S304~311, R165~169, P81~82 | 첫 실행 순서: 화면 색 → 로그인 → 보안 안내 → 폴더 신뢰 | **수정 필요** (한 단계 추가)<br>**[반영됨]** S·R·P | 샌드박스 ①(VS Code 흉내): `Security notes` 다음, 폴더 신뢰 전에 `Use Claude Code's terminal setup?` 화면. 기본 선택 `❯ 1. Yes, use recommended settings`. ②(일반 터미널)에서는 안 나옴 (2026-12-08). 공식 문서: https://code.claude.com/docs/en/terminal-config "the first-run terminal setup prompt" 언급, VS Code에서 `/terminal-setup`은 Shift+Enter 키 설정을 쓰고 `terminal.integrated.gpuAcceleration`을 `"off"`로, 스크롤 감도를 바꾼다. | **S304 [화면] 목록 3과 4 사이에 추가:** `3-1. Use Claude Code's terminal setup? → 기본 선택 1. Yes, use recommended settings 그대로 엔터. 자막 "터미널 추천 설정 = 그냥 엔터" [확인 필요: 실제 VS Code에서 나오는지·문구 — 샌드박스는 VS Code를 흉내 낸 환경]`<br>**S311 교체:** "처음이면 화면 색은 그냥 엔터, 로그인은 1번 구독 계정, 안내는 읽고 엔터, 터미널 설정도 그냥 엔터."<br>**R 6단계 4번 목록 3과 4 사이:** `터미널 설정을 바꿀까 묻는 화면(Use Claude Code's terminal setup?) → 그냥 엔터(추천 설정). VS Code 터미널 설정 몇 가지(줄바꿈 키 등)가 바뀌어요. 2번을 골라도 실습에는 문제없어요.`<br>**P81:** `화면 색 고르기 → 로그인 → 보안 안내 → 터미널 설정(그냥 엔터) → "이 폴더를 믿나요?"`<br>**R 리허설 #7**에 "terminal setup 화면 유무·문구" 추가.<br>1번은 Claude Code 바깥의 VS Code 설정도 바꾼다(화면 문구 "outside Claude Code too"). 바꾸는 게 싫으면 "2번 고르고 엔터"로 안내해도 된다. 크리에이터가 정한다. |
| 12 | S304 ("1편을 따라 한 분의 화면에서는 앞의 일부가 안 나올 수 있으니"), S312~314 | 실습 ④ 멘트가 모든 시청자에게 "이번엔 Claude Code가 이 폴더를 믿냐고 물어요" | **수정 필요**<br>**[반영됨]** S·R·P | https://code.claude.com/docs/en/security "Claude Code shows the workspace trust dialog when you start it in a folder you haven't trusted." / "trust acceptance is saved per directory" / 샌드박스 ③·④: 이미 신뢰한 폴더를 다시 켜면 신뢰 화면·설정 화면 없이 바로 입력칸 (2026-12-08) | 1편에서 `my-portfolio`를 이미 믿는다고 고른 A 시청자는 **앞의 일부가 아니라 처음 화면들이 모두 안 나오고** 바로 입력칸이 뜰 가능성이 높다.<br>**S304 [화면] 문장 교체:** "1편을 따라 한 분은 같은 폴더를 이미 믿는다고 골랐으므로 아래 화면들이 나오지 않고 바로 입력칸이 뜬다. 자막 '1편 하신 분: 바로 입력칸'."<br>**S311 앞에 한 줄 추가:** "1편 하신 분은 바로 입력칸이 떠요. 처음 오신 분만 보세요."<br>**R 6단계 4번 앞:** `A 분은 1편에서 이 폴더를 이미 믿는다고 골랐다면 아래 화면 없이 바로 입력칸이 떠요.`<br>(폴더를 옮기거나 이름을 바꿨다면 다시 묻는다.) |
| 13 | S308, S313, S354~362, R169, R229~230, P82 | 폴더 신뢰 화면 기본 선택 `❯ No, exit`, "그냥 엔터 치면 꺼져요", "터미널에선 마우스 클릭이 안 돼요" | **정확** | EP01 #9. 오늘 샌드박스 ①·②에서 두 번 다시 확인(v2.1.339) / terminal-guide "터미널에서 항목을 클릭할 수 없습니다. 화살표 키를 사용하여 이동합니다." (2026-12-08) | 없음. 녹화 버전에서 기본 선택이 다르면 대본 메모 3대로 두 곳을 같이 고친다. |
| 14 | S316, R172 | 상태 표시줄 `⏵⏵ auto mode on` `[확인 필요]`, "오토 모드: 이 폴더 안 파일 고치기는 묻지 않고 바로 해요", "위험해 보이는 일은 멈추거나 물어봐요" | **정확**<br>**[반영됨]** S·R (`[확인 필요]` 삭제) | https://code.claude.com/docs/en/permission-modes "With Claude Code v2.1.283 or later, auto mode is the built-in starting permission mode for interactive terminal and VS Code sessions on every plan and provider." / "Read-only actions and file edits in your working directory are auto-approved" / CLI 상태 표시줄 "`⏵⏵ auto mode on`" / 샌드박스 `⏵⏵ auto mode on (shift+tab to cycle)` (2026-12-08) | S316·R172의 `[확인 필요]`는 지워도 된다. 자막은 화면 그대로 쓰면 된다. 참고: 지원하지 않는 모델이거나 설정으로 꺼져 있으면 Manual로 시작한다(같은 문서). 녹화 화면이 다르면 녹화를 따른다. |
| 15 | S327, R193, P95 | `/exit`, 빈 입력칸에서 `Ctrl + D` 두 번 | **정확** | EP01 #14. quickstart "`/exit` or Ctrl+D twice — Exit Claude Code" / 샌드박스 `/exit` 실행 종료 (2026-12-08) | 없음 |
| 16 | R247, R257 | `/undo`(= `/rewind`), 빈 입력칸에서 `Esc` 두 번, 되돌릴 부탁 고르고 "Restore code" | **정확** | EP01 #13. 재확인: https://code.claude.com/docs/ko/checkpointing "`/rewind` 또는 별칭인 `/undo`" / "프롬프트 입력란이 비어 있을 때 `Esc`를 두 번" / "**Restore code**: 대화는 유지하면서 파일 변경 사항을 되돌립니다" (2026-12-08) | 선택: 같은 문서 "외부 변경 사항이 손실될 수 있음"(Claude가 고친 뒤 사용자가 같은 파일을 손으로 고치고 되돌리면 그 손 수정도 사라질 수 있다). R247 끝에 `Claude가 고친 뒤 내가 또 손으로 고쳤다면, /undo가 내 수정까지 되돌릴 수 있어요.` 한 줄을 넣을 수 있다. |
| 17 | R248 | "둘 다 잠깐 쓰는 되돌리기예요. 확실한 '세이브 포인트'는 9편(Git)에서 배워요." | **정확** (Claude Code 쪽) | checkpointing "버전 관리의 대체가 아님 … Git과 같은 버전 관리를 계속 사용" (2026-12-08). VS Code `Ctrl + Z` 쪽은 #32. | 없음 |

### B. VS Code 관련 (첫 검수 때 `code.visualstudio.com` 차단 → 재검수에서 #18, 21, 22, 25, 27, 28 판정)

| # | 위치 | 원문 | 판정 | 근거 URL·확인일 | 수정안 |
|---|---|---|---|---|---|
| 18 | S232, R48, R109 | VS Code 공식 다운로드 `https://code.visualstudio.com/`, 무료 여부·지원 OS `[확인 필요]` | **정확** (재검수)<br>**[반영됨]** S·R | https://code.visualstudio.com/download "Download Visual Studio Code — Free, built on open source, and runs everywhere." / Windows "Requires Windows 10 or 11, 64-bit" / macOS "macOS 12.0 or later". 홈(https://code.visualstudio.com/)의 Download 버튼도 `/download`로 간다. https://code.visualstudio.com/docs/supporting/faq "Is VS Code free? Yes, VS Code is free for private or commercial use." (2026-12-08, 페이지 기준 VS Code 1.149) | 주소는 다운로드 페이지 `https://code.visualstudio.com/download`로 쓴다. S [화면]에 "무료 · Windows 10·11 64비트 · macOS 12 이상", R 준비물 4번·2단계 1번에 같은 주소와 조건을 넣고 `[확인 필요]` 삭제. 멘트는 그대로("공식 사이트에서 내 컴퓨터에 맞는 파일"). 참고: Claude Code 쪽 조건(macOS 13 이상)이 더 높으므로 실습 조건은 #2를 따른다. |
| 19 | S232, R110 | "선택 화면이 나오면 기본값 그대로 '다음'을 눌러도 돼요." | **확인 불가** | VS Code 문서 차단. 리허설 #3 미실시. | `[확인 필요]` 유지. 리허설 #3 결과로 결정. |
| 20 | S232, R115 | 한국어 언어팩 권유 알림, "닫아도 돼요" | **확인 불가** | VS Code 문서 차단. 리허설 #4 미실시. | `[확인 필요]` 유지. 알림이 안 뜨면 S232 해당 지시와 R115 문장을 지운다. |
| 21 | S251, S255, S383, R135, R237 | `File → Open Folder...` (파일 → 폴더 열기) | **정확** (재검수)<br>**[반영됨]** S·R (`[확인 필요]` 삭제) | https://code.visualstudio.com/docs/editing/workspaces/workspaces "You can open a workspace by using the **File > Open Folder...** menu, and then selecting a folder." / https://code.visualstudio.com/docs/setup/setup-overview "Select File > Open Folder to open an existing project folder" (2026-12-08). 문서는 OS를 나누지 않는다. 참고(공식 소스 `microsoft/vscode` 1.149.0 `workspaceActions.ts`): Mac 메뉴에도 `Open Folder...`가 있고, Mac에는 `Open...`이 하나 더 있다(Windows의 `Open File...` 자리). | 메뉴 이름은 그대로. Mac 화면에 `Open...`도 보이니 녹화 때 `Open Folder...`를 정확히 짚는다. |
| 22 | S251, S257, R137 | VS Code가 폴더 신뢰를 묻는 창(폴더를 열 때), "내 폴더니까 믿는 쪽을 골라요" | **수정 필요** (재검수: 묻는 시점이 다름. 버튼 문구는 문서에 없음)<br>**[반영됨]** S·R | https://code.visualstudio.com/docs/editing/workspaces/workspace-trust (2026-12-02 갱신): "`security.workspace.trust.startupPrompt` … **Default is never, so new folders open in Restricted Mode with a trust banner instead of an upfront dialog.**" / "When you open a new folder, it opens in Restricted Mode with a trust banner." / "**opening a terminal is blocked by default** when a folder is open in Restricted Mode. **If you try to open a terminal while in Restricted Mode, VS Code displays a prompt to confirm that you trust the folder. If you cancel the dialog, VS Code stays in Restricted Mode, and does not open the terminal.**" / "Yes, you can still browse and edit source code in Restricted Mode." / https://code.visualstudio.com/docs/terminal/basics "Opening a terminal is blocked when a workspace is in Restricted Mode" (2026-12-08). 창 문구·버튼 이름은 문서에 없다. 참고(공식 소스 1.149.0 `workspace.contribution.ts`·`terminalInstance.ts`): 제목 `Do you trust the authors of the files in this folder?`, 본문 `Creating a terminal process requires executing code`, 버튼 `Trust Folder & Continue` / `Manage` / `Cancel`. 기본값 `never`는 1.146.0~1.149.0 태그에서 같다. | 폴더를 열 때는 창이 아니라 위쪽 제한 모드 안내 줄이 뜨고, **신뢰는 실습 ④에서 Terminal → New Terminal을 누를 때** 묻는다. 손 편집(실습 ③)은 제한 모드에서도 된다.<br>**S 실습 ③:** [화면]의 신뢰 창 지시를 "제한 모드 안내 줄이 뜰 수 있다, 그대로 둔다"로 바꾸고, 멘트 "폴더를 믿냐고 묻는 창이 뜨면, 내 폴더니까 믿는 쪽을 골라요."를 **실습 ④ "위쪽 메뉴 Terminal, New Terminal." 다음 줄로 옮긴다**(글자 수 그대로).<br>**S 실습 ④ [화면]:** 신뢰 창을 보여주고 믿는 쪽 버튼 형광펜, 취소하면 터미널이 안 열린다는 점 표시. 버튼 문구는 `[확인 필요]`로 좁혀 남김.<br>**S 메모 4:** "VS Code가 터미널을 열 때 묻는 창"으로 고침.<br>**R 4단계 3번:** 제한 모드 안내 줄 설명으로 교체. **R 6단계 1번:** 신뢰 창 안내 + "취소하면 터미널이 안 열려요" 추가, 버튼 문구만 `[확인 필요]`. |
| 23 | S127~131, S259 | VS Code 화면: 왼쪽 파일 목록(Explorer) = 선반, 가운데 편집 화면 = 책상, 아래 터미널 = 창구 | **확인 불가** (저위험) | VS Code 문서 차단. 녹화 화면 위에 형광펜을 치는 연출이라 녹화 자체가 확인이 된다. | 없음. 녹화 화면의 실제 배치를 따른다. |
| 24 | S267, S278, R145, P55 | 찾기 Windows `Ctrl + F` / Mac `Cmd + F` | **정확** [반영됨] | VS Code 공식 단축키표(2026-12-08 재검수에서 확인) | script.md 265행 반영. README·prompts는 녹화 때 함께 정리 |
| 25 | S281, S284, S366, S371, R149, R233, P67 | 저장 Windows `Ctrl + S` / Mac `Cmd + S`, 파일 이름 탭의 "저장 안 됨" 표시 (자동 저장이 아니라는 전제) | **정확** (재검수)<br>**[반영됨]** S·R (`[확인 필요]` 삭제) | https://code.visualstudio.com/docs/editing/codebasics "Save / Auto Save": "**By default, VS Code requires an explicit action to save your changes to disk, ⌘S (Windows, Linux Ctrl+S).**" / "When an editor has unsaved changes, **a dot indicator is displayed in the editor tab**" / Auto Save는 `File > Auto Save`로 켜는 선택 기능 / 단축키표 https://code.visualstudio.com/shortcuts/keyboard-shortcuts-macos.pdf `⌘S Save`, https://code.visualstudio.com/shortcuts/keyboard-shortcuts-windows.pdf `Ctrl+S Save` (2026-12-08) | 단축키 그대로. 탭 표시는 "점(●)". R 막히는 곳 2번에 "저장 안 됨 표시(동그란 점)", R 5단계 3번에 "VS Code는 기본으로 자동 저장을 안 해요" 추가. #43("저장 안 하면 브라우저는 예전 종이")도 이 문서로 뒷받침된다. 참고: 시청자가 Auto Save를 켜 둔 경우엔 점이 금방 사라진다. |
| 26 | S281, R150 | 브라우저 새로고침 Windows `F5` / Mac `Cmd + R` | **확인 불가** (저위험) | EP01 #25와 같음. 브라우저 공식 도움말 미대조. | 녹화 때 실제 키로 확인 |
| 27 | S292, S296, R159 | `Terminal → New Terminal`, R159 "단축키는 `` Ctrl + ` ``" | **정확** (재검수: **Mac도 `` Ctrl + ` ``**. Claude Code 문서의 Mac `` Cmd+` ``는 VS Code 문서와 다름)<br>**[반영됨]** S·R (`[확인 필요]` 삭제) | https://code.visualstudio.com/docs/terminal/basics "From the menu, use the **Terminal > New Terminal** or View > Terminal menu commands." / "To toggle the terminal panel, use the **⌃`** (Windows, Linux **Ctrl+`**) keyboard shortcut." / "To create a new terminal, use the ⌃⇧` (Windows, Linux Ctrl+Shift+`)" / https://code.visualstudio.com/docs/terminal/getting-started 같은 표기 / 단축키표 https://code.visualstudio.com/shortcuts/keyboard-shortcuts-macos.pdf "**⌃` Show integrated terminal**", "⌃⇧` Create new terminal" / windows.pdf "Ctrl+` Show integrated terminal" (2026-12-08). ⌃는 Control 키 기호(⌘가 Command). 참고(공식 소스 1.149.0 `terminal.contribution.ts`): `primary: KeyMod.CtrlCmd | Backquote, mac: { primary: KeyMod.WinCtrl | Backquote }` → Mac은 Control. 반대 자료: https://code.claude.com/docs/ko/vs-code "Mac에서는 `` Cmd+` ``"(오늘 다시 확인, 그대로). 키 설정은 VS Code가 정하므로 VS Code 문서를 따른다. | 대본 멘트는 메뉴만 말하므로 그대로. S [화면] 메모를 "Mac·Windows 모두 Ctrl + 백틱 키(Mac도 Cmd가 아니라 Ctrl)"로 교체. **R 6단계 1번:** `터미널 여는 단축키는 Windows·Mac 모두 Ctrl + `(백틱 키)예요. Mac도 Cmd가 아니라 Ctrl이에요.` (`` Ctrl + ` ``는 터미널 패널 열기/닫기, "New Terminal" 자체의 단축키는 `` Ctrl + Shift + ` ``라서 "터미널 여는 단축키"라고 썼다.) 숏폼·자막에 Mac `Cmd + 백틱`을 쓰지 않는다. |
| 28 | S292, S297, R160 | "아래에 창구가 열렸죠. 지금 연 파일철에서 바로 시작해요." / "이 터미널은 지금 열어 둔 `my-portfolio` 폴더에서 시작해요." | **정확** (재검수)<br>**[반영됨]** S·R·P (확인 방법은 그대로 두고 `[확인 필요]` 삭제) | 재검수: https://code.visualstudio.com/docs/terminal/basics "Visual Studio Code includes a full-featured integrated terminal that **starts at the root of your workspace**." / "Working directory: **By default, the terminal will open at the folder that is opened in the Explorer.**" (`terminal.integrated.cwd`로 바꿀 수 있음) / https://code.visualstudio.com/docs/terminal/getting-started "The shell's working directory starts at the root of the workspace folder." (2026-12-08). 첫 검수: Claude Code 문서는 "통합 터미널을 연 다음 `claude`를 실행"이라고만 쓴다(vs-code). 대신 확인 방법은 공식 근거가 있다: quickstart "The Claude Code prompt appears with the version, current model, and **working directory** shown above it." / 샌드박스 머리글에 `…/my-portfolio` 경로 표시 (2026-12-08) | **재검수:** 원래 멘트("지금 연 파일철에서 바로 시작해요")도 공식 문서와 맞다. 이미 반영한 "맨 위 폴더 위치로 확인" 멘트는 그대로 두고(시청자가 직접 확인할 수 있어 더 좋다), S [화면]·R 6단계 2번의 `[확인 필요]`만 지우고 "터미널은 열어 둔 폴더에서 시작한다(공식 문서)"를 적었다. 단, 제한 모드에서는 신뢰 전까지 터미널이 안 열린다(#22).<br>(첫 검수 수정안) 멘트가 단정하고 있어 녹화 전 확인이 필요하다. 확인 전이라도 **확인 방법을 멘트에 넣으면 안전하다.**<br>**S297~298 교체:** "아래에 창구가 열렸죠. claude 치고 엔터. 켜지면 맨 위에 지금 폴더 위치가 나와요. 끝이 my-portfolio면 맞게 켠 거예요." (단, 처음 켜는 분은 신뢰 화면에도 폴더 경로가 나온다: `Accessing workspace:`)<br>**S292 [화면]:** 형광펜 대상을 셸 프롬프트 대신(또는 함께) Claude Code 머리글의 폴더 경로로.<br>**R160 교체:** `화면 아래에 터미널이 열려요. claude를 켜면 맨 위에 지금 폴더 위치가 나와요. 끝이 my-portfolio인지 보세요. [확인 필요: VS Code 터미널 시작 위치]` |
| 29 | S292, R160 | Windows 기본 셸이 PowerShell인지 `[확인 필요]` | **확인 불가** (영향 낮음)<br>**[반영됨]** S·R (확인 항목에서 뺌) | VS Code 문서 차단. 다만 Claude Code는 어느 셸이든 실행된다: setup "셸: Bash, Zsh, PowerShell 또는 CMD", "설치 후 모든 터미널에서 `claude`를 실행하세요" (2026-12-08) | 대본·README에서 기본 셸 이름을 말하지 않으면 확인할 필요가 없다. 지금 대본은 말하지 않으므로 표의 확인 항목에서 빼도 된다. |
| 30 | S60, S327, S330, R185 | Claude가 고친 내용이 VS Code 편집 화면에 바로 반영되는지 | **확인 불가** | VS Code 문서 차단, 리허설 #8 미실시. 참고: Claude Code VS Code 확장을 설치하고 터미널의 CLI가 연결되면 diff 보기 등을 쓸 수 있다(vs-code "VS Code에서 CLI 실행"). 이번 실습은 확장 없이 진행하므로 해당 없음. | `[확인 필요]` 유지. 대본의 대체 연출(새로고침만 보여주기)이 이미 준비돼 있다. |
| 31 | S377~383, R236~237 (막히는 곳 3) | "VS Code에서 파일만 열었을 수 있어요." 파일만 열었을 때 터미널 시작 위치 `[확인 필요]` | **확인 불가** | VS Code 문서 차단. 참고(공식): https://code.claude.com/docs/en/security "When you start Claude Code directly in your home directory, trust acceptance is held for the current session only … the prompt reappears on each launch." (2026-12-08) | `[확인 필요]` 유지. 원인(파일만 열기)은 녹화로 확인하되, 확인 방법은 #28처럼 "맨 위 폴더 위치"를 쓰면 공식 근거가 있다.<br>**S380~383 제안:** "셋. Claude가 내 파일을 못 찾아요. 켜졌을 때 맨 위 폴더 위치를 보세요. 끝이 my-portfolio가 아니면 다른 데서 켠 거예요. File, Open Folder로 my-portfolio 폴더를 다시 열고, 터미널도 새로 열어서 claude를 켜세요." |
| 32 | R246, R254 | VS Code에서 `Ctrl + Z`(Mac `Cmd + Z`)로 되돌리기 | **확인 불가** (저위험) | VS Code 문서 차단. | `[확인 필요]` 유지, 녹화 때 확인 |
| 33 | R129, R251 | "Windows가 파일 이름 뒤 꼬리표(`.html`)를 숨겨서 보여주는 경우" / "VS Code 왼쪽 파일 목록에서는 `index.html`로 보여요" | **확인 불가** (저위험) | Microsoft 문서(EP01에서 차단)·VS Code 문서(차단) 모두 대조 못 함. | `[확인 필요]` 유지. 녹화하는 Windows 화면으로 확인 |

### C. VS Code 확장·IDE 연동

| # | 위치 | 원문 | 판정 | 근거 URL·확인일 | 수정안 |
|---|---|---|---|---|---|
| 34 | S17 (메모 5) | "Claude Code의 VS Code 전용 확장(통합 기능)은 존재·이름·설치법이 확인되지 않아 넣지 않았다." / 넣을 한 줄 후보: "VS Code 안에서 버튼으로 쓰는 방법도 있어요. 이 시리즈는 터미널로 갈게요." | **수정 필요** (메모 전제가 틀림, 한 줄 추가 권장)<br>**[반영됨]** S·R | https://code.claude.com/docs/ko/vs-code: "VS Code 확장 프로그램은 Claude Code를 위한 기본 그래픽 인터페이스를 제공하며, IDE에 직접 통합됩니다. **이것이 VS Code에서 Claude Code를 사용하는 권장 방법입니다.**" / 설치: "Extensions 보기를 열고, "Claude Code"를 검색한 다음 **Install**" / 필수 조건 "VS Code 1.94.0 이상", 유료 구독(Pro, Max, Ultra, Team, Enterprise) 또는 Console 계정 / "확장 프로그램을 설치해도 `claude`가 셸 PATH에 추가되지는 않습니다" / "Claude Code v2.1.318 이상에서는 확장 프로그램이 자동으로 설치되지 않으므로" / terminal-guide "Claude Code는 다음에서도 사용할 수 있습니다: VS Code 및 JetBrains IDE의 편집기 확장" (2026-12-08) | 확장은 공식으로 있고 이름은 "Claude Code"다. 대본의 지금 흐름(확장 없이 통합 터미널에서 `claude`)은 공식 문서가 안내하는 방법이라 그대로 맞다(#35). 확장을 안 다루는 건 괜찮지만, 시청자가 검색하면 바로 "권장 방법"이라는 문서를 보게 되므로 한 줄 언급을 권장한다.<br>**S388 앞에 추가(약 10초):** "참고로 VS Code에는 Claude Code 확장 프로그램도 있어요. 버튼과 창으로 쓰는 방식인데, 이 시리즈는 1편처럼 터미널로 갈게요."<br>**[화면] 자막(선택):** "VS Code 확장: Extensions에서 'Claude Code' 검색 (유료 구독 필요)"<br>**메모 5 교체:** "VS Code 확장(이름 'Claude Code')은 공식 문서에 있고 'VS Code에서의 권장 방법'으로 소개된다(factcheck #34). 이 시리즈는 터미널 방식을 유지하고 막히는 곳 끝에 한 줄만 언급한다."<br>**R (선택) 자주 막히는 곳에 추가:** `**(덤) VS Code에 Claude Code 확장이 있던데요?** 있어요(공식). 창과 버튼으로 쓰는 방식이에요. 다만 확장만 설치하면 터미널에서 claude 명령은 생기지 않아요. 이 시리즈는 1단계에서 설치한 claude를 터미널에서 써요.` |
| 35 | S290~298, R155~157 | VS Code 안 터미널에서 `claude`를 켜서 쓰기, "따로 터미널을 열 필요가 없어요" | **정확** | https://code.claude.com/docs/ko/vs-code "VS Code를 벗어나지 않고 CLI를 사용하려면 … 통합 터미널을 연 다음 `claude`를 실행합니다." / "CLI는 모든 터미널에서 작동합니다." / 확장 없이도 CLI는 동작하고, 확장은 diff 보기·진단 공유 같은 연동 기능용이다 / 샌드박스: 확장 없이 `/ide` → `No available IDEs detected`, 실습 진행에는 영향 없음 (2026-12-08) | 없음 |

### D. 개념·비유

| # | 위치 | 원문 | 판정 | 근거 URL·확인일 | 수정안 |
|---|---|---|---|---|---|
| 36 | S108~110 | "터미널이에요. 컴퓨터한테 글자로 말을 거는 창구죠. 창구라서 글자만 오가요. **내 파일이 어떻게 생겼는지는 여기서 안 보여요.**" | **수정 필요** (경미)<br>**[반영됨]** S | "글자만 오간다"는 맞다: terminal-guide "Claude Code는 완전히 텍스트로 실행됩니다." 그러나 "안 보여요"는 지나치다. 터미널에서도 파일 내용을 글자로 볼 수 있고, Claude Code는 고친 내용을 터미널에 글자로 보여준다(샌드박스 첫 화면의 테마 고르기에도 코드 변경 예시가 글자로 나옴). (2026-12-08) | "파일을 펼쳐 놓고 한눈에 보는 곳은 아니다"로 범위를 좁힌다.<br>**S110 교체:** "그래서 파일을 펼쳐 놓고 한눈에 보기는 어려워요."<br>[화면] 자막 "터미널 = 글자로 말을 거는 창구"는 그대로. |
| 37 | S115~131 | IDE = 작업실(보고·고치고·저장하고·직원한테 말 걸기까지 한 방), "오늘 설치할 VS Code가 그런 작업실 중 하나예요" | **정확** (단순화 허용) | Claude Code 공식 문서도 VS Code를 IDE로 부른다: vs-code "VS Code 확장 프로그램은 … IDE에 직접 통합됩니다", terminal-guide "VS Code 및 JetBrains IDE의 편집기 확장" (2026-12-08). 편집·파일 목록·터미널을 한 화면에 모은 도구라는 비유는 틀린 이해를 심지 않는다. | 없음 |
| 38 | S121, S125 | "IDE = Integrated Development Environment (통합 개발 환경)" `[확인 필요: 영문 표기 — 저위험]` | **확인 불가** (저위험) | 널리 쓰는 용어지만 이번 세션에서 열 수 있는 공식 문서(code.claude.com)에 풀네임이 나오지 않고, VS Code 문서는 차단됐다. | `[확인 필요]` 유지. 바꿀 필요는 낮다. |
| 39 | S133~136 | "작업실은 식당 안의 한 구역이 아니에요. 가게를 고칠 때 들어가는 공간이에요." | **정확** (개념 검토) | 개념 설명 검토(공식 URL 해당 없음). IDE는 웹사이트를 만드는 도구이고, 방문자가 보는 웹사이트의 일부가 아니다. "IDE = 주방(백엔드)"으로 오해할 여지를 미리 막는 좋은 설명이다. | 없음 |
| 40 | S140~151, R119 | 파일 = 종이 한 장, 폴더 = 파일철, ".html은 꼬리표(확장자) — 브라우저용 설계도라는 표시" | **정확** (단순화 허용) | 개념 설명 검토. 확장자가 파일 종류를 알려 주는 이름표라는 핵심이 맞다. | 없음 |
| 41 | S157, S382, R237 | "Claude Code는 내가 켠 폴더 안에서 일해요." | **정확** (단순화 허용) | https://code.claude.com/docs/en/security "Working directory boundary: In Manual mode, Claude Code asks you before its file tools read or write outside the folder where it was started and its subfolders." / permission-modes "file edits in your working directory are auto-approved" (2026-12-08). 폴더 밖은 "못 한다"가 아니라 "묻고 한다"지만, 초보자용 설명으로 틀린 이해를 심지는 않는다. | 없음 |
| 42 | S153 | 신뢰 화면 `Claude Code'll be able to read, edit, and execute files here` → 자막 "이 폴더의 파일을 읽고, 고치고, 실행할 수 있어요" | **정확** | 샌드박스 ①·② 원문 일치 (2026-12-08) | 없음 |
| 43 | S285, S372, R149 | "저장은 고친 종이를 파일철에 다시 꽂는 거예요." / "저장 안 하면 브라우저는 예전 종이를 보여줘요." | **정확** (개념 검토) | 편집 화면에서 고친 내용은 저장해야 디스크의 파일에 반영되고, 브라우저는 디스크의 파일을 읽는다. 비유가 정확하다. | 없음 |
| 44 | S324~325 | "끝에 '다른 데는 건드리지 마'를 붙였죠. **범위를 정해 주면, 원하는 곳만 바뀌어요.**" | **수정 필요** (단정 완화)<br>**[반영됨]** S | quickstart "Be specific with your requests"(구체적으로 부탁하라)는 근거가 되지만, 원하는 곳**만** 바뀐다는 보장은 문서에 없다. README R257도 "Claude가 다른 데도 고쳤어요"를 다루고, 리허설 #9(3회 실행)도 아직이다 (2026-12-08). | **S325 교체:** "범위를 정해 주면, 엉뚱한 데를 덜 건드려요."<br>R182 "원하는 곳만 바뀌게 하는 습관이에요"는 "습관"이라 그대로 둬도 된다. |
| 45 | R188 | "문장이 영상과 다른 줄에 붙거나 같은 줄 끝에 붙어도 괜찮아요. 브라우저에서는 똑같이 문단 끝에 이어져 보여요." | **정확** (조건부) | `final/index.html` 220~227행: 추가 문장이 자기소개 `<p>` 안에 있다. HTML은 문단 안 줄바꿈을 띄어쓰기로 보여준다(개념 검토). 같은 `<p>` 안일 때만 맞다. | 선택: "같은 문단 안이라면"을 덧붙인다. |
| 46 | R202~203 | 숙제: `김하늘`이 맨 위 큰 이름·자기소개·저작권 줄·`<title>` 줄에 있음, `숫자 속에서 이야기를 찾는 데이터 분석가` | **정확** | `demo/start/index.html` 확인: 6행 `<title>`, 211행 `<h1>`, 223행 자기소개, 311행 저작권 줄 / 212행 한 줄 소개 (2026-12-08) | 없음 |
| 47 | R55~57 | 보안 한 줄: 설치 명령은 공식 문서에서만, 비밀번호는 브라우저 로그인 화면에만, API 키는 파일에 적지 않음, 오늘은 키 불필요 | **정확** | quickstart "follow the prompts to complete authentication in your browser" / vs-code "유료 Claude 구독 … 또는 Claude Console 계정이 작동하며, API 키가 필요하지 않습니다" (2026-12-08). CLAUDE.md 보안 규칙("키를 코드에 넣지 않는다")도 지켰다. | 없음 |

### E. 기타

| # | 위치 | 원문 | 판정 | 근거 URL·확인일 | 수정안 |
|---|---|---|---|---|---|
| 48 | S415 | YouTube 챕터 규칙(첫 챕터 0:00, 3개 이상, 각 10초 이상, 오름차순) | **확인 불가** | EP01 #28과 같음. YouTube 공식 도움말 미대조(외부 호스트 추가 시도 안 함). | `packaging-writer` 단계에서 확인 |
| 49 | R257 | "AI는 매번 조금씩 다르게 움직여요." | **확인 불가** (저위험) | EP01 #27과 같음. | 없음 |

---

## 반영 시 정리할 `[확인 필요]` 표시

| 파일·줄 | 처리 |
|---|---|
| S219 (설치 직후 같은 터미널 인식) | #7 반영 후 **삭제**. 대본 끝 "남은 확인 항목" 4번도 삭제 |
| S316, R172 (`⏵⏵ auto mode on`) | #14 근거로 **삭제 가능**. 대본 끝 "남은 확인 항목" 16번도 삭제 |
| R240 (문제 해결 절 이름·주소) | #8 반영 후 삭제. "VS Code 재시작" 부분만 `[확인 필요]` 유지 |
| S292·R160 (Windows 기본 셸) | #29: 대본에서 셸 이름을 말하지 않으므로 확인 항목에서 빼도 됨 |
| S304·R165·P81 (첫 실행 순서) | #11 반영 시 `terminal setup` 화면에 새 `[확인 필요]` 추가 |
| S17 (메모 5) | #34 반영 후 교체 |
| S121 (IDE 영문 표기) | **유지** (#38) |
| S60, S232(2곳), S241, S267, S281(1곳: 새로고침), S292(신뢰 창 버튼 문구 — 실습 ③에서 옮김), S327(2곳), S377 / R110, R115, R123, R145, R159(신뢰 창 버튼 문구 — 4단계에서 옮김), R185, R233(1곳: 파일만 열었을 때), R240, R246, R251(2곳) | **유지.** 재검수에서도 문서로 확인 못 한 항목(#19, 20, 22 버튼 문구, 24, 26, 30~33) 또는 리허설 대상. 녹화 화면으로 크리에이터가 채운 뒤 삭제. (재검수로 삭제: S232 다운로드, S251 메뉴, S281 저장, S292 메뉴·단축키·시작 위치 / R48, R109, R135, R149, R159 단축키, R160, R233 표시 모양·저장 — "재검수 기록" 참고) |

---

## 반영 기록 (2026-12-08, script-writer)

약어: S = `script.md`, R = `demo/README.md`, P = `demo/steps/prompts.md`. 위치는 반영 후 파일의 구간·제목 기준.

| # | 반영 | 반영 위치 | 비고 |
|---|---|---|---|
| 7 | 반영됨 | S 실습 [3:15~4:30] 설치 끝 [화면]·멘트("멈춘 것 같아도 기다리세요" / "설치 완료 문구가 나오면, 터미널 창을 닫고 새로 열어요" / "새 창에서 버전 확인 명령을…") / R 1단계 Mac·Windows 2~3번 / P 1번 끝 / R 리허설 #2 | 리허설 #2의 `[확인 필요]` 삭제(공식 절차로 대체). "기다리세요"는 짧게 줄여 멘트에 남기고, 설치 완료 문구 원문은 자막·README에만 |
| 8 | 반영됨 | R 자주 막히는 곳 4번 전체 교체 | 문제 해결 절 이름·주소 `[확인 필요]` 삭제. "VS Code 재시작으로 해결되는지"만 `[확인 필요]` 유지. 확장만 설치하면 `claude`가 안 생긴다는 문장 포함 |
| 11 | 반영됨 | S 실습 ④ [화면] 목록 3-1, 멘트 "터미널 설정도 그냥 엔터", 메모 9(1번이 VS Code 설정도 바꾼다는 점, 2번으로 바꿀지는 크리에이터 결정) / R 6단계 4번 목록 4 / P 3번 / R 리허설 #7 | 새 `[확인 필요]` 3곳(S·R·P): 실제 VS Code에서 나오는지·문구 |
| 12 | 반영됨 | S 실습 ④ [화면] A·B 지시와 멘트 `(A에게)`·`(B에게)`, 메모 3 / R 6단계 4번 앞 A 안내 / P 3번 / R 리허설 #7 | "폴더를 옮기거나 이름을 바꾸면 다시 묻는다"는 R에만. A 화면은 B 녹화 뒤 같은 폴더에서 다시 켠 장면으로 대체 가능 |
| 14 | 반영됨 | S 실습 ④ 프롬프트 [화면] / R 6단계 오토 모드 문단 / R 리허설 #7 | `[확인 필요]` 삭제. 녹화 화면이 다르면 녹화를 따른다는 단서는 남김 |
| 27 | 반영됨 (표시만) | S 실습 ④ 첫 [화면]의 `[확인 필요]` / R 6단계 1번 / R 리허설 #6 | 사용자 지시대로 단축키를 정하지 않고 "Mac은 Ctrl + 백틱 키 또는 Cmd + 백틱 키, 녹화 때 눌러 보고 하나로"만 표시. 대본 멘트는 원래대로 메뉴만 말한다 |
| 28 | 반영됨 (확인 방법) | S 실습 ④ 멘트 "아래에 창구가 열렸죠. claude 치고 엔터." + 머리글 경로 [화면]·멘트 "켜지면 맨 위에 폴더 위치가 나와요. 끝이 my-portfolio면 맞아요." / S 막히는 곳 3 [화면] 끝 / R 6단계 2번·5번 / P 3번 / R 리허설 #6 | "지금 연 파일철에서 바로 시작해요." 단정 삭제. 시작 위치 자체는 확인 불가라 `[확인 필요]` 유지. 막히는 곳 3 멘트는 분량 때문에 #31 제안 문장은 넣지 않고 [화면]에만 같은 확인 장면을 넣음 |
| 29 | 반영됨 | S 실습 ④ `[확인 필요]`, S "남은 확인 항목" / R 6단계 2번 | "Windows 기본 셸"을 확인 항목에서 뺌 |
| 34 | 반영됨 | S 메모 5 교체 / S 막히는 곳 3 뒤 [화면]·멘트 "참고로 VS Code 안에서 버튼으로 쓰는 방법도 있어요. 자세한 건 18편에서 볼게요. 그 전까진 터미널로 갈게요." / R 자주 막히는 곳 (덤) 추가 | 멘트는 메모 5에 준비해 둔 한 줄(전문용어 "확장 프로그램" 없이 "버튼으로 쓰는 방법")을 쓰고, "공식 권장 방법·유료 구독 필요"는 자막으로. **`curriculum.md` 18편 행에는 아직 VS Code 확장이 없다** → `curriculum-planner`가 18편에 넣어야 예고와 맞는다 |
| 36 | 반영됨 | S 개념 [1:00~2:10] 멘트 "파일을 펼쳐 놓고 한눈에 보기는 어려워요." | 바로 다음 줄이 "그래서"로 시작해 수정안의 "그래서"는 뺐다 |
| 44 | 반영됨 | S 실습 ④ 멘트 "범위를 정해 주면, 엉뚱한 데를 덜 건드려요." | R 7단계 "습관이에요"는 수정안대로 그대로 둠 |

- 확인 불가 항목(#18~33, 38, 48, 49)의 `[확인 필요]`는 손대지 않았다(#27·#28은 표시 문구만 보강, #29는 항목에서 뺌).
- 남은 `[확인 필요]`: S 본문 18곳(확인 대상 17가지), R 20곳, P 1곳.
- 분량: 반영으로 늘어난 멘트(#7·#11·#12·#28·#34, 약 +215자)만큼 겹치는 말을 자막으로 돌려(실습 ①②③④·막히는 곳 1~3, 약 −175자, 줄인 문장 목록은 S "예상 분량") 대본 예상 길이 **약 9분 53초**(낭독 약 2,809자 = 8분 55초 + 무음 화면 약 58초). 실습이 약 27초 길어져 편집본의 막히는 곳 챕터는 약 8:14에 온다. `packaging.md` 챕터는 편집 후 실제 타임코드로 맞춘다.
- 미반영: `plan.md`, `packaging.md`. 선택 제안 #16(`/undo` 손 수정 경고 한 줄), #45("같은 문단 안이라면")는 "수정 필요"가 아니라 이번 범위에서 뺐다.

---

## 재검수 기록 (2026-12-08, fact-checker — VS Code 항목)

`code.visualstudio.com` 접속이 열려 첫 검수 때 "확인 불가"였던 VS Code 항목을 공식 문서와 다시 대조했다. 대상은 다운로드 경로, 폴더 열기 메뉴, Workspace Trust 창, 내장 터미널 메뉴·단축키, 저장 단축키, 터미널 시작 폴더, 자동 저장. 문서 페이지는 2026-12-02 갱신본(VS Code 1.149, https://code.visualstudio.com/updates "Release date: December 2, 2026"). 문서에 없는 화면 문구는 공식 소스(`raw.githubusercontent.com/microsoft/vscode/1.149.0/…`)를 **참고로만** 적고 `[확인 필요]`를 남겼다.

**다시 판정한 항목: 6개**

| # | 첫 검수 | 재검수 | 핵심 근거 |
|---|---|---|---|
| 18 | 확인 불가 | **정확** | /download "Free", "Requires Windows 10 or 11, 64-bit", "macOS 12.0 or later" / FAQ "VS Code is free" |
| 21 | 확인 불가 | **정확** | docs/editing/workspaces/workspaces "File > Open Folder... menu" |
| 22 | 확인 불가 | **수정 필요 [반영됨]** | docs/editing/workspaces/workspace-trust: 새 폴더는 묻지 않고 제한 모드(배너)로 열림, **터미널을 열 때** 신뢰를 묻고 취소하면 터미널이 안 열림. 버튼 문구는 문서에 없음 |
| 25 | 확인 불가 | **정확** | docs/editing/codebasics "By default, VS Code requires an explicit action to save … ⌘S (Windows, Linux Ctrl+S)", 탭에 점 표시 = 자동 저장 기본 꺼짐 |
| 27 | 확인 불가 | **정확** | docs/terminal/basics `Terminal > New Terminal`, "⌃` (Windows, Linux Ctrl+`)", macOS 단축키표 "⌃` Show integrated terminal" |
| 28 | 확인 불가 | **정확** | docs/terminal/basics "starts at the root of your workspace", "the terminal will open at the folder that is opened in the Explorer" |

**Mac 터미널 단축키 결론: `` Ctrl + ` ``(⌃`).** VS Code 문서 세 곳(terminal/basics, terminal/getting-started, tips-and-tricks)과 공식 macOS 단축키표 PDF가 모두 `⌃`(Control)를 쓰고, 1.149.0 소스도 Mac 키를 `WinCtrl`(= Control)로 둔다. Claude Code 문서(https://code.claude.com/docs/ko/vs-code, /en/vs-code)의 "Mac에서는 `` Cmd+` ``"는 VS Code 문서와 다르다. 키 설정은 VS Code가 정하므로 VS Code 문서를 따랐다. 참고로 `` Ctrl + ` ``는 터미널 패널 열기/닫기이고, 메뉴 "New Terminal"과 같은 동작의 단축키는 `` Ctrl + Shift + ` ``(Mac ⌃⇧`)다.

**원본 파일에 바꾼 곳** (말하는 멘트는 한 줄 옮긴 것 말고 바꾸지 않았다 → 낭독 분량 그대로)

| 파일 | 바꾼 곳 | 내용 |
|---|---|---|
| S | 메모 2, 메모 4 | VS Code 재검수 사실 반영. 메모 4: VS Code 신뢰 창은 "터미널을 열 때", 멘트 삭제 기준도 실습 ④로 |
| S | 실습 ② [화면] | `[확인 필요: 다운로드 주소·무료·지원 OS]` → `https://code.visualstudio.com/download`(무료 · Windows 10·11 64비트 · macOS 12 이상) |
| S | 실습 ③ [화면]·멘트 | 메뉴 `[확인 필요]` 삭제. 신뢰 창 지시 → "제한 모드 안내 줄이 뜰 수 있다, 그대로 둔다". 멘트 "폴더를 믿냐고 묻는 창이 뜨면, 내 폴더니까 믿는 쪽을 골라요."를 **실습 ④로 옮김** |
| S | 실습 ③ 저장 [화면], 막히는 곳 2 [화면] | 저장 `[확인 필요]` 삭제, "탭 점 표시·자동 저장 기본 꺼짐" 근거 표시 |
| S | 실습 ④ [화면]·멘트 | 메뉴·단축키·시작 위치 `[확인 필요]` 2개 삭제(Mac도 Ctrl + 백틱 키). 신뢰 창 지시 추가 + 버튼 문구만 좁힌 `[확인 필요]` 1개. 멘트 "위쪽 메뉴 Terminal, New Terminal." 다음에 옮겨 온 한 줄 |
| S | 남은 확인 항목 표 | 4·8·11·13·14번 취소선, 9번을 "신뢰 창 문구·버튼 이름(실습 ④)"으로 좁힘, 개수 갱신 |
| R | 준비물 4번, 2단계 1번 | 다운로드 주소 `/download`와 무료·지원 OS, `[확인 필요]` 2개 삭제 |
| R | 4단계 1·3번 | 메뉴 `[확인 필요]` 삭제. 3번 신뢰 창 문장 → "제한 모드 안내 줄이 떠도 괜찮아요 … 6단계에서 터미널을 열 때 물어봐요" |
| R | 5단계 3번 | 저장 `[확인 필요]` 삭제, "VS Code는 기본으로 자동 저장을 안 해요." 추가 |
| R | 6단계 1·2번 | 단축키 "Windows·Mac 모두 Ctrl + `", 신뢰 창 안내 + "취소하면 터미널이 안 열려요"(버튼 문구만 `[확인 필요]`), 시작 위치 `[확인 필요]` 삭제 + "터미널은 열어 둔 폴더에서 시작해요" |
| R | 막히는 곳 2번 | "저장 안 됨 표시(동그란 점)", `[확인 필요]` 2개 삭제 |
| R | 리허설 #5, #6 | 확인된 부분 취소선, 남은 확인 대상(신뢰 창 문구·버튼, 파일만 열었을 때)만 남김 |
| P | — | 대상 `[확인 필요]` 없음. 바꾸지 않음 |

**분량:** 낭독 멘트는 실습 ③의 한 줄(공백 포함 35자)을 실습 ④로 옮겼을 뿐 더하거나 뺀 말이 없다. 실습 합계 약 1,490자, 전체 약 2,809자 그대로. 실습 ③이 약 6초 짧아지고 ④가 약 6초 길어지므로 6:40 챕터는 편집본에서 약 6초 앞당겨질 수 있다(편집 후 실제 타임코드로 맞춤).

**남은 `[확인 필요]` (본문 기준):** S 13곳(확인 대상 12가지), R 12곳, P 1곳 = **26곳**. (반영 직전: S 18, R 20, P 1 = 39곳)

**범위 밖이지만 재검수 중 본 것 (판정은 바꾸지 않음, 참고)**
- #19 설치 선택 화면: Mac은 `.dmg`를 열어 `Visual Studio Code.app`을 Applications 폴더로 끌어 넣는 방식이라 "다음" 버튼이 없다(https://code.visualstudio.com/docs/setup/mac). Windows User setup은 관리자 권한이 필요 없고, 설치 중 **GitHub Copilot CLI 페이지**(지금 설치 / 처음 실행할 때 설치 / 추가 안 함)가 나올 수 있다(https://code.visualstudio.com/docs/setup/windows). R 2단계 2번 "기본값 그대로 '다음'"은 리허설 #3에서 이 화면까지 보고 정할 것.
- #24 찾기는 VS Code 단축키표 PDF에 `⌘F Find` / `Ctrl+F Find`로 나온다. 이번 요청 범위 밖이라 판정과 `[확인 필요]`는 그대로 뒀다(다음 검수에서 반영 가능). #32 되돌리기는 단축키표에 없어 보지 못했다.
- #11 샌드박스의 `TERM_PROGRAM=vscode` 흉내는 VS Code 문서(docs/terminal/shell-integration)가 같은 값으로 통합 터미널을 가린다는 간접 근거가 생겼다. 화면 자체는 여전히 녹화 확인.
- Claude Code 확장 쪽 참고: VS Code 문서상 제한 모드에서는 AI 에이전트·확장이 꺼진다. 오늘 실습(확장 없이 터미널의 `claude`)에는 영향 없음. 신뢰는 터미널을 열 때 이미 하게 된다.
