# 가상 터미널(ConPTY)에서 프로그램을 돌리며 출력을 시간과 함께 기록하는 도구
import os, time, json, threading
import pyte
from winpty import PtyProcess


class Session:
    def __init__(self, argv, cwd, cols, rows, cast_path, env_extra=None):
        env = {k: v for k, v in os.environ.items() if not k.startswith(('CLAUDECODE', 'CLAUDE_CODE_', 'CLAUDE_AGENT'))}
        env.update(env_extra or {})
        env['COLORTERM'] = 'truecolor'
        self.cols, self.rows = cols, rows
        self.p = PtyProcess.spawn(argv, cwd=cwd, dimensions=(rows, cols), env=env)
        self.t0 = time.time()
        self.screen = pyte.Screen(cols, rows)
        self.stream = pyte.Stream(self.screen)
        self.lock = threading.Lock()
        self.last_out = time.time()
        self.cast = open(cast_path, 'w', encoding='utf-8')
        self.cast.write(json.dumps({'version': 2, 'width': cols, 'height': rows, 'timestamp': int(self.t0)}) + '\n')
        self.events = []
        self.alive = True
        threading.Thread(target=self._reader, daemon=True).start()

    def now(self):
        return time.time() - self.t0

    def _reader(self):
        while self.alive:
            try:
                data = self.p.read(65536)
            except EOFError:
                self.alive = False
                break
            except Exception:
                time.sleep(0.02)
                continue
            if not data:
                time.sleep(0.01)
                continue
            with self.lock:
                self.cast.write(json.dumps([round(self.now(), 4), 'o', data], ensure_ascii=False) + '\n')
                self.cast.flush()
                try:
                    self.stream.feed(data)
                except Exception:
                    pass
                self.last_out = time.time()

    def text(self):
        with self.lock:
            return '\n'.join(self.screen.display)

    def mark(self, name):
        self.events.append((round(self.now(), 3), name))
        print(f'[{self.now():7.2f}] {name}', flush=True)

    def send(self, s):
        self.p.write(s)

    def type(self, s, cps=11.0):
        for ch in s:
            self.p.write(ch)
            time.sleep(1.0 / cps)

    def paste(self, s):
        self.p.write('\x1b[200~' + s + '\x1b[201~')

    def quiet_for(self):
        return time.time() - self.last_out

    def wait_for(self, pred, timeout=60, poll=0.2):
        end = time.time() + timeout
        while time.time() < end:
            t = self.text()
            if pred(t):
                return t
            time.sleep(poll)
        return None

    def wait_quiet(self, sec, timeout=60):
        end = time.time() + timeout
        while time.time() < end:
            if self.quiet_for() >= sec:
                return True
            time.sleep(0.1)
        return False

    def close(self):
        try:
            self.p.terminate(force=True)
        except Exception:
            pass
        self.alive = False
        time.sleep(0.3)
        self.cast.close()
