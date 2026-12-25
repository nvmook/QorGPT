"""Запуск сгенерированного кода для HumanEval/MBPP. Без torch.

Отдельный процесс, чистое окружение, лимиты времени/памяти. Это НЕ полноценная песочница:
запускать только на одноразовой машине без секретов (Kaggle-kernel, CI-раннер).
"""
import os, re, secrets, signal, subprocess, sys, tempfile
from pathlib import Path

STOPS = ("\nclass ", "\ndef ", "\nif ", "\nprint(", "\n# ", "\n@", "\nassert ")


def truncate_completion(text):
    """Обрезает продолжение там, где модель начала следующий блок."""
    cuts = [i for i in (text.find(s) for s in STOPS) if i >= 0]
    return text[:min(cuts)] if cuts else text


def extract_code(answer):
    m = re.search(r"```(?:[Pp]ython)?[ \t]*\n(.*?)(?:```|\Z)", answer, re.S)
    return m.group(1) if m else answer


def _limits(timeout):
    def apply():
        import resource
        for what, value in ((resource.RLIMIT_CPU, int(timeout) + 1), (resource.RLIMIT_AS, 2 * 1024**3),
                            (resource.RLIMIT_FSIZE, 1024**2)):
            resource.setrlimit(what, (value, value))
    return apply


def run_program(code, timeout=5.0):
    """True, только если программа дошла до конца без ошибок."""
    marker = secrets.token_hex(16)
    with tempfile.TemporaryDirectory() as d:
        main, out = Path(d) / "main.py", Path(d) / "out.txt"
        main.write_text(f"{code}\nimport os as _o\n_o.write(1, b'\\n{marker}')\n", encoding="utf-8")
        with open(out, "wb") as f:
            p = subprocess.Popen([sys.executable, "-I", str(main)], cwd=d, stdin=subprocess.DEVNULL,
                                 stdout=f, stderr=subprocess.DEVNULL, env={"PATH": "/usr/bin:/bin"},
                                 start_new_session=True, preexec_fn=_limits(timeout))
            try:
                p.wait(timeout)
            except subprocess.TimeoutExpired:
                return False
            finally:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                p.wait()
        return p.returncode == 0 and marker.encode() in out.read_bytes()
