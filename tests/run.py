"""Tiny pytest-compatible runner for environments without pytest: python -m tests.run"""
import importlib, inspect, sys, tempfile, time, traceback
from pathlib import Path


class _Skip(Exception):
    pass


class _MonkeyPatch:
    def __init__(self):
        self._undo = []

    def setitem(self, d, k, v):
        self._undo.append((d, k, d.get(k, KeyError)))
        d[k] = v

    def undo(self):
        for d, k, v in reversed(self._undo):
            d.pop(k, None) if v is KeyError else d.__setitem__(k, v)


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def main() -> int:
    Path("logs").mkdir(exist_ok=True)
    sys.stdout = _Tee(sys.__stdout__, open("logs/tests.log", "w", encoding="utf-8"))
    import types
    fake = types.ModuleType("pytest")
    fake.skip = lambda msg="": (_ for _ in ()).throw(_Skip(msg))
    fake.fixture = lambda *a, **k: (lambda f: f) if not a or not callable(a[0]) else a[0]
    def _importorskip(name):
        try:
            return importlib.import_module(name)
        except ImportError:
            raise _Skip(f"{name} not installed")
    fake.importorskip = _importorskip
    sys.modules.setdefault("pytest", fake)
    conf = importlib.import_module("tests.conftest")
    fixtures = {"d1_cases": conf.d1_cases}
    cache: dict = {}
    fails = 0
    t0 = time.time()
    for path in sorted(Path("tests").glob("test_*.py")):
        try:
            mod = importlib.import_module(f"tests.{path.stem}")
        except _Skip as e:
            print(f"SKIP {path.stem} ({e})")
            continue
        local = {n: f for n, f in vars(mod).items() if callable(f) and n in ("model",)}
        for name, fn in vars(mod).items():
            if not name.startswith("test_"):
                continue
            mp = _MonkeyPatch()
            try:
                kw = {}
                for a in inspect.signature(fn).parameters:
                    if a == "tmp_path":
                        kw[a] = Path(tempfile.mkdtemp())
                    elif a == "monkeypatch":
                        kw[a] = mp
                    else:
                        if a not in cache:
                            f = fixtures.get(a) or local[a]
                            deps = {d: cache.setdefault(d, fixtures[d]()) for d in inspect.signature(f).parameters}
                            cache[a] = f(**deps)
                        kw[a] = cache[a]
                fn(**kw)
                print(f"PASS {path.stem}::{name}")
            except _Skip as e:
                print(f"SKIP {path.stem}::{name} ({e})")
            except Exception:
                fails += 1
                print(f"FAIL {path.stem}::{name}\n{traceback.format_exc(limit=3)}")
            finally:
                mp.undo()
    print(f"{'FAILED' if fails else 'OK'}: {fails} failures in {time.time() - t0:.1f}s")
    return int(bool(fails))


if __name__ == "__main__":
    sys.exit(main())
