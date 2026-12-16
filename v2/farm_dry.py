# local dry run of a generated farm kernel: same script, Kaggle paths swapped for local ones
#   python farm_dry.py MODULE.py   (jobs from farm_dry_jobs.json, workers=1)
import pathlib, re, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import farm
# build the kernel files but do not push
farm.subprocess = type("S", (), {"run": staticmethod(lambda *a, **k: type("R", (), {"stdout": "", "stderr": ""})())})
farm.push("dry", sys.argv[1], "farm_dry_jobs.json", workers=1)
import subprocess  # the real one, for the generated script
src = (farm.HERE / "farm" / "dry" / "sb-farm-dry.py").read_text(encoding="utf-8")
work = farm.HERE / "farm" / "dry" / "work"
work.mkdir(exist_ok=True)
src, n = re.subn(r"MOUNT = next\(.*?\n.*?\n", 'MOUNT = pathlib.Path(r"D:/ml-work/sbsim/data")\n', src, count=1, flags=re.S)
assert n == 1, "MOUNT line not found"
src = src.replace('pathlib.Path("/kaggle/working")', f'pathlib.Path(r"{work}")').replace("/kaggle/working", work.as_posix())
exec(compile(src, "dry", "exec"))
