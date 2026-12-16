import pathlib, re
src = pathlib.Path(r"D:\ml-work\sbsim\kaggle_eval\ctrly\sb-eval-ctrly.py").read_text(encoding="utf-8")
work = pathlib.Path(r"D:\ml-work\sbsim\kaggle_eval\_dry"); work.mkdir(exist_ok=True)
src = re.sub(r"DATA = next\(.*?\n.*?\n", 'DATA = pathlib.Path(r"D:/ml-work/sbsim/data")\n', src, flags=re.S)
src = src.replace('WORK = pathlib.Path("/kaggle/working")', f'WORK = pathlib.Path(r"{work}")')
src = re.sub(r'"--scenarios", \*\[.*?\]\]', '"--steps", "50", "--scenarios", "building_train_2/singapore_1"]', src, flags=re.S)
exec(compile(src, "dry", "exec"))
