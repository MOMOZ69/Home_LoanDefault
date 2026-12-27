from prepare import prepare

prepare(globals())
exec(Path("efficiency/experiments.py").read_text())
