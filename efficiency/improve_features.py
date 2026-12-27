from prepare import prepare

prepare(globals())
exec(Path("efficiency/train_features.py").read_text())
