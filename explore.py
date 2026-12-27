import pandas as pd, glob

for f in glob.glob("data/raw/*.csv"):
    df = pd.read_csv(f)
    print(f, df.shape)
    print(df.head(), "\n")