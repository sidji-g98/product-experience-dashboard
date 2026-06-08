import pandas as pd

df = pd.read_csv("requests.csv")
print("Before:", len(df), "rows")

# a request is junk if it contains JSON characters or JSON key words
junk = df["request"].astype(str).str.contains(
    r'[\[\]{}":]|feature|sentiment|attribute|request_t',
    case=False, regex=True, na=True)
clean = df[~junk].copy()

# tidy so identical requests group together
clean["request"] = clean["request"].str.strip().str.lower()

clean.to_csv("requests_clean.csv", index=False)
print("After:", len(clean), "clean requests")
print("\nTop requests:")
print(clean["request"].value_counts().head(15))