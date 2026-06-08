import os, json, time, csv
from dotenv import load_dotenv
from google import genai
from google.genai import types
import pandas as pd

load_dotenv()
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

FEATURES = ["sound", "battery", "comfort", "app", "connectivity", "price", "build"]
SAMPLE = 200    # total reviews to tag
BATCH = 40      # reviews per call (bigger = far fewer calls)

def tag_batch(reviews):
    numbered = "\n".join(f"{i+1}. {t}" for i, t in enumerate(reviews))
    prompt = f"""You are analysing customer reviews for wireless earbuds.
Possible features: {", ".join(FEATURES)}.
For EACH numbered review: list ONLY features actually mentioned (sentiment: positive, negative, neutral),
do NOT invent features, capture any feature request (else null).
Return ONLY a JSON array, one object per review, in order:
[{{"index":1,"features":[{{"feature":"sound","sentiment":"positive"}}],"request":null}}]

Reviews:
{numbered}
"""
    for _ in range(3):
        try:
            resp = client.models.generate_content(
                model="gemini-2.5-flash-lite", contents=prompt,
                config=types.GenerateContentConfig(response_mime_type="application/json"))
            return json.loads(resp.text)
        except Exception as e:
            if "RESOURCE_EXHAUSTED" in str(e) or "429" in str(e):
                print("  per-minute limit, waiting 60s..."); time.sleep(60)
            else:
                raise
    raise RuntimeError("DAILY_LIMIT")   # signal to stop and resume later

def load_done():
    if os.path.exists("done_ids.txt"):
        return set(int(x) for x in open("done_ids.txt").read().split())
    return set()

def append_csv(path, rows, fields):
    if not rows: return
    exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if not exists: w.writeheader()
        w.writerows(rows)

if __name__ == "__main__":
    df = pd.read_csv("reviews.csv")
    step = max(1, len(df) // SAMPLE)
    df = df.iloc[::step].head(SAMPLE).reset_index(drop=True)

    done = load_done()
    df = df[~df["review_id"].isin(done)].reset_index(drop=True)
    print(f"{len(done)} already tagged. {len(df)} left.")

    try:
        for start in range(0, len(df), BATCH):
            chunk = df.iloc[start:start + BATCH]
            print(f"Tagging {len(chunk)} reviews...")
            tags = tag_batch(list(chunk["review_text"]))
            frows, rrows = [], []
            for obj, (_, row) in zip(tags, chunk.iterrows()):
                for fr in obj.get("features", []):
                    frows.append({"review_id": row["review_id"], "date": row["date"],
                        "rating": row["rating"], "feature": fr.get("feature"), "sentiment": fr.get("sentiment")})
                if obj.get("request"):
                    rrows.append({"review_id": row["review_id"], "date": row["date"], "request": obj["request"]})
            append_csv("feature_sentiment.csv", frows, ["review_id","date","rating","feature","sentiment"])
            append_csv("requests.csv", rrows, ["review_id","date","request"])
            with open("done_ids.txt", "a") as f:
                for rid in chunk["review_id"]:
                    f.write(f"{rid}\n")
            print(f"  saved batch. progress: {start + len(chunk)}/{len(df)}")
            time.sleep(2)
        print("\nAll done! Files: feature_sentiment.csv, requests.csv")
    except RuntimeError:
        print("\nHit today's free limit. Progress is saved - just rerun this tomorrow to continue.")