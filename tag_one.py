import os, json
from dotenv import load_dotenv
from google import genai
from google.genai import types
import pandas as pd

load_dotenv()
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

FEATURES = ["sound", "battery", "comfort", "app", "connectivity", "price", "build"]

def tag_review(text):
    prompt = f"""You are analysing a customer review for wireless earbuds.
Possible features: {", ".join(FEATURES)}.
For the review below:
- List ONLY the features actually mentioned, each with sentiment: positive, negative, or neutral.
- Do NOT invent features that are not mentioned.
- If the customer asks for a new feature or improvement, put it in "request"; otherwise use null.
Return ONLY valid JSON like:
{{"features": [{{"feature": "sound", "sentiment": "positive"}}], "request": null}}

Review:
{text}
"""
    resp = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    return json.loads(resp.text)

if __name__ == "__main__":
    # 1) fixed examples to sanity-check
    samples = [
        "Worth every rupee. Also the battery life is excellent. The sound quality is incredible.",
        "The app crashes constantly and the connection keeps dropping.",
        "Comfortable fit, but I wish it had a louder max volume.",
    ]
    for s in samples:
        print("\nREVIEW:", s)
        print("TAGS:", json.dumps(tag_review(s), ensure_ascii=False))

    # 2) a few REAL reviews from your dataset
    df = pd.read_csv("reviews.csv")
    print("\n--- Real reviews from your data ---")
    for text in df["review_text"].head(8):
        print("\nREVIEW:", text)
        print("TAGS:", json.dumps(tag_review(text), ensure_ascii=False))