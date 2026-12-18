# -*- coding: utf-8 -*-
"""
მარტივი AI ჩატბოტი ტერმინალისთვის.
არანაირი ბიბლიოთეკა არ სჭირდება - მხოლოდ Python 3.
მუშაობს TF-IDF + cosine similarity მეთოდით (სიმბოლოთა 3-გრამებზე,
რაც ქართულ ენაზეც კარგად მუშაობს) და ახალს სწავლობს შენგან.
"""
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

KB_FILE = Path(__file__).parent / "knowledge.json"
THRESHOLD = 0.4  # რაც დაბალია, მით "გაბედულად" პასუხობს


STOPWORDS = {"რა", "არის", "რით", "ვინ", "როგორ", "what", "is", "the", "a", "how", "who"}


def normalize(text: str) -> str:
    words = re.sub(r"[^\w\s]", " ", text.lower()).split()
    kept = [w for w in words if w not in STOPWORDS]
    return " ".join(kept or words)


def ngrams(text: str, n: int = 3):
    out = []
    for word in normalize(text).split():
        w = f" {word} "
        if len(w) <= n:
            out.append(w)
        else:
            out.extend(w[i:i + n] for i in range(len(w) - n + 1))
    return out


class Brain:
    def __init__(self, path: Path):
        self.path = path
        self.data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        self.build()

    def build(self):
        docs = [Counter(ngrams(item["q"])) for item in self.data]
        df = Counter()
        for d in docs:
            df.update(d.keys())
        n = max(len(docs), 1)
        self.idf = {t: math.log((n + 1) / (c + 1)) + 1 for t, c in df.items()}
        self.vecs = [self.vec(d) for d in docs]

    def vec(self, counts):
        v = {t: c * self.idf.get(t, 1.0) for t, c in counts.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}

    def answer(self, question: str):
        if not self.data:
            return None, 0.0
        q = self.vec(Counter(ngrams(question)))
        best, best_score = None, 0.0
        for item, v in zip(self.data, self.vecs):
            score = sum(w * v.get(t, 0.0) for t, w in q.items())
            if score > best_score:
                best, best_score = item, score
        if best_score < THRESHOLD:
            return None, best_score
        return best["a"], best_score

    def learn(self, q: str, a: str):
        self.data.append({"q": q, "a": a})
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
        self.build()


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stdin.reconfigure(encoding="utf-8")

    brain = Brain(KB_FILE)
    print("=" * 50)
    print(" 🤖 მარტივი AI ჩატბოტი")
    print(" დაწერე შეკითხვა. გასასვლელად: exit")
    print("=" * 50)

    while True:
        try:
            q = input("\nშენ: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nნახვამდის!")
            break
        if not q:
            continue
        if q.lower() in {"exit", "quit", "გასვლა", "გამოსვლა"}:
            print("ნახვამდის!")
            break

        ans, score = brain.answer(q)
        if ans:
            print(f"AI: {ans}")
        else:
            print("AI: ამაზე პასუხი არ ვიცი 🤔 შეგიძლია მასწავლო.")
            new = input("    სწორი პასუხი (ან Enter გამოსატოვებლად): ").strip()
            if new:
                brain.learn(q, new)
                print("AI: გავიგე, დავიმახსოვრე! ✅")


if __name__ == "__main__":
    main()
