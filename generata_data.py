import pandas as pd
import random

positive = [
    "i love this", "this is amazing", "very good", "excellent",
    "superb", "fantastic", "great product", "nice", "beautiful"
]

negative = [
    "i hate this", "very bad", "worst ever", "terrible",
    "awful", "not good", "bad experience"
]

neutral = [
    "it is ok", "its ok", "okay", "average",
    "nothing special", "fine", "normal product",
    "not bad not good"
]

data = []

for _ in range(6000):
    sentiment = random.choice(["positive","negative","neutral"])

    if sentiment == "positive":
        text = random.choice(positive)
    elif sentiment == "negative":
        text = random.choice(negative)
    else:
        text = random.choice(neutral)

    data.append([text, sentiment])

df = pd.DataFrame(data, columns=["text","sentiment"])
df.to_csv("data.csv", index=False)

print("Dataset ready")