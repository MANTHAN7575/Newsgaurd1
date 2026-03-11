import pandas as pd

# Load original Kaggle files
fake = pd.read_csv("data/Fake.csv")
real = pd.read_csv("data/True.csv")

# Keep ONLY the article body text
fake_clean = fake[["text"]].copy()
real_clean = real[["text"]].copy()

# Add labels
fake_clean["label"] = "FAKE"
real_clean["label"] = "REAL"

# Remove empty rows
fake_clean.dropna(inplace=True)
real_clean.dropna(inplace=True)

# Remove very short articles (<25 words)
fake_clean = fake_clean[fake_clean["text"].str.split().str.len() >= 25]
real_clean = real_clean[real_clean["text"].str.split().str.len() >= 25]
# -----------------------------
# ADD COVID FAKE NEWS DATA
# -----------------------------
covid_fake = pd.read_csv("new_raw_datasets/data.csv")

# Use headlines as text
covid_fake = covid_fake[["headlines"]].dropna()
covid_fake.rename(columns={"headlines": "text"}, inplace=True)

# Label as FAKE
covid_fake["label"] = "FAKE"

# Headlines are short → allow shorter length
covid_fake = covid_fake[covid_fake["text"].str.split().str.len() >= 5]

# Merge into fake data
fake_clean = pd.concat([fake_clean, covid_fake], ignore_index=True)

# -----------------------------
# ADD FakeNewsNet
# -----------------------------
fnn = pd.read_csv("new_raw_datasets/FakeNewsNet.csv")

fnn = fnn[["title", "real"]].dropna()
fnn.rename(columns={"title": "text"}, inplace=True)

fnn["label"] = fnn["real"].apply(lambda x: "REAL" if x == 1 else "FAKE")
fnn = fnn[fnn["text"].str.split().str.len() >= 5]

fake_clean = pd.concat([fake_clean, fnn[fnn["label"] == "FAKE"]], ignore_index=True)
real_clean = pd.concat([real_clean, fnn[fnn["label"] == "REAL"]], ignore_index=True)

# -----------------------------
# ADD BBC REAL NEWS
# -----------------------------
bbc = pd.read_csv("new_raw_datasets/BBC news dataset.csv")

bbc = bbc[["description"]].dropna()
bbc.rename(columns={"description": "text"}, inplace=True)

bbc["label"] = "REAL"
bbc = bbc[bbc["text"].str.split().str.len() >= 25]

real_clean = pd.concat([real_clean, bbc], ignore_index=True)

# -----------------------------
# ADD NEWS CATEGORY REAL NEWS
# -----------------------------
news_cat = pd.read_csv("new_raw_datasets/NewsCategorizer.csv")

news_cat = news_cat[["short_description"]].dropna()
news_cat.rename(columns={"short_description": "text"}, inplace=True)

news_cat["label"] = "REAL"
news_cat = news_cat[news_cat["text"].str.split().str.len() >= 25]

real_clean = pd.concat([real_clean, news_cat], ignore_index=True)


# Save FINAL datasets
fake_clean.to_csv("data/fake.csv", index=False)
real_clean.to_csv("data/real.csv", index=False)

print("✅ Final datasets created successfully")
print("Fake samples:", len(fake_clean))
print("Real samples:", len(real_clean))
