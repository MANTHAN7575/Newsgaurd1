import pandas as pd

# Load datasets
real = pd.read_csv("data/real.csv")
fake = pd.read_csv("data/fake.csv")

# Combine
df = pd.concat([real, fake], ignore_index=True)

# Save final dataset
df.to_csv("data/final_dataset.csv", index=False)

print("✅ Final dataset created successfully")
print("Shape:", df.shape)
print(df.head())
