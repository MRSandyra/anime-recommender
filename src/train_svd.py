import pandas as pd
import pickle
from surprise import SVD, Dataset, Reader

ratings = pd.read_csv("data/rating.csv")
db = pd.read_csv("data/anime_db.csv")

# Hanya rating untuk anime yang ada di DB kita
valid_ids = db["anime_id"].unique()
ratings = ratings[ratings["anime_id"].isin(valid_ids)]

# Filter user yang cukup rating
user_counts = ratings["user_id"].value_counts()
users_ok = user_counts[user_counts >= 50].index
ratings = ratings[ratings["user_id"].isin(users_ok)]

reader = Reader(rating_scale=(1, 10))
data = Dataset.load_from_df(ratings[["user_id", "anime_id", "rating"]], reader)
trainset = data.build_full_trainset()

model = SVD(n_factors=50, n_epochs=10, lr_all=0.005, reg_all=0.02)
model.fit(trainset)

with open("models/svd_model.pkl", "wb") as f:
    pickle.dump(model, f)
print("SVD model trained on seed ratings.")