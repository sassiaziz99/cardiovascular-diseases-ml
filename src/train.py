import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import joblib

from preprocessing import clean_data

# 1. Load raw data
df = pd.read_csv("../data/cardio_train.csv", sep=";")
# (your code here)

# 2. Clean it
df = clean_data(df)
# (your code here)

# 3. Split into X and y
x = df.drop('cardio',axis=1)
y = df['cardio']
# (your code here)

# 4. Train/test split
x_train, x_test, y_train, y_test = train_test_split (x, y, test_size=0.2, random_state=42, stratify=y)
# (your code here)

# 5. Train Gradient Boosting with tuned hyperparameters

final_model = GradientBoostingClassifier(
    n_estimators=300,
    learning_rate=0.1,
    max_depth=3,
    random_state=42
)
final_model.fit(x_train, y_train)

# (your code here — use n_estimators=300, learning_rate=0.1, max_depth=3, random_state=42)

# 6. Evaluate
y_pred_final = final_model.predict(x_test)

acc_final = accuracy_score(y_test, y_pred_final)
prec_final = precision_score(y_test, y_pred_final)
rec_final = recall_score(y_test, y_pred_final)
f1_final = f1_score(y_test, y_pred_final)

print(f'final accuracy: {acc_final:.4f}')
print(f'final precision: {prec_final:.4f}')
print(f'final recall: {rec_final:.4f}')
print(f'final f1 score: {f1_final:.4f}')

print(confusion_matrix(y_test, y_pred_final))
# (your code here — print accuracy, precision, recall, f1)

# 7. Save the model
import joblib
joblib.dump(final_model, '../models/gradient_boosting_final.pkl')
import numpy as np

loaded_model = joblib.load('../models/gradient_boosting_final.pkl')

test_pred_original = final_model.predict(x_test)
test_pred_loaded = loaded_model.predict(x_test)

print('prediction match: ', np.array_equal(test_pred_original, test_pred_loaded))   
# (your code here)

if __name__ == "__main__":
    pass