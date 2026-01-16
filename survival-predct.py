import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder

# 1. Load the dataset
# Replace 'titanic_data.csv' with your actual dataset file
df = pd.read_csv('survival-prediction.csv')

# 2. Data Preprocessing
# Handle missing values (e.g., fill with median/mean or drop rows/columns)
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
df.drop('Ticket', axis=1, inplace=True) # Example: dropping a column with many missing values

# Encode categorical features
le = LabelEncoder()
df['Sex'] = le.fit_transform(df['Sex'])
df['Embarked'] = le.fit_transform(df['Embarked'])

# Select features and target variable
features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked', 'Survival']
X = df[features]
y = df['Survival']

# 3. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Model Training
# Choose a suitable model (e.g., RandomForestClassifier, LogisticRegression, XGBoost)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 5. Model Evaluation
y_pred = model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 6. Make predictions on new data (example)
new_passenger = pd.DataFrame([[3, 1, 22, 1, 0, 7.25, 2, 4]], columns=features)
prediction = model.predict(new_passenger)
if prediction[0] == 1:
    print("Predicted: Survived")
else:
    print("Predicted: Not Survived")