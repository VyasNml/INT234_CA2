import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import r2_score, mean_absolute_error, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.tree import DecisionTreeClassifier, plot_tree

def load_datasets():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data = {"raw": {}, "processed": {}}

    try:
        data["raw"]["dropout_2021"] = pd.read_csv(os.path.join(base_dir, "Datasets", "D0_UDISE_2021_22_Table_6_13.csv"))
        data["raw"]["dropout_2022"] = pd.read_csv(os.path.join(base_dir, "Datasets", "D1_UDISE_2022_23_Table_6_13.csv"))
        data["raw"]["dropout_2023"] = pd.read_csv(os.path.join(base_dir, "Datasets", "D2_UDISE_2023_24_Table_6_13.csv"))
        data["raw"]["funding"] = {}
        data["raw"]["funding"]["dataset_2_1"] = pd.read_csv(os.path.join(base_dir, "Datasets", "2_1_dataset.csv"))
        data["raw"]["funding"]["dataset_2_2"] = pd.read_csv(os.path.join(base_dir, "Datasets", "2_2_dataset.csv"))
        data["raw"]["funding"]["dataset_2_3"] = pd.read_csv(os.path.join(base_dir, "Datasets", "2_3_dataset.csv"))
        
        print("Files loaded successfully!")
    except FileNotFoundError as e:
        print(f"Error: {e}")

    return data

def data_preprocessing(data):
    """Preprocesses all raw data for the project."""
    # Dropout data preprocessing
    processed_data = []
    for year, key in zip(["2021-22", "2022-23", "2023-24"], ["dropout_2021", "dropout_2022", "dropout_2023"]):
        df = data["raw"][key].copy()

        if "Sl. No." in df.columns:
            df = df.drop(columns=["Sl. No."])

        df.rename(columns={col: "State" for col in df.columns if "State" in col}, inplace=True)
        df["Year"] = year
        
        id_vars = ["State", "Year"]
        value_vars = [col for col in df.columns if col not in id_vars]
        
        df_long = pd.melt(df, id_vars=id_vars, value_vars=value_vars, var_name="Level_Gender", value_name="DropoutRate")
        
        extracted_data = df_long['Level_Gender'].str.extract(r'Dropout Rate - (.*) - (.*)')
        df_long['Level'] = extracted_data[0].str.strip()
        df_long['Gender'] = extracted_data[1].str.strip()

        df_long['Level'] = df_long['Level'].str.replace(r'\s*\(\d+\s*to\s*\d+\)\s*|\s*\(\d+-\d+\)\s*', '', regex=True).str.title()
        df_long.drop(columns=['Level_Gender'], inplace=True)
        
        processed_data.append(df_long)

    dropout_long = pd.concat(processed_data, ignore_index=True)
    dropout_long['DropoutRate'] = pd.to_numeric(dropout_long['DropoutRate'], errors='coerce')
    dropout_long = dropout_long[dropout_long['State'] != 'India']
    data["processed"]["dropout_long"] = dropout_long

    # Funding and merged data preprocessing
    df_funding = data["raw"]["funding"]["dataset_2_1"].copy()
    df_funding.rename(columns={col: "State" for col in df_funding.columns if "State" in col}, inplace=True)
    
    if "Sl. No." in df_funding.columns:
        df_funding = df_funding.drop(columns=["Sl. No."])

    funding_cols_2023_24 = ['Funds Approved in 2023-24', 'Central Share 2023-24', 'Funds Released in 2023-24']
    df_funding.dropna(subset=funding_cols_2023_24, inplace=True)

    cols_to_drop_2024_25 = [col for col in df_funding.columns if '2024-25' in col]
    df_funding = df_funding.drop(columns=cols_to_drop_2024_25)

    df_dropout_2023_24 = data["processed"]["dropout_long"][data["processed"]["dropout_long"]['Year'] == '2023-24'].copy()
    df_dropout_total = df_dropout_2023_24[df_dropout_2023_24['Gender'] == 'Total'].copy()
    df_dropout_total_agg = df_dropout_total.groupby(['State', 'Level'])['DropoutRate'].mean().reset_index()
    df_dropout_state_avg = df_dropout_total_agg.groupby('State')['DropoutRate'].mean().reset_index()
    df_dropout_state_avg.rename(columns={'DropoutRate': 'AverageTotalDropoutRate_2023-24'}, inplace=True)

    df_funding['State'] = df_funding['State'].str.strip()
    df_dropout_state_avg['State'] = df_dropout_state_avg['State'].str.strip()

    funding_dropout_merged = pd.merge(df_funding, df_dropout_state_avg, on='State', how='inner')
    data["processed"]["funding_dropout_merged"] = funding_dropout_merged

def objective_1_trend_analysis(data):
    """Analyzes and visualizes trends in student dropout rates."""
    df = data["processed"]["dropout_long"]

    # State-wise total dropout rate heatmap
    heatmap_data = df.groupby(['State', 'Year'])['DropoutRate'].mean().unstack()
    heatmap_data = heatmap_data.dropna(how='all')
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(heatmap_data, cmap='viridis', annot=False)
    plt.title('State-wise Average Dropout Rate Across Years')
    plt.xlabel('Year')
    plt.ylabel('State')
    plt.tight_layout()
    plt.show()

    # Top 5 States with highest dropout rate in the latest year
    latest_year = df['Year'].max()
    latest_year_data = df[df['Year'] == latest_year]
    
    state_dropout = latest_year_data.groupby('State')['DropoutRate'].mean().nlargest(5)
    
    plt.figure(figsize=(10, 6))
    state_dropout.plot(kind='bar')
    plt.title(f'Top 5 States with Highest Average Dropout Rate in {latest_year}')
    plt.xlabel('State')
    plt.ylabel('Average Dropout Rate (%)')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

def objective_2_funding_vs_dropout(data):
    """Analyzes the relationship between government funding and student dropout rates."""
    df = data["processed"]["funding_dropout_merged"]

    # Define features and target
    features = ['Funds Approved in 2023-24', 'Central Share 2023-24', 'Funds Released in 2023-24']
    target = 'AverageTotalDropoutRate_2023-24'

    # Defensive check for columns
    for col in features + [target]:
        if col not in df.columns:
            print(f"Error: Column '{col}' not found in the dataframe.")
            return

    X = df[features]
    y = df[target]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train model and predict
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Evaluation
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    print("\n\n--- Objective 2: Funding vs Dropout Analysis ---")
    print(f"R² Score: {r2}")
    print(f"Mean Absolute Error: {mae}")

    # Regression coefficients
    coefficients = pd.DataFrame(model.coef_, X.columns, columns=['Coefficient'])
    print("\nRegression Coefficients:")
    print(coefficients)

    # Scatter plot: Actual vs Predicted
    plt.figure(figsize=(10, 6))
    plt.scatter(y_test, y_pred)
    plt.xlabel("Actual Dropout Rate")
    plt.ylabel("Predicted Dropout Rate")
    plt.title("Actual vs. Predicted Dropout Rate")
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
    plt.show()

    # Bar chart: Regression coefficients
    plt.figure(figsize=(10, 6))
    coefficients.plot(kind='bar', legend=None)
    plt.title('Regression Coefficients (Feature Importance)')
    plt.ylabel('Coefficient Value')
    plt.xticks(rotation=45)
    plt.show()

def objective_3_dropout_prediction(data):
    """Builds a prediction-focused model to estimate student dropout rates."""
    print("\n\n--- Objective 3: Dropout Rate Prediction Model ---")

    df = data["processed"]["funding_dropout_merged"]

    # Define features and target
    features = ['Funds Approved in 2023-24', 'Central Share 2023-24', 'Funds Released in 2023-24']
    target = 'AverageTotalDropoutRate_2023-24'

    X = df[features]
    y = df[target]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train model and predict
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Evaluation
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    print(f"R² Score: {r2}")
    print(f"Mean Absolute Error: {mae}")

    # Scatter plot: Actual vs Predicted
    plt.figure(figsize=(10, 6))
    plt.scatter(y_test, y_pred)
    plt.xlabel("Actual Dropout Rate")
    plt.ylabel("Predicted Dropout Rate")
    plt.title("Actual vs. Predicted Dropout Rate (Test Set)")
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
    plt.show()

def objective_4_dropout_risk_classification(data):
    """Classifies states into High-Risk and Low-Risk dropout categories."""
    print("\n\n--- Objective 4: Dropout Risk Classification ---")

    df = data["processed"]["funding_dropout_merged"].copy()

    # Create binary target "DropoutRisk"
    median_dropout_rate = df['AverageTotalDropoutRate_2023-24'].median()
    df['DropoutRisk'] = (df['AverageTotalDropoutRate_2023-24'] > median_dropout_rate).astype(int)

    # Define features and target
    features = ['Funds Approved in 2023-24', 'Central Share 2023-24', 'Funds Released in 2023-24']
    target = 'DropoutRisk'

    X = df[features]
    y = df[target]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train model and predict
    model = LogisticRegression(random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Evaluation
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print(f"Accuracy: {accuracy}")
    print(f"Precision: {precision}")
    print(f"Recall: {recall}")
    print(f"F1-score: {f1}")

    # Confusion matrix
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set_xlabel('Predicted labels')
    ax.set_ylabel('True labels')
    ax.set_title('Confusion Matrix')
    ax.xaxis.set_ticklabels(['Low Risk', 'High Risk'])
    ax.yaxis.set_ticklabels(['Low Risk', 'High Risk'])
    plt.show()

def objective_5_decision_tree_explainability(data):
    """Explains student dropout risk using an interpretable Decision Tree model."""
    print("\n\n--- Objective 5: Decision Tree Explainability ---")

    df = data["processed"]["funding_dropout_merged"].copy()

    # Create binary target "DropoutRisk"
    if 'DropoutRisk' not in df.columns:
        median_dropout_rate = df['AverageTotalDropoutRate_2023-24'].median()
        df['DropoutRisk'] = (df['AverageTotalDropoutRate_2023-24'] > median_dropout_rate).astype(int)

    # Define features and target
    features = ['Funds Approved in 2023-24', 'Central Share 2023-24', 'Funds Released in 2023-24']
    target = 'DropoutRisk'

    X = df[features]
    y = df[target]

    # Train model
    model = DecisionTreeClassifier(max_depth=3, random_state=42)
    model.fit(X, y)

    # Plot the Decision Tree structure
    plt.figure(figsize=(20, 10))
    plot_tree(model, feature_names=features, class_names=['Low Risk', 'High Risk'], filled=True, rounded=True)
    plt.title("Decision Tree for Dropout Risk")
    plt.show()

    # Feature importance
    importances = pd.DataFrame({'feature': X.columns, 'importance': model.feature_importances_})
    importances = importances.sort_values('importance', ascending=False)

    plt.figure(figsize=(10, 6))
    sns.barplot(x='importance', y='feature', data=importances)
    plt.title('Feature Importance')
    plt.show()

    print("\nFeature Importances:")
    print(importances)

if __name__ == "__main__":
    data = load_datasets()
    data_preprocessing(data)
    objective_1_trend_analysis(data)
    objective_2_funding_vs_dropout(data)
    objective_3_dropout_prediction(data)
    objective_4_dropout_risk_classification(data)
    objective_5_decision_tree_explainability(data)
