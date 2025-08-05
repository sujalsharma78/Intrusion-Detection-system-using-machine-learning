# --- Step 0: Import Necessary Libraries ---
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
import time
import joblib # Library for saving and loading models
import os

# --- Feature Selection and Label Encoding Function ---
def select_features(df):
    """
    Selects a predefined list of important features from the dataframe
    and encodes the labels.
    """
    # This list contains features known to be effective for this dataset
    important_features = [
        'Bwd Packet Length Max', 'Bwd Packet Length Mean', 'Bwd Packet Length Std',
        'Flow Bytes/s', 'Flow IAT Max', 'Flow IAT Mean', 'Flow Packets/s',
        'Fwd IAT Total', 'Fwd Packet Length Max', 'Fwd Packet Length Mean',
        'Fwd Packet Length Std', 'Init_Win_bytes_backward', 'Init_Win_bytes_forward',
        'min_seg_size_forward', 'Packet Length Mean', 'Packet Length Std',
        'Packet Length Variance', 'Subflow Fwd Bytes', 'Total Length of Fwd Packets',
        'Avg Fwd Segment Size'
    ]
    
    # Check if all required features are present in the dataframe
    missing_features = [f for f in important_features if f not in df.columns]
    if missing_features:
        print("CRITICAL ERROR: The following required features are missing from your dataset:")
        for feature in missing_features:
            print(f"  - '{feature}'")
        return None, None, None

    print(f"\nAll {len(important_features)} important features were found. Proceeding...")
    X = df[important_features]
    y = df['Label']

    # Convert text labels to numbers
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    return X, y_encoded, le

# --- Main Execution Block ---
if __name__ == '__main__':
    # === Step 1: Define Save Path for Local Machine ===
    # This script will now save model files to a local folder.
    save_path = 'IDS_Project_Models/'
    # Create the directory if it doesn't exist
    os.makedirs(save_path, exist_ok=True)
    print(f"Model files will be saved to: {save_path}")


    # === Step 2: Start with your combined DataFrame ===
    # This script assumes you have already loaded your data into a
    # pandas DataFrame called 'combined_df'.
    try:
        _ = combined_df.shape
        print("\nUsing pre-loaded 'combined_df'.")
    except NameError:
        print("\nInfo: 'combined_df' not found. This script is intended to be run in an environment where 'combined_df' is already loaded.")
        # Exit if the dataframe is not loaded
        exit()

    # --- Step 3: Clean the DataFrame ---
    print("\nCleaning the DataFrame...")
    combined_df.columns = combined_df.columns.str.strip()
    print("DataFrame cleaned successfully.")
    
    # --- Step 4: Feature Selection & Label Encoding ---
    X, y_encoded, label_encoder = select_features(combined_df)

    if X is not None:
        # --- Step 5: Split Data into Training and Testing Sets ---
        print("\nSplitting data into training and testing sets (80/20)...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
        )

        # --- Step 6: Undersampling the Majority Class ---
        print("\nReducing 'BENIGN' samples to make balancing more efficient...")
        rus = RandomUnderSampler(sampling_strategy='auto', random_state=42)
        X_train_under, y_train_under = rus.fit_resample(X_train, y_train)

        # --- Step 7: Impute Missing Values ---
        print("\nImputing missing values using the mean strategy...")
        imputer = SimpleImputer(strategy='mean')
        X_train_imputed = imputer.fit_transform(X_train_under)
        X_test_imputed = imputer.transform(X_test)
        print("Imputation complete.")

        # --- Step 8: Oversampling with SMOTE ---
        print("\nApplying SMOTE to balance the attack classes...")
        smote = SMOTE(random_state=42)
        X_train_resampled, y_train_resampled = smote.fit_resample(X_train_imputed, y_train_under)
        print("SMOTE applied successfully.")
        
        # --- Step 9: Train the XGBoost Model ---
        print("\nTraining the XGBoost classifier...")
        start_time = time.time()
        
        model = xgb.XGBClassifier(
            objective='multi:softmax', eval_metric='mlogloss', use_label_encoder=False,
            n_estimators=200, learning_rate=0.1, max_depth=8, random_state=42
        )
        model.fit(X_train_resampled, y_train_resampled)
        
        end_time = time.time()
        print(f"Model training completed in {end_time - start_time:.2f} seconds.")

        # --- Step 10: Evaluate the Model ---
        print("\nEvaluating the model on the imputed test set...")
        y_pred = model.predict(X_test_imputed)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

        print("\nClassification Report:")
        # Use the label_encoder to get the original text labels for the report
        target_names = label_encoder.classes_
        print(classification_report(y_test, y_pred, target_names=target_names))

        # --- Step 11: Save the Model and Preprocessing Objects Locally ---
        print("\nSaving the trained model and preprocessing objects...")
        joblib.dump(model, os.path.join(save_path, 'ids_model.joblib'))
        joblib.dump(imputer, os.path.join(save_path, 'imputer.joblib'))
        joblib.dump(label_encoder, os.path.join(save_path, 'label_encoder.joblib'))
        print("Model and objects saved successfully.")

        # --- Step 12: Visualize the Results ---
        print("Generating confusion matrix...")
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(14, 12))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=target_names, yticklabels=target_names)
        plt.title('Confusion Matrix', fontsize=16)
        plt.ylabel('Actual Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.show()
