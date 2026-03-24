import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping
import os
import sys

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

def create_sequences(data, target, seq_length):
    xs, ys = [], []
    for i in range(len(data)-seq_length):
        xs.append(data[i:(i+seq_length)])
        ys.append(target[i+seq_length])
    return np.array(xs), np.array(ys)

class MinEpochEarlyStopping(EarlyStopping):
    def __init__(self, min_epochs=10, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.min_epochs = min_epochs
    def on_epoch_end(self, epoch, logs=None):
        if epoch < self.min_epochs:
            self.wait = 0 
            return
        super().on_epoch_end(epoch, logs)

def main():
    file_path = "merged_optimized_dataset.csv"
    if not os.path.exists(file_path):
        print(f"Error: {file_path} not found.")
        sys.exit(1)

    print("Loading dataset and formatting lag features...")
    df = pd.read_csv(file_path)

    for i in range(1, 4):
        df[f'turbidity_lag_{i}'] = df['turbidity'].shift(i)
        df[f'ph_lag_{i}'] = df['ph'].shift(i)
        df[f'conductivity_lag_{i}'] = df['conductivity'].shift(i)
    df = df.dropna().reset_index(drop=True)

    median_turbidity = df['turbidity'].median()
    df['turbidity_class'] = (df['turbidity'] >= median_turbidity).astype(int)
    
    base_features = ['conductivity', 'no3', 'temp', 'ph', 'dayofweek', 'month']
    lag_features = [f'{col}_lag_{i}' for col in ['turbidity', 'ph', 'conductivity'] for i in range(1, 4)]
    features = base_features + lag_features
    
    X = df[features]
    y_class = df['turbidity_class']

    X_train, X_test, y_train, y_test = train_test_split(X, y_class, test_size=0.2, random_state=42)

    print("Training Logistic Regression...")
    lr_model = LogisticRegression(max_iter=1000)
    lr_model.fit(X_train, y_train)
    print(f"Logistic Regression Accuracy: {accuracy_score(y_test, lr_model.predict(X_test)):.4f}")

    print("Training Random Forest...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    print(f"Random Forest Accuracy: {accuracy_score(y_test, rf_model.predict(X_test)):.4f}")

    print("Preparing LSTM sequences...")
    target_series = df['turbidity'].values
    seq_length = 42 
    X_seq, y_seq = create_sequences(X.values, target_series, seq_length)
    
    split_index = int(len(X_seq) * 0.8)
    X_train_seq, X_test_seq = X_seq[:split_index], X_seq[split_index:]
    y_train_seq, y_test_seq = y_seq[:split_index], y_seq[split_index:]

    model = Sequential([
        LSTM(64, activation='tanh', input_shape=(seq_length, len(features))),
        Dense(32, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    
    early_stop = MinEpochEarlyStopping(monitor='val_loss', patience=10, min_epochs=10, restore_best_weights=True)

    print("Training LSTM...")
    model.fit(
        X_train_seq, y_train_seq,
        epochs=20, 
        validation_data=(X_test_seq, y_test_seq),
        callbacks=[early_stop],
        verbose=1,
        batch_size=64
    )

    test_loss = model.evaluate(X_test_seq, y_test_seq, verbose=0)
    print(f"\nLSTM Final Test MSE Loss: {test_loss:.6f}")

    print("\n" + "="*40)
    print("MANUAL PREDICTION PROMPT")
    print("="*40)
    try:
        cond = float(input("Enter Conductivity: "))
        no3 = float(input("Enter NO3: "))
        temp = float(input("Enter Temperature: "))
        ph = float(input("Enter pH: "))
        dow = float(input("Enter Day of Week (0-1): "))
        month = float(input("Enter Month (0-1): "))
    except ValueError:
        print("Invalid input! Exiting.")
        return

    last_3 = df.tail(3)
    manual_features = {
        'conductivity': [cond], 'no3': [no3], 'temp': [temp], 'ph': [ph], 'dayofweek': [dow], 'month': [month]
    }
    
    for col in ['turbidity', 'ph', 'conductivity']:
        manual_features[f'{col}_lag_1'] = [last_3.iloc[2][col]]
        manual_features[f'{col}_lag_2'] = [last_3.iloc[1][col]]
        manual_features[f'{col}_lag_3'] = [last_3.iloc[0][col]]
        
    sample_flat = pd.DataFrame(manual_features)[features]

    rf_pred = rf_model.predict(sample_flat)[0]
    lr_pred = lr_model.predict(sample_flat)[0]

    last_27 = df.tail(seq_length + 3).copy()
    for i in range(1, 4):
        last_27[f'turbidity_lag_{i}'] = last_27['turbidity'].shift(i)
        last_27[f'ph_lag_{i}'] = last_27['ph'].shift(i)
        last_27[f'conductivity_lag_{i}'] = last_27['conductivity'].shift(i)
    
    last_24_features = last_27.dropna().reset_index(drop=True)[features]
    last_24_features.iloc[-1] = sample_flat.iloc[0]
    
    sample_seq = np.array([last_24_features.values])
    lstm_pred = model.predict(sample_seq, verbose=0)[0][0]

    print("\n--- PREDICTION RESULTS ---")
    print(f"Random Forest Class: {'High Turbidity (1)' if rf_pred == 1 else 'Low Turbidity (0)'}")
    print(f"Logistic Regression Class: {'High Turbidity (1)' if lr_pred == 1 else 'Low Turbidity (0)'}")
    print(f"LSTM Forecasted Turbidity: {lstm_pred:.6f}")

if __name__ == "__main__":
    main()
