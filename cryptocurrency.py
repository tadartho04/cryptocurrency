import zipfile
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import matplotlib.pyplot as plt
import io

# === Step 1: Read CSV from ZIP ===
zip_path = "crypto.zip"
csv_filename = None

# Find the CSV inside the zip
with zipfile.ZipFile(zip_path, 'r') as z:
    for name in z.namelist():
        if name.endswith(".csv"):
            csv_filename = name
            break
    if csv_filename is None:
        raise FileNotFoundError("No CSV file found inside crypto.zip")

    # Read the CSV directly into pandas
    with z.open(csv_filename) as f:
        df = pd.read_csv(f)

print("Loaded data shape:", df.shape)
print(df.head())

# === Step 2: Preprocessing ===
# Convert timestamp to datetime
df['Timestamp'] = pd.to_datetime(df['Timestamp'], unit='s')
df.set_index('Timestamp', inplace=True)

# Use only Close price for prediction
data = df[['Close']].values

# Normalize
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data)

# Create sequences
sequence_length = 60
X, y = [], []
for i in range(sequence_length, len(scaled_data)):
    X.append(scaled_data[i-sequence_length:i, 0])
    y.append(scaled_data[i, 0])
X, y = np.array(X), np.array(y)

# Reshape for LSTM
X = np.reshape(X, (X.shape[0], X.shape[1], 1))

# === Step 3: Build LSTM Model ===
model = Sequential()
model.add(LSTM(units=50, return_sequences=True, input_shape=(X.shape[1], 1)))
model.add(Dropout(0.2))
model.add(LSTM(units=50, return_sequences=False))
model.add(Dropout(0.2))
model.add(Dense(units=1))

model.compile(optimizer='adam', loss='mean_squared_error')

# === Step 4: Train ===
model.fit(X, y, epochs=5, batch_size=32)

# === Step 5: Predict ===
predictions = model.predict(X)
predictions = scaler.inverse_transform(predictions)

# === Step 6: Plot ===
plt.figure(figsize=(10, 6))
plt.plot(df.index[sequence_length:], data[sequence_length:], color='blue', label='Actual Price')
plt.plot(df.index[sequence_length:], predictions, color='red', label='Predicted Price')
plt.title("Crypto Price Prediction")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.show()










