import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import torch
import torch.nn as nn

df = pd.read_csv("datset here")
df = df.dropna()

X = df.drop(columns=["label"])
y = df["label"]

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

le = LabelEncoder()
y_encoded = le.fit_transform(y)

X_df = pd.DataFrame(X_scaled)
y_df = pd.Series(y_encoded)

X_train, X_test, y_train, y_test = train_test_split(X_df, y_df, test_size=0.2, random_state=42)

X_train_tensor = torch.tensor(X_train.values, dtype=torch.float32).unsqueeze(1)
X_test_tensor = torch.tensor(X_test.values, dtype=torch.float32).unsqueeze(1)
y_train_tensor = torch.tensor(y_train.values, dtype=torch.long)
y_test_tensor = torch.tensor(y_test.values, dtype=torch.long)

class RWKVClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(RWKVClassifier, self).__init__()
        self.rnn = nn.RNN(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)
    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(out[:, -1, :])

input_size = X_train.shape[1]
hidden_size = 128
num_classes = len(le.classes_)

rwkv_model = RWKVClassifier(input_size, hidden_size, num_classes)
optimizer_rwkv = torch.optim.Adam(rwkv_model.parameters(), lr=0.001)
criterion_rwkv = nn.CrossEntropyLoss()

for epoch in range(20):
    rwkv_model.train()
    optimizer_rwkv.zero_grad()
    output = rwkv_model(X_train_tensor)
    loss = criterion_rwkv(output, y_train_tensor)
    loss.backward()
    optimizer_rwkv.step()
    print(f"Epoch {epoch+1} - RWKV Loss: {loss.item():.4f}")

rwkv_model.eval()
with torch.no_grad():
    pred_logits = rwkv_model(X_test_tensor)
    y_rwkv_pred = torch.argmax(pred_logits, dim=1).numpy()
rwkv_class_labels = le.inverse_transform(y_rwkv_pred)

class LSTM_Autoencoder(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(LSTM_Autoencoder, self).__init__()
        self.encoder = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.decoder = nn.LSTM(hidden_size, input_size, batch_first=True)
    def forward(self, x):
        _, (h, _) = self.encoder(x)
        h_repeat = h.repeat(x.size(1), 1, 1).permute(1, 0, 2)
        decoded, _ = self.decoder(h_repeat)
        return decoded

def compute_reconstruction_error(x, recon_x):
    return torch.mean((x - recon_x) ** 2, dim=(1, 2))

lstm_model = LSTM_Autoencoder(input_size, hidden_size=64)
optimizer_lstm = torch.optim.Adam(lstm_model.parameters(), lr=0.001)
criterion_lstm = nn.MSELoss()

for epoch in range(5):
    lstm_model.train()
    recon = lstm_model(X_train_tensor)
    loss = criterion_lstm(recon, X_train_tensor)
    optimizer_lstm.zero_grad()
    loss.backward()
    optimizer_lstm.step()
    print(f"Epoch {epoch+1} - LSTM Recon Loss: {loss.item():.4f}")

lstm_model.eval()
with torch.no_grad():
    recon_test = lstm_model(X_test_tensor)
    reconstruction_errors = compute_reconstruction_error(X_test_tensor, recon_test).numpy()

LSTM_THRESHOLD = 0.08
final_output = []
for rwkv_label, error in zip(rwkv_class_labels, reconstruction_errors):
    if rwkv_label == 'Benign' and error < LSTM_THRESHOLD:
        final_output.append("Benign")
    elif rwkv_label == 'Benign':
        final_output.append("Suspicious")
    else:
        final_output.append(f"Attack: {rwkv_label}")

acc = accuracy_score(y_test, y_rwkv_pred) * 100
print(f"\nRWKV Test Accuracy: {acc:.2f}%")
print("\n=== RWKV Classification Report ===")
print(classification_report(y_test, y_rwkv_pred, target_names=le.classes_))

print("\n=== Final Output Decisions ===")
for i in range(10):
    print(f"Sample {i}: RWKV = {rwkv_class_labels[i]} | LSTM Err = {reconstruction_errors[i]:.5f} → Final = {final_output[i]}")
