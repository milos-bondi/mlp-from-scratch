"""Train a PyTorch MLP on MNIST for comparison with the NumPy version."""

import torch
import numpy as np
from mlp.data import load_mnist

from torch.nn import Sequential, Linear, ReLU, CrossEntropyLoss
from torch.utils.data import TensorDataset, DataLoader


random_seed = 43
rng = np.random.default_rng(seed=random_seed)
INPUT_FEATURES = 784
HIDDEN_FEATURES = 128
OUTPUT_FEATURES = 10
batch_size = 64

epochs = 10


# Use the same layer sizes and training settings as the NumPy implementation.
model = Sequential(Linear(in_features=INPUT_FEATURES, out_features=HIDDEN_FEATURES), ReLU(), Linear(in_features=HIDDEN_FEATURES, out_features=OUTPUT_FEATURES))

loss_function = CrossEntropyLoss()
optimizer = torch.optim.SGD(params=model.parameters(), lr=0.1)


# Load MNIST through the shared data helper, then convert the arrays to tensors.
X_train, y_train, X_test, y_test = load_mnist()


X_train = torch.as_tensor(X_train, dtype=torch.float32)
y_train = torch.as_tensor(y_train, dtype=torch.int64)
X_test = torch.as_tensor(X_test, dtype=torch.float32)
y_test = torch.as_tensor(y_test, dtype=torch.int64)

# Pair each image with its target label and create a shuffled training loader.
train_dataset = TensorDataset(X_train, y_train)
test_dataset = TensorDataset(X_test, y_test)

train_loader = DataLoader(dataset=train_dataset, batch_size=64, shuffle=True)

for epoch in range(epochs):
    # Train on each mini-batch and accumulate the batch losses.
    model.train()
    running_loss = 0.0

    for X_batch, y_batch in train_loader:
        # Clear gradients left by the previous mini-batch.
        optimizer.zero_grad()

        # Compute class logits and the cross-entropy loss.
        logits = model(X_batch)

        loss = loss_function(logits, y_batch)

        # Backpropagate the loss and update the model parameters.
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    avg_train_loss = running_loss / len(train_loader)

    # Evaluate on the test set without tracking gradients.
    model.eval()

    with torch.no_grad():
        test_logits = model.forward(X_test)
        preds = torch.argmax(test_logits, axis=1)
        test_acc = (preds == y_test).float().mean().item()

    print(f"Epoch {epoch+1}/{epochs} | Train Loss: {avg_train_loss:.4f} | Test Acc: {test_acc*100:.2f}%")

