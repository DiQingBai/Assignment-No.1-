import matplotlib.pyplot as plt

# Epochs
epochs = list(range(1, 11))

# Training Loss
loss = [1.7818, 1.6523, 1.2561, 0.8411, 0.6032, 0.3953, 0.2639, 0.1620, 0.1112, 0.0755]

# Validation Accuracy (%)
val_acc = [21.58, 52.16, 61.51, 65.83, 67.27, 66.55, 67.63, 68.35, 67.99, 70.86]

# Plot
fig, ax1 = plt.subplots(figsize=(10,6))

# Loss
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss', color='red')
ax1.plot(epochs, loss, color='red', marker='o', label='Loss')
ax1.tick_params(axis='y', labelcolor='red')

# Validation Accuracy
ax2 = ax1.twinx()
ax2.set_ylabel('Validation Accuracy (%)', color='blue')
ax2.plot(epochs, val_acc, color='blue', marker='s', label='Val Acc')
ax2.tick_params(axis='y', labelcolor='blue')

plt.title("Training Loss and Validation Accuracy per Epoch")
fig.tight_layout()

# Show the plot in a window
plt.show()

# Optional: save to a file
fig.savefig("evaluation_graph.png")