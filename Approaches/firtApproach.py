import matplotlib.pyplot as plt

# Data from your training logs
epochs = [1, 2, 3, 4, 5, 6, 7]
train_acc = [0.4033, 0.7343, 0.8068, 0.8508, 0.8880, 0.9135, 0.9314]
val_acc = [0.6931, 0.7616, 0.7878, 0.7941, 0.8073, 0.8125, 0.8116]
train_loss = [3.1784, 1.4004, 0.8063, 0.6530, 0.4961, 0.3771, 0.2912]
val_loss = [1.7368, 1.0568, 0.8477, 0.7743, 0.7563, 0.7149, 0.7222]

# Create figure with two subplots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# Plot accuracy curves
ax1.plot(epochs, train_acc, 'b-o', label='Training Accuracy')
ax1.plot(epochs, val_acc, 'r-o', label='Validation Accuracy')
ax1.set_title('Accuracy Progress', fontsize=14)
ax1.set_xlabel('Epochs', fontsize=12)
ax1.set_ylabel('Accuracy', fontsize=12)
ax1.set_xticks(epochs)
ax1.grid(True, linestyle='--', alpha=0.7)
ax1.legend(loc='lower right')

# Plot loss curves
ax2.plot(epochs, train_loss, 'b-s', label='Training Loss')
ax2.plot(epochs, val_loss, 'r-s', label='Validation Loss')
ax2.set_title('Loss Progress', fontsize=14)
ax2.set_xlabel('Epochs', fontsize=12)
ax2.set_ylabel('Loss', fontsize=12)
ax2.set_xticks(epochs)
ax2.grid(True, linestyle='--', alpha=0.7)
ax2.legend(loc='upper right')

# Highlight early stopping point on both plots
for ax in [ax1, ax2]:
    ax.axvline(x=7, color='gray', linestyle='--', alpha=0.5)
    ax.text(7.1, ax.get_ylim()[0] + 0.05*(ax.get_ylim()[1]-ax.get_ylim()[0]), 
            'Early Stop', rotation=90, va='center')

plt.tight_layout()
plt.show()