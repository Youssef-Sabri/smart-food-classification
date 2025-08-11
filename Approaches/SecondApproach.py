import matplotlib.pyplot as plt
import numpy as np

# Data from training logs
epochs = list(range(1, 21))
train_acc = [0.0122, 0.0408, 0.2087, 0.4322, 0.5537, 0.6884, 0.7533, 0.7798, 0.7986, 0.8093, 
             0.8174, 0.8278, 0.8334, 0.8363, 0.8427, 0.8450, 0.8457, 0.8467, 0.8472, 0.8500]
val_acc = [0.0107, 0.1110, 0.4078, 0.5826, 0.6690, 0.7496, 0.7797, 0.7895, 0.7975, 0.8022,
           0.8052, 0.8076, 0.8139, 0.8141, 0.8149, 0.8152, 0.8141, 0.8146, 0.8146, 0.8146]
train_loss = [4.7030, 4.5197, 4.0503, 3.4298, 2.8477, 2.0419, 1.6817, 1.5601, 1.4897, 1.4447,
              1.4136, 1.3855, 1.3641, 1.3502, 1.3371, 1.3295, 1.3214, 1.3186, 1.3169, 1.3136]
val_loss = [4.6839, 4.2684, 3.5695, 2.8054, 2.2433, 1.6830, 1.5371, 1.4846, 1.4563, 1.4340,
            1.4205, 1.4154, 1.4015, 1.3976, 1.3937, 1.3912, 1.3907, 1.3911, 1.3903, 1.3903]
learning_rates = [6.24e-6, 1.22e-5, 1.81e-5, 2.41e-5, 3.00e-5, 2.97e-5, 2.87e-5, 2.71e-5, 
                  2.50e-5, 2.25e-5, 1.96e-5, 1.66e-5, 1.34e-5, 1.04e-5, 7.50e-6, 4.96e-6,
                  2.86e-6, 1.30e-6, 3.28e-7, 0.0]

# Create figure with subplots
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 15), gridspec_kw={'height_ratios': [2, 2, 1]})

# Plot accuracy curves
ax1.plot(epochs, train_acc, 'b-o', label='Training Accuracy')
ax1.plot(epochs, val_acc, 'r-o', label='Validation Accuracy')
ax1.set_title('Training Progress', fontsize=14, pad=20)
ax1.set_ylabel('Accuracy', fontsize=12)
ax1.set_ylim(0, 0.9)
ax1.grid(True, linestyle='--', alpha=0.7)
ax1.legend(loc='lower right')

# Plot loss curves
ax2.plot(epochs, train_loss, 'b-s', label='Training Loss')
ax2.plot(epochs, val_loss, 'r-s', label='Validation Loss')
ax2.set_ylabel('Loss', fontsize=12)
ax2.set_ylim(0, 5)
ax2.grid(True, linestyle='--', alpha=0.7)
ax2.legend(loc='upper right')

# Plot learning rate
ax3.semilogy(epochs, learning_rates, 'g-^', label='Learning Rate')
ax3.set_xlabel('Epochs', fontsize=12)
ax3.set_ylabel('Learning Rate', fontsize=12)
ax3.grid(True, linestyle='--', alpha=0.7)
ax3.legend(loc='upper right')

# Highlight fine-tuning start and add annotations
for ax in [ax1, ax2, ax3]:
    ax.axvline(x=5.5, color='purple', linestyle='--', alpha=0.5)
    ax.text(5.6, ax.get_ylim()[1]*0.8, 'Unfreeze All', rotation=90, va='top', color='purple')
    
    # Add epoch numbers every 5 epochs
    for epoch in range(0, 21, 5):
        ax.axvline(x=epoch, color='gray', linestyle=':', alpha=0.3)

plt.tight_layout()
plt.show()