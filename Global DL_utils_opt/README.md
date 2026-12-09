# 📉 Loss Management & Visualization


This module provides utility functions for collecting, organizing, and visualizing loss <br>
values during deep learning model training.

- 🗂️ **LossManager:** Stores and organizes losses hierarchically according to  <br>
   the training procedure (cross-validation training, cross-validation validation,  <br>
   or full-dataset training).

- 🪜 **Hierarchical Structure:** Organizes loss values at multiple levels:  
  - **🗃️ Fold → 📈 Epoch → 📦 Batch**

- 🔄 **Automatic Management:** Automatically creates the required Fold, Epoch,  <br>
and Batch objects during training, providing a consistent interface for recording <br>
and retrieving losses.

- 📊 **Loss Visualization:** Uses Plotly to interactively visualize:
  - 🏋️ Training and 🧪 validation loss curves.
  - 📈 Mean convergence trends across cross-validation folds.
  - 🧬 Individual fold learning curves.
  - 🚧 Epoch boundaries and validation intervals for batch-level analysis.

- 🛠️ **Flexible Plotting:** Automatically handles different loss curve lengths, <br>
  calculates mean losses across folds, and ensures consistent colors, markers, <br>
  and hover information.
