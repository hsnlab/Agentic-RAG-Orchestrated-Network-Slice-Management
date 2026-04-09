import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import SAGEConv

from graph_builder import (
    build_graph_splits,
    inverse_target_scaler
)


# =========================
# MODEL
# =========================
class GraphSAGEModel(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, dropout=0.3):
        super().__init__()

        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels)
        self.conv3 = SAGEConv(hidden_channels, hidden_channels)

        self.lin     = nn.Linear(hidden_channels, out_channels)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.conv3(x, edge_index)
        x = F.relu(x)

        x = self.lin(x)
        return x


# =========================
# LOSS + METRICS
# =========================
def compute_loss(pred, y, mask):
    return F.mse_loss(pred[mask], y[mask])


def compute_metrics(pred, y, mask, scaler):
    pred = pred[mask]
    y    = y[mask]

    # Inverse transform back to original Bytes/s scale before computing metrics
    pred_orig = inverse_target_scaler(pred, scaler)
    y_orig    = inverse_target_scaler(y,    scaler)

    mae  = torch.mean(torch.abs(pred_orig - y_orig))
    rmse = torch.sqrt(torch.mean((pred_orig - y_orig) ** 2))

    return mae.item(), rmse.item()


# =========================
# TRAIN ONE EPOCH
# =========================
def train_epoch(model, data, optimizer):
    model.train()
    optimizer.zero_grad()

    out  = model(data.x, data.edge_index)
    loss = compute_loss(out, data.y, data.train_mask)
    loss.backward()
    optimizer.step()

    return loss.item()


# =========================
# EVALUATION
# Fix: use data.train_mask from the correct split, not hardcoded train_mask
# =========================
@torch.no_grad()
def evaluate(model, data, scaler):
    model.eval()

    out = model(data.x, data.edge_index)

    # Use the mask from the passed data object (correct for val/test splits too)
    loss         = compute_loss(out, data.y, data.train_mask)
    mae, rmse    = compute_metrics(out, data.y, data.train_mask, scaler)

    return loss.item(), mae, rmse


# =========================
# TRAINING LOOP (EARLY STOPPING)
# =========================
def train_model(model, train_data, val_data, scaler,
                epochs=200,
                lr=0.001,
                patience=20):

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_loss    = float("inf")
    patience_counter = 0

    for epoch in range(1, epochs + 1):
        train_loss               = train_epoch(model, train_data, optimizer)
        val_loss, val_mae, val_rmse = evaluate(model, val_data, scaler)

        print(f"Epoch {epoch:03d} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"Val MAE: {val_mae:.2f} | "
              f"Val RMSE: {val_rmse:.2f}")

        if val_loss < best_val_loss:
            best_val_loss    = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), "best_model.pt")
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f"\nEarly stopping triggered at epoch {epoch}")
            break

    # Reload best checkpoint
    model.load_state_dict(torch.load("best_model.pt", weights_only=True))

    return model


# =========================
# MAIN RUN
# =========================
def run_training():
    print("Loading graphs...")

    train_data, val_data, test_data, ip_to_idx, node_scaler, edge_scaler, target_scaler = build_graph_splits("data.csv")

    print("\nGraph stats:")
    print(f"  Nodes:    {train_data.num_nodes}")
    print(f"  Edges:    {train_data.num_edges}")
    print(f"  Features: {train_data.num_node_features}")

    model = GraphSAGEModel(
        in_channels=train_data.num_node_features,
        hidden_channels=64,
        out_channels=1,
        dropout=0.3,
    )

    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")

    print("\nTraining...")
    model = train_model(
        model,
        train_data,
        val_data,
        target_scaler,
        epochs=200,
        lr=0.001,
        patience=20,
    )

    print("\nEvaluating on test set...")
    test_loss, test_mae, test_rmse = evaluate(model, test_data, target_scaler)

    print("\n=== FINAL TEST RESULTS ===")
    print(f"  Test Loss: {test_loss:.4f}")
    print(f"  Test MAE:  {test_mae:.2f} Bytes/s")
    print(f"  Test RMSE: {test_rmse:.2f} Bytes/s")


# =========================
# ENTRY POINT
# =========================
if __name__ == "__main__":
    run_training()