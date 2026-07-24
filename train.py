import torch
import torch.nn as nn
from src.graph.build_graph import create_hetero_graph
from src.graph.model import FinGuardGNN

def train():
    print("--- Starting FinGuard-AI GNN Training Loop ---")
    
    # 1. Load Graph Data
    data = create_hetero_graph()
    
    # Extract node features and edge indices dictionary
    x_dict = {'user': data['user'].x}
    edge_index_dict = {
        ('user', 'TRANSACTED_WITH', 'user'): data['user', 'TRANSACTED_WITH', 'user'].edge_index,
        ('user', 'COMMUNICATED_WITH', 'user'): data['user', 'COMMUNICATED_WITH', 'user'].edge_index
    }
    
    # Targets for communication edge risk (1 = High Risk, 0 = Low Risk)
    comm_edges = data['user', 'COMMUNICATED_WITH', 'user'].edge_index
    comm_labels = data['user', 'COMMUNICATED_WITH', 'user'].edge_attr
    
    # 2. Instantiate Model, Loss Function, and Optimizer
    model = FinGuardGNN(hidden_channels=32)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.BCELoss()
    
    model.train()
    epochs = 30
    
    print("\nTraining GNN Model...")
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        
        # Forward pass: get updated node embeddings
        out_dict = model(x_dict, edge_index_dict)
        
        # Predict risk on communication edges
        predictions = model.predict_edge_risk(out_dict['user'], comm_edges)
        
        loss = criterion(predictions, comm_labels)
        loss.backward()
        optimizer.step()
        
        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:02d}/{epochs} | Loss: {loss.item():.4f}")
            
    # Save Model Checkpoint
    torch.save(model.state_dict(), "models/finguard_gnn.pt")
    print("\n✅ Training Complete! Model saved to './models/finguard_gnn.pt'")

if __name__ == "__main__":
    train()