import pandas as pd
import torch
from torch_geometric.data import HeteroData

def create_hetero_graph(txns_path="data/transactions.csv", comms_path="data/communications.csv"):
    print("Loading raw CSV data...")
    df_txns = pd.read_csv(txns_path)
    df_comms = pd.read_csv(comms_path)

    # Extract unique users
    users = sorted(list(set(df_txns['sender_id']).union(set(df_txns['receiver_id'])).union(set(df_comms['sender_id']))))
    user_to_idx = {user: i for i, user in enumerate(users)}
    num_users = len(users)

    # Initialize PyG HeteroData structure
    data = HeteroData()

    # Create dummy initial node features (User representation vectors)
    # Dimension 16: e.g., user profile embeddings
    data['user'].x = torch.randn((num_users, 16), dtype=torch.float)

    # Build Transaction Edges (user -> TRANSACTED_WITH -> user)
    txn_sources = [user_to_idx[u] for u in df_txns['sender_id']]
    txn_targets = [user_to_idx[u] for u in df_txns['receiver_id']]
    txn_edge_index = torch.tensor([txn_sources, txn_targets], dtype=torch.long)
    
    # Transaction edge features (Amount, Fraud Flag)
    txn_edge_attr = torch.tensor(df_txns[['amount', 'is_fraud']].values, dtype=torch.float)

    data['user', 'TRANSACTED_WITH', 'user'].edge_index = txn_edge_index
    data['user', 'TRANSACTED_WITH', 'user'].edge_attr = txn_edge_attr

    # Build Communication Edges (user -> COMMUNICATED_WITH -> user)
    comm_sources = [user_to_idx[u] for u in df_comms['sender_id']]
    comm_targets = [user_to_idx[u] for u in df_comms['receiver_id']]
    comm_edge_index = torch.tensor([comm_sources, comm_targets], dtype=torch.long)

    # Edge label: HIGH risk = 1, LOW risk = 0
    comm_risk_labels = torch.tensor([1 if r == 'HIGH' else 0 for r in df_comms['risk_label']], dtype=torch.float)

    data['user', 'COMMUNICATED_WITH', 'user'].edge_index = comm_edge_index
    data['user', 'COMMUNICATED_WITH', 'user'].edge_attr = comm_risk_labels.unsqueeze(1)

    print("\n✅ Graph Built Successfully!")
    print(f" - Total Nodes (Users): {num_users}")
    print(f" - Transaction Edges: {data['user', 'TRANSACTED_WITH', 'user'].edge_index.shape[1]}")
    print(f" - Communication Edges: {data['user', 'COMMUNICATED_WITH', 'user'].edge_index.shape[1]}")

    return data

if __name__ == "__main__":
    graph = create_hetero_graph()