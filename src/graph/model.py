import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HeteroConv, GATConv, Linear

class FinGuardGNN(torch.nn.Module):
    def __init__(self, hidden_channels=32):
        super(FinGuardGNN, self).__init__()
        
        # Heterogeneous Graph Convolution Layer using Graph Attention
        self.conv1 = HeteroConv({
            ('user', 'TRANSACTED_WITH', 'user'): GATConv(-1, hidden_channels, add_self_loops=False),
            ('user', 'COMMUNICATED_WITH', 'user'): GATConv(-1, hidden_channels, add_self_loops=False),
        }, aggr='sum')
        
        self.conv2 = HeteroConv({
            ('user', 'TRANSACTED_WITH', 'user'): GATConv(hidden_channels, hidden_channels, add_self_loops=False),
            ('user', 'COMMUNICATED_WITH', 'user'): GATConv(hidden_channels, hidden_channels, add_self_loops=False),
        }, aggr='sum')
        
        # Classifier Head for Edge / Anomaly Risk Prediction
        self.classifier = nn.Sequential(
            Linear(hidden_channels * 2, 16),
            nn.ReLU(),
            Linear(16, 1),
            nn.Sigmoid()
        )

    def forward(self, x_dict, edge_index_dict):
        # Layer 1 Convolution
        x_dict = self.conv1(x_dict, edge_index_dict)
        x_dict = {key: F.relu(x) for key, x in x_dict.items()}
        
        # Layer 2 Convolution
        x_dict = self.conv2(x_dict, edge_index_dict)
        x_dict = {key: F.relu(x) for key, x in x_dict.items()}
        
        return x_dict

    def predict_edge_risk(self, user_embeddings, edge_index):
        # Extract features for source and target nodes of each edge
        src_nodes = user_embeddings[edge_index[0]]
        dst_nodes = user_embeddings[edge_index[1]]
        
        # Concatenate source & destination node representations
        edge_repr = torch.cat([src_nodes, dst_nodes], dim=-1)
        
        # Predict risk score between 0 and 1
        return self.classifier(edge_repr)