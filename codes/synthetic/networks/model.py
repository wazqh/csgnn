import torch
import torch.nn as nn
import torch.nn.functional as F

from csgnn.conv import CSGNNConv, global_add_pool


def _cp_edges_from_data(data, k):
    if hasattr(data, "cp_edges_by_hop"):
        return data.cp_edges_by_hop
    cp_edges_by_hop = {}
    for hop in range(1, k + 1):
        legacy_name = f"pos_{hop}"
        zero_based_name = f"pos_{hop - 1}"
        if hasattr(data, legacy_name):
            cp_edges_by_hop[hop] = getattr(data, legacy_name)
        elif hasattr(data, zero_based_name):
            cp_edges_by_hop[hop] = getattr(data, zero_based_name)
    return cp_edges_by_hop


class CSGNN(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim,
        cutoff,
        n_classes,
        dropout,
        device,
        residuals=True,
        l2_norm=False,
        predict=True,
        use_cp=True,
        use_cc=True,
        stratified_cp=True,
        preserve_original_edges=True,
        num_layers=None,
    ):
        super(CSGNN, self).__init__()
        self.cutoff = cutoff
        self.device = device
        self.residuals = residuals
        self.dropout = dropout
        self.l2_norm = l2_norm
        self.predict = predict

        self.feature_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        depth = num_layers if num_layers is not None else max(1, cutoff - 1)
        self.convs = nn.ModuleList(
            [
                CSGNNConv(
                    hidden_dim,
                    hidden_dim,
                    k=cutoff,
                    use_cp=use_cp,
                    use_cc=use_cc,
                    stratified_cp=stratified_cp,
                    preserve_original_edges=preserve_original_edges,
                )
                for _ in range(depth)
            ]
        )

        if self.predict:
            self.linear1 = nn.Linear(hidden_dim, hidden_dim)
            self.linear2 = nn.Linear(hidden_dim, n_classes)

        self.reset_parameters()

    def reset_parameters(self):
        for layer in self.feature_encoder.children():
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()
        for conv in self.convs:
            conv.reset_parameters()
        if self.predict:
            self.linear1.reset_parameters()
            self.linear2.reset_parameters()

    def forward(self, data):
        x = data.x
        h = self.feature_encoder(x)

        edge_index = getattr(data, "edge_index", None)
        if edge_index is None:
            edge_index = getattr(data, "nb_list")

        cp_edges_by_hop = _cp_edges_from_data(data, self.cutoff)
        cc_membership = getattr(data, "cc_membership", None)

        for conv in self.convs:
            h_next = conv(
                h,
                edge_index=edge_index,
                cp_edges_by_hop=cp_edges_by_hop,
                cc_membership=cc_membership,
            )
            h = h + h_next if self.residuals and h_next.shape == h.shape else h_next
            if self.l2_norm:
                h = F.normalize(h, p=2, dim=-1)

        batch = getattr(data, "batch", None)
        h = global_add_pool(h, batch)

        if self.predict:
            h = F.relu(self.linear1(h))
            h = F.dropout(h, training=self.training, p=self.dropout)
            h = self.linear2(h)

        return h
