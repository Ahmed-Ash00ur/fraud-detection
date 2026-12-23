"""Names of the graph features, free of heavy imports so that serving can load without PyTorch."""

from __future__ import annotations

# Plain counts of earlier reports: what a simple watch list knows (Model 1b).
REPORT_FEATURES = (
    "payer_reports_30d",
    "payee_reports_30d",
    "payee_report_rate_30d",
    "device_reports_30d",
    "subnet_reports_30d",
)
SIDE_FEATURES = (
    "in_links_30d",
    "out_links_30d",
    "out_in_ratio_7d",
    "repeat_sender_share",
    "young_neighbour_share",
    "suspect_neighbour_share",
    "device_peers_30d",
    "suspect_device_peers_30d",
    "flow_depth_24h",
)
PROXIMITY_FEATURES = ("fraud_pagerank", "steps_to_fraud")
PAIR_FEATURES = ("common_neighbours", "share_a_device", "payee_paid_payer_before")
GRAPH_FEATURES = (
    *(f"{side}_{n}" for side in ("payer", "payee") for n in (*SIDE_FEATURES, *PROXIMITY_FEATURES)),
    *PAIR_FEATURES,
)
GNN_FEATURES = ("gnn_payment_logit", "gnn_payer_logit", "gnn_payee_logit")
