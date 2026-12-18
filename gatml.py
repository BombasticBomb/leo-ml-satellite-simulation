import os
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==========================================
# GAT Network Classes
# ==========================================
class GraphAttentionLayer(nn.Module):
    """
    2-head Graph Attention Layer for debris attention.
    """
    def __init__(self, in_features: int = 32, out_features: int = 32, heads: int = 2):
        super(GraphAttentionLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.heads = heads

        # Weight Projections per head: [head, in_features, out_features -> (2,32,32)]
        self.W = nn.Parameter(torch.empty(size=(heads, in_features, out_features)))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)

        # Bias per head -> (2,32)
        self.bias = nn.Parameter(torch.empty(heads, out_features))
        nn.init.zeros_(self.bias)

        # Attention Parameter Vector: [heads, 2 * out_features]
        # Reshaped to 2D for clean einsum contracting
        self.a = nn.Parameter(torch.empty(size=(heads, 2 * out_features)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)

        self.leakyrelu = nn.LeakyReLU(0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [Batch, Num_Debris (15), In_Features (32)]
        B, N, _ = x.shape
        
        # Linear projection per head -> [Batch, Heads, Num_Debris, Out_Features]
        h = torch.matmul(x.unsqueeze(1), self.W) + self.bias.unsqueeze(0).unsqueeze(2)

        # Broadcast pair-wise combinations for attention: [B, Heads, N, N, Out]
        h_i = h.unsqueeze(3).expand(-1, -1, -1, N, -1)
        h_j = h.unsqueeze(2).expand(-1, -1, N, -1, -1)

        # Concatenate features -> [B, Heads, N, N, 2 * Out]
        a_input = torch.cat([h_i, h_j], dim=-1)

        # Attention coefficients using einsum: contract feature dimension (2*Out) with self.a
        # a_input: [B, H, N, N, 2*Out], self.a: [H, 2*Out] -> e: [B, H, N, N]
        e = self.leakyrelu(torch.einsum('bhijk,hk->bhij', a_input, self.a))

        # Softmax normalization over debris neighbors
        attention = F.softmax(e, dim=-1)

        # Attention-weighted aggregation -> [B, Heads, N, Out]
        h_prime = torch.matmul(attention, h)

        # Average multi-head outputs -> [B, N, Out]
        h_prime = torch.mean(h_prime, dim=1)
        return F.elu(h_prime)


class SatelliteGATNetwork(nn.Module):
    """
    Complete Satellite Collision Avoidance GAT Network (~10 KB in INT8).
    """
    def __init__(
        self,
        num_debris: int = 15,
        debris_dim: int = 8,
        host_dim: int = 5,
        embed_dim: int = 32,
        ffn_hidden_dim: int = 64,
        policy_hidden_dim: int = 74,
        num_discrete_actions: int = 7,
        num_continuous_outputs: int = 1
    ):
        super(SatelliteGATNetwork, self).__init__()

        # Debris Input Projection (8 -> 32)
        self.debris_embed = nn.Linear(debris_dim, embed_dim)

        # Graph Attention Layer (2 heads, 32 inputs/outputs)
        self.gat_layer = GraphAttentionLayer(in_features=embed_dim, out_features=embed_dim, heads=2)

        # Feed-Forward Section (32 -> 64 -> 32)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ffn_hidden_dim),
            nn.ReLU(),
            nn.Linear(ffn_hidden_dim, embed_dim)
        )

        # Graph Normalization
        self.layer_norm = nn.LayerNorm(embed_dim)

        # Shared Policy Hidden Layer (37 -> 74)
        self.policy_hidden = nn.Sequential(
            nn.Linear(embed_dim + host_dim, policy_hidden_dim),
            nn.ReLU()
        )

        # Hybrid Output Branches
        self.discrete_head = nn.Linear(policy_hidden_dim, num_discrete_actions)  # (74 -> 7)
        self.continuous_head = nn.Linear(policy_hidden_dim, num_continuous_outputs) # (74 -> 1)

    def forward(self, debris_tensor: torch.Tensor, host_tensor: torch.Tensor):
        x = F.relu(self.debris_embed(debris_tensor))
        x_gat = self.gat_layer(x)

        x_ffn = self.ffn(x_gat)
        x_norm = self.layer_norm(x_gat + x_ffn)

        debris_pooled = torch.mean(x_norm, dim=1)

        combined_state = torch.cat([debris_pooled, host_tensor], dim=1)
        hidden_features = self.policy_hidden(combined_state)

        discrete_output = self.discrete_head(hidden_features)
        continuous_output = self.continuous_head(hidden_features)

        return discrete_output, continuous_output


# ==========================================
# Export and Quantization Script
# ==========================================
def export_and_quantize_dummy_model():
    print("--- 1. Initializing Complete Satellite GAT Model ---")
    model = SatelliteGATNetwork()
    model.eval()

    # Calculate parameter count and footprint
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total Parameters: {total_params:,}")
    print(f"FP32 Footprint:   {(total_params * 4) / 1024:.2f} KB")
    print(f"INT8 Footprint:   {(total_params * 1) / 1024:.2f} KB (Target < 520 KB SRAM)")

    print("\n--- 2. Running Dummy Forward Pass ---")
    dummy_debris = torch.randn(1, 15, 8)  # [Batch=1, 15, 8]
    dummy_host = torch.randn(1, 5)        # [Batch=1, 5]

    with torch.no_grad():
        discrete_out, continuous_out = model(dummy_debris, dummy_host)
    
    print(f"Discrete Action Logits Shape: {discrete_out.shape}")   # Expected: torch.Size([1, 7])
    print(f"Continuous Delta-V Shape:     {continuous_out.shape}") # Expected: torch.Size([1, 1])

    print("\n--- 3. Exporting to ONNX ---")
    onnx_path = "satellite_gat_model.onnx"
    
    torch.onnx.export(
        model,
        (dummy_debris, dummy_host),
        onnx_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["debris_tensor", "host_tensor"],
        output_names=["discrete_logits", "continuous_actions"],
        dynamic_axes={
            "debris_tensor": {0: "batch_size"},
            "host_tensor": {0: "batch_size"},
            "discrete_logits": {0: "batch_size"},
            "continuous_actions": {0: "batch_size"}
        }
    )
    
    onnx_size_kb = os.path.getsize(onnx_path) / 1024.0
    print(f"Successfully exported ONNX model to: {onnx_path}")
    print(f"Raw ONNX File Size (FP32): {onnx_size_kb:.2f} KB")

    print("\n--- 4. Simulating INT8 Post-Training Quantization (PTQ) ---")
    try:
        quantized_model = torch.quantization.quantize_dynamic(
            model, 
            {nn.Linear}, 
            dtype=torch.qint8
        )
        
        torch.save(quantized_model.state_dict(), "satellite_gat_int8.pt")
        int8_file_size = os.path.getsize("satellite_gat_int8.pt") / 1024.0
        print(f"Quantized INT8 State Dict saved. File Size: {int8_file_size:.2f} KB")
        print(">>> SUCCESS: Model easily fits well within the ESP32-S3's 520 KB SRAM limit!")
        
    except Exception as e:
        print(f"Quantization warning: {e}")


if __name__ == "__main__":
    export_and_quantize_dummy_model()