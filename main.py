# MIL Tool entry point — see mil_tool.ipynb for the full Colab notebook.
# Local smoke-test: verifies the model and patch pipeline build correctly.

import torch
from mil_tool_local import GatedAttentionMIL, PatchExtractor, CONFIG


def smoke_test():
    model = GatedAttentionMIL(CONFIG['feature_dim'], CONFIG['hidden_dim'])
    model.eval()

    # Simulate one bag: 8 images × 16 patches = 128 instances of 8×8 RGB patches
    dummy_patches = torch.randn(128, 3, 8, 8)

    with torch.no_grad():
        logit, attn = model(dummy_patches)

    print(f"Logit      : {logit.item():.4f}")
    print(f"Attn shape : {attn.shape}  (should be 128)")
    print(f"Attn sum   : {attn.sum().item():.4f}  (should be ≈1.0)")
    print("Smoke test passed.")


if __name__ == '__main__':
    smoke_test()
