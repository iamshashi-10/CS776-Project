import torch
import torch_pruning as tp
from depth_anything_v2.dpt import DepthAnythingV2
import copy


def prune_model(model, pruning_ratio=0.3):
    print(f"Pruning model with ratio: {pruning_ratio}")

    example_inputs = torch.randn(1, 3, 518, 518)

    # Use RandomImportance to avoid potential issues with MagnitudeImportance for now
    # imp = tp.importance.MagnitudeImportance(p=2)
    imp = tp.importance.RandomImportance()

    ignored_layers = []
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.Linear) and m.out_features == 1:
            ignored_layers.append(m)
        if "qkv" in name:
            ignored_layers.append(m)
        if "patch_embed" in name:
            ignored_layers.append(m)

    # Add more robust ignored layers logic if needed
    # For ViT, sometimes we need to ignore the patch embedding or CLS token related layers if they cause issues

    pruner = tp.pruner.MetaPruner(
        model,
        example_inputs,
        importance=imp,
        pruning_ratio=pruning_ratio,
        ignored_layers=ignored_layers,
    )

    base_macs, base_nparams = tp.utils.count_ops_and_params(model, example_inputs)
    print(
        f"Base MACs: {base_macs / 1e9:.3f} G, Base Params: {base_nparams / 1e6:.3f} M"
    )

    # Step-by-step pruning to identify the issue
    try:
        pruner.step()
    except IndexError as e:
        print(f"IndexError during pruning: {e}")
        # Print more context if possible
        raise e

    pruned_macs, pruned_nparams = tp.utils.count_ops_and_params(model, example_inputs)
    print(
        f"Pruned MACs: {pruned_macs / 1e9:.3f} G, Pruned Params: {pruned_nparams / 1e6:.3f} M"
    )

    return model


def main():
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    model_configs = {
        "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    }
    encoder = "vits"
    model = DepthAnythingV2(**model_configs[encoder])

    checkpoint_path = f"checkpoints/depth_anything_v2_{encoder}.pth"
    try:
        state_dict = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(state_dict)
        print("Loaded weights successfully.")
    except FileNotFoundError:
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        return

    model.eval()

    pruned_model = prune_model(model, pruning_ratio=0.05)

    save_path = f"checkpoints/depth_anything_v2_{encoder}_pruned_5.pth"
    torch.save(pruned_model.state_dict(), save_path)
    print(f"Saved pruned model to {save_path}")

    torch.save(
        pruned_model, f"checkpoints/depth_anything_v2_{encoder}_pruned_5_full.pth"
    )
    print(
        f"Saved full pruned model object to checkpoints/depth_anything_v2_{encoder}_pruned_5_full.pth"
    )


if __name__ == "__main__":
    main()
