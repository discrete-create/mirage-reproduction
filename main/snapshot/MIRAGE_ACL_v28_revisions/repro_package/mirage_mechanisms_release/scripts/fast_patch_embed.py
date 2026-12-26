"""Exact visual patch projection used for Qwen inference."""
import torch

def patch_qwen_conv3d_to_linear(model):
    """Exact stride==kernel Conv3d -> F.linear replacement bypassing PyTorch 2.9+cu128 cuDNN Conv3d slowdown."""
    vis = getattr(getattr(model, "model", model), "visual", None)
    if vis is None or not hasattr(vis, "patch_embed") or not hasattr(vis.patch_embed, "proj"):
        return
    pe = vis.patch_embed
    proj = pe.proj
    if not isinstance(proj, torch.nn.Conv3d):
        return
    if tuple(proj.kernel_size) != tuple(proj.stride) or any(p != 0 for p in proj.padding):
        return
    w = proj.weight.detach().reshape(proj.out_channels, -1).contiguous()
    b = proj.bias.detach().contiguous() if proj.bias is not None else None
    def fast_fwd(hidden_states):
        return torch.nn.functional.linear(hidden_states.to(device=w.device, dtype=w.dtype), w, b)
    pe.forward = fast_fwd
    print(f"[FastPatchEmbed] Replaced Conv3d {tuple(proj.weight.shape)} -> exact F.linear", flush=True)
