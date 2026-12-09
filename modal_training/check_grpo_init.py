"""
Check which weights the GRPO checkpoints were initialized from.

For every layer targeted by the SFT LoRA adapter, compare
    D     = W_grpo - W_base            (what GRPO checkpoint changed vs. pretrained)
    S     = (alpha / r) * B @ A        (the SFT LoRA update)
If GRPO started from the SFT model, D ~= S + (small GRPO update): cos(D, S) near 1
and ||D|| >= ||S||. If it started from the pretrained model, cos(D, S) ~= 0.

    modal run modal_training/check_grpo_init.py
"""

import modal

app = modal.App("check-grpo-init")
image = modal.Image.debian_slim().pip_install("torch", "safetensors", "huggingface_hub")

BASE = "Qwen/Qwen3.5-2B"
SFT_ADAPTER = "technojules/qwen3.5-2b-sft-medquad"
GRPO = {
    "grpo_r1": "mli5/qwen3.5-2b-grpo-medquad-reward-conditioned",
    "grpo_r2": "mli5/qwen3.5-2b-grpo-medquad-new-reward-conditioned",
}


def _layer_key(name: str) -> str:
    """Normalize a parameter name to 'layers.<i>.<...>' so base/GRPO/adapter keys line up."""
    i = name.find("layers.")
    return name[i:] if i >= 0 else name


@app.function(image=image, cpu=4, memory=32768, timeout=3600, secrets=[modal.Secret.from_dotenv()])
def check() -> dict:
    import json
    import os

    import torch
    from huggingface_hub import hf_hub_download, list_repo_files
    from safetensors.torch import load_file

    tok = os.environ.get("HF_TOKEN")

    def load_full(repo):
        files = [f for f in list_repo_files(repo, token=tok) if f.endswith(".safetensors") and "/" not in f]
        sd = {}
        for f in files:
            sd.update(load_file(hf_hub_download(repo, f, token=tok)))
        return {_layer_key(k): v for k, v in sd.items() if "layers." in k and k.endswith(".weight")}

    cfg = json.load(open(hf_hub_download(SFT_ADAPTER, "adapter_config.json", token=tok)))
    scale = cfg["lora_alpha"] / cfg["r"]
    adapter = load_file(hf_hub_download(SFT_ADAPTER, "adapter_model.safetensors", token=tok))
    sft_delta = {}
    for k, a in adapter.items():
        if "lora_A" not in k or "visual" in k:
            continue
        b = adapter[k.replace("lora_A", "lora_B")]
        sft_delta[_layer_key(k.replace(".lora_A", ""))] = scale * (b.float() @ a.float())

    base = load_full(BASE)
    out = {"n_sft_layers": len(sft_delta), "scale": scale}
    for tag, repo in GRPO.items():
        grpo = load_full(repo)
        cos, d_norm, s_norm, resid, matched = [], [], [], [], 0
        for k, s in sft_delta.items():
            if k not in base or k not in grpo or base[k].shape != s.shape:
                continue
            matched += 1
            d = grpo[k].float() - base[k].float()
            cos.append(torch.nn.functional.cosine_similarity(d.flatten(), s.flatten(), dim=0).item())
            d_norm.append(d.norm().item())
            s_norm.append(s.norm().item())
            resid.append((d - s).norm().item() / (s.norm().item() + 1e-12))
        changed = sum(1 for k in grpo if k in base and grpo[k].shape == base[k].shape
                      and not torch.equal(grpo[k], base[k]))
        out[tag] = {
            "matched_layers": matched,
            "layers_changed_vs_base": changed,
            "layers_total": sum(1 for k in grpo if k in base),
            "mean_cos(D,SFT)": sum(cos) / max(1, len(cos)),
            "min_cos": min(cos) if cos else None,
            "max_cos": max(cos) if cos else None,
            "mean_norm_D": sum(d_norm) / max(1, len(d_norm)),
            "mean_norm_SFT": sum(s_norm) / max(1, len(s_norm)),
            "mean_rel_resid ||D-SFT||/||SFT||": sum(resid) / max(1, len(resid)),
        }
        print(tag, json.dumps(out[tag], indent=1))
    return out


@app.local_entrypoint()
def main():
    import json

    result = check.remote()
    with open("rescore_outputs/grpo_init_check.json", "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
