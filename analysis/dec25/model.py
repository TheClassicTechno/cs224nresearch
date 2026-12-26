from huggingface_hub import snapshot_download

model = "mistralai/Mistral-7B-Instruct-v0.3"
revision = "c170c708c41dac9275d15a8fff4eca08d52bab71"
if __name__ == "__main__":
    print(
        snapshot_download(
            model,
            revision=revision,
            allow_patterns=["model-*safetensors", "*.json"],
            max_workers=4,
        )
    )
