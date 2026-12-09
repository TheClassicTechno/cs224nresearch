import modal
from modal_image import image

app = modal.App("cs224nresearch")

@app.function(
    image=image,
    gpu="L4",  # Change to "A100", "T4", etc. if needed
    secrets=[modal.Secret.from_dotenv()],
    timeout=60*60*4  # 4 hours, adjust as needed
)
def train_ppo():
    import os
    # Example: run PPO training
    # from training.ppo_train import main
    # main()
    print("PPO training would start here. Implement your logic.")
