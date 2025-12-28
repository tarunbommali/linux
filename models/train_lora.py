"""
LoRA Training Script for Stable Diffusion
Fine-tune Stable Diffusion with your custom dataset
"""

import torch
import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from diffusers import StableDiffusionPipeline, DDPMScheduler
from diffusers.loaders import LoraLoaderMixin
from tqdm import tqdm
import torch.nn.functional as F

# ============ CONFIGURATION ============
MODEL_ID = "runwayml/stable-diffusion-v1-5"
DATASET_PATH = "../dataset/Human Faces/Real Images"  # Real human faces
OUTPUT_DIR = "./trained_lora"
INSTANCE_PROMPT = "a photo of a realistic human face"  # Training prompt

# Training subset (use first N images to avoid memory issues)
MAX_IMAGES = 500  # Adjust based on your GPU memory

# Training params
NUM_EPOCHS = 5
BATCH_SIZE = 1
LEARNING_RATE = 1e-4
LORA_RANK = 16
IMAGE_SIZE = 512

# ============ DEVICE SETUP ============
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32
print(f"Using device: {device}")

# ============ CUSTOM DATASET ============
class CustomImageDataset(Dataset):
    def __init__(self, folder_path, size=512, max_images=None):
        self.folder_path = folder_path
        self.size = size
        self.images = [
            os.path.join(folder_path, f) 
            for f in os.listdir(folder_path) 
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))
        ]
        # Limit images to prevent memory issues
        if max_images:
            self.images = self.images[:max_images]
        print(f"Found {len(self.images)} images in {folder_path}")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image_path = self.images[idx]
        image = Image.open(image_path).convert("RGB")
        image = image.resize((self.size, self.size), Image.LANCZOS)
        
        # Convert to tensor and normalize to [-1, 1]
        import torchvision.transforms as T
        transform = T.Compose([
            T.ToTensor(),
            T.Normalize([0.5], [0.5])
        ])
        return transform(image)

# ============ LOAD MODEL ============
print("Loading Stable Diffusion model...")
pipe = StableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=dtype,
    safety_checker=None
)
pipe.to(device)

# Get components
vae = pipe.vae
unet = pipe.unet
text_encoder = pipe.text_encoder
tokenizer = pipe.tokenizer
noise_scheduler = DDPMScheduler.from_pretrained(MODEL_ID, subfolder="scheduler")

# Freeze VAE and text encoder
vae.requires_grad_(False)
text_encoder.requires_grad_(False)

# ============ ADD LORA LAYERS ============
from peft import LoraConfig, get_peft_model

lora_config = LoraConfig(
    r=LORA_RANK,
    lora_alpha=LORA_RANK * 2,
    init_lora_weights="gaussian",
    target_modules=["to_k", "to_q", "to_v", "to_out.0"],
)

unet = get_peft_model(unet, lora_config)
unet.print_trainable_parameters()

# ============ PREPARE DATASET ============
dataset = CustomImageDataset(DATASET_PATH, size=IMAGE_SIZE, max_images=MAX_IMAGES)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# ============ OPTIMIZER ============
optimizer = torch.optim.AdamW(unet.parameters(), lr=LEARNING_RATE)

# ============ ENCODE PROMPT ============
def encode_prompt(prompt):
    text_inputs = tokenizer(
        prompt,
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt"
    )
    text_embeddings = text_encoder(text_inputs.input_ids.to(device))[0]
    return text_embeddings

prompt_embeds = encode_prompt(INSTANCE_PROMPT)

# ============ TRAINING LOOP ============
print(f"\n🚀 Starting LoRA Training...")
print(f"   Epochs: {NUM_EPOCHS}")
print(f"   Images: {len(dataset)}")
print(f"   LoRA Rank: {LORA_RANK}")
print(f"   Prompt: {INSTANCE_PROMPT}\n")

unet.train()

for epoch in range(NUM_EPOCHS):
    epoch_loss = 0
    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}")
    
    for batch in progress_bar:
        images = batch.to(device, dtype=dtype)
        
        # Encode images to latent space
        with torch.no_grad():
            latents = vae.encode(images).latent_dist.sample()
            latents = latents * vae.config.scaling_factor
        
        # Sample noise
        noise = torch.randn_like(latents)
        timesteps = torch.randint(
            0, noise_scheduler.config.num_train_timesteps,
            (latents.shape[0],), device=device
        ).long()
        
        # Add noise to latents
        noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
        
        # Expand prompt embeddings for batch
        encoder_hidden_states = prompt_embeds.repeat(latents.shape[0], 1, 1)
        
        # Predict noise
        noise_pred = unet(
            noisy_latents,
            timesteps,
            encoder_hidden_states=encoder_hidden_states
        ).sample
        
        # Calculate loss
        loss = F.mse_loss(noise_pred, noise)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        epoch_loss += loss.item()
        progress_bar.set_postfix({"loss": loss.item()})
    
    avg_loss = epoch_loss / len(dataloader)
    print(f"Epoch {epoch+1} - Average Loss: {avg_loss:.4f}")

# ============ SAVE MODEL ============
print(f"\n💾 Saving LoRA weights to {OUTPUT_DIR}...")
os.makedirs(OUTPUT_DIR, exist_ok=True)
unet.save_pretrained(OUTPUT_DIR)

print("\n✅ Training Complete!")
print(f"   Model saved to: {OUTPUT_DIR}")
print(f"   Use 'use_lora.py' to generate images with your trained model")
