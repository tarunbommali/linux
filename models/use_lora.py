"""
Use Trained LoRA Model for Image Generation
Generates images using your fine-tuned Stable Diffusion model
"""

import torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
from PIL import Image
import os
from datetime import datetime

# ============ CONFIGURATION ============
MODEL_ID = "runwayml/stable-diffusion-v1-5"
LORA_WEIGHTS_PATH = "./trained_lora"
OUTPUT_DIR = "./generated_images"

# Generation params
DEFAULT_STEPS = 30
DEFAULT_GUIDANCE = 7.5
DEFAULT_SIZE = 512

# ============ DEVICE SETUP ============
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32
print(f"🖥️  Using device: {device}")

# ============ LOAD MODEL ============
print("📦 Loading Stable Diffusion...")
pipe = StableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=dtype,
    safety_checker=None
)

# Use faster scheduler
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

# Load LoRA weights
print(f"🔧 Loading LoRA weights from {LORA_WEIGHTS_PATH}...")
try:
    pipe.unet.load_adapter(LORA_WEIGHTS_PATH)
    print("✅ LoRA weights loaded successfully!")
except Exception as e:
    print(f"⚠️  Could not load LoRA weights: {e}")
    print("   Continuing with base model...")

pipe.to(device)

# Enable memory optimizations
if device == "cuda":
    pipe.enable_attention_slicing()
    try:
        pipe.enable_xformers_memory_efficient_attention()
        print("✅ xformers enabled for faster generation")
    except:
        pass

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============ GENERATION FUNCTION ============
def generate_image(
    prompt: str,
    negative_prompt: str = "blurry, bad quality, distorted, ugly",
    num_steps: int = DEFAULT_STEPS,
    guidance_scale: float = DEFAULT_GUIDANCE,
    width: int = DEFAULT_SIZE,
    height: int = DEFAULT_SIZE,
    seed: int = None
):
    """Generate an image from a text prompt."""
    
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)
    else:
        generator = None
    
    print(f"\n🎨 Generating: '{prompt}'")
    print(f"   Steps: {num_steps}, Guidance: {guidance_scale}, Size: {width}x{height}")
    
    image = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=num_steps,
        guidance_scale=guidance_scale,
        width=width,
        height=height,
        generator=generator
    ).images[0]
    
    # Save with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{OUTPUT_DIR}/generated_{timestamp}.png"
    image.save(filename)
    print(f"💾 Saved to: {filename}")
    
    return image, filename

# ============ BATCH GENERATION ============
def generate_batch(prompt: str, count: int = 4, **kwargs):
    """Generate multiple images from a prompt."""
    images = []
    for i in range(count):
        print(f"\n--- Image {i+1}/{count} ---")
        img, path = generate_image(prompt, seed=i, **kwargs)
        images.append((img, path))
    return images

# ============ INTERACTIVE MODE ============
def interactive_mode():
    """Run interactive prompt-based generation."""
    print("\n" + "="*50)
    print("🎨 LoRA Image Generator - Interactive Mode")
    print("="*50)
    print("Commands:")
    print("  'quit' - Exit")
    print("  'batch N' - Generate N images")
    print("  'steps N' - Set inference steps")
    print("  'guidance N' - Set guidance scale")
    print("="*50 + "\n")
    
    steps = DEFAULT_STEPS
    guidance = DEFAULT_GUIDANCE
    
    while True:
        try:
            user_input = input("\n📝 Enter prompt (or command): ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() == 'quit':
                print("👋 Goodbye!")
                break
            
            if user_input.lower().startswith('batch '):
                try:
                    count = int(user_input.split()[1])
                    prompt = input("   Enter prompt for batch: ").strip()
                    generate_batch(prompt, count, num_steps=steps, guidance_scale=guidance)
                except ValueError:
                    print("❌ Invalid batch count")
                continue
            
            if user_input.lower().startswith('steps '):
                try:
                    steps = int(user_input.split()[1])
                    print(f"✅ Steps set to {steps}")
                except ValueError:
                    print("❌ Invalid steps value")
                continue
            
            if user_input.lower().startswith('guidance '):
                try:
                    guidance = float(user_input.split()[1])
                    print(f"✅ Guidance set to {guidance}")
                except ValueError:
                    print("❌ Invalid guidance value")
                continue
            
            # Regular prompt - generate image
            generate_image(user_input, num_steps=steps, guidance_scale=guidance)
            
        except KeyboardInterrupt:
            print("\n👋 Interrupted. Goodbye!")
            break

# ============ MAIN ============
if __name__ == "__main__":
    print("\n" + "="*50)
    print("🚀 LoRA Model Ready!")
    print("="*50)
    
    # Example generation
    print("\n📌 Example prompts for your trained model:")
    print("   'a photo of sks person wearing sunglasses'")
    print("   'a photo of sks person in a futuristic city'")
    print("   'portrait of sks person, oil painting style'")
    
    # Start interactive mode
    interactive_mode()
