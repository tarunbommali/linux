"""
Gradio Web UI for LoRA Image Generation
A user-friendly interface to generate images with your trained model
"""

import torch
import gradio as gr
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
import os
from datetime import datetime

# ============ CONFIGURATION ============
MODEL_ID = "runwayml/stable-diffusion-v1-5"
LORA_WEIGHTS_PATH = "./trained_lora"
OUTPUT_DIR = "./generated_images"

# ============ DEVICE SETUP ============
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

# ============ LOAD MODEL ============
print("📦 Loading model...")
pipe = StableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=dtype,
    safety_checker=None
)
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

# Try to load LoRA weights
lora_loaded = False
if os.path.exists(LORA_WEIGHTS_PATH):
    try:
        pipe.unet.load_adapter(LORA_WEIGHTS_PATH)
        lora_loaded = True
        print("✅ LoRA weights loaded!")
    except Exception as e:
        print(f"⚠️  LoRA load failed: {e}")

pipe.to(device)

if device == "cuda":
    pipe.enable_attention_slicing()

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============ PROMPT ENHANCEMENT ============
def enhance_prompt(prompt: str, style: str) -> str:
    """Add style modifiers to prompt."""
    styles = {
        "None": "",
        "Cinematic": ", cinematic lighting, dramatic, movie scene, 8k",
        "Anime": ", anime style, vibrant colors, studio ghibli",
        "Photorealistic": ", photorealistic, ultra detailed, DSLR photo, sharp focus",
        "Oil Painting": ", oil painting, artistic, brushstrokes, classical art",
        "Digital Art": ", digital art, concept art, artstation, trending",
        "Portrait": ", portrait photography, professional headshot, soft lighting",
    }
    return prompt + styles.get(style, "")

# ============ GENERATION FUNCTION ============
def generate(
    prompt: str,
    negative_prompt: str,
    style: str,
    steps: int,
    guidance: float,
    width: int,
    height: int,
    seed: int,
    num_images: int
):
    """Generate images from prompt."""
    
    # Enhance prompt with style
    enhanced_prompt = enhance_prompt(prompt, style)
    
    # Set seed
    if seed == -1:
        seed = torch.randint(0, 2**32, (1,)).item()
    generator = torch.Generator(device=device).manual_seed(seed)
    
    # Generate
    images = pipe(
        prompt=enhanced_prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=steps,
        guidance_scale=guidance,
        width=width,
        height=height,
        generator=generator,
        num_images_per_prompt=num_images
    ).images
    
    # Save images
    saved_paths = []
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for i, img in enumerate(images):
        path = f"{OUTPUT_DIR}/gen_{timestamp}_{i}.png"
        img.save(path)
        saved_paths.append(path)
    
    info = f"✅ Generated {len(images)} image(s)\n"
    info += f"📌 Seed: {seed}\n"
    info += f"💾 Saved to: {OUTPUT_DIR}"
    
    return images, info, seed

# ============ GRADIO UI ============
with gr.Blocks(title="🎨 LoRA Image Generator", theme=gr.themes.Soft()) as ui:
    gr.Markdown("""
    # 🎨 LoRA Stable Diffusion Generator
    Generate images using your fine-tuned model!
    """)
    
    with gr.Row():
        with gr.Column(scale=2):
            prompt = gr.Textbox(
                label="✏️ Prompt",
                placeholder="a photo of sks person wearing sunglasses in a cyberpunk city",
                lines=3
            )
            negative_prompt = gr.Textbox(
                label="❌ Negative Prompt",
                value="blurry, bad quality, distorted, ugly, deformed",
                lines=2
            )
            
            with gr.Row():
                style = gr.Dropdown(
                    label="🎭 Style",
                    choices=["None", "Cinematic", "Anime", "Photorealistic", 
                             "Oil Painting", "Digital Art", "Portrait"],
                    value="None"
                )
                num_images = gr.Slider(1, 4, value=1, step=1, label="🖼️ Images")
            
            with gr.Row():
                steps = gr.Slider(10, 50, value=30, step=5, label="🔄 Steps")
                guidance = gr.Slider(1, 20, value=7.5, step=0.5, label="🎯 Guidance")
            
            with gr.Row():
                width = gr.Slider(256, 768, value=512, step=64, label="📏 Width")
                height = gr.Slider(256, 768, value=512, step=64, label="📐 Height")
            
            seed = gr.Number(label="🎲 Seed (-1 = random)", value=-1)
            
            generate_btn = gr.Button("🚀 Generate", variant="primary", size="lg")
        
        with gr.Column(scale=3):
            gallery = gr.Gallery(label="Generated Images", columns=2, height=500)
            info_box = gr.Textbox(label="ℹ️ Info", interactive=False)
            used_seed = gr.Number(label="Used Seed", interactive=False)
    
    # Connect button
    generate_btn.click(
        fn=generate,
        inputs=[prompt, negative_prompt, style, steps, guidance, 
                width, height, seed, num_images],
        outputs=[gallery, info_box, used_seed]
    )
    
    # Examples
    gr.Examples(
        examples=[
            ["a photo of sks person wearing sunglasses", "blurry, ugly", "Cinematic"],
            ["portrait of sks person smiling", "blurry, ugly", "Portrait"],
            ["sks person in a fantasy forest", "blurry, ugly", "Digital Art"],
            ["sks person as anime character", "blurry, ugly", "Anime"],
        ],
        inputs=[prompt, negative_prompt, style]
    )
    
    # Footer
    gr.Markdown(f"""
    ---
    **Status:** {'✅ LoRA Loaded' if lora_loaded else '⚠️ Using Base Model'} | 
    **Device:** {device.upper()} | 
    **Model:** {MODEL_ID}
    """)

# ============ LAUNCH ============
if __name__ == "__main__":
    print("\n🚀 Launching Gradio UI...")
    ui.launch(share=False, server_name="0.0.0.0", server_port=7860)
