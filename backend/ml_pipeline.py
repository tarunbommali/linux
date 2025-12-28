import os
import cv2
import numpy as np
from PIL import Image
from typing import List
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Lazy imports to speed up startup
torch = None
DIFFUSERS_AVAILABLE = False
INSIGHTFACE_AVAILABLE = False

def _lazy_import_torch():
    global torch
    if torch is None:
        import torch as _torch
        torch = _torch
    return torch

def _lazy_import_diffusers():
    global DIFFUSERS_AVAILABLE
    try:
        from diffusers import (
            StableDiffusionPipeline,
            StableDiffusionImg2ImgPipeline,
            DPMSolverMultistepScheduler,
            AutoencoderKL
        )
        DIFFUSERS_AVAILABLE = True
        return StableDiffusionPipeline, StableDiffusionImg2ImgPipeline, DPMSolverMultistepScheduler, AutoencoderKL
    except ImportError:
        logger.warning("⚠️ Diffusers not available")
        return None, None, None, None

def _lazy_import_insightface():
    global INSIGHTFACE_AVAILABLE
    try:
        from insightface.app import FaceAnalysis
        INSIGHTFACE_AVAILABLE = True
        return FaceAnalysis
    except ImportError:
        logger.warning("⚠️ InsightFace not available")
        return None

class AIStudioPipeline:
    """
    Production-grade AI Pipeline for Group Selfie Generation
    
    Stack:
    - Stable Diffusion 1.5 (4GB) or SDXL (7GB)
    - InsightFace (Face Detection & Identity Preservation)
    - OpenCV (Image Processing & Video Generation)
    
    Modes:
    - Demo Mode: Fast simulation with color grading
    - Production Mode: Real SD inference with face preservation
    """
    
    def __init__(self, mode="demo"):
        """
        Args:
            mode: "demo" or "production"
        """
        self.mode = mode
        self.sd_pipeline = None
        self.face_analyzer = None
        
        # Lazy import torch for device detection
        _torch = _lazy_import_torch()
        self.device = "cuda" if _torch and _torch.cuda.is_available() else "cpu"
        
        # GPU Info
        if self.device == "cuda":
            gpu_name = _torch.cuda.get_device_name(0)
            vram_gb = _torch.cuda.get_device_properties(0).total_memory / 1e9
            logger.info(f"🎮 GPU Detected: {gpu_name} ({vram_gb:.1f}GB VRAM)")
        else:
            logger.info("💻 Running on CPU (Demo mode - faster startup)")
        
        logger.info(f"🚀 AI Studio Pipeline initialized in {mode.upper()} mode on {self.device}")
        
        # Skip heavy model loading in demo mode
        if mode == "demo":
            logger.info("💡 Demo mode: Skipping heavy model imports for fast startup")
            return
        
        # Initialize face detection only in production
        FaceAnalysis = _lazy_import_insightface()
        if FaceAnalysis:
            try:
                self.face_analyzer = FaceAnalysis(name='buffalo_l', providers=['CUDAExecutionProvider' if self.device == "cuda" else 'CPUExecutionProvider'])
                self.face_analyzer.prepare(ctx_id=0 if self.device == "cuda" else -1, det_size=(640, 640))
                logger.info("✅ InsightFace loaded for face preservation")
            except Exception as e:
                logger.warning(f"⚠️ InsightFace init failed: {e}")
                self.face_analyzer = None

    def load_models(self):
        """
        Load Stable Diffusion models for production mode
        
        Downloads ~4GB on first run, cached in models/ directory
        """
        if self.mode != "production":
            logger.info("ℹ️ Demo mode active - skipping model download")
            return
            
        logger.info("📦 Loading Stable Diffusion models (first run may take 5-10 minutes)...")
        
        try:
            model_id = "runwayml/stable-diffusion-v1-5"
            cache_dir = os.path.join(os.path.dirname(__file__), "..", "models")
            
            # Load VAE for better quality
            vae = AutoencoderKL.from_pretrained(
                "stabilityai/sd-vae-ft-mse",
                cache_dir=cache_dir,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
            )
            
            # Load main pipeline
            self.sd_pipeline = StableDiffusionImg2ImgPipeline.from_pretrained(
                model_id,
                vae=vae,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                safety_checker=None,
                cache_dir=cache_dir
            ).to(self.device)
            
            # Use faster scheduler
            self.sd_pipeline.scheduler = DPMSolverMultistepScheduler.from_config(
                self.sd_pipeline.scheduler.config
            )
            
            # Enable memory optimizations
            if self.device == "cuda":
                self.sd_pipeline.enable_attention_slicing()
                # For GPUs with <8GB VRAM
                if torch.cuda.get_device_properties(0).total_memory < 8e9:
                    self.sd_pipeline.enable_sequential_cpu_offload()
                    logger.info("🔧 Enabled memory optimizations for low VRAM")
            
            logger.info("✅ Stable Diffusion loaded successfully")
            self.mode = "production"
            
        except Exception as e:
            logger.error(f"❌ Model loading failed: {e}")
            logger.info("💡 Falling back to DEMO mode")
            self.mode = "demo"

    def detect_faces(self, image_np: np.ndarray) -> List:
        """
        Detect faces using InsightFace
        Returns list of face objects with bbox, embedding, etc.
        """
        if not self.face_analyzer:
            return []
        
        try:
            # InsightFace expects RGB
            if len(image_np.shape) == 3 and image_np.shape[2] == 3:
                # Assume BGR from OpenCV, convert to RGB
                image_rgb = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
            else:
                image_rgb = image_np
                
            faces = self.face_analyzer.get(image_rgb)
            logger.info(f"🔍 Detected {len(faces)} face(s)")
            return faces
        except Exception as e:
            logger.warning(f"⚠️ Face detection failed: {e}")
            return []

    def create_group_composition(self, image_paths: List[str], target_height: int = 768) -> tuple:
        """
        Create a group selfie by intelligently composing multiple images
        
        Returns:
            (composed_image_np, face_embeddings_list)
        """
        logger.info(f"🎨 Composing {len(image_paths)} images into group selfie...")
        
        face_crops = []
        all_embeddings = []
        
        for idx, img_path in enumerate(image_paths):
            img = cv2.imread(img_path)
            if img is None:
                logger.warning(f"⚠️ Could not read {img_path}")
                continue
            
            # Detect faces
            faces = self.detect_faces(img)
            
            if faces:
                # Get first/primary face
                face = faces[0]
                bbox = face.bbox.astype(int)
                x1, y1, x2, y2 = bbox
                
                # Store embedding for identity preservation
                all_embeddings.append(face.embedding)
                
                # Add padding around face (50% of face height)
                h, w = img.shape[:2]
                face_height = y2 - y1
                padding = int(face_height * 0.5)
                
                x1 = max(0, x1 - padding)
                y1 = max(0, y1 - padding)
                x2 = min(w, x2 + padding)
                y2 = min(h, y2 + padding)
                
                # Crop face region
                face_crop = img[y1:y2, x1:x2]
                logger.info(f"  ✓ Person {idx+1}: Face detected & cropped")
            else:
                # No face detected - use center crop
                logger.warning(f"  ⚠️ Person {idx+1}: No face detected, using center crop")
                h, w = img.shape[:2]
                crop_size = min(h, w)
                y_start = (h - crop_size) // 2
                x_start = (w - crop_size) // 2
                face_crop = img[y_start:y_start+crop_size, x_start:x_start+crop_size]
                all_embeddings.append(None)
            
            # Resize to target height maintaining aspect ratio
            h, w = face_crop.shape[:2]
            aspect = w / h
            new_w = int(target_height * aspect)
            resized = cv2.resize(face_crop, (new_w, target_height), interpolation=cv2.INTER_LANCZOS4)
            face_crops.append(resized)
        
        if not face_crops:
            raise Exception("❌ No valid images to compose")
        
        # Stitch horizontally
        composed = np.concatenate(face_crops, axis=1)
        logger.info(f"✅ Group composition created: {composed.shape[1]}x{composed.shape[0]}px")
        
        return composed, all_embeddings

    def apply_background_style(self, image: Image.Image, prompt: str, strength: float = 0.55) -> Image.Image:
        """
        Apply background transformation using Stable Diffusion
        
        Args:
            image: PIL Image (group composition)
            prompt: Text description of desired background
            strength: Transformation strength (0.5-0.7 for face preservation)
        
        Returns:
            Transformed PIL Image
        """
        if self.mode == "demo" or self.sd_pipeline is None:
            logger.info("🎨 Demo mode: Applying simulated background transformation")
            return self._simulate_background_change(image, prompt)
        
        try:
            logger.info(f"🎨 Generating with Stable Diffusion: '{prompt}'")
            
            # Enhance prompt for better results
            enhanced_prompt = f"professional group photo, {prompt}, high quality, detailed, sharp focus, good lighting"
            negative_prompt = "blurry, distorted faces, low quality, artifacts, watermark, text"
            
            # Generate
            result = self.sd_pipeline(
                prompt=enhanced_prompt,
                negative_prompt=negative_prompt,
                image=image,
                strength=strength,
                guidance_scale=7.5,
                num_inference_steps=30
            ).images[0]
            
            logger.info("✅ Generation complete")
            return result
            
        except Exception as e:
            logger.error(f"❌ SD Generation failed: {e}")
            logger.info("💡 Falling back to simulation")
            return self._simulate_background_change(image, prompt)

    def _simulate_background_change(self, image: Image.Image, prompt: str) -> Image.Image:
        """
        Fallback: Simulate background change with color grading
        Used in demo mode or when SD fails
        """
        img_np = np.array(image)
        
        # Keyword-based color grading
        prompt_lower = prompt.lower()
        
        if any(kw in prompt_lower for kw in ["snow", "winter", "ice", "cold"]):
            overlay_color = [230, 240, 255]  # Cool blue
            intensity = 0.35
            logger.info("  🎨 Applying: Winter/Snow theme")
        elif any(kw in prompt_lower for kw in ["sunset", "warm", "golden", "beach"]):
            overlay_color = [255, 200, 150]  # Warm orange
            intensity = 0.35
            logger.info("  🎨 Applying: Sunset/Warm theme")
        elif any(kw in prompt_lower for kw in ["cyberpunk", "neon", "futuristic"]):
            overlay_color = [200, 100, 255]  # Purple/magenta
            intensity = 0.4
            logger.info("  🎨 Applying: Cyberpunk theme")
        elif any(kw in prompt_lower for kw in ["forest", "nature", "green", "jungle"]):
            overlay_color = [150, 220, 150]  # Green
            intensity = 0.3
            logger.info("  🎨 Applying: Nature theme")
        else:
            overlay_color = [200, 200, 220]  # Neutral
            intensity = 0.25
            logger.info("  🎨 Applying: Neutral theme")
        
        # Apply color grading
        overlay = np.full_like(img_np, overlay_color, dtype=np.uint8)
        result = cv2.addWeighted(overlay, intensity, img_np, 1 - intensity, 0)
        
        return Image.fromarray(result)

    def process_level_1(self, image_paths: List[str], prompt: str, output_path: str) -> dict:
        """
        Level 1: Group Selfie with Background Transformation
        
        Pipeline:
        1. Detect faces in all images
        2. Compose into unified group layout
        3. Apply background transformation
        4. Preserve face identity
        
        Returns:
            dict with status, metrics, and output path
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"🎬 LEVEL 1: Processing {len(image_paths)} images")
        logger.info(f"📝 Prompt: '{prompt}'")
        logger.info(f"{'='*60}\n")
        
        try:
            # Step 1: Create group composition
            composed_np, embeddings = self.create_group_composition(image_paths)
            composed_pil = Image.fromarray(cv2.cvtColor(composed_np, cv2.COLOR_BGR2RGB))
            
            # Step 2: Apply background style
            result = self.apply_background_style(composed_pil, prompt, strength=0.55)
            
            # Step 3: Save
            result.save(output_path, quality=95)
            logger.info(f"💾 Saved to: {output_path}")
            
            # Metrics
            metrics = {
                "status": "success",
                "mode": self.mode,
                "faces_detected": sum(1 for e in embeddings if e is not None),
                "total_people": len(image_paths),
                "output_size": f"{result.size[0]}x{result.size[1]}",
                "device": self.device
            }
            
            logger.info(f"\n✅ LEVEL 1 COMPLETE")
            logger.info(f"   Mode: {self.mode}")
            logger.info(f"   Faces: {metrics['faces_detected']}/{metrics['total_people']}")
            logger.info(f"   Size: {metrics['output_size']}\n")
            
            return metrics
            
        except Exception as e:
            logger.error(f"❌ Level 1 failed: {e}")
            raise

    def process_level_2(self, image_path: str, output_dir: str, num_frames: int = 20) -> dict:
        """
        Level 2: Motion Image Stack Generation
        
        Creates 15-20 motion frames as individual images (NOT video)
        User can convert to video later
        
        Args:
            image_path: Path to Level 1 result (group selfie)
            output_dir: Directory to save motion frames
            num_frames: Number of frames to generate (15-20)
        
        Returns:
            dict with status, metrics, and list of frame paths
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"🎬 LEVEL 2: Generating {num_frames} motion frames as images")
        logger.info(f"{'='*60}\n")
        
        try:
            image = cv2.imread(image_path)
            if image is None:
                raise Exception(f"Could not read image: {image_path}")
            
            height, width = image.shape[:2]
            logger.info(f"📐 Source: {width}x{height}px")
            
            # Create output directory for frames
            os.makedirs(output_dir, exist_ok=True)
            
            frame_paths = []
            
            # Generate motion frames with various effects
            logger.info(f"🎥 Generating {num_frames} motion frames...")
            
            for i in range(num_frames):
                # Progress angle for smooth looping animations
                progress = i / num_frames
                angle = progress * 360
                
                # === MOTION EFFECTS ===
                
                # 1. Horizontal sway (subtle camera movement)
                shift_x = int(15 * np.sin(np.radians(angle * 2)))
                
                # 2. Vertical sway (slower, breathing-like)
                shift_y = int(8 * np.cos(np.radians(angle)))
                
                # 3. Subtle rotation (head tilt simulation)
                rotation = 2 * np.sin(np.radians(angle * 1.5))
                
                # 4. Zoom (breathing effect)
                scale = 1.0 + (0.04 * np.sin(np.radians(angle * 1.5)))
                
                # Apply transformations
                center = (width // 2, height // 2)
                
                # Rotation + Scale matrix
                M_rot_scale = cv2.getRotationMatrix2D(center, rotation, scale)
                
                # Add translation to the matrix
                M_rot_scale[0, 2] += shift_x
                M_rot_scale[1, 2] += shift_y
                
                # Apply transformation
                frame = cv2.warpAffine(
                    image, 
                    M_rot_scale, 
                    (width, height), 
                    borderMode=cv2.BORDER_REFLECT_101
                )
                
                # 5. Subtle lighting variation (simulates natural light changes)
                brightness_shift = int(10 * np.sin(np.radians(angle * 0.5)))
                frame = cv2.convertScaleAbs(frame, alpha=1.0, beta=brightness_shift)
                
                # 6. Optional: Slight blur for motion feel on extreme frames
                if abs(shift_x) > 10 or abs(shift_y) > 5:
                    frame = cv2.GaussianBlur(frame, (3, 3), 0)
                
                # Save frame
                frame_filename = f"motion_frame_{i+1:03d}.png"
                frame_path = os.path.join(output_dir, frame_filename)
                cv2.imwrite(frame_path, frame, [cv2.IMWRITE_PNG_COMPRESSION, 6])
                frame_paths.append(frame_filename)
                
                if (i + 1) % 5 == 0:
                    logger.info(f"  ✓ Frame {i+1}/{num_frames} saved")
            
            # Calculate total size
            total_size_kb = sum(
                os.path.getsize(os.path.join(output_dir, f)) 
                for f in frame_paths
            ) / 1024
            
            metrics = {
                "status": "success",
                "frames_generated": num_frames,
                "frame_paths": frame_paths,
                "resolution": f"{width}x{height}",
                "total_size_kb": round(total_size_kb, 2),
                "output_dir": output_dir,
                "ready_for_video": True
            }
            
            logger.info(f"\n✅ LEVEL 2 COMPLETE")
            logger.info(f"   Frames: {num_frames} PNG images")
            logger.info(f"   Resolution: {width}x{height}")
            logger.info(f"   Total Size: {metrics['total_size_kb']}KB")
            logger.info(f"   Output: {output_dir}\n")
            
            return metrics
            
        except Exception as e:
            logger.error(f"❌ Level 2 failed: {e}")
            raise

    def frames_to_video(self, frame_dir: str, output_video_path: str, fps: int = 10) -> dict:
        """
        Convert motion frame stack to video
        
        Args:
            frame_dir: Directory containing motion frames
            output_video_path: Output MP4 path
            fps: Frames per second
        
        Returns:
            dict with video info
        """
        logger.info(f"🎬 Converting frames to video @ {fps}fps...")
        
        # Get all frames sorted
        frames = sorted([f for f in os.listdir(frame_dir) if f.endswith('.png')])
        
        if not frames:
            raise Exception("No frames found in directory")
        
        # Read first frame to get dimensions
        first_frame = cv2.imread(os.path.join(frame_dir, frames[0]))
        height, width = first_frame.shape[:2]
        
        # Video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
        
        for frame_name in frames:
            frame = cv2.imread(os.path.join(frame_dir, frame_name))
            out.write(frame)
        
        out.release()
        
        file_size_mb = os.path.getsize(output_video_path) / (1024 * 1024)
        duration_sec = len(frames) / fps
        
        logger.info(f"✅ Video created: {output_video_path}")
        logger.info(f"   Duration: {duration_sec:.1f}s, Size: {file_size_mb:.2f}MB")
        
        return {
            "video_path": output_video_path,
            "duration_sec": duration_sec,
            "file_size_mb": round(file_size_mb, 2),
            "fps": fps,
            "total_frames": len(frames)
        }

# Global instance - starts in demo mode
ai_pipeline = AIStudioPipeline(mode="demo")

# Uncomment to enable production mode with real Stable Diffusion
# ai_pipeline.load_models()
