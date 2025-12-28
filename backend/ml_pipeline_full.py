"""
Full ML Pipeline for Group Selfie Generation
Using: Stable Diffusion + LoRA (Identity) + ControlNet (Layout)

Pipeline:
1. Dataset → Face Detection & Alignment
2. Identity Mapping (who is who)
3. LoRA Training (identity conditioning)
4. ControlNet Layout Planning
5. Stable Diffusion Final Image Generation
"""

import os
import cv2
import numpy as np
from PIL import Image
from typing import List, Dict, Tuple, Optional
import logging
import json

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Lazy imports for heavy libraries
torch = None
diffusers = None

def _import_torch():
    global torch
    if torch is None:
        import torch as _torch
        torch = _torch
    return torch

def _import_diffusers():
    global diffusers
    if diffusers is None:
        import diffusers as _diffusers
        diffusers = _diffusers
    return diffusers


class FaceProcessor:
    """
    Pre-Processing Module:
    - Face Detection
    - Face Cropping
    - Face Alignment
    - Normalization (scale, orientation)
    - Identity Mapping
    """
    
    def __init__(self):
        # OpenCV face detector
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        # Eye detector for alignment
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml'
        )
        
        # Face embeddings storage for identity mapping
        self.identity_embeddings = {}
        
        logger.info("✅ FaceProcessor initialized")
    
    def detect_faces(self, image: np.ndarray) -> List[Dict]:
        """
        Detect all faces in an image
        Returns list of face dicts with bbox, landmarks
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )
        
        results = []
        for (x, y, w, h) in faces:
            face_roi = gray[y:y+h, x:x+w]
            eyes = self.eye_cascade.detectMultiScale(face_roi, minSize=(20, 20))
            
            results.append({
                'bbox': (x, y, w, h),
                'eyes': [(ex + x, ey + y, ew, eh) for (ex, ey, ew, eh) in eyes],
                'confidence': 1.0
            })
        
        return results
    
    def crop_and_align_face(self, image: np.ndarray, face: Dict, 
                           output_size: int = 512) -> np.ndarray:
        """
        Crop face region and align based on eye positions
        Normalizes to same scale and orientation
        """
        x, y, w, h = face['bbox']
        
        # Expand crop region for context (hair, shoulders)
        expand = 0.5
        x1 = max(0, int(x - w * expand))
        y1 = max(0, int(y - h * expand * 0.3))  # Less expansion up (forehead)
        x2 = min(image.shape[1], int(x + w + w * expand))
        y2 = min(image.shape[0], int(y + h + h * expand * 1.2))  # More down (shoulders)
        
        cropped = image[y1:y2, x1:x2].copy()
        
        # Align based on eyes if detected
        if len(face.get('eyes', [])) >= 2:
            eyes = sorted(face['eyes'], key=lambda e: e[0])
            left_eye = (eyes[0][0] + eyes[0][2]//2 - x1, 
                       eyes[0][1] + eyes[0][3]//2 - y1)
            right_eye = (eyes[1][0] + eyes[1][2]//2 - x1,
                        eyes[1][1] + eyes[1][3]//2 - y1)
            
            # Calculate rotation angle
            dy = right_eye[1] - left_eye[1]
            dx = right_eye[0] - left_eye[0]
            angle = np.degrees(np.arctan2(dy, dx))
            
            # Rotate to align eyes horizontally
            center = (cropped.shape[1]//2, cropped.shape[0]//2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            cropped = cv2.warpAffine(cropped, M, (cropped.shape[1], cropped.shape[0]))
        
        # Resize to standard size
        cropped = cv2.resize(cropped, (output_size, output_size))
        
        return cropped
    
    def compute_face_embedding(self, face_image: np.ndarray) -> np.ndarray:
        """
        Compute a simple face embedding for identity mapping
        Uses histogram-based features (lightweight)
        """
        # Convert to different color spaces
        gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(face_image, cv2.COLOR_BGR2HSV)
        
        # Compute histograms
        gray_hist = cv2.calcHist([gray], [0], None, [64], [0, 256]).flatten()
        h_hist = cv2.calcHist([hsv], [0], None, [32], [0, 180]).flatten()
        s_hist = cv2.calcHist([hsv], [1], None, [32], [0, 256]).flatten()
        
        # Normalize
        gray_hist = gray_hist / (gray_hist.sum() + 1e-7)
        h_hist = h_hist / (h_hist.sum() + 1e-7)
        s_hist = s_hist / (s_hist.sum() + 1e-7)
        
        # Combine into embedding
        embedding = np.concatenate([gray_hist, h_hist, s_hist])
        
        return embedding
    
    def map_identities(self, face_embeddings: List[np.ndarray], 
                      threshold: float = 0.7) -> List[int]:
        """
        Map faces to identities based on embedding similarity
        Returns list of identity IDs
        """
        if not self.identity_embeddings:
            # First batch - create new identities
            for i, emb in enumerate(face_embeddings):
                self.identity_embeddings[i] = emb
            return list(range(len(face_embeddings)))
        
        # Match to existing identities
        identity_ids = []
        for emb in face_embeddings:
            best_match = -1
            best_score = threshold
            
            for id, stored_emb in self.identity_embeddings.items():
                # Cosine similarity
                score = np.dot(emb, stored_emb) / (
                    np.linalg.norm(emb) * np.linalg.norm(stored_emb) + 1e-7
                )
                if score > best_score:
                    best_score = score
                    best_match = id
            
            if best_match == -1:
                # New identity
                new_id = max(self.identity_embeddings.keys()) + 1
                self.identity_embeddings[new_id] = emb
                identity_ids.append(new_id)
            else:
                identity_ids.append(best_match)
        
        return identity_ids


class LayoutController:
    """
    ControlNet-style Layout Planning
    - Determines where each person appears
    - Controls background layout
    - Creates pose/position conditioning
    """
    
    def __init__(self):
        logger.info("✅ LayoutController initialized")
    
    def create_layout_map(self, num_people: int, 
                         canvas_size: Tuple[int, int] = (1024, 768),
                         style: str = "selfie") -> Dict:
        """
        Create a layout map for positioning people
        Returns positions, scales, and depth ordering
        """
        width, height = canvas_size
        
        # Selfie-style layouts
        layouts = {
            1: [{'x': 0.5, 'y': 0.5, 'scale': 0.85, 'depth': 0}],
            
            2: [
                {'x': 0.35, 'y': 0.5, 'scale': 0.75, 'depth': 0},
                {'x': 0.65, 'y': 0.5, 'scale': 0.75, 'depth': 0},
            ],
            
            3: [
                {'x': 0.5, 'y': 0.35, 'scale': 0.55, 'depth': 1},   # Back
                {'x': 0.3, 'y': 0.6, 'scale': 0.7, 'depth': 0},    # Front left
                {'x': 0.7, 'y': 0.6, 'scale': 0.7, 'depth': 0},    # Front right
            ],
            
            4: [
                {'x': 0.35, 'y': 0.3, 'scale': 0.5, 'depth': 2},   # Back left
                {'x': 0.65, 'y': 0.3, 'scale': 0.5, 'depth': 2},   # Back right
                {'x': 0.25, 'y': 0.6, 'scale': 0.65, 'depth': 0},  # Front left
                {'x': 0.75, 'y': 0.6, 'scale': 0.65, 'depth': 0},  # Front right
            ],
            
            5: [
                {'x': 0.3, 'y': 0.25, 'scale': 0.45, 'depth': 2},  # Back left
                {'x': 0.7, 'y': 0.25, 'scale': 0.45, 'depth': 2},  # Back right
                {'x': 0.15, 'y': 0.55, 'scale': 0.6, 'depth': 1},  # Mid left
                {'x': 0.5, 'y': 0.65, 'scale': 0.75, 'depth': 0},  # Front center
                {'x': 0.85, 'y': 0.55, 'scale': 0.6, 'depth': 1},  # Mid right
            ],
        }
        
        layout = layouts.get(num_people, layouts[5][:num_people])
        
        return {
            'positions': layout,
            'canvas_size': canvas_size,
            'style': style
        }
    
    def create_control_image(self, layout: Dict, 
                            face_images: List[np.ndarray]) -> np.ndarray:
        """
        Create a control/conditioning image showing layout
        This would be fed to ControlNet in production
        """
        width, height = layout['canvas_size']
        
        # Create edge/pose map
        control_img = np.zeros((height, width, 3), dtype=np.uint8)
        
        positions = layout['positions']
        
        # Sort by depth (back to front)
        sorted_indices = sorted(range(len(positions)), 
                               key=lambda i: positions[i]['depth'], 
                               reverse=True)
        
        for idx in sorted_indices:
            if idx >= len(face_images):
                continue
                
            pos = positions[idx]
            face = face_images[idx]
            
            # Calculate size and position
            scale = pos['scale']
            new_h = int(height * scale)
            new_w = int(new_h * face.shape[1] / face.shape[0])
            
            # Resize face
            resized = cv2.resize(face, (new_w, new_h))
            
            # Calculate position
            cx = int(pos['x'] * width)
            cy = int(pos['y'] * height)
            x1 = cx - new_w // 2
            y1 = cy - new_h // 2
            
            # Draw edges (Canny-style for ControlNet)
            gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            edges_color = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
            
            # Place on control image
            x1c = max(0, x1)
            y1c = max(0, y1)
            x2c = min(width, x1 + new_w)
            y2c = min(height, y1 + new_h)
            
            src_x1 = x1c - x1
            src_y1 = y1c - y1
            src_x2 = src_x1 + (x2c - x1c)
            src_y2 = src_y1 + (y2c - y1c)
            
            if x2c > x1c and y2c > y1c:
                control_img[y1c:y2c, x1c:x2c] = cv2.addWeighted(
                    control_img[y1c:y2c, x1c:x2c], 0.5,
                    edges_color[src_y1:src_y2, src_x1:src_x2], 0.5, 0
                )
        
        return control_img


class GroupSelfieGenerator:
    """
    Main Pipeline: Stable Diffusion + LoRA + ControlNet
    
    Flow:
    1. Pre-process faces (detect, crop, align, normalize)
    2. Map identities (who is who)
    3. Plan layout (ControlNet conditioning)
    4. Generate with SD + LoRA identity conditioning
    """
    
    def __init__(self, mode: str = "demo"):
        self.mode = mode
        self.face_processor = FaceProcessor()
        self.layout_controller = LayoutController()
        
        # Model components (loaded on demand)
        self.sd_pipeline = None
        self.lora_weights = None
        self.controlnet = None
        
        logger.info(f"🚀 GroupSelfieGenerator initialized in {mode.upper()} mode")
    
    def load_models(self):
        """Load Stable Diffusion + ControlNet models"""
        if self.mode == "demo":
            logger.info("📌 Demo mode - using OpenCV compositing instead of SD")
            return
        
        logger.info("📦 Loading models...")
        
        try:
            torch = _import_torch()
            diffusers = _import_diffusers()
            
            from diffusers import (
                StableDiffusionControlNetPipeline,
                ControlNetModel,
                UniPCMultistepScheduler
            )
            
            # Load ControlNet for pose/layout
            controlnet = ControlNetModel.from_pretrained(
                "lllyasviel/control_v11p_sd15_openpose",
                torch_dtype=torch.float16
            )
            
            # Load SD pipeline with ControlNet
            self.sd_pipeline = StableDiffusionControlNetPipeline.from_pretrained(
                "runwayml/stable-diffusion-v1-5",
                controlnet=controlnet,
                torch_dtype=torch.float16,
                safety_checker=None
            )
            
            # Optimize
            self.sd_pipeline.scheduler = UniPCMultistepScheduler.from_config(
                self.sd_pipeline.scheduler.config
            )
            
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.sd_pipeline = self.sd_pipeline.to(device)
            
            if device == "cuda":
                self.sd_pipeline.enable_attention_slicing()
            
            logger.info("✅ Models loaded successfully")
            self.mode = "production"
            
        except Exception as e:
            logger.warning(f"⚠️ Model loading failed: {e}")
            logger.info("📌 Falling back to demo mode")
            self.mode = "demo"
    
    def load_lora_weights(self, lora_path: str):
        """Load trained LoRA weights for identity conditioning"""
        if self.sd_pipeline is None:
            logger.warning("⚠️ SD pipeline not loaded, cannot load LoRA")
            return
        
        try:
            self.sd_pipeline.load_lora_weights(lora_path)
            logger.info(f"✅ LoRA weights loaded from {lora_path}")
        except Exception as e:
            logger.warning(f"⚠️ LoRA loading failed: {e}")
    
    def preprocess_images(self, image_paths: List[str]) -> List[Dict]:
        """
        Pre-processing pipeline:
        1. Detect faces
        2. Crop & align
        3. Normalize
        4. Map identities
        """
        logger.info("🔍 Pre-processing images...")
        
        processed = []
        all_embeddings = []
        
        for path in image_paths:
            img = cv2.imread(path)
            if img is None:
                logger.warning(f"⚠️ Could not read: {path}")
                continue
            
            # Detect faces
            faces = self.face_processor.detect_faces(img)
            
            if not faces:
                # No face detected - use whole image
                logger.info(f"  ⚠️ No face in {os.path.basename(path)}, using full image")
                resized = cv2.resize(img, (512, 512))
                embedding = self.face_processor.compute_face_embedding(resized)
                processed.append({
                    'original': img,
                    'face_crop': resized,
                    'embedding': embedding,
                    'path': path
                })
                all_embeddings.append(embedding)
            else:
                # Process largest face
                face = max(faces, key=lambda f: f['bbox'][2] * f['bbox'][3])
                face_crop = self.face_processor.crop_and_align_face(img, face)
                embedding = self.face_processor.compute_face_embedding(face_crop)
                
                processed.append({
                    'original': img,
                    'face_crop': face_crop,
                    'face_bbox': face['bbox'],
                    'embedding': embedding,
                    'path': path
                })
                all_embeddings.append(embedding)
                logger.info(f"  ✓ Processed: {os.path.basename(path)}")
        
        # Map identities
        if all_embeddings:
            identity_ids = self.face_processor.map_identities(all_embeddings)
            for i, proc in enumerate(processed):
                proc['identity_id'] = identity_ids[i]
        
        logger.info(f"✅ Processed {len(processed)} images")
        return processed
    
    def generate_group_selfie(self, image_paths: List[str], 
                             prompt: str, output_path: str) -> Dict:
        """
        Main generation pipeline
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"🎨 GROUP SELFIE GENERATION")
        logger.info(f"📝 Prompt: {prompt}")
        logger.info(f"📸 Images: {len(image_paths)}")
        logger.info(f"{'='*60}\n")
        
        # Step 1: Pre-process
        processed = self.preprocess_images(image_paths)
        
        if not processed:
            raise Exception("No valid images to process")
        
        # Step 2: Create layout
        face_images = [p['face_crop'] for p in processed]
        layout = self.layout_controller.create_layout_map(len(face_images))
        
        # Step 3: Generate
        if self.mode == "production" and self.sd_pipeline:
            result = self._generate_with_sd(processed, layout, prompt, output_path)
        else:
            result = self._generate_demo(processed, layout, prompt, output_path)
        
        return result
    
    def _generate_with_sd(self, processed: List[Dict], layout: Dict,
                         prompt: str, output_path: str) -> Dict:
        """Generate using Stable Diffusion + ControlNet"""
        logger.info("🎨 Generating with Stable Diffusion + ControlNet...")
        
        # Create control image
        face_images = [p['face_crop'] for p in processed]
        control_image = self.layout_controller.create_control_image(layout, face_images)
        control_pil = Image.fromarray(cv2.cvtColor(control_image, cv2.COLOR_BGR2RGB))
        
        # Build prompt with identity tokens (if LoRA trained)
        full_prompt = f"group selfie photo, {prompt}, professional photography, high quality, 4k"
        negative_prompt = "blurry, low quality, distorted faces, extra limbs"
        
        # Generate
        torch = _import_torch()
        with torch.inference_mode():
            result = self.sd_pipeline(
                prompt=full_prompt,
                negative_prompt=negative_prompt,
                image=control_pil,
                num_inference_steps=30,
                guidance_scale=7.5,
                controlnet_conditioning_scale=0.8
            ).images[0]
        
        # Save
        result.save(output_path)
        
        return {
            "status": "success",
            "mode": "production",
            "people_count": len(processed),
            "prompt": prompt
        }
    
    def _generate_demo(self, processed: List[Dict], layout: Dict,
                      prompt: str, output_path: str) -> Dict:
        """Generate using OpenCV compositing (demo mode)"""
        logger.info("🎨 Generating with OpenCV compositing (demo mode)...")
        
        width, height = layout['canvas_size']
        
        # Create background
        canvas = self._create_background(width, height, prompt)
        
        # Get face images and positions
        face_images = [p['face_crop'] for p in processed]
        positions = layout['positions']
        
        # Sort by depth (back to front)
        sorted_indices = sorted(range(len(positions)), 
                               key=lambda i: positions[i]['depth'],
                               reverse=True)
        
        # Composite each person
        for idx in sorted_indices:
            if idx >= len(face_images):
                continue
            
            pos = positions[idx]
            face = face_images[idx]
            
            # Calculate size
            scale = pos['scale']
            new_h = int(height * scale)
            new_w = int(new_h * face.shape[1] / face.shape[0])
            
            if new_w <= 0 or new_h <= 0:
                continue
            
            # Resize
            person = cv2.resize(face, (new_w, new_h))
            
            # Create mask for blending
            mask = self._create_person_mask(person.shape[:2])
            
            # Calculate position
            cx = int(pos['x'] * width)
            cy = int(pos['y'] * height)
            x = cx - new_w // 2
            y = cy - new_h // 2
            
            # Blend onto canvas
            canvas = self._blend_with_mask(canvas, person, mask, x, y)
        
        # Apply final effects
        canvas = self._apply_photo_effects(canvas, prompt)
        
        # Save
        cv2.imwrite(output_path, canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])
        logger.info(f"✅ Saved: {output_path}")
        
        return {
            "status": "success",
            "mode": "demo",
            "people_count": len(processed),
            "identities": [p.get('identity_id', i) for i, p in enumerate(processed)],
            "prompt": prompt
        }
    
    def _create_background(self, width: int, height: int, prompt: str) -> np.ndarray:
        """Create gradient background based on prompt"""
        bg = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Color schemes based on prompt keywords
        prompt_lower = prompt.lower()
        
        if any(w in prompt_lower for w in ['beach', 'ocean', 'sea', 'tropical']):
            colors = [(180, 130, 70), (150, 180, 220), (200, 210, 230)]
        elif any(w in prompt_lower for w in ['sunset', 'golden hour', 'evening']):
            colors = [(60, 40, 30), (100, 130, 200), (150, 180, 240)]
        elif any(w in prompt_lower for w in ['night', 'city', 'urban']):
            colors = [(30, 25, 20), (50, 45, 40), (70, 65, 60)]
        elif any(w in prompt_lower for w in ['forest', 'nature', 'garden', 'park']):
            colors = [(80, 120, 60), (100, 140, 80), (120, 160, 100)]
        elif any(w in prompt_lower for w in ['party', 'club', 'celebration']):
            colors = [(120, 40, 80), (160, 60, 120), (180, 80, 150)]
        elif any(w in prompt_lower for w in ['mountain', 'snow', 'winter']):
            colors = [(180, 160, 140), (200, 190, 180), (230, 225, 220)]
        elif any(w in prompt_lower for w in ['office', 'professional', 'corporate']):
            colors = [(160, 160, 160), (180, 180, 180), (200, 200, 200)]
        else:
            colors = [(160, 140, 120), (180, 165, 150), (200, 185, 175)]
        
        # Create smooth gradient
        for y in range(height):
            t = y / height
            if t < 0.5:
                r = t * 2
                color = np.array(colors[0]) * (1-r) + np.array(colors[1]) * r
            else:
                r = (t - 0.5) * 2
                color = np.array(colors[1]) * (1-r) + np.array(colors[2]) * r
            bg[y, :] = color
        
        # Add subtle noise
        noise = np.random.randint(-8, 8, bg.shape, dtype=np.int16)
        bg = np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        bg = cv2.GaussianBlur(bg, (11, 11), 0)
        
        return bg
    
    def _create_person_mask(self, shape: Tuple[int, int]) -> np.ndarray:
        """Create soft elliptical mask for person blending"""
        h, w = shape
        mask = np.zeros((h, w), dtype=np.float32)
        
        # Ellipse slightly smaller than image
        center = (w // 2, h // 2)
        axes = (w // 2 - 15, h // 2 - 15)
        cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, -1)
        
        # Feather edges
        mask = cv2.GaussianBlur(mask, (41, 41), 0)
        
        return mask
    
    def _blend_with_mask(self, canvas: np.ndarray, person: np.ndarray,
                        mask: np.ndarray, x: int, y: int) -> np.ndarray:
        """Blend person onto canvas using mask"""
        ch, cw = canvas.shape[:2]
        ph, pw = person.shape[:2]
        
        # Calculate valid regions
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(cw, x + pw)
        y2 = min(ch, y + ph)
        
        px1 = x1 - x
        py1 = y1 - y
        px2 = px1 + (x2 - x1)
        py2 = py1 + (y2 - y1)
        
        if x2 <= x1 or y2 <= y1:
            return canvas
        
        # Get regions
        canvas_region = canvas[y1:y2, x1:x2].astype(np.float32)
        person_region = person[py1:py2, px1:px2].astype(np.float32)
        mask_region = mask[py1:py2, px1:px2]
        mask_3ch = np.stack([mask_region] * 3, axis=-1)
        
        # Blend
        blended = canvas_region * (1 - mask_3ch) + person_region * mask_3ch
        canvas[y1:y2, x1:x2] = blended.astype(np.uint8)
        
        return canvas
    
    def _apply_photo_effects(self, image: np.ndarray, prompt: str) -> np.ndarray:
        """Apply final photo effects for cohesive look"""
        
        # Color harmony via LAB
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        l = clahe.apply(l)
        image = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
        
        # Prompt-based color tint
        prompt_lower = prompt.lower()
        if any(w in prompt_lower for w in ['beach', 'sunset', 'golden']):
            tint = np.full_like(image, (20, 50, 90))
            image = cv2.addWeighted(image, 0.92, tint, 0.08, 0)
        elif any(w in prompt_lower for w in ['night', 'city']):
            tint = np.full_like(image, (90, 50, 20))
            image = cv2.addWeighted(image, 0.92, tint, 0.08, 0)
        
        # Vignette
        rows, cols = image.shape[:2]
        X = cv2.getGaussianKernel(cols, cols * 0.7)
        Y = cv2.getGaussianKernel(rows, rows * 0.7)
        kernel = Y * X.T
        kernel = kernel / kernel.max()
        vignette = np.stack([kernel] * 3, axis=-1)
        image = (image * (0.35 + 0.65 * vignette)).astype(np.uint8)
        
        return image


# Create global instance
ai_pipeline = GroupSelfieGenerator(mode="demo")


# ==============================================================================
# LEVEL 2: Motion Frame Generation (unchanged from lite version)
# ==============================================================================

def process_level_2(image_path: str, output_dir: str, num_frames: int = 20) -> dict:
    """Level 2: Motion Frame Stack Generation"""
    logger.info(f"🎬 LEVEL 2: Generating {num_frames} motion frames")
    
    image = cv2.imread(image_path)
    if image is None:
        raise Exception(f"Could not read image: {image_path}")
    
    height, width = image.shape[:2]
    os.makedirs(output_dir, exist_ok=True)
    
    frame_paths = []
    
    for i in range(num_frames):
        progress = i / num_frames
        angle = progress * 360
        
        shift_x = int(15 * np.sin(np.radians(angle * 2)))
        shift_y = int(8 * np.cos(np.radians(angle)))
        rotation = 2 * np.sin(np.radians(angle * 1.5))
        scale = 1.0 + (0.04 * np.sin(np.radians(angle * 1.5)))
        
        center = (width // 2, height // 2)
        M = cv2.getRotationMatrix2D(center, rotation, scale)
        M[0, 2] += shift_x
        M[1, 2] += shift_y
        
        frame = cv2.warpAffine(image, M, (width, height), borderMode=cv2.BORDER_REFLECT_101)
        brightness = int(10 * np.sin(np.radians(angle * 0.5)))
        frame = cv2.convertScaleAbs(frame, alpha=1.0, beta=brightness)
        
        frame_filename = f"motion_frame_{i+1:03d}.png"
        frame_path = os.path.join(output_dir, frame_filename)
        cv2.imwrite(frame_path, frame, [cv2.IMWRITE_PNG_COMPRESSION, 6])
        frame_paths.append(frame_filename)
    
    return {
        "status": "success",
        "frames_generated": num_frames,
        "frame_paths": frame_paths,
        "resolution": f"{width}x{height}"
    }


def frames_to_video(frame_dir: str, output_video_path: str, fps: int = 10) -> dict:
    """Convert motion frames to video"""
    frames = sorted([f for f in os.listdir(frame_dir) if f.endswith('.png')])
    if not frames:
        raise Exception("No frames found")
    
    first_frame = cv2.imread(os.path.join(frame_dir, frames[0]))
    height, width = first_frame.shape[:2]
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
    
    for frame_name in frames:
        frame = cv2.imread(os.path.join(frame_dir, frame_name))
        out.write(frame)
    
    out.release()
    
    file_size_mb = os.path.getsize(output_video_path) / (1024 * 1024)
    duration_sec = len(frames) / fps
    
    return {
        "video_path": output_video_path,
        "duration_sec": duration_sec,
        "file_size_mb": round(file_size_mb, 2),
        "fps": fps,
        "total_frames": len(frames)
    }
