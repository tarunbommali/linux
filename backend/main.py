from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import os
import shutil
import uuid
import uvicorn
from typing import List
# Removed torch import for faster startup

app = FastAPI()

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Move up one level to access sibling directories
ROOT_DIR = os.path.dirname(BASE_DIR)

DATASET_DIR = os.path.join(ROOT_DIR, "dataset")
MODELS_DIR = os.path.join(ROOT_DIR, "models")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Mount outputs so frontend can access generated images
app.mount("/outputs", StaticFiles(directory=OUTPUT_DIR), name="outputs")

@app.get("/")
def read_root():
    return {"message": "AI Selfie Studio Backend Ready"}

@app.post("/upload")
async def upload_images(files: List[UploadFile] = File(...)):
    if len(files) > 5:
        raise HTTPException(status_code=400, detail="Max 5 images allowed")
    
    file_paths = []
    for file in files:
        file_id = str(uuid.uuid4())
        extension = file.filename.split(".")[-1]
        filename = f"{file_id}.{extension}"
        file_path = os.path.join(UPLOAD_DIR, filename)
        
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Return the absolute path or a relative URL depending on need
        # For local usage, we can return the filename and construct valid URLs or just paths
        file_paths.append({"filename": filename, "path": file_path})
        
    return {"uploaded_files": file_paths}

from ml_pipeline_lite import ai_pipeline

import json

@app.post("/level1/generate")
async def generate_background(
    prompt: str = Form(...),
    image_filenames: str = Form(...) # JSON list of filenames
):
    try:
        filenames = json.loads(image_filenames)
    except:
        raise HTTPException(status_code=400, detail="Invalid image filenames format")

    if not filenames or len(filenames) == 0:
        raise HTTPException(status_code=400, detail="No images provided")

    input_paths = []
    for fname in filenames:
        path = os.path.join(UPLOAD_DIR, fname)
        if not os.path.exists(path):
            raise HTTPException(status_code=404, detail=f"Image {fname} not found")
        input_paths.append(path)
        
    output_filename = f"group_selfie_{uuid.uuid4()}.png"
    output_path = os.path.join(OUTPUT_DIR, output_filename)
    
    # Process
    try:
        metrics = ai_pipeline.process_level_1(input_paths, prompt, output_path)
    except Exception as e:
        print(f"Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    
    # Return with metrics
    return {
        "status": "success", 
        "result_url": f"http://localhost:8000/outputs/{output_filename}",
        "metrics": metrics
    }

@app.post("/level2/motion")
async def generate_motion(
    image_url: str = Form(...),
    num_frames: int = Form(default=20)
):
    """
    Level 2: Generate motion image stack (15-20 frames)
    Returns individual frame URLs for later video conversion
    """
    # Extract filename from URL
    filename = image_url.split("/")[-1]
    input_path = os.path.join(OUTPUT_DIR, filename)
    
    if not os.path.exists(input_path):
        raise HTTPException(status_code=404, detail="Source image for motion not found")
    
    # Create unique output directory for frames
    motion_id = str(uuid.uuid4())
    frames_dir = os.path.join(OUTPUT_DIR, f"motion_{motion_id}")
    os.makedirs(frames_dir, exist_ok=True)
    
    try:
        # Generate motion frames (15-20 images)
        num_frames = max(15, min(20, num_frames))  # Clamp between 15-20
        metrics = ai_pipeline.process_level_2(input_path, frames_dir, num_frames=num_frames)
    except Exception as e:
        print(f"Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    
    # Build frame URLs
    frame_urls = [
        f"http://localhost:8000/outputs/motion_{motion_id}/{frame}" 
        for frame in metrics["frame_paths"]
    ]
    
    return {
        "status": "success",
        "motion_id": motion_id,
        "frame_urls": frame_urls,
        "total_frames": len(frame_urls),
        "metrics": metrics
    }

@app.post("/level2/convert-to-video")
async def convert_to_video(
    motion_id: str = Form(...),
    fps: int = Form(default=10)
):
    """
    Convert motion frame stack to video
    """
    frames_dir = os.path.join(OUTPUT_DIR, f"motion_{motion_id}")
    
    if not os.path.exists(frames_dir):
        raise HTTPException(status_code=404, detail="Motion frames not found")
    
    video_filename = f"video_{motion_id}.mp4"
    video_path = os.path.join(OUTPUT_DIR, video_filename)
    
    try:
        result = ai_pipeline.frames_to_video(frames_dir, video_path, fps=fps)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
    return {
        "status": "success",
        "video_url": f"http://localhost:8000/outputs/{video_filename}",
        "metrics": result
    }

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
