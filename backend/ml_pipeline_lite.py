"""
Lightweight ML Pipeline for Demo Mode
Wraps the full pipeline for backward compatibility
"""
from ml_pipeline_full import (
    GroupSelfieGenerator, 
    process_level_2, 
    frames_to_video,
    FaceProcessor,
    LayoutController
)
import logging

logger = logging.getLogger(__name__)


class AIStudioPipeline:
    """
    Wrapper class for backward compatibility
    Uses GroupSelfieGenerator internally
    """
    
    def __init__(self, mode="demo"):
        self.generator = GroupSelfieGenerator(mode=mode)
        self.mode = mode
        self.device = "cpu"
    
    def process_level_1(self, image_paths, prompt, output_path):
        """Generate group selfie"""
        return self.generator.generate_group_selfie(image_paths, prompt, output_path)
    
    def process_level_2(self, image_path, output_dir, num_frames=20):
        """Generate motion frames"""
        return process_level_2(image_path, output_dir, num_frames)
    
    def frames_to_video(self, frame_dir, output_video_path, fps=10):
        """Convert frames to video"""
        return frames_to_video(frame_dir, output_video_path, fps)


# Global instance
ai_pipeline = AIStudioPipeline(mode="demo")
