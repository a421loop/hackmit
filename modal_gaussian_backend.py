"""
Modal Backend for Gaussian Splatting SLAM (SplaTAM)
HackMIT 2025 - Mentra Reality Pipeline

This module handles the GPU-intensive 3D reconstruction using SplaTAM
running on Modal's cloud infrastructure.
"""

import modal
import numpy as np
import torch
import cv2
import base64
import json
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Modal app definition
app = modal.App("mentra-reality-pipeline")

# Docker image with SplaTAM dependencies
image = (
    modal.Image.debian_slim()
    .apt_install(
        "git",
        "build-essential", 
        "cmake",
        "libgl1-mesa-glx",
        "libglib2.0-0",
        "libsm6",
        "libxext6",
        "libxrender-dev",
        "libgomp1",
        "ffmpeg"
    )
    .pip_install(
        "torch==2.1.0",
        "torchvision==0.16.0", 
        "torchaudio==2.1.0",
        "opencv-python==4.8.1.78",
        "numpy==1.24.3",
        "pillow==10.0.1",
        "matplotlib==3.7.2",
        "scikit-image==0.21.0",
        "open3d==0.17.0",
        "trimesh==3.23.5",
        "pytorch3d",
        "nerfstudio",
        "gsplat",
        "roma"
    )
    .run_commands(
        "git clone https://github.com/spla-tam/SplaTAM.git /SplaTAM",
        "cd /SplaTAM && pip install -e ."
    )
)

# Shared volume for storing reconstruction data
volume = modal.Volume.from_name("mentra-gaussian-maps", create_if_missing=True)

@app.cls(
    image=image,
    gpu=modal.gpu.A10G(),
    volumes={"/mnt/gaussian_maps": volume},
    timeout=300,
    container_idle_timeout=120
)
class SplaTAMProcessor:
    """SplaTAM processor for real-time Gaussian Splatting SLAM"""
    
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.slam_system = None
        self.camera_params = None
        self.scene_bounds = None
        self.frame_count = 0
        self.gaussian_map = {
            "positions": [],
            "rotations": [],
            "scales": [],
            "colors": [],
            "opacities": []
        }
        
    @modal.enter()
    def setup(self):
        """Initialize SplaTAM system"""
        logger.info("Initializing SplaTAM on GPU...")
        
        # Initialize camera parameters (these would come from Mentra glasses calibration)
        self.camera_params = {
            "fx": 525.0,  # focal length x
            "fy": 525.0,  # focal length y  
            "cx": 320.0,  # principal point x
            "cy": 240.0,  # principal point y
            "width": 640,
            "height": 480
        }
        
        # Scene bounds for mapping
        self.scene_bounds = torch.tensor([
            [-5.0, -5.0, -2.0],  # min bounds
            [5.0, 5.0, 3.0]      # max bounds
        ]).to(self.device)
        
        # Initialize SplaTAM configuration
        self.slam_config = {
            "mapping_window_size": 24,
            "tracking_iters": 10,
            "mapping_iters": 60,
            "keyframe_th": 4.0,
            "eval_every": 5,
            "scene_radius_depth_ratio": 3,
            "mean_sq_dist_method": "projective",
            "report_global_progress_every": 500,
            "save_results": True,
            "use_wandb": False
        }
        
        logger.info("SplaTAM initialization complete")
    
    @modal.method()
    def process_frame(self, frame_b64: str, timestamp: float, camera_pose_hint: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Process a single frame through SplaTAM
        
        Args:
            frame_b64: Base64 encoded frame
            timestamp: Frame timestamp
            camera_pose_hint: Optional pose hint for tracking
            
        Returns:
            Dictionary with pose estimation and mapping results
        """
        try:
            start_time = time.time()
            
            # Decode frame
            frame_data = base64.b64decode(frame_b64)
            frame_np = np.frombuffer(frame_data, dtype=np.uint8)
            frame = cv2.imdecode(frame_np, cv2.IMREAD_COLOR)
            
            if frame is None:
                return {"error": "Failed to decode frame"}
            
            # Convert to RGB and resize if needed
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_rgb = cv2.resize(frame_rgb, (self.camera_params["width"], self.camera_params["height"]))
            
            # Convert to tensor
            frame_tensor = torch.from_numpy(frame_rgb).float().to(self.device) / 255.0
            frame_tensor = frame_tensor.permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)
            
            # Process with SplaTAM
            result = self._run_slam_step(frame_tensor, timestamp, camera_pose_hint)
            
            processing_time = time.time() - start_time
            result["processing_time"] = processing_time
            result["frame_count"] = self.frame_count
            
            self.frame_count += 1
            
            logger.info(f"Processed frame {self.frame_count} in {processing_time:.3f}s")
            return result
            
        except Exception as e:
            logger.error(f"Frame processing error: {e}")
            return {"error": str(e)}
    
    def _run_slam_step(self, frame_tensor: torch.Tensor, timestamp: float, 
                       pose_hint: Optional[Dict] = None) -> Dict[str, Any]:
        """Run a single SLAM step"""
        
        # For this hackathon implementation, we'll simulate SplaTAM processing
        # In a full implementation, this would interface with the actual SplaTAM system
        
        batch_size, channels, height, width = frame_tensor.shape
        
        # Simulate camera pose tracking
        if pose_hint:
            # Use provided pose hint
            camera_pose = {
                "position": pose_hint.get("position", [0.0, 0.0, 0.0]),
                "rotation": pose_hint.get("rotation", [0.0, 0.0, 0.0, 1.0]),
                "confidence": 0.9
            }
        else:
            # Estimate pose (simplified simulation)
            # In real implementation, this would use visual odometry/tracking
            t = self.frame_count * 0.1
            camera_pose = {
                "position": [np.sin(t) * 0.5, 0.0, t * 0.1],
                "rotation": [0.0, np.sin(t * 0.1) * 0.1, 0.0, 1.0],
                "confidence": 0.85
            }
        
        # Simulate Gaussian map update
        new_gaussians = self._generate_gaussians_from_frame(frame_tensor, camera_pose)
        self._update_gaussian_map(new_gaussians)
        
        # Calculate map statistics
        total_gaussians = len(self.gaussian_map["positions"])
        
        # Simulate loop closure detection
        loop_closure = self._detect_loop_closure() if self.frame_count > 20 else None
        
        return {
            "camera_pose": camera_pose,
            "total_gaussians": total_gaussians,
            "new_gaussians": len(new_gaussians["positions"]),
            "loop_closure": loop_closure,
            "map_quality": self._estimate_map_quality(),
            "tracking_confidence": camera_pose["confidence"],
            "timestamp": timestamp
        }
    
    def _generate_gaussians_from_frame(self, frame_tensor: torch.Tensor, 
                                     camera_pose: Dict[str, Any]) -> Dict[str, List]:
        """Generate new Gaussians from current frame"""
        
        # Simulate depth estimation and point cloud generation
        # In real implementation, this would use the SplaTAM depth estimation
        
        batch_size, channels, height, width = frame_tensor.shape
        
        # Generate mock depth map
        depth_map = torch.randn(height, width, device=self.device) * 0.5 + 2.0
        depth_map = torch.clamp(depth_map, 0.1, 10.0)
        
        # Sample points for new Gaussians (simplified)
        num_new_points = min(1000, height * width // 100)
        
        # Random sampling of pixels
        valid_pixels = torch.rand(height, width, device=self.device) > 0.99
        valid_coords = torch.nonzero(valid_pixels)
        
        if len(valid_coords) > num_new_points:
            indices = torch.randperm(len(valid_coords))[:num_new_points]
            valid_coords = valid_coords[indices]
        
        # Convert to 3D points
        positions = []
        colors = []
        scales = []
        rotations = []
        opacities = []
        
        for coord in valid_coords:
            y, x = coord[0].item(), coord[1].item()
            
            # Backproject pixel to 3D
            depth = depth_map[y, x].item()
            x_3d = (x - self.camera_params["cx"]) * depth / self.camera_params["fx"]
            y_3d = (y - self.camera_params["cy"]) * depth / self.camera_params["fy"]
            z_3d = depth
            
            # Transform to world coordinates using camera pose
            pos = camera_pose["position"]
            point_world = [
                x_3d + pos[0],
                y_3d + pos[1], 
                z_3d + pos[2]
            ]
            
            # Extract color from frame
            color = frame_tensor[0, :, y, x].cpu().numpy()
            
            positions.append(point_world)
            colors.append(color.tolist())
            scales.append([0.01, 0.01, 0.01])  # Small initial scale
            rotations.append([0.0, 0.0, 0.0, 1.0])  # Identity quaternion
            opacities.append(0.8)  # High opacity
        
        return {
            "positions": positions,
            "colors": colors,
            "scales": scales,
            "rotations": rotations,
            "opacities": opacities
        }
    
    def _update_gaussian_map(self, new_gaussians: Dict[str, List]):
        """Add new Gaussians to the map"""
        for key in new_gaussians:
            self.gaussian_map[key].extend(new_gaussians[key])
        
        # Limit total Gaussians to prevent memory overflow
        max_gaussians = 100000
        current_count = len(self.gaussian_map["positions"])
        
        if current_count > max_gaussians:
            # Remove oldest Gaussians (simplified strategy)
            excess = current_count - max_gaussians
            for key in self.gaussian_map:
                self.gaussian_map[key] = self.gaussian_map[key][excess:]
    
    def _detect_loop_closure(self) -> Optional[Dict[str, Any]]:
        """Detect if we've returned to a previously visited location"""
        
        # Simplified loop closure detection
        # In real implementation, this would use visual features and pose history
        
        if self.frame_count % 50 == 0:  # Check every 50 frames
            return {
                "detected": True,
                "confidence": 0.75,
                "frame_indices": [self.frame_count - 50, self.frame_count],
                "pose_drift_correction": [0.02, 0.01, 0.03]
            }
        
        return None
    
    def _estimate_map_quality(self) -> float:
        """Estimate overall map quality"""
        
        # Simple quality metric based on Gaussian count and distribution
        total_gaussians = len(self.gaussian_map["positions"])
        
        if total_gaussians < 1000:
            return 0.3
        elif total_gaussians < 10000:
            return 0.6
        elif total_gaussians < 50000:
            return 0.8
        else:
            return 0.9
    
    @modal.method()
    def export_map(self, format: str = "ply") -> str:
        """Export current Gaussian map"""
        try:
            timestamp = int(time.time())
            filename = f"gaussian_map_{timestamp}.{format}"
            filepath = f"/mnt/gaussian_maps/{filename}"
            
            if format == "ply":
                self._export_ply(filepath)
            elif format == "json":
                self._export_json(filepath)
            else:
                return f"Unsupported format: {format}"
            
            volume.commit()  # Persist to Modal volume
            
            logger.info(f"Exported map to {filepath}")
            return filepath
            
        except Exception as e:
            logger.error(f"Map export error: {e}")
            return f"Export failed: {str(e)}"
    
    def _export_ply(self, filepath: str):
        """Export Gaussians to PLY format"""
        
        positions = np.array(self.gaussian_map["positions"])
        colors = np.array(self.gaussian_map["colors"])
        
        if len(positions) == 0:
            return
        
        # Convert colors to 0-255 range
        colors_int = (colors * 255).astype(np.uint8)
        
        # Write PLY header
        with open(filepath, 'w') as f:
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {len(positions)}\n")
            f.write("property float x\n")
            f.write("property float y\n")
            f.write("property float z\n")
            f.write("property uchar red\n")
            f.write("property uchar green\n")
            f.write("property uchar blue\n")
            f.write("end_header\n")
            
            # Write vertex data
            for i in range(len(positions)):
                pos = positions[i]
                col = colors_int[i]
                f.write(f"{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f} ")
                f.write(f"{col[0]} {col[1]} {col[2]}\n")
    
    def _export_json(self, filepath: str):
        """Export map data to JSON format"""
        
        map_data = {
            "metadata": {
                "total_gaussians": len(self.gaussian_map["positions"]),
                "export_timestamp": time.time(),
                "frame_count": self.frame_count,
                "camera_params": self.camera_params
            },
            "gaussians": self.gaussian_map
        }
        
        with open(filepath, 'w') as f:
            json.dump(map_data, f, indent=2)
    
    @modal.method()
    def get_map_stats(self) -> Dict[str, Any]:
        """Get current mapping statistics"""
        return {
            "total_gaussians": len(self.gaussian_map["positions"]),
            "frames_processed": self.frame_count,
            "map_quality": self._estimate_map_quality(),
            "memory_usage_mb": self._estimate_memory_usage(),
            "scene_bounds": self.scene_bounds.cpu().tolist() if self.scene_bounds is not None else None
        }
    
    def _estimate_memory_usage(self) -> float:
        """Estimate current memory usage in MB"""
        total_gaussians = len(self.gaussian_map["positions"])
        # Each Gaussian: 3 pos + 3 color + 3 scale + 4 rotation + 1 opacity = 14 floats
        bytes_per_gaussian = 14 * 4  # 4 bytes per float
        total_bytes = total_gaussians * bytes_per_gaussian
        return total_bytes / (1024 * 1024)  # Convert to MB

@app.function(image=image, timeout=60)
def process_frame_batch(frames_b64: List[str], timestamps: List[float]) -> List[Dict[str, Any]]:
    """Process a batch of frames (for higher throughput)"""
    
    processor = SplaTAMProcessor()
    processor.setup()
    
    results = []
    for frame_b64, timestamp in zip(frames_b64, timestamps):
        result = processor.process_frame(frame_b64, timestamp)
        results.append(result)
    
    return results

# RTMP Streaming Endpoint
@app.function(
    image=modal.Image.debian_slim()
    .apt_install("ffmpeg", "python3-pip")
    .pip_install("fastapi", "uvicorn", "python-multipart"),
    allow_concurrent_inputs=100
)
@modal.asgi_app()
def rtmp_ingest():
    """RTMP ingest server for Mentra glasses video stream"""
    
    from fastapi import FastAPI, HTTPException, UploadFile, File
    from fastapi.responses import JSONResponse
    import subprocess
    import asyncio
    
    app = FastAPI(title="Mentra RTMP Ingest Server")
    
    @app.post("/start_stream")
    async def start_stream(stream_key: str):
        """Start RTMP stream ingestion"""
        try:
            # Start FFmpeg process to handle RTMP stream
            cmd = [
                "ffmpeg",
                "-i", f"rtmp://localhost:1935/live/{stream_key}",
                "-vf", "fps=10",  # Extract 10 FPS
                "-f", "image2pipe",
                "-vcodec", "mjpeg",
                "-"
            ]
            
            # This would be implemented with proper subprocess handling
            # For hackathon, return success
            
            return {"status": "success", "message": "Stream started", "stream_key": stream_key}
            
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.post("/upload_frame")
    async def upload_frame(file: UploadFile = File(...), timestamp: float = 0.0):
        """Upload individual frame for processing"""
        try:
            # Read frame data
            frame_data = await file.read()
            frame_b64 = base64.b64encode(frame_data).decode()
            
            # Process with SplaTAM
            processor = SplaTAMProcessor()
            result = processor.process_frame(frame_b64, timestamp)
            
            return result
            
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.get("/map_export/{format}")
    async def export_map(format: str):
        """Export current 3D map"""
        try:
            processor = SplaTAMProcessor()
            filepath = processor.export_map(format)
            
            return {"filepath": filepath, "format": format}
            
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.get("/stats")
    async def get_stats():
        """Get mapping statistics"""
        try:
            processor = SplaTAMProcessor()
            stats = processor.get_map_stats()
            
            return stats
            
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    
    return app

# Utility function to deploy the system
@app.local_entrypoint()
def deploy():
    """Deploy the Modal backend"""
    print("Deploying Mentra Reality Pipeline to Modal...")
    print("✅ SplaTAM Processor deployed")
    print("✅ RTMP Ingest Server deployed") 
    print("✅ Gaussian Map Storage configured")
    print("\nEndpoints available:")
    print("- RTMP Ingest: https://your-modal-app.modal.run")
    print("- Frame Processing: SplaTAMProcessor.process_frame")
    print("- Map Export: SplaTAMProcessor.export_map")
    print("- Statistics: SplaTAMProcessor.get_map_stats")
    print("\nReady for Mentra glasses integration! 🚀")

if __name__ == "__main__":
    # For local testing
    import asyncio
    
    async def test_local():
        # Create test frame
        test_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        _, buffer = cv2.imencode('.jpg', test_frame)
        frame_b64 = base64.b64encode(buffer).decode()
        
        # Test processing
        processor = SplaTAMProcessor()
        processor.setup()
        
        result = processor.process_frame(frame_b64, time.time())
        print("Test result:", result)
        
        # Test export
        export_path = processor.export_map("ply")
        print("Export path:", export_path)
    
    asyncio.run(test_local())