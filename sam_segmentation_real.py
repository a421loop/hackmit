"""
SAM (Segment Anything Model) Integration for Mentra Reality Pipeline
Real-time object segmentation and tracking for video streams
"""

import cv2
import numpy as np
import torch
import torchvision.transforms as T
from typing import Dict, List, Any, Optional, Tuple
import logging
import time
from dataclasses import dataclass
from collections import defaultdict
import asyncio

# Configure logging
logger = logging.getLogger(__name__)

@dataclass
class SegmentationMask:
    """Data structure for segmentation results"""
    mask_id: int
    bbox: Tuple[int, int, int, int]  # x, y, width, height
    mask: np.ndarray
    confidence: float
    area: int
    center: Tuple[float, float]
    predicted_class: Optional[str] = None
    stability_score: Optional[float] = None
    tracking_id: Optional[int] = None

@dataclass
class SegmentationFrame:
    """Frame-level segmentation results"""
    frame_id: int
    timestamp: float
    masks: List[SegmentationMask]
    total_objects: int
    processing_time: float
    frame_resolution: Tuple[int, int]

class SAMSegmentationProcessor:
    """Real-time SAM segmentation processor"""
    
    def __init__(self, model_type: str = "vit_h", device: str = "auto"):
        self.model_type = model_type
        self.device = self._setup_device(device)
        self.model = None
        self.predictor = None
        self.transform = None
        self.is_loaded = False
        
        # Tracking state
        self.tracking_id_counter = 0
        self.previous_masks = []
        self.mask_tracking_threshold = 0.3
        
        # Performance monitoring
        self.processing_stats = {
            "frames_processed": 0,
            "avg_processing_time": 0.0,
            "total_objects_detected": 0
        }
    
    def _setup_device(self, device: str) -> torch.device:
        """Setup compute device"""
        if device == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                return torch.device("mps")
            else:
                return torch.device("cpu")
        return torch.device(device)
    
    def load_model(self) -> bool:
        """Load SAM model"""
        try:
            logger.info(f"Loading SAM model {self.model_type} on {self.device}")
            
            # In a real implementation, you would load the actual SAM model here
            # For hackathon demo, we'll simulate the model loading
            
            # from segment_anything import sam_model_registry, SamPredictor
            # sam = sam_model_registry[self.model_type](checkpoint="path/to/checkpoint")
            # sam.to(device=self.device)
            # self.predictor = SamPredictor(sam)
            
            # For now, simulate model loading
            time.sleep(2)  # Simulate loading time
            
            # Setup image preprocessing transforms
            self.transform = T.Compose([
                T.ToPILImage(),
                T.Resize((1024, 1024)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            
            self.is_loaded = True
            logger.info("SAM model loaded successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load SAM model: {e}")
            return False
    
    async def segment_frame(self, frame: np.ndarray, frame_id: int, 
                          timestamp: float) -> SegmentationFrame:
        """Perform segmentation on a single frame"""
        if not self.is_loaded:
            if not self.load_model():
                raise RuntimeError("SAM model not loaded")
        
        start_time = time.time()
        
        try:
            # Preprocess frame
            processed_frame = self._preprocess_frame(frame)
            
            # Generate masks using SAM
            masks = await self._generate_masks(processed_frame, frame.shape[:2])
            
            # Post-process and filter masks
            filtered_masks = self._filter_and_refine_masks(masks, frame.shape[:2])
            
            # Track objects across frames
            tracked_masks = self._track_objects(filtered_masks)
            
            processing_time = time.time() - start_time
            
            # Update statistics
            self._update_stats(processing_time, len(tracked_masks))
            
            # Create segmentation frame result
            seg_frame = SegmentationFrame(
                frame_id=frame_id,
                timestamp=timestamp,
                masks=tracked_masks,
                total_objects=len(tracked_masks),
                processing_time=processing_time,
                frame_resolution=(frame.shape[1], frame.shape[0])
            )
            
            # Store for tracking
            self.previous_masks = tracked_masks
            
            logger.debug(f"Segmented frame {frame_id}: {len(tracked_masks)} objects in {processing_time:.3f}s")
            
            return seg_frame
            
        except Exception as e:
            logger.error(f"Segmentation error for frame {frame_id}: {e}")
            # Return empty result on error
            return SegmentationFrame(
                frame_id=frame_id,
                timestamp=timestamp,
                masks=[],
                total_objects=0,
                processing_time=time.time() - start_time,
                frame_resolution=(frame.shape[1], frame.shape[0])
            )
    
    def _preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """Preprocess frame for SAM"""
        # Convert BGR to RGB if needed
        if len(frame.shape) == 3 and frame.shape[2] == 3:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        else:
            frame_rgb = frame
        
        return frame_rgb
    
    async def _generate_masks(self, frame: np.ndarray, original_shape: Tuple[int, int]) -> List[Dict]:
        """Generate segmentation masks using SAM"""
        
        # For hackathon demo, we'll simulate SAM mask generation
        # In real implementation, this would use the actual SAM model
        
        height, width = original_shape
        masks = []
        
        # Simulate generating multiple masks across the image
        num_objects = np.random.randint(3, 8)  # Random number of objects
        
        for i in range(num_objects):
            # Generate random bounding box
            x = np.random.randint(0, width - 100)
            y = np.random.randint(0, height - 100)
            w = np.random.randint(50, min(200, width - x))
            h = np.random.randint(50, min(200, height - y))
            
            # Generate mock segmentation mask
            mask = np.zeros((height, width), dtype=bool)
            
            # Create elliptical mask within bounding box
            center_x, center_y = x + w//2, y + h//2
            for py in range(max(0, y), min(height, y + h)):
                for px in range(max(0, x), min(width, x + w)):
                    # Ellipse equation
                    dx, dy = (px - center_x) / (w/2), (py - center_y) / (h/2)
                    if dx*dx + dy*dy <= 1.0:
                        mask[py, px] = True
            
            # Calculate mask properties
            area = np.sum(mask)
            if area < 100:  # Skip very small masks
                continue
            
            confidence = np.random.uniform(0.7, 0.95)
            stability_score = np.random.uniform(0.8, 0.98)
            
            masks.append({
                "segmentation": mask,
                "bbox": [x, y, w, h],
                "area": area,
                "predicted_iou": confidence,
                "stability_score": stability_score,
                "crop_box": [x, y, x+w, y+h]
            })
        
        return masks
    
    def _filter_and_refine_masks(self, raw_masks: List[Dict], 
                                frame_shape: Tuple[int, int]) -> List[SegmentationMask]:
        """Filter and refine generated masks"""
        
        filtered_masks = []
        height, width = frame_shape
        
        for i, mask_data in enumerate(raw_masks):
            # Filter by area (remove very small or very large masks)
            area = mask_data["area"]
            total_pixels = height * width
            area_ratio = area / total_pixels
            
            if area_ratio < 0.001 or area_ratio > 0.5:  # Skip if too small or too large
                continue
            
            # Filter by confidence
            confidence = mask_data.get("predicted_iou", 0.0)
            if confidence < 0.5:
                continue
            
            # Calculate mask center
            mask = mask_data["segmentation"]
            y_coords, x_coords = np.where(mask)
            if len(x_coords) == 0:
                continue
            
            center_x = float(np.mean(x_coords))
            center_y = float(np.mean(y_coords))
            
            # Create SegmentationMask object
            seg_mask = SegmentationMask(
                mask_id=i,
                bbox=tuple(mask_data["bbox"]),
                mask=mask,
                confidence=confidence,
                area=area,
                center=(center_x, center_y),
                stability_score=mask_data.get("stability_score")
            )
            
            filtered_masks.append(seg_mask)
        
        return filtered_masks
    
    def _track_objects(self, current_masks: List[SegmentationMask]) -> List[SegmentationMask]:
        """Track objects across frames using IoU matching"""
        
        if not self.previous_masks:
            # First frame - assign new tracking IDs
            for mask in current_masks:
                mask.tracking_id = self.tracking_id_counter
                self.tracking_id_counter += 1
            return current_masks
        
        # Calculate IoU between current and previous masks
        matched_masks = []
        used_previous_ids = set()
        
        for current_mask in current_masks:
            best_iou = 0.0
            best_previous_mask = None
            
            for prev_mask in self.previous_masks:
                if prev_mask.tracking_id in used_previous_ids:
                    continue
                
                iou = self._calculate_mask_iou(current_mask.mask, prev_mask.mask)
                
                if iou > best_iou and iou > self.mask_tracking_threshold:
                    best_iou = iou
                    best_previous_mask = prev_mask
            
            if best_previous_mask:
                # Match found - use previous tracking ID
                current_mask.tracking_id = best_previous_mask.tracking_id
                used_previous_ids.add(best_previous_mask.tracking_id)
            else:
                # New object - assign new tracking ID
                current_mask.tracking_id = self.tracking_id_counter
                self.tracking_id_counter += 1
            
            matched_masks.append(current_mask)
        
        return matched_masks
    
    def _calculate_mask_iou(self, mask1: np.ndarray, mask2: np.ndarray) -> float:
        """Calculate Intersection over Union between two masks"""
        intersection = np.logical_and(mask1, mask2)
        union = np.logical_or(mask1, mask2)
        
        if np.sum(union) == 0:
            return 0.0
        
        return np.sum(intersection) / np.sum(union)
    
    def _update_stats(self, processing_time: float, num_objects: int):
        """Update processing statistics"""
        self.processing_stats["frames_processed"] += 1
        
        # Update average processing time
        prev_avg = self.processing_stats["avg_processing_time"]
        frame_count = self.processing_stats["frames_processed"]
        new_avg = (prev_avg * (frame_count - 1) + processing_time) / frame_count
        self.processing_stats["avg_processing_time"] = new_avg
        
        self.processing_stats["total_objects_detected"] += num_objects
    
    def get_processing_stats(self) -> Dict[str, Any]:
        """Get processing statistics"""
        stats = self.processing_stats.copy()
        if stats["frames_processed"] > 0:
            stats["avg_objects_per_frame"] = (
                stats["total_objects_detected"] / stats["frames_processed"]
            )
        else:
            stats["avg_objects_per_frame"] = 0.0
        
        return stats
    
    def visualize_segmentation(self, frame: np.ndarray, 
                             seg_frame: SegmentationFrame,
                             show_masks: bool = True,
                             show_bboxes: bool = True,
                             show_labels: bool = True) -> np.ndarray:
        """Visualize segmentation results on frame"""
        
        vis_frame = frame.copy()
        
        # Color palette for different objects
        colors = [
            (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
            (255, 0, 255), (0, 255, 255), (128, 0, 0), (0, 128, 0),
            (0, 0, 128), (128, 128, 0), (128, 0, 128), (0, 128, 128)
        ]
        
        for i, mask in enumerate(seg_frame.masks):
            color = colors[i % len(colors)]
            
            # Draw mask overlay
            if show_masks:
                mask_colored = np.zeros_like(vis_frame)
                mask_colored[mask.mask] = color
                vis_frame = cv2.addWeighted(vis_frame, 0.8, mask_colored, 0.2, 0)
            
            # Draw bounding box
            if show_bboxes:
                x, y, w, h = mask.bbox
                cv2.rectangle(vis_frame, (x, y), (x + w, y + h), color, 2)
            
            # Draw labels
            if show_labels:
                x, y, w, h = mask.bbox
                label = f"ID:{mask.tracking_id} ({mask.confidence:.2f})"
                if mask.predicted_class:
                    label = f"{mask.predicted_class} {label}"
                
                cv2.putText(vis_frame, label, (x, y - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # Draw frame info
        info_text = f"Frame {seg_frame.frame_id}: {seg_frame.total_objects} objects"
        cv2.putText(vis_frame, info_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return vis_frame
    
    def export_masks_for_3d_projection(self, seg_frame: SegmentationFrame) -> Dict[str, Any]:
        """Export masks in format suitable for 3D projection"""
        
        masks_data = []
        
        for mask in seg_frame.masks:
            # Get mask contours for 3D projection
            contours, _ = cv2.findContours(
                mask.mask.astype(np.uint8), 
                cv2.RETR_EXTERNAL, 
                cv2.CHAIN_APPROX_SIMPLE
            )
            
            # Convert contours to list of points
            contour_points = []
            for contour in contours:
                points = contour.reshape(-1, 2).tolist()
                contour_points.append(points)
            
            mask_data = {
                "tracking_id": mask.tracking_id,
                "bbox": mask.bbox,
                "center": mask.center,
                "area": mask.area,
                "confidence": mask.confidence,
                "contours": contour_points,
                "predicted_class": mask.predicted_class
            }
            
            masks_data.append(mask_data)
        
        return {
            "frame_id": seg_frame.frame_id,
            "timestamp": seg_frame.timestamp,
            "masks": masks_data,
            "frame_resolution": seg_frame.frame_resolution
        }

# Utility functions for integration
async def process_video_stream_with_sam(video_source, sam_processor: SAMSegmentationProcessor):
    """Process video stream with SAM segmentation"""
    
    cap = cv2.VideoCapture(video_source)
    frame_id = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            timestamp = time.time()
            
            # Process frame with SAM
            seg_frame = await sam_processor.segment_frame(frame, frame_id, timestamp)
            
            # Visualize results
            vis_frame = sam_processor.visualize_segmentation(frame, seg_frame)
            
            # Display or save frame
            cv2.imshow('SAM Segmentation', vis_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            
            frame_id += 1
            
    finally:
        cap.release()
        cv2.destroyAllWindows()

def create_sam_processor_for_mentra():
    """Create SAM processor optimized for Mentra glasses"""
    
    # Use lighter model for real-time performance
    processor = SAMSegmentationProcessor(
        model_type="vit_b",  # Lighter than vit_h for real-time
        device="auto"
    )
    
    # Optimize for real-time tracking
    processor.mask_tracking_threshold = 0.2  # Lower threshold for better tracking
    
    return processor

# Integration with Claude VLM
class SAMClaudeIntegration:
    """Integration between SAM segmentation and Claude VLM"""
    
    def __init__(self, sam_processor: SAMSegmentationProcessor):
        self.sam_processor = sam_processor
        
    def prepare_segmentation_for_claude(self, frame: np.ndarray, 
                                      seg_frame: SegmentationFrame) -> Dict[str, Any]:
        """Prepare segmentation data for Claude VLM analysis"""
        
        # Extract object information
        objects = []
        for mask in seg_frame.masks:
            x, y, w, h = mask.bbox
            
            # Extract object region from frame
            object_region = frame[y:y+h, x:x+w]
            
            # Calculate additional properties
            object_info = {
                "id": mask.tracking_id,
                "bbox": {"x": x, "y": y, "width": w, "height": h},
                "center": {"x": mask.center[0], "y": mask.center[1]},
                "area_pixels": mask.area,
                "confidence": mask.confidence,
                "stability": mask.stability_score,
                "relative_size": mask.area / (frame.shape[0] * frame.shape[1]),
                "aspect_ratio": w / h if h > 0 else 1.0,
                "position_description": self._describe_position(mask.center, frame.shape)
            }
            
            objects.append(object_info)
        
        return {
            "frame_info": {
                "frame_id": seg_frame.frame_id,
                "timestamp": seg_frame.timestamp,
                "resolution": seg_frame.frame_resolution,
                "total_objects": seg_frame.total_objects
            },
            "objects": objects,
            "spatial_relationships": self._analyze_spatial_relationships(seg_frame.masks),
            "scene_layout": self._analyze_scene_layout(seg_frame.masks, frame.shape)
        }
    
    def _describe_position(self, center: Tuple[float, float], 
                          frame_shape: Tuple[int, int]) -> str:
        """Describe object position in natural language"""
        height, width = frame_shape
        x, y = center
        
        # Determine horizontal position
        if x < width * 0.33:
            h_pos = "left"
        elif x < width * 0.67:
            h_pos = "center"
        else:
            h_pos = "right"
        
        # Determine vertical position
        if y < height * 0.33:
            v_pos = "top"
        elif y < height * 0.67:
            v_pos = "middle"
        else:
            v_pos = "bottom"
        
        return f"{v_pos} {h_pos}"
    
    def _analyze_spatial_relationships(self, masks: List[SegmentationMask]) -> List[Dict]:
        """Analyze spatial relationships between objects"""
        relationships = []
        
        for i, mask1 in enumerate(masks):
            for j, mask2 in enumerate(masks):
                if i >= j:
                    continue
                
                # Calculate relative positions
                dx = mask2.center[0] - mask1.center[0]
                dy = mask2.center[1] - mask1.center[1]
                distance = np.sqrt(dx*dx + dy*dy)
                
                # Determine relationship
                if abs(dx) > abs(dy):
                    if dx > 0:
                        relation = "right of"
                    else:
                        relation = "left of"
                else:
                    if dy > 0:
                        relation = "below"
                    else:
                        relation = "above"
                
                relationships.append({
                    "object1_id": mask1.tracking_id,
                    "object2_id": mask2.tracking_id,
                    "relationship": relation,
                    "distance_pixels": distance
                })
        
        return relationships
    
    def _analyze_scene_layout(self, masks: List[SegmentationMask], 
                            frame_shape: Tuple[int, int]) -> Dict[str, Any]:
        """Analyze overall scene layout"""
        height, width = frame_shape
        
        # Divide frame into grid
        grid_rows, grid_cols = 3, 3
        grid = [[0 for _ in range(grid_cols)] for _ in range(grid_rows)]
        
        # Count objects in each grid cell
        for mask in masks:
            grid_x = int(mask.center[0] / width * grid_cols)
            grid_y = int(mask.center[1] / height * grid_rows)
            
            grid_x = min(grid_x, grid_cols - 1)
            grid_y = min(grid_y, grid_rows - 1)
            
            grid[grid_y][grid_x] += 1
        
        # Calculate layout metrics
        total_objects = len(masks)
        if total_objects > 0:
            avg_x = sum(mask.center[0] for mask in masks) / total_objects
            avg_y = sum(mask.center[1] for mask in masks) / total_objects
            
            layout_bias_x = (avg_x - width/2) / (width/2)  # -1 to 1
            layout_bias_y = (avg_y - height/2) / (height/2)  # -1 to 1
        else:
            layout_bias_x = 0.0
            layout_bias_y = 0.0
        
        return {
            "object_grid": grid,
            "total_objects": total_objects,
            "layout_bias": {
                "horizontal": layout_bias_x,  # Negative = left bias, Positive = right bias
                "vertical": layout_bias_y     # Negative = top bias, Positive = bottom bias
            },
            "density": total_objects / (width * height) * 10000,  # Objects per 10k pixels
            "coverage": sum(mask.area for mask in masks) / (width * height)  # Fraction covered
        }

# Real-time segmentation pipeline for Mentra integration
class MentraSegmentationPipeline:
    """Complete segmentation pipeline for Mentra glasses integration"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.sam_processor = SAMSegmentationProcessor(
            model_type=config.get("sam_model_type", "vit_b"),
            device=config.get("device", "auto")
        )
        self.claude_integration = SAMClaudeIntegration(self.sam_processor)
        
        # Performance tracking
        self.frame_queue = []
        self.max_queue_size = config.get("max_queue_size", 10)
        
    async def initialize(self) -> bool:
        """Initialize the segmentation pipeline"""
        logger.info("Initializing Mentra segmentation pipeline...")
        
        if not self.sam_processor.load_model():
            logger.error("Failed to load SAM model")
            return False
        
        logger.info("Segmentation pipeline initialized successfully")
        return True
    
    async def process_mentra_frame(self, frame: np.ndarray, 
                                 frame_id: int, timestamp: float,
                                 camera_pose: Optional[Dict] = None) -> Dict[str, Any]:
        """Process frame from Mentra glasses"""
        
        try:
            # Segment frame
            seg_frame = await self.sam_processor.segment_frame(frame, frame_id, timestamp)
            
            # Prepare data for Claude VLM
            claude_data = self.claude_integration.prepare_segmentation_for_claude(frame, seg_frame)
            
            # Export for 3D projection
            projection_data = self.sam_processor.export_masks_for_3d_projection(seg_frame)
            
            # Combine all results
            result = {
                "segmentation": {
                    "frame_id": seg_frame.frame_id,
                    "timestamp": seg_frame.timestamp,
                    "total_objects": seg_frame.total_objects,
                    "processing_time": seg_frame.processing_time,
                    "masks": [
                        {
                            "id": mask.tracking_id,
                            "bbox": mask.bbox,
                            "confidence": mask.confidence,
                            "area": mask.area,
                            "center": mask.center
                        }
                        for mask in seg_frame.masks
                    ]
                },
                "claude_ready_data": claude_data,
                "3d_projection_data": projection_data,
                "camera_pose": camera_pose,
                "performance": self.sam_processor.get_processing_stats()
            }
            
            # Add to processing queue for analysis
            self._add_to_queue(result)
            
            return result
            
        except Exception as e:
            logger.error(f"Error processing Mentra frame {frame_id}: {e}")
            return {
                "error": str(e),
                "frame_id": frame_id,
                "timestamp": timestamp
            }
    
    def _add_to_queue(self, result: Dict[str, Any]):
        """Add result to processing queue"""
        self.frame_queue.append(result)
        
        # Keep queue size manageable
        if len(self.frame_queue) > self.max_queue_size:
            self.frame_queue.pop(0)
    
    def get_recent_segmentation_history(self, num_frames: int = 5) -> List[Dict[str, Any]]:
        """Get recent segmentation history for temporal analysis"""
        return self.frame_queue[-num_frames:] if self.frame_queue else []
    
    def analyze_temporal_patterns(self) -> Dict[str, Any]:
        """Analyze temporal patterns in segmentation"""
        if len(self.frame_queue) < 2:
            return {"error": "Insufficient frames for temporal analysis"}
        
        # Track object persistence
        object_persistence = defaultdict(int)
        object_first_seen = {}
        object_last_seen = {}
        
        for frame_data in self.frame_queue:
            timestamp = frame_data.get("segmentation", {}).get("timestamp", 0)
            masks = frame_data.get("segmentation", {}).get("masks", [])
            
            for mask in masks:
                obj_id = mask["id"]
                object_persistence[obj_id] += 1
                
                if obj_id not in object_first_seen:
                    object_first_seen[obj_id] = timestamp
                object_last_seen[obj_id] = timestamp
        
        # Calculate statistics
        avg_persistence = sum(object_persistence.values()) / len(object_persistence) if object_persistence else 0
        
        # Identify stable vs transient objects
        stable_objects = [obj_id for obj_id, count in object_persistence.items() if count >= len(self.frame_queue) * 0.7]
        transient_objects = [obj_id for obj_id, count in object_persistence.items() if count < len(self.frame_queue) * 0.3]
        
        return {
            "total_unique_objects": len(object_persistence),
            "stable_objects": stable_objects,
            "transient_objects": transient_objects,
            "avg_object_persistence": avg_persistence,
            "frames_analyzed": len(self.frame_queue)
        }
    
    def create_segmentation_summary_for_claude(self) -> str:
        """Create natural language summary for Claude VLM"""
        if not self.frame_queue:
            return "No segmentation data available."
        
        recent_frame = self.frame_queue[-1]
        temporal_analysis = self.analyze_temporal_patterns()
        
        seg_data = recent_frame.get("segmentation", {})
        objects = seg_data.get("masks", [])
        
        # Create summary
        summary_parts = []
        
        # Current frame summary
        summary_parts.append(f"Currently detecting {len(objects)} objects in the scene.")
        
        if objects:
            # Object positions
            positions = [obj["center"] for obj in objects]
            avg_x = sum(pos[0] for pos in positions) / len(positions)
            avg_y = sum(pos[1] for pos in positions) / len(positions)
            
            # Describe distribution
            if len(objects) > 1:
                summary_parts.append("Objects are distributed across the field of view.")
            
            # Largest objects
            largest_obj = max(objects, key=lambda x: x["area"])
            summary_parts.append(f"The largest object occupies approximately {largest_obj['area']} pixels.")
        
        # Temporal patterns
        if temporal_analysis.get("total_unique_objects", 0) > 0:
            stable_count = len(temporal_analysis.get("stable_objects", []))
            transient_count = len(temporal_analysis.get("transient_objects", []))
            
            if stable_count > 0:
                summary_parts.append(f"{stable_count} objects appear to be stationary or persistent.")
            if transient_count > 0:
                summary_parts.append(f"{transient_count} objects appear to be moving or temporary.")
        
        return " ".join(summary_parts)

# Example usage and testing
if __name__ == "__main__":
    import asyncio
    
    async def test_sam_pipeline():
        """Test the SAM segmentation pipeline"""
        
        # Configuration
        config = {
            "sam_model_type": "vit_b",
            "device": "auto",
            "max_queue_size": 10
        }
        
        # Create pipeline
        pipeline = MentraSegmentationPipeline(config)
        
        # Initialize
        if not await pipeline.initialize():
            print("Failed to initialize pipeline")
            return
        
        # Test with sample frames
        for i in range(5):
            # Create test frame
            test_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            
            # Process frame
            result = await pipeline.process_mentra_frame(
                test_frame, i, time.time()
            )
            
            print(f"Frame {i}: {result.get('segmentation', {}).get('total_objects', 0)} objects detected")
        
        # Analyze temporal patterns
        temporal_analysis = pipeline.analyze_temporal_patterns()
        print("Temporal analysis:", temporal_analysis)
        
        # Create summary
        summary = pipeline.create_segmentation_summary_for_claude()
        print("Summary for Claude:", summary)
    
    # Run test
    asyncio.run(test_sam_pipeline())