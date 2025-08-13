import os
import numpy as np
import random
from typing import List, Tuple, Dict
import logging
from abc import ABC, abstractmethod

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class Config:
    NORMAL_DIR = 'X3D_Videos/Training_Normal_Videos_Anomaly'
    ANOMALY_DIR = 'X3D_Videos/Training_Anomaly_Videos'  # You'll need this
    OUTPUT_DIR = 'X3D_Videos/Adversarial_Training_Data'
    EXPECTED_SHAPE = (192, 16, 10, 10)
    
    # Attack parameters
    ATTACK_STRENGTH = 0.1
    NUM_ADVERSARIAL_PER_VIDEO = 5

class AdversarialTransformation(ABC):
    """Base class for adversarial transformations"""
    
    @abstractmethod
    def apply(self, x: np.ndarray, strength: float = 0.1) -> np.ndarray:
        pass

class NormalizingTransformations:
    """Transformations that make anomalous videos look more normal"""
    
    @staticmethod
    def temporal_smoothing(x: np.ndarray, strength: float = 0.1) -> np.ndarray:
        """Smooth temporal variations to make motion look more normal"""
        smoothed = x.copy()
        # Apply moving average across temporal dimension
        window_size = max(1, int(strength * x.shape[1]))
        if window_size > 1:
            for i in range(x.shape[1]):
                start = max(0, i - window_size // 2)
                end = min(x.shape[1], i + window_size // 2 + 1)
                smoothed[:, i, :, :] = np.mean(x[:, start:end, :, :], axis=1)
        return smoothed
    
    @staticmethod
    def spatial_denoising(x: np.ndarray, strength: float = 0.1) -> np.ndarray:
        """Remove spatial noise to make appearance more normal"""
        denoised = x.copy()
        # Apply gaussian-like smoothing
        noise_reduction = strength * np.std(x)
        # Simple spatial smoothing approximation
        for d in range(x.shape[0]):
            for t in range(x.shape[1]):
                frame = x[d, t, :, :]
                # Simple 3x3 average filter approximation
                if frame.shape[0] > 2 and frame.shape[1] > 2:
                    smoothed_frame = frame.copy()
                    for i in range(1, frame.shape[0]-1):
                        for j in range(1, frame.shape[1]-1):
                            neighborhood = frame[i-1:i+2, j-1:j+2]
                            smoothed_frame[i, j] = (1-strength) * frame[i, j] + strength * np.mean(neighborhood)
                    denoised[d, t, :, :] = smoothed_frame
        return denoised
    
    @staticmethod
    def intensity_normalization(x: np.ndarray, strength: float = 0.1) -> np.ndarray:
        """Normalize intensity distributions to look more like normal videos"""
        normalized = x.copy()
        # Move towards zero mean, unit variance
        current_mean = np.mean(x)
        current_std = np.std(x)
        target_mean = 0.0
        target_std = 1.0
        
        # Gradual normalization
        new_mean = (1 - strength) * current_mean + strength * target_mean
        new_std = (1 - strength) * current_std + strength * target_std
        
        if current_std > 0:
            normalized = (normalized - current_mean) / current_std
            normalized = normalized * new_std + new_mean
        
        return normalized
    
    @staticmethod
    def motion_dampening(x: np.ndarray, strength: float = 0.1) -> np.ndarray:
        """Reduce motion intensity to appear more normal"""
        dampened = x.copy()
        # Reduce temporal differences
        for t in range(1, x.shape[1]):
            motion = x[:, t, :, :] - x[:, t-1, :, :]
            dampened_motion = motion * (1 - strength)
            dampened[:, t, :, :] = dampened[:, t-1, :, :] + dampened_motion
        return dampened

class AnomalousTransformations:
    """Transformations that make normal videos look anomalous (but shouldn't fool robust detector)"""
    
    @staticmethod
    def fake_motion_injection(x: np.ndarray, strength: float = 0.1) -> np.ndarray:
        """Add fake motion patterns that look anomalous but preserve normal structure"""
        modified = x.copy()
        # Add periodic motion that's clearly artificial
        for t in range(x.shape[1]):
            # Sinusoidal fake motion
            motion_pattern = strength * np.sin(2 * np.pi * t / x.shape[1])
            modified[:, t, :, :] += motion_pattern
        return modified
    
    @staticmethod
    def superficial_noise_injection(x: np.ndarray, strength: float = 0.1) -> np.ndarray:
        """Add surface-level noise that looks anomalous but doesn't change core features"""
        noisy = x.copy()
        # Add structured noise that's easily identifiable
        noise_pattern = np.random.normal(0, strength * np.std(x), x.shape)
        # Make noise more obvious in high-activity regions
        activity_mask = np.abs(x) > np.percentile(np.abs(x), 75)
        noise_pattern[activity_mask] *= 2
        noisy += noise_pattern
        return noisy
    
    @staticmethod
    def fake_spatial_anomalies(x: np.ndarray, strength: float = 0.1) -> np.ndarray:
        """Add fake spatial anomalies that are detectable as artificial"""
        modified = x.copy()
        # Add geometric patterns that are clearly artificial
        d, t, h, w = x.shape
        
        # Add checkerboard-like patterns in random locations
        num_patterns = max(1, int(strength * 10))
        for _ in range(num_patterns):
            # Random location and size
            start_h = random.randint(0, max(1, h - 3))
            start_w = random.randint(0, max(1, w - 3))
            size = random.randint(2, min(4, h - start_h, w - start_w))
            
            # Add checkerboard pattern
            for i in range(size):
                for j in range(size):
                    if (i + j) % 2 == 0:
                        modified[:, :, start_h + i, start_w + j] += strength * np.std(x)
        
        return modified
    
    @staticmethod
    def temporal_pattern_injection(x: np.ndarray, strength: float = 0.1) -> np.ndarray:
        """Inject fake temporal patterns that look anomalous"""
        modified = x.copy()
        # Add artificial temporal patterns
        for d in range(x.shape[0]):
            for h in range(x.shape[2]):
                for w in range(x.shape[3]):
                    # Add sawtooth pattern
                    for t in range(x.shape[1]):
                        pattern_value = strength * (t % 4 - 2) * np.std(x)
                        modified[d, t, h, w] += pattern_value
        return modified

class RobustTrainingDataGenerator:
    """Generate adversarial training data for robust anomaly detection"""
    
    def __init__(self, config: Config = None):
        self.config = config or Config()
        
        # Initialize transformation sets
        self.normalizing_transforms = [
            NormalizingTransformations.temporal_smoothing,
            NormalizingTransformations.spatial_denoising,
            NormalizingTransformations.intensity_normalization,
            NormalizingTransformations.motion_dampening
        ]
        
        self.anomalous_transforms = [
            AnomalousTransformations.fake_motion_injection,
            AnomalousTransformations.superficial_noise_injection,
            AnomalousTransformations.fake_spatial_anomalies,
            AnomalousTransformations.temporal_pattern_injection
        ]
    
    def generate_adversarial_anomalies(self, anomaly_video: np.ndarray) -> List[Tuple[np.ndarray, str]]:
        """
        Generate adversarial versions of anomalous videos that look more normal
        but should still be detected as anomalous by a robust system
        """
        adversarial_anomalies = []
        
        for i, transform in enumerate(self.normalizing_transforms):
            try:
                # Apply normalizing transformation with varying strengths
                for strength in [0.1, 0.3, 0.5]:
                    transformed = transform(anomaly_video, strength)
                    label = f"adv_anomaly_normalize_{i}_str{int(strength*10)}"
                    adversarial_anomalies.append((transformed, label))
            except Exception as e:
                logger.warning(f"Failed to apply normalizing transform {i}: {e}")
        
        return adversarial_anomalies
    
    def generate_adversarial_normals(self, normal_video: np.ndarray) -> List[Tuple[np.ndarray, str]]:
        """
        Generate adversarial versions of normal videos that look anomalous
        but should still be detected as normal by a robust system
        """
        adversarial_normals = []
        
        for i, transform in enumerate(self.anomalous_transforms):
            try:
                # Apply anomalous-looking transformation with varying strengths
                for strength in [0.1, 0.2, 0.4]:
                    transformed = transform(normal_video, strength)
                    label = f"adv_normal_anomalize_{i}_str{int(strength*10)}"
                    adversarial_normals.append((transformed, label))
            except Exception as e:
                logger.warning(f"Failed to apply anomalous transform {i}: {e}")
        
        return adversarial_normals
    
    def generate_mixed_adversarials(self, normal_video: np.ndarray, 
                                   anomaly_video: np.ndarray) -> List[Tuple[np.ndarray, str]]:
        """
        Generate mixed adversarial examples using both normal and anomalous videos
        """
        mixed_adversarials = []
        
        try:
            # Strategy 1: Blend normal and anomalous features
            for blend_ratio in [0.2, 0.5, 0.8]:
                blended = blend_ratio * normal_video + (1 - blend_ratio) * anomaly_video
                label = f"mixed_blend_{int(blend_ratio*10)}"
                # This should be labeled based on which component dominates
                true_label = "normal" if blend_ratio > 0.5 else "anomaly"
                mixed_adversarials.append((blended, f"{label}_{true_label}"))
            
            # Strategy 2: Spatial mixing
            mixed_spatial = normal_video.copy()
            # Replace random spatial regions with anomalous content
            d, t, h, w = normal_video.shape
            num_patches = random.randint(1, 3)
            
            for _ in range(num_patches):
                # Random patch
                patch_h = random.randint(1, h//2)
                patch_w = random.randint(1, w//2)
                start_h = random.randint(0, h - patch_h)
                start_w = random.randint(0, w - patch_w)
                
                mixed_spatial[:, :, start_h:start_h+patch_h, start_w:start_w+patch_w] = \
                    anomaly_video[:, :, start_h:start_h+patch_h, start_w:start_w+patch_w]
            
            mixed_adversarials.append((mixed_spatial, "mixed_spatial_normal"))
            
            # Strategy 3: Temporal mixing
            mixed_temporal = normal_video.copy()
            # Replace random temporal segments
            num_segments = random.randint(1, 2)
            
            for _ in range(num_segments):
                seg_length = random.randint(1, t//3)
                start_t = random.randint(0, t - seg_length)
                mixed_temporal[:, start_t:start_t+seg_length, :, :] = \
                    anomaly_video[:, start_t:start_t+seg_length, :, :]
            
            mixed_adversarials.append((mixed_temporal, "mixed_temporal_normal"))
            
        except Exception as e:
            logger.warning(f"Failed to generate mixed adversarials: {e}")
        
        return mixed_adversarials
    
    def create_training_dataset(self):
        """Create comprehensive adversarial training dataset"""
        os.makedirs(self.config.OUTPUT_DIR, exist_ok=True)
        
        # Load normal videos
        normal_files = [f for f in os.listdir(self.config.NORMAL_DIR) 
                       if f.endswith('.npy') and 'Normal' in f and 'pseudo' not in f]
        
        # Load anomalous videos (you need to have these)
        anomaly_files = []
        if os.path.exists(self.config.ANOMALY_DIR):
            anomaly_files = [f for f in os.listdir(self.config.ANOMALY_DIR) 
                           if f.endswith('.npy') and 'Anomaly' in f]
        
        normal_videos = []
        anomaly_videos = []
        
        # Load normal videos
        for f in normal_files:
            try:
                video = np.load(os.path.join(self.config.NORMAL_DIR, f))
                if video.shape == self.config.EXPECTED_SHAPE:
                    normal_videos.append((video, f))
            except Exception as e:
                logger.error(f"Error loading normal video {f}: {e}")
        
        # Load anomaly videos
        for f in anomaly_files:
            try:
                video = np.load(os.path.join(self.config.ANOMALY_DIR, f))
                if video.shape == self.config.EXPECTED_SHAPE:
                    anomaly_videos.append((video, f))
            except Exception as e:
                logger.error(f"Error loading anomaly video {f}: {e}")
        
        logger.info(f"Loaded {len(normal_videos)} normal and {len(anomaly_videos)} anomaly videos")
        
        # Generate adversarial examples
        dataset_info = []
        
        # 1. Generate adversarial anomalies (anomalies made to look normal)
        for anomaly_video, filename in anomaly_videos:
            adv_anomalies = self.generate_adversarial_anomalies(anomaly_video)
            
            for adv_video, label in adv_anomalies:
                output_filename = f"{filename.replace('.npy', '')}_{label}.npy"
                output_path = os.path.join(self.config.OUTPUT_DIR, output_filename)
                np.save(output_path, adv_video)
                
                # Record: this should still be classified as anomaly
                dataset_info.append({
                    'filename': output_filename,
                    'true_label': 'anomaly',
                    'attack_type': 'normalize_anomaly',
                    'original_file': filename
                })
        
        # 2. Generate adversarial normals (normals made to look anomalous)
        for normal_video, filename in normal_videos:
            adv_normals = self.generate_adversarial_normals(normal_video)
            
            for adv_video, label in adv_normals:
                output_filename = f"{filename.replace('.npy', '')}_{label}.npy"
                output_path = os.path.join(self.config.OUTPUT_DIR, output_filename)
                np.save(output_path, adv_video)
                
                # Record: this should still be classified as normal
                dataset_info.append({
                    'filename': output_filename,
                    'true_label': 'normal',
                    'attack_type': 'anomalize_normal',
                    'original_file': filename
                })
        
        # 3. Generate mixed adversarials (if we have both types)
        if normal_videos and anomaly_videos:
            for normal_video, normal_file in normal_videos[:5]:  # Limit for demo
                for anomaly_video, anomaly_file in anomaly_videos[:5]:
                    mixed_advs = self.generate_mixed_adversarials(normal_video, anomaly_video)
                    
                    for adv_video, label in mixed_advs:
                        true_label = label.split('_')[-1]  # Extract true label
                        output_filename = f"mixed_{normal_file.replace('.npy', '')}_{anomaly_file.replace('.npy', '')}_{label}.npy"
                        output_path = os.path.join(self.config.OUTPUT_DIR, output_filename)
                        np.save(output_path, adv_video)
                        
                        dataset_info.append({
                            'filename': output_filename,
                            'true_label': true_label,
                            'attack_type': 'mixed_adversarial',
                            'original_files': [normal_file, anomaly_file]
                        })
        
        # Save dataset information
        import json
        with open(os.path.join(self.config.OUTPUT_DIR, 'dataset_info.json'), 'w') as f:
            json.dump(dataset_info, f, indent=2)
        
        logger.info(f"Generated {len(dataset_info)} adversarial training examples")
        logger.info("Dataset info saved to dataset_info.json")
        
        return dataset_info

def main():
    """Main execution"""
    generator = RobustTrainingDataGenerator()
    dataset_info = generator.create_training_dataset()
    
    print(f"\nGenerated adversarial training dataset with {len(dataset_info)} examples")
    print(f"Files saved to: {generator.config.OUTPUT_DIR}")
    
    # Print summary
    attack_types = {}
    true_labels = {}
    
    for info in dataset_info:
        attack_type = info['attack_type']
        true_label = info['true_label']
        
        attack_types[attack_type] = attack_types.get(attack_type, 0) + 1
        true_labels[true_label] = true_labels.get(true_label, 0) + 1
    
    print("\nDataset Summary:")
    print("Attack Types:", attack_types)
    print("True Labels:", true_labels)

if __name__ == '__main__':
    main() 