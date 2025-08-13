"""
Advanced Adversarial Detection and Training modules for QIRADS framework.
Includes geometric inconsistency analysis and progressive geometric hardening.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Dict, Optional, Any
import math


class GeometricInconsistencyAnalyzer(nn.Module):
    """Analyzes geometric inconsistencies to detect adversarial examples."""
    
    def __init__(self, feature_dim: int = 192, analysis_depth: int = 3):
        super().__init__()
        self.feature_dim = feature_dim
        self.analysis_depth = analysis_depth
        
        # Multi-scale geometric analysis networks
        self.geometric_analyzers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(feature_dim, feature_dim // (2**i)),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(feature_dim // (2**i), feature_dim // (2**(i+1))),
                nn.GELU(),
                nn.Linear(feature_dim // (2**(i+1)), 1),
                nn.Sigmoid()
            ) for i in range(analysis_depth)
        ])
        
        # Geometric feature extractors
        self.curvature_estimator = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.GELU(),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
        self.manifold_distance_estimator = nn.Sequential(
            nn.Linear(feature_dim * 2, 128),
            nn.GELU(),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.ReLU()  # Distance is non-negative
        )
        
        # Reference geometric statistics
        self.register_buffer('normal_curvature_mean', torch.tensor(0.5))
        self.register_buffer('normal_curvature_std', torch.tensor(0.1))
        self.register_buffer('normal_distance_mean', torch.tensor(1.0))
        self.register_buffer('normal_distance_std', torch.tensor(0.2))
        
    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        """
        Analyze geometric inconsistencies in input features.
        Args:
            input_features: [B, T, H, W, C] or [B, N, C]
        Returns:
            geometric_inconsistency_score: [B] inconsistency scores
        """
        # Flatten if needed
        if len(input_features.shape) == 5:
            B, T, H, W, C = input_features.shape
            features = input_features.view(B, T * H * W, C)
        else:
            features = input_features
            B = features.shape[0]
        
        # Average over spatial/temporal dimensions for global analysis
        global_features = features.mean(dim=1)  # [B, C]
        
        # Multi-scale geometric analysis
        geometric_scores = []
        for analyzer in self.geometric_analyzers:
            score = analyzer(global_features)  # [B, 1]
            geometric_scores.append(score)
        
        # Estimate local curvature
        curvature = self.curvature_estimator(global_features)  # [B, 1]
        
        # Detect curvature anomalies
        curvature_z_score = torch.abs(
            (curvature.squeeze() - self.normal_curvature_mean) / (self.normal_curvature_std + 1e-8)
        )
        
        # Estimate manifold distances (pairwise within batch)
        distance_scores = []
        for i in range(min(B, 10)):  # Limit for efficiency
            for j in range(i + 1, min(B, 10)):
                pairwise_features = torch.cat([global_features[i:i+1], global_features[j:j+1]], dim=-1)
                distance = self.manifold_distance_estimator(pairwise_features)
                distance_scores.append(distance)
        
        if distance_scores:
            avg_distance = torch.stack(distance_scores).mean()
            distance_anomaly = torch.abs(
                (avg_distance - self.normal_distance_mean) / (self.normal_distance_std + 1e-8)
            )
        else:
            distance_anomaly = torch.tensor(0.0, device=global_features.device)
        
        # Combine all geometric inconsistency measures
        geometric_inconsistency = torch.stack(geometric_scores, dim=-1).mean(dim=-1).squeeze()  # [B]
        
        # Add curvature and distance anomalies
        if geometric_inconsistency.dim() == 0:  # Scalar case
            geometric_inconsistency = geometric_inconsistency.unsqueeze(0).expand(B)
        
        total_inconsistency = (
            geometric_inconsistency + 
            0.3 * curvature_z_score + 
            0.2 * distance_anomaly.expand(B)
        )
        
        return total_inconsistency
    
    def update_normal_statistics(self, normal_features: torch.Tensor):
        """Update statistics from normal data."""
        with torch.no_grad():
            if len(normal_features.shape) == 5:
                features = normal_features.view(normal_features.shape[0], -1, normal_features.shape[-1])
            else:
                features = normal_features
            
            global_features = features.mean(dim=1)
            
            # Update curvature statistics
            curvatures = self.curvature_estimator(global_features)
            self.normal_curvature_mean = 0.99 * self.normal_curvature_mean + 0.01 * curvatures.mean()
            self.normal_curvature_std = 0.99 * self.normal_curvature_std + 0.01 * curvatures.std()
            
            # Update distance statistics
            B = global_features.shape[0]
            distances = []
            for i in range(min(B, 5)):
                for j in range(i + 1, min(B, 5)):
                    pairwise = torch.cat([global_features[i:i+1], global_features[j:j+1]], dim=-1)
                    distance = self.manifold_distance_estimator(pairwise)
                    distances.append(distance)
            
            if distances:
                distance_tensor = torch.stack(distances)
                self.normal_distance_mean = 0.99 * self.normal_distance_mean + 0.01 * distance_tensor.mean()
                self.normal_distance_std = 0.99 * self.normal_distance_std + 0.01 * distance_tensor.std()


class AdaptiveThresholdLearner(nn.Module):
    """Learns adaptive thresholds for adversarial detection."""
    
    def __init__(self, initial_threshold: float = 0.5, learning_rate: float = 0.01):
        super().__init__()
        self.learning_rate = learning_rate
        
        # Learnable threshold parameters
        self.log_threshold = nn.Parameter(torch.log(torch.tensor(initial_threshold)))
        
        # Threshold adaptation history
        self.register_buffer('detection_history', torch.zeros(100))  # Last 100 detections
        self.register_buffer('history_index', torch.tensor(0, dtype=torch.long))
        
        # Statistics for threshold adaptation
        self.register_buffer('false_positive_rate', torch.tensor(0.05))  # Target FPR
        self.register_buffer('current_fpr', torch.tensor(0.05))
        
    def forward(self) -> torch.Tensor:
        """Get current adaptive threshold."""
        return torch.sigmoid(self.log_threshold)
    
    def get_threshold(self) -> torch.Tensor:
        """Public method to get threshold."""
        return self.forward()
    
    def update_threshold(self, predictions: torch.Tensor, true_labels: torch.Tensor):
        """
        Update threshold based on recent performance.
        Args:
            predictions: [B] adversarial scores
            true_labels: [B] true labels (1 for adversarial, 0 for normal)
        """
        with torch.no_grad():
            current_threshold = self.get_threshold()
            
            # Make binary predictions
            binary_predictions = (predictions > current_threshold).float()
            
            # Update detection history
            batch_size = predictions.shape[0]
            for i in range(batch_size):
                self.detection_history[self.history_index] = binary_predictions[i]
                self.history_index = (self.history_index + 1) % 100
            
            # Compute current false positive rate
            normal_mask = (true_labels == 0)
            if normal_mask.sum() > 0:
                current_fp = ((binary_predictions == 1) & normal_mask).float().mean()
                self.current_fpr = 0.9 * self.current_fpr + 0.1 * current_fp
            
            # Adapt threshold to maintain target FPR
            if self.current_fpr > self.false_positive_rate:
                # Too many false positives, increase threshold
                self.log_threshold.data += self.learning_rate
            elif self.current_fpr < self.false_positive_rate * 0.5:
                # Too few detections, decrease threshold
                self.log_threshold.data -= self.learning_rate
            
            # Clamp threshold to reasonable range
            self.log_threshold.data = torch.clamp(self.log_threshold.data, -3.0, 3.0)


class AdversarialDetector(nn.Module):
    """Complete real-time adversarial detection module."""
    
    def __init__(self, feature_dim: int = 192):
        super().__init__()
        self.feature_dim = feature_dim
        
        # Core detection components
        self.geometric_analyzer = GeometricInconsistencyAnalyzer(feature_dim)
        self.threshold_learner = AdaptiveThresholdLearner()
        
        # Additional inconsistency analyzers
        self.temporal_inconsistency_net = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.GELU(),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
        self.spatial_inconsistency_net = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.GELU(),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
        # Feature fusion for final detection
        self.detection_fusion = nn.Sequential(
            nn.Linear(4, 16),  # geometric + temporal + spatial + threshold
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(16, 8),
            nn.GELU(),
            nn.Linear(8, 1),
            nn.Sigmoid()
        )
        
    def forward(self, input_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Detect adversarial examples in real-time.
        Args:
            input_features: [B, T, H, W, C] input features
        Returns:
            Tuple of (is_adversarial, adversarial_scores)
        """
        # Geometric inconsistency analysis
        geometric_score = self.geometric_analyzer(input_features)  # [B]
        
        # Temporal inconsistency analysis
        if len(input_features.shape) == 5:
            B, T, H, W, C = input_features.shape
            # Analyze temporal smoothness
            temporal_features = input_features.mean(dim=(2, 3))  # [B, T, C]
            temporal_diffs = torch.diff(temporal_features, dim=1)  # [B, T-1, C]
            temporal_consistency = temporal_diffs.norm(dim=-1).mean(dim=-1)  # [B]
            temporal_score = self.temporal_inconsistency_net(
                temporal_features.mean(dim=1)  # [B, C]
            ).squeeze(-1)  # [B]
        else:
            temporal_score = torch.zeros(input_features.shape[0], device=input_features.device)
        
        # Spatial inconsistency analysis
        if len(input_features.shape) == 5:
            # Analyze spatial smoothness
            spatial_features = input_features.mean(dim=1)  # [B, H, W, C]
            B, H, W, C = spatial_features.shape
            spatial_diffs_h = torch.diff(spatial_features, dim=1)  # [B, H-1, W, C]
            spatial_diffs_w = torch.diff(spatial_features, dim=2)  # [B, H, W-1, C]
            spatial_consistency = (
                spatial_diffs_h.norm(dim=-1).mean(dim=(1, 2)) + 
                spatial_diffs_w.norm(dim=-1).mean(dim=(1, 2))
            ) / 2  # [B]
            spatial_score = self.spatial_inconsistency_net(
                spatial_features.mean(dim=(1, 2))  # [B, C]
            ).squeeze(-1)  # [B]
        else:
            spatial_score = torch.zeros(input_features.shape[0], device=input_features.device)
        
        # Get adaptive threshold
        threshold = self.threshold_learner.get_threshold()
        threshold_feature = threshold.expand(input_features.shape[0])  # [B]
        
        # Fuse all detection features
        detection_features = torch.stack([
            geometric_score,
            temporal_score,
            spatial_score,
            threshold_feature
        ], dim=-1)  # [B, 4]
        
        # Final adversarial score
        adversarial_scores = self.detection_fusion(detection_features).squeeze(-1)  # [B]
        
        # Binary detection decision
        is_adversarial = adversarial_scores > threshold
        
        return is_adversarial, adversarial_scores
    
    def topological_inconsistency(self, input_features: torch.Tensor) -> torch.Tensor:
        """Compute topological inconsistency (placeholder for integration)."""
        # This would integrate with TopologicalInvarianceModule
        return torch.zeros(input_features.shape[0], device=input_features.device)
    
    def causal_inconsistency(self, input_features: torch.Tensor) -> torch.Tensor:
        """Compute causal inconsistency (placeholder for integration)."""
        # This would integrate with CausalConsistencyRegularizer
        return torch.zeros(input_features.shape[0], device=input_features.device)
    
    def combine_scores(self, geo_score: torch.Tensor, topo_score: torch.Tensor, 
                      causal_score: torch.Tensor) -> torch.Tensor:
        """Combine different inconsistency scores."""
        return 0.5 * geo_score + 0.3 * topo_score + 0.2 * causal_score
    
    def update_normal_statistics(self, normal_features: torch.Tensor):
        """Update normal data statistics for all components."""
        self.geometric_analyzer.update_normal_statistics(normal_features)


class ProgressiveGeometricTraining:
    """Progressive geometric hardening training strategy."""
    
    def __init__(self, model: nn.Module, geometric_complexity_schedule: List[float]):
        self.model = model
        self.complexity_schedule = geometric_complexity_schedule
        self.current_epoch = 0
        
        # Geometric transformation modules
        self.geometric_transforms = GeometricTransformations()
        
    def train_epoch(self, data_loader: Any, optimizer: Any, epoch: int) -> Dict[str, float]:
        """
        Train one epoch with progressive geometric hardening.
        Args:
            data_loader: Training data loader
            optimizer: Optimizer
            epoch: Current epoch number
        Returns:
            Dictionary of training metrics
        """
        self.current_epoch = epoch
        current_complexity = self._get_current_complexity()
        
        total_loss = 0.0
        total_samples = 0
        
        self.model.train()
        
        for batch_idx, batch in enumerate(data_loader):
            if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                # Unpack batch based on your dataset structure
                if len(batch) == 4:  # Training mode: (normal_feat, normal_label, anomaly_feat, anomaly_label)
                    normal_feat, normal_label, anomaly_feat, anomaly_label = batch
                    features = torch.cat([normal_feat, anomaly_feat], dim=0)
                    labels = torch.cat([normal_label, anomaly_label], dim=0)
                else:  # Test mode: (features, labels)
                    features, labels = batch
            else:
                features = batch
                labels = torch.zeros(features.shape[0])  # Default labels
            
            # Apply geometric transformations at current complexity level
            geometric_features = self.apply_geometric_constraints(
                features, complexity_level=current_complexity
            )
            
            # Forward pass through QIRADS model
            if hasattr(self.model, 'forward') and callable(self.model.forward):
                try:
                    model_output = self.model(geometric_features)
                    
                    # Handle different output formats
                    if isinstance(model_output, dict):
                        anomaly_scores = model_output.get('anomaly_score', model_output.get('logits'))
                        reg_losses = model_output.get('regularization_losses', {})
                    else:
                        anomaly_scores = model_output
                        reg_losses = {}
                    
                    # Compute primary anomaly detection loss
                    if anomaly_scores is not None:
                        if len(anomaly_scores.shape) > 1:
                            anomaly_scores = anomaly_scores.squeeze()
                        
                        # Convert labels to appropriate device and type
                        labels = labels.to(anomaly_scores.device).float()
                        
                        # Primary loss (binary cross-entropy)
                        primary_loss = F.binary_cross_entropy_with_logits(anomaly_scores, labels)
                    else:
                        primary_loss = torch.tensor(0.0, device=features.device)
                    
                    # Add regularization losses
                    total_reg_loss = sum(reg_losses.values()) if reg_losses else torch.tensor(0.0, device=features.device)
                    
                    # Geometric consistency loss
                    geometric_loss = self._compute_geometric_consistency_loss(features, geometric_features)
                    
                    # Total loss
                    total_batch_loss = primary_loss + 0.1 * total_reg_loss + 0.05 * geometric_loss
                    
                except Exception as e:
                    print(f"Error in forward pass: {e}")
                    # Fallback: simple MSE loss
                    total_batch_loss = F.mse_loss(features.mean(), labels.float().mean())
            else:
                # Fallback for models without proper forward method
                total_batch_loss = torch.tensor(0.0, device=features.device, requires_grad=True)
            
            # Backward pass
            optimizer.zero_grad()
            total_batch_loss.backward()
            
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            # Accumulate metrics
            total_loss += total_batch_loss.item()
            total_samples += features.shape[0]
        
        avg_loss = total_loss / max(len(data_loader), 1)
        
        return {
            'loss': avg_loss,
            'complexity': current_complexity,
            'epoch': epoch
        }
    
    def _get_current_complexity(self) -> float:
        """Get current geometric complexity based on epoch."""
        if self.current_epoch < len(self.complexity_schedule):
            return self.complexity_schedule[self.current_epoch]
        else:
            return self.complexity_schedule[-1]  # Use maximum complexity
    
    def apply_geometric_constraints(self, features: torch.Tensor, 
                                  complexity_level: float) -> torch.Tensor:
        """
        Apply geometric transformations based on complexity level.
        Args:
            features: [B, T, H, W, C] input features
            complexity_level: Complexity level [0, 1]
        Returns:
            Transformed features with geometric constraints
        """
        if complexity_level == 0.0:
            return features  # No transformation
        
        # Apply progressive geometric transformations
        transformed_features = features.clone()
        
        # Riemannian metric constraints (increasing with complexity)
        if complexity_level > 0.2:
            transformed_features = self.geometric_transforms.apply_riemannian_constraint(
                transformed_features, strength=complexity_level * 0.5
            )
        
        # Topological constraints
        if complexity_level > 0.4:
            transformed_features = self.geometric_transforms.apply_topological_constraint(
                transformed_features, strength=complexity_level * 0.3
            )
        
        # Causal constraints
        if complexity_level > 0.6:
            transformed_features = self.geometric_transforms.apply_causal_constraint(
                transformed_features, strength=complexity_level * 0.2
            )
        
        # Information-theoretic constraints
        if complexity_level > 0.8:
            transformed_features = self.geometric_transforms.apply_information_constraint(
                transformed_features, strength=complexity_level * 0.1
            )
        
        return transformed_features
    
    def _compute_geometric_consistency_loss(self, original: torch.Tensor, 
                                          transformed: torch.Tensor) -> torch.Tensor:
        """Compute loss to ensure geometric consistency."""
        # Encourage semantic preservation while allowing geometric transformation
        feature_distance = F.mse_loss(original, transformed)
        
        # Penalize excessive transformation
        transformation_magnitude = torch.norm(transformed - original, p=2, dim=-1).mean()
        
        consistency_loss = 0.1 * feature_distance + 0.01 * transformation_magnitude
        
        return consistency_loss


class GeometricTransformations(nn.Module):
    """Geometric transformations for progressive hardening."""
    
    def __init__(self):
        super().__init__()
        
        # Learnable transformation parameters
        self.riemannian_transform = nn.Linear(192, 192)
        self.topological_transform = nn.Linear(192, 192)
        self.causal_transform = nn.Linear(192, 192)
        self.information_transform = nn.Linear(192, 192)
        
    def apply_riemannian_constraint(self, features: torch.Tensor, strength: float) -> torch.Tensor:
        """Apply Riemannian geometric constraints."""
        if len(features.shape) == 5:
            B, T, H, W, C = features.shape
            features_flat = features.view(-1, C)
            
            # Apply Riemannian transformation
            transformed = self.riemannian_transform(features_flat)
            transformed = features_flat + strength * (transformed - features_flat)
            
            return transformed.view(B, T, H, W, C)
        else:
            transformed = self.riemannian_transform(features)
            return features + strength * (transformed - features)
    
    def apply_topological_constraint(self, features: torch.Tensor, strength: float) -> torch.Tensor:
        """Apply topological constraints."""
        if len(features.shape) == 5:
            B, T, H, W, C = features.shape
            features_flat = features.view(-1, C)
            
            # Apply topological transformation
            transformed = self.topological_transform(features_flat)
            transformed = features_flat + strength * (transformed - features_flat)
            
            return transformed.view(B, T, H, W, C)
        else:
            transformed = self.topological_transform(features)
            return features + strength * (transformed - features)
    
    def apply_causal_constraint(self, features: torch.Tensor, strength: float) -> torch.Tensor:
        """Apply causal consistency constraints."""
        if len(features.shape) == 5:
            B, T, H, W, C = features.shape
            features_flat = features.view(-1, C)
            
            # Apply causal transformation
            transformed = self.causal_transform(features_flat)
            transformed = features_flat + strength * (transformed - features_flat)
            
            return transformed.view(B, T, H, W, C)
        else:
            transformed = self.causal_transform(features)
            return features + strength * (transformed - features)
    
    def apply_information_constraint(self, features: torch.Tensor, strength: float) -> torch.Tensor:
        """Apply information-theoretic constraints."""
        if len(features.shape) == 5:
            B, T, H, W, C = features.shape
            features_flat = features.view(-1, C)
            
            # Apply information-theoretic transformation
            transformed = self.information_transform(features_flat)
            transformed = features_flat + strength * (transformed - features_flat)
            
            return transformed.view(B, T, H, W, C)
        else:
            transformed = self.information_transform(features)
            return features + strength * (transformed - features)
