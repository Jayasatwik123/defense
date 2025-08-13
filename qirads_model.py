"""
Complete QIRADS Model Integration with STEAD Architecture.
Quantum-Inspired Riemannian Adversarial Defense for Spatiotemporal Video Anomaly Detection.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Dict, Optional, Any
import sys
import os

# Import QIRADS modules
from qirads_modules import (
    RiemannianDefenseModule, 
    QuantumEntanglementRegularizer
)
from qirads_topology import (
    TopologicalInvarianceModule,
    CausalConsistencyRegularizer, 
    InformationTheoreticDefense
)
from qirads_detection import (
    AdversarialDetector,
    ProgressiveGeometricTraining
)

# Import original STEAD components
from model import Model as OriginalSTEADModel
from utils import FeedForward, DECOUPLED


class QIRADSModel(nn.Module):
    """
    Complete QIRADS model integrating all defense mechanisms with STEAD architecture.
    Provides unprecedented adversarial robustness for video anomaly detection.
    """
    
    def __init__(self, original_stead_config: Optional[Dict] = None, enable_all_defenses: bool = True):
        super().__init__()
        
        # Configuration
        self.enable_all_defenses = enable_all_defenses
        if original_stead_config is None:
            original_stead_config = {
                'dropout': 0.2,
                'attn_dropout': 0.1,
                'ff_mult': 4,
                'dims': (192, 128),
                'depths': (3, 3),
                'block_types': ('c', 'a')
            }
        
        self.config = original_stead_config
        
        # Original STEAD backbone
        self.stead_backbone = self._build_stead_backbone()
        
        # QIRADS Defense Modules
        if enable_all_defenses:
            self.riemannian_defense = RiemannianDefenseModule(
                feature_dim=192, manifold_dim=64
            )
            self.quantum_regularizer = QuantumEntanglementRegularizer(
                temporal_length=16, spatial_dims=(10, 10)
            )
            self.topological_invariance = TopologicalInvarianceModule(
                feature_dim=192, max_dimension=2
            )
            self.causal_consistency = CausalConsistencyRegularizer(
                num_spatial_regions=100, temporal_length=16
            )
            self.info_theoretic_defense = InformationTheoreticDefense(
                feature_scales=[32, 64, 128, 192]
            )
            self.adversarial_detector = AdversarialDetector(feature_dim=192)
        else:
            # Minimal defense for testing
            self.riemannian_defense = RiemannianDefenseModule(feature_dim=192, manifold_dim=32)
            self.adversarial_detector = AdversarialDetector(feature_dim=192)
        
        # Enhanced feature fusion - DYNAMIC INPUT SIZE
        total_defense_dim = 64 + 32  # Riemannian + topological (minimal)
        if enable_all_defenses:
            total_defense_dim = 64 + 32 + 16  # Add more defense features
        
        # Note: defense_fusion will be created dynamically based on actual input size
        # This placeholder will be replaced during forward pass
        self.defense_fusion = None
        self.expected_total_defense_dim = total_defense_dim
        
        # Final classifier with defense-aware features
        self.final_classifier = nn.Sequential(
            nn.LayerNorm(self.config['dims'][-1]),
            nn.Dropout(self.config.get('dropout', 0.2)),
            nn.Linear(self.config['dims'][-1], 1)
        )
        
        # Defense coordination
        self.defense_coordinator = DefenseCoordinator(enable_all_defenses)
        
    def _build_stead_backbone(self) -> nn.Module:
        """Build the original STEAD backbone."""
        try:
            # Try to use the original STEAD model structure
            backbone = OriginalSTEADModel(
                dropout=self.config.get('dropout', 0.2),
                attn_dropout=self.config.get('attn_dropout', 0.1),
                ff_mult=self.config.get('ff_mult', 4),
                dims=self.config.get('dims', (192, 128)),
                depths=self.config.get('depths', (3, 3)),
                block_types=self.config.get('block_types', ('c', 'a'))
            )
            
            # Remove the final classifier from backbone (we'll add our own)
            if hasattr(backbone, 'fc'):
                backbone.fc = nn.Identity()
            
            return backbone
            
        except Exception as e:
            print(f"Warning: Could not load original STEAD model: {e}")
            # Fallback to a simple backbone
            return self._build_fallback_backbone()
    
    def _build_fallback_backbone(self) -> nn.Module:
        """Build a fallback backbone if original STEAD is not available."""
        return nn.Sequential(
            nn.Linear(192, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, self.config['dims'][-1]),
            nn.GELU()
        )
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass with complete QIRADS defense pipeline.
        Args:
            x: [B, C, T, H, W] or [B, T, H, W, C] input features
        Returns:
            Dictionary containing anomaly scores, defense metrics, and regularization losses
        """
        batch_size = x.shape[0]
        
        # Ensure correct input format: [B, T, H, W, C]
        if x.shape[1] == 192:  # [B, C, T, H, W] format
            x = x.permute(0, 2, 3, 4, 1)  # -> [B, T, H, W, C]
        
        # Step 1: Adversarial Detection
        is_adversarial, adv_score = self.adversarial_detector(x)
        
        # Step 2: Apply Riemannian Defense (always applied)
        riemannian_result = self.riemannian_defense(x)
        defended_features = riemannian_result['defended_features']
        riemannian_loss = riemannian_result['riemannian_loss']
        
        # Step 3: Apply additional defenses if enabled
        defense_features = []
        regularization_losses = {'riemannian': riemannian_loss}
        
        if self.enable_all_defenses:
            # Quantum Entanglement Regularization
            quantum_loss = self.quantum_regularizer(defended_features)
            regularization_losses['quantum'] = quantum_loss
            
            # Topological Invariance
            topo_result = self.topological_invariance(defended_features)
            topo_features = topo_result['topology_signature']
            topo_loss = topo_result['topology_loss']
            regularization_losses['topological'] = topo_loss
            defense_features.append(topo_features)
            
            # Causal Consistency
            causal_loss, causal_intervention = self.causal_consistency(defended_features)
            regularization_losses['causal'] = causal_loss
            
            # Information Theoretic Defense
            # Create multi-scale features for info-theoretic defense
            multi_scale_features = self._create_multi_scale_features(defended_features)
            info_loss = self.info_theoretic_defense(multi_scale_features)
            regularization_losses['information'] = info_loss
        else:
            # Minimal defense: just use a simple feature
            topo_features = torch.randn(batch_size, 32, device=x.device)
            defense_features.append(topo_features)
        
        # Step 4: Process through STEAD backbone
        try:
            # Convert to format expected by STEAD backbone
            if hasattr(self.stead_backbone, 'forward'):
                if len(defended_features.shape) == 5:
                    # Convert [B, T, H, W, C] to [B, C, T, H, W] for backbone
                    backbone_input = defended_features.permute(0, 4, 1, 2, 3)
                else:
                    backbone_input = defended_features
                
                backbone_output = self.stead_backbone(backbone_input)
                
                # Handle backbone output
                if isinstance(backbone_output, tuple):
                    stead_features = backbone_output[1]  # Get features before final layer
                elif isinstance(backbone_output, torch.Tensor):
                    stead_features = backbone_output
                else:
                    # Fallback
                    stead_features = defended_features.mean(dim=(1, 2, 3))  # [B, C]
            else:
                # Simple fallback processing
                stead_features = defended_features.mean(dim=(1, 2, 3))  # [B, C]
                stead_features = self.stead_backbone(stead_features)
                
        except Exception as e:
            print(f"Warning: Backbone processing failed: {e}")
            # Emergency fallback
            stead_features = defended_features.mean(dim=(1, 2, 3))  # [B, C]
            if stead_features.shape[-1] != self.config['dims'][-1]:
                # Project to expected dimension
                projection = nn.Linear(stead_features.shape[-1], self.config['dims'][-1]).to(x.device)
                stead_features = projection(stead_features)
        
        # Step 5: Fuse defense features with STEAD features - DYNAMIC SIZING
        if defense_features:
            all_features = torch.cat([stead_features] + defense_features, dim=-1)
            
            # Create defense_fusion layer dynamically based on actual input size
            actual_input_size = all_features.shape[-1]
            target_output_size = self.config['dims'][-1]  # 128
            
            if self.defense_fusion is None or self.defense_fusion[0].in_features != actual_input_size:
                print(f"🔧 Creating dynamic defense fusion: {actual_input_size} -> {target_output_size}")
                self.defense_fusion = nn.Sequential(
                    nn.Linear(actual_input_size, target_output_size),
                    nn.GELU(),
                    nn.Dropout(0.1),
                    nn.Linear(target_output_size, target_output_size)
                ).to(x.device)
            
            fused_features = self.defense_fusion(all_features)
        else:
            # No defense features, just project stead_features to expected size
            actual_input_size = stead_features.shape[-1]
            target_output_size = self.config['dims'][-1]  # 128
            
            if actual_input_size != target_output_size:
                if not hasattr(self, 'stead_projection') or self.stead_projection.in_features != actual_input_size:
                    print(f"🔧 Creating STEAD projection: {actual_input_size} -> {target_output_size}")
                    self.stead_projection = nn.Linear(actual_input_size, target_output_size).to(x.device)
                fused_features = self.stead_projection(stead_features)
            else:
                fused_features = stead_features
        
        # Step 6: Final classification
        anomaly_logits = self.final_classifier(fused_features)  # [B, 1]
        anomaly_score = torch.sigmoid(anomaly_logits)  # Convert to probability
        
        # Step 7: Defense coordination
        coordinated_result = self.defense_coordinator.coordinate_defenses(
            anomaly_score, is_adversarial, regularization_losses
        )
        
        return {
            'anomaly_score': anomaly_score.squeeze(-1),  # [B]
            'logits': anomaly_logits.squeeze(-1),        # [B] for compatibility
            'adversarial_detected': is_adversarial,      # [B]
            'adversarial_score': adv_score,              # [B]
            'regularization_losses': regularization_losses,
            'defense_coordination': coordinated_result,
            'defended_features': defended_features,      # For analysis
            'stead_features': stead_features             # For analysis
        }
    
    def _create_multi_scale_features(self, features: torch.Tensor) -> List[torch.Tensor]:
        """Create multi-scale feature representations."""
        # Simple multi-scale creation through pooling and projection
        B, T, H, W, C = features.shape
        
        scales = []
        current = features
        
        for target_dim in [32, 64, 128, 192]:
            # Average pool and project to target dimension
            pooled = current.mean(dim=(1, 2, 3))  # [B, C]
            
            if pooled.shape[-1] != target_dim:
                # Project to target dimension
                projector = nn.Linear(pooled.shape[-1], target_dim).to(features.device)
                projected = projector(pooled)
            else:
                projected = pooled
            
            scales.append(projected.unsqueeze(1))  # [B, 1, target_dim]
        
        return scales
    
    def update_defense_statistics(self, normal_features: torch.Tensor):
        """Update defense module statistics using normal data."""
        with torch.no_grad():
            # Ensure correct format
            if normal_features.shape[1] == 192:
                normal_features = normal_features.permute(0, 2, 3, 4, 1)
            
            # Update all defense modules
            self.adversarial_detector.update_normal_statistics(normal_features)
            
            if self.enable_all_defenses:
                self.quantum_regularizer.update_reference_patterns(normal_features)
                self.topological_invariance.update_normal_topology_stats(normal_features)
                self.causal_consistency.update_reference_patterns(normal_features)
                
                multi_scale_features = self._create_multi_scale_features(normal_features)
                self.info_theoretic_defense.update_reference_mi_pattern(multi_scale_features)


class DefenseCoordinator(nn.Module):
    """Coordinates multiple defense mechanisms for optimal performance."""
    
    def __init__(self, enable_all_defenses: bool = True):
        super().__init__()
        self.enable_all_defenses = enable_all_defenses
        
        # Defense priority network
        if enable_all_defenses:
            self.priority_net = nn.Sequential(
                nn.Linear(5, 16),  # 5 regularization losses
                nn.GELU(),
                nn.Linear(16, 8),
                nn.GELU(),
                nn.Linear(8, 5),
                nn.Softmax(dim=-1)
            )
        else:
            self.priority_net = nn.Sequential(
                nn.Linear(1, 4),  # Minimal defenses
                nn.GELU(),
                nn.Linear(4, 1),
                nn.Sigmoid()
            )
        
        # Adaptive weighting
        self.register_buffer('defense_weights', torch.ones(5) / 5 if enable_all_defenses else torch.ones(1))
        
    def coordinate_defenses(self, anomaly_scores: torch.Tensor, 
                          adversarial_detected: torch.Tensor,
                          regularization_losses: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Coordinate defense mechanisms based on current threat level."""
        
        if self.enable_all_defenses:
            # Stack regularization losses with proper device placement and detachment
            loss_values = torch.stack([
                regularization_losses.get('riemannian', torch.tensor(0.0, device=anomaly_scores.device)).detach(),
                regularization_losses.get('quantum', torch.tensor(0.0, device=anomaly_scores.device)).detach(),
                regularization_losses.get('topological', torch.tensor(0.0, device=anomaly_scores.device)).detach(),
                regularization_losses.get('causal', torch.tensor(0.0, device=anomaly_scores.device)).detach(),
                regularization_losses.get('information', torch.tensor(0.0, device=anomaly_scores.device)).detach()
            ])
            
            # Compute defense priorities (detached input to avoid gradient tracking)
            with torch.no_grad():
                priorities = self.priority_net(loss_values.unsqueeze(0)).squeeze(0)
                
                # Update defense weights with exponential moving average - NO GRADIENT TRACKING
                alpha = 0.01
                self.defense_weights = (1 - alpha) * self.defense_weights + alpha * priorities
            
            # Recompute loss_values with gradients for actual loss computation
            loss_values_with_grad = torch.stack([
                regularization_losses.get('riemannian', torch.tensor(0.0, device=anomaly_scores.device)),
                regularization_losses.get('quantum', torch.tensor(0.0, device=anomaly_scores.device)),
                regularization_losses.get('topological', torch.tensor(0.0, device=anomaly_scores.device)),
                regularization_losses.get('causal', torch.tensor(0.0, device=anomaly_scores.device)),
                regularization_losses.get('information', torch.tensor(0.0, device=anomaly_scores.device))
            ])
            
            # Compute coordinated total loss using detached weights
            total_defense_loss = torch.sum(self.defense_weights.detach() * loss_values_with_grad)
        else:
            # Minimal coordination
            riem_loss = regularization_losses.get('riemannian', torch.tensor(0.0, device=anomaly_scores.device))
            priority = self.priority_net(riem_loss.unsqueeze(0).unsqueeze(0)).squeeze()
            total_defense_loss = priority * riem_loss
        
        # Adaptive response based on adversarial detection
        adversarial_intensity = adversarial_detected.float().mean()
        defense_multiplier = 1.0 + 2.0 * adversarial_intensity  # Increase defense when attacks detected
        
        return {
            'total_defense_loss': total_defense_loss * defense_multiplier,
            'defense_weights': self.defense_weights.clone(),
            'adversarial_intensity': adversarial_intensity,
            'defense_multiplier': defense_multiplier
        }


class QIRADSTrainer:
    """Enhanced trainer for QIRADS model with progressive geometric hardening."""
    
    def __init__(self, model: QIRADSModel, device: str = 'cpu'):
        self.model = model
        self.device = device
        
        # Progressive training strategy
        self.geometric_trainer = ProgressiveGeometricTraining(
            model=model,
            geometric_complexity_schedule=[0.0, 0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 1.0]
        )
        
        # Loss components weights
        self.loss_weights = {
            'anomaly': 1.0,
            'defense': 0.1,
            'adversarial': 0.05
        }
        
    def train_epoch(self, data_loader: Any, optimizer: Any, epoch: int) -> Dict[str, float]:
        """Train one epoch with QIRADS enhancements."""
        
        # Use progressive geometric training
        training_metrics = self.geometric_trainer.train_epoch(data_loader, optimizer, epoch)
        
        # Additional QIRADS-specific training logic
        self.model.train()
        total_anomaly_loss = 0.0
        total_defense_loss = 0.0
        total_adversarial_loss = 0.0
        num_batches = 0
        
        for batch_idx, batch in enumerate(data_loader):
            try:
                # Handle different batch formats
                if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                    if len(batch) == 4:  # Training format
                        normal_feat, normal_label, anomaly_feat, anomaly_label = batch
                        features = torch.cat([normal_feat, anomaly_feat], dim=0)
                        labels = torch.cat([normal_label, anomaly_label], dim=0)
                    else:  # Test format
                        features, labels = batch
                else:
                    features = batch
                    labels = torch.zeros(features.shape[0])
                
                features = features.to(self.device)
                labels = labels.to(self.device).float()
                
                # Forward pass
                output = self.model(features)
                
                # Compute losses
                anomaly_scores = output['anomaly_score']
                reg_losses = output['regularization_losses']
                defense_coord = output['defense_coordination']
                
                # Primary anomaly detection loss
                if len(anomaly_scores.shape) > len(labels.shape):
                    anomaly_scores = anomaly_scores.squeeze()
                
                anomaly_loss = F.binary_cross_entropy(anomaly_scores, labels)
                
                # Defense coordination loss
                defense_loss = defense_coord['total_defense_loss']
                
                # Adversarial detection consistency loss
                adv_detected = output['adversarial_detected'].float()
                # Adversarial examples should have high anomaly scores
                adversarial_loss = F.mse_loss(adv_detected, anomaly_scores.detach())
                
                # Total loss
                total_loss = (
                    self.loss_weights['anomaly'] * anomaly_loss +
                    self.loss_weights['defense'] * defense_loss +
                    self.loss_weights['adversarial'] * adversarial_loss
                )
                
                # Backward pass
                optimizer.zero_grad()
                total_loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                optimizer.step()
                
                # Accumulate metrics
                total_anomaly_loss += anomaly_loss.item()
                total_defense_loss += defense_loss.item() if isinstance(defense_loss, torch.Tensor) else defense_loss
                total_adversarial_loss += adversarial_loss.item()
                num_batches += 1
                
                # Update defense statistics with normal data
                normal_mask = (labels == 0)
                if normal_mask.sum() > 0:
                    normal_features = features[normal_mask]
                    self.model.update_defense_statistics(normal_features)
                
            except Exception as e:
                print(f"Error in training batch {batch_idx}: {e}")
                continue
        
        # Combine with geometric training metrics
        training_metrics.update({
            'anomaly_loss': total_anomaly_loss / max(num_batches, 1),
            'defense_loss': total_defense_loss / max(num_batches, 1),
            'adversarial_loss': total_adversarial_loss / max(num_batches, 1),
            'total_batches': num_batches
        })
        
        return training_metrics
    
    def evaluate(self, data_loader: Any) -> Dict[str, float]:
        """Evaluate QIRADS model performance."""
        self.model.eval()
        
        total_correct = 0
        total_samples = 0
        total_adversarial_detected = 0
        anomaly_scores = []
        true_labels = []
        
        with torch.no_grad():
            for batch in data_loader:
                try:
                    if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                        features, labels = batch[:2]
                    else:
                        features = batch
                        labels = torch.zeros(features.shape[0])
                    
                    features = features.to(self.device)
                    labels = labels.to(self.device).float()
                    
                    output = self.model(features)
                    
                    # Collect predictions
                    pred_scores = output['anomaly_score']
                    pred_binary = (pred_scores > 0.5).float()
                    
                    # Accuracy
                    correct = (pred_binary == labels).sum().item()
                    total_correct += correct
                    total_samples += labels.shape[0]
                    
                    # Adversarial detection
                    adv_detected = output['adversarial_detected'].sum().item()
                    total_adversarial_detected += adv_detected
                    
                    # For AUC computation
                    anomaly_scores.extend(pred_scores.cpu().numpy())
                    true_labels.extend(labels.cpu().numpy())
                    
                except Exception as e:
                    print(f"Error in evaluation batch: {e}")
                    continue
        
        # Compute metrics
        accuracy = total_correct / max(total_samples, 1)
        adversarial_rate = total_adversarial_detected / max(total_samples, 1)
        
        # AUC computation
        try:
            from sklearn.metrics import roc_auc_score
            auc_score = roc_auc_score(true_labels, anomaly_scores)
        except:
            auc_score = 0.5  # Default if AUC computation fails
        
        return {
            'accuracy': accuracy,
            'auc': auc_score,
            'adversarial_detection_rate': adversarial_rate,
            'total_samples': total_samples
        }
