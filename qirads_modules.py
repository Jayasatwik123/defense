"""
Quantum-Inspired Riemannian Adversarial Defense for Spatiotemporal Video Anomaly Detection (QIRADS)
Complete implementation of novel geometric defense mechanisms for video anomaly detection.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Dict, Optional
import math
from torch.distributions import MultivariateNormal


class MetricTensorNetwork(nn.Module):
    """Learns the Riemannian metric tensor for the feature manifold."""
    
    def __init__(self, feature_dim: int, manifold_dim: int):
        super().__init__()
        self.feature_dim = feature_dim
        self.manifold_dim = manifold_dim
        
        # Network to learn metric tensor components
        self.metric_net = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(feature_dim // 2, manifold_dim * manifold_dim),
        )
        
        # Ensure positive definiteness
        self.pos_def_transform = nn.Softplus()
        
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Generate metric tensor from features.
        Args:
            features: [B, T, H, W, C] or [B, N, C]
        Returns:
            metric_tensor: [B, manifold_dim, manifold_dim]
        """
        # Flatten spatial dimensions if needed
        if len(features.shape) == 5:
            B, T, H, W, C = features.shape
            features = features.view(B, -1, C).mean(dim=1)  # [B, C]
        elif len(features.shape) == 3:
            features = features.mean(dim=1)  # [B, C]
            
        # Generate metric tensor components
        metric_flat = self.metric_net(features)  # [B, manifold_dim^2]
        metric_tensor = metric_flat.view(-1, self.manifold_dim, self.manifold_dim)
        
        # Ensure positive definiteness: G = L @ L^T + ε*I
        L = torch.tril(metric_tensor)  # Lower triangular
        diag_indices = torch.arange(self.manifold_dim)
        L[:, diag_indices, diag_indices] = self.pos_def_transform(L[:, diag_indices, diag_indices])
        
        epsilon = 1e-6
        identity = torch.eye(self.manifold_dim, device=features.device)
        metric_tensor = torch.bmm(L, L.transpose(-2, -1)) + epsilon * identity
        
        return metric_tensor


class GeodesicProjection(nn.Module):
    """Projects features onto geodesics to correct adversarial perturbations."""
    
    def __init__(self, manifold_dim: int, num_geodesics: int = 8):
        super().__init__()
        self.manifold_dim = manifold_dim
        self.num_geodesics = num_geodesics
        
        # Learnable geodesic basis vectors
        self.geodesic_basis = nn.Parameter(
            torch.randn(num_geodesics, manifold_dim) / math.sqrt(manifold_dim)
        )
        
        # Projection weights
        self.projection_weights = nn.Sequential(
            nn.Linear(manifold_dim, num_geodesics),
            nn.Softmax(dim=-1)
        )
        
    def forward(self, features: torch.Tensor, metric_tensor: torch.Tensor) -> torch.Tensor:
        """
        Project features onto learned geodesics.
        Args:
            features: [B, manifold_dim] or [B*N, manifold_dim]
            metric_tensor: [B, manifold_dim, manifold_dim] or [B*N, manifold_dim, manifold_dim]
        Returns:
            projected_features: [B, manifold_dim] or [B*N, manifold_dim]
        """
        if len(features.shape) == 2:
            # Batch processing mode
            return self._batch_forward(features, metric_tensor)
        else:
            # Original single batch mode
            return self._single_forward(features, metric_tensor)
    
    def _single_forward(self, features: torch.Tensor, metric_tensor: torch.Tensor) -> torch.Tensor:
        """Original forward method for single batch."""
        B = features.shape[0]
        
        # Compute projection weights
        weights = self.projection_weights(features)  # [B, num_geodesics]
        
        # Project onto geodesic subspace
        geodesic_projections = []
        for i in range(self.num_geodesics):
            basis_vec = self.geodesic_basis[i].unsqueeze(0).expand(B, -1)  # [B, manifold_dim]
            
            # Riemannian inner product: <u, v>_g = u^T G v
            inner_product = torch.bmm(
                features.unsqueeze(1),
                torch.bmm(metric_tensor, basis_vec.unsqueeze(-1))
            ).squeeze()  # [B]
            
            # Geodesic projection
            projection = inner_product.unsqueeze(-1) * basis_vec  # [B, manifold_dim]
            geodesic_projections.append(projection)
        
        # Weighted combination of geodesic projections
        geodesic_projections = torch.stack(geodesic_projections, dim=1)  # [B, num_geodesics, manifold_dim]
        projected_features = torch.sum(weights.unsqueeze(-1) * geodesic_projections, dim=1)
        
        return projected_features
    
    def _batch_forward(self, features: torch.Tensor, metric_tensor: torch.Tensor) -> torch.Tensor:
        """Optimized batch forward for multiple spatial-temporal locations."""
        BN, D = features.shape
        
        # Compute projection weights
        weights = self.projection_weights(features)  # [BN, num_geodesics]
        
        # Expand basis vectors: [BN, num_geodesics, manifold_dim]
        basis_expanded = self.geodesic_basis.unsqueeze(0).expand(BN, -1, -1)
        
        # Vectorized Riemannian inner products
        features_expanded = features.unsqueeze(1)  # [BN, 1, manifold_dim]
        
        # Compute metric_tensor @ basis for all geodesics
        metric_basis = torch.bmm(
            metric_tensor.unsqueeze(1).expand(-1, self.num_geodesics, -1, -1).contiguous().reshape(BN * self.num_geodesics, D, D),
            basis_expanded.reshape(BN * self.num_geodesics, D, 1)
        ).reshape(BN, self.num_geodesics, D)
        
        # Inner products: features^T @ (metric_tensor @ basis)
        inner_products = torch.bmm(
            features_expanded.expand(-1, self.num_geodesics, -1).contiguous().reshape(BN * self.num_geodesics, 1, D),
            metric_basis.reshape(BN * self.num_geodesics, D, 1)
        ).reshape(BN, self.num_geodesics)
        
        # Geodesic projections
        geodesic_projections = inner_products.unsqueeze(-1) * basis_expanded
        
        # Weighted combination
        projected_features = torch.sum(weights.unsqueeze(-1) * geodesic_projections, dim=1)
        
        return projected_features


class CurvatureAwareAttention(nn.Module):
    """Attention mechanism that considers Riemannian curvature."""
    
    def __init__(self, manifold_dim: int, num_heads: int = 8):
        super().__init__()
        self.manifold_dim = manifold_dim
        self.num_heads = num_heads
        self.head_dim = manifold_dim // num_heads
        
        self.query_proj = nn.Linear(manifold_dim, manifold_dim)
        self.key_proj = nn.Linear(manifold_dim, manifold_dim)
        self.value_proj = nn.Linear(manifold_dim, manifold_dim)
        self.out_proj = nn.Linear(manifold_dim, manifold_dim)
        
        # Curvature estimation network
        self.curvature_net = nn.Sequential(
            nn.Linear(manifold_dim, manifold_dim // 2),
            nn.GELU(),
            nn.Linear(manifold_dim // 2, 1),
            nn.Sigmoid()
        )
        
    def forward(self, features: torch.Tensor, metric_tensor: torch.Tensor) -> torch.Tensor:
        """
        Apply curvature-aware attention.
        Args:
            features: [B, N, manifold_dim]
            metric_tensor: [B, manifold_dim, manifold_dim]
        Returns:
            attended_features: [B, N, manifold_dim]
        """
        B, N, D = features.shape
        
        # Project to Q, K, V
        Q = self.query_proj(features)  # [B, N, D]
        K = self.key_proj(features)    # [B, N, D]
        V = self.value_proj(features)  # [B, N, D]
        
        # Reshape for multi-head attention
        Q = Q.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, N, d]
        K = K.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, N, d]
        V = V.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, N, d]
        
        # Compute Riemannian distances for attention weights
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        # Estimate curvature for each position
        curvature_scores = self.curvature_net(features)  # [B, N, 1]
        curvature_scores = curvature_scores.transpose(1, 2).unsqueeze(1)  # [B, 1, 1, N]
        
        # Modulate attention by curvature (high curvature = potential adversarial region)
        attention_scores = attention_scores * (1.0 - curvature_scores)
        
        # Apply softmax
        attention_weights = F.softmax(attention_scores, dim=-1)
        
        # Apply attention
        attended = torch.matmul(attention_weights, V)  # [B, H, N, d]
        attended = attended.transpose(1, 2).contiguous().view(B, N, D)
        
        # Output projection
        output = self.out_proj(attended)
        
        return output


class RiemannianDefenseModule(nn.Module):
    """Complete Riemannian defense module combining metric learning and geodesic projection."""
    
    def __init__(self, feature_dim: int = 192, manifold_dim: int = 64):
        super().__init__()
        self.feature_dim = feature_dim
        self.manifold_dim = manifold_dim
        
        # Core components
        self.metric_tensor_net = MetricTensorNetwork(feature_dim, manifold_dim)
        self.geodesic_projector = GeodesicProjection(manifold_dim)
        self.curvature_attention = CurvatureAwareAttention(manifold_dim)
        
        # Feature transformation layers
        self.to_manifold = nn.Linear(feature_dim, manifold_dim)
        self.from_manifold = nn.Linear(manifold_dim, feature_dim)
        
        # Consistency loss components
        self.consistency_weight = nn.Parameter(torch.tensor(1.0))
        
    def forward(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Apply Riemannian defense to input features.
        Args:
            features: [B, T, H, W, C] input features
        Returns:
            Dictionary containing defended features and regularization losses
        """
        original_shape = features.shape
        B, T, H, W, C = original_shape
        
        # Reshape for processing: [B, T*H*W, C]
        features_flat = features.view(B, T * H * W, C)
        
        # Transform to manifold space
        manifold_features = self.to_manifold(features_flat)  # [B, N, manifold_dim]
        
        # Learn metric tensor
        metric_tensor = self.metric_tensor_net(features)  # [B, manifold_dim, manifold_dim]
        
        # Apply geodesic projection for adversarial correction (OPTIMIZED - Vectorized)
        # Instead of looping, process all spatial-temporal locations at once
        B, N, D = manifold_features.shape
        
        # Reshape to process all locations simultaneously: [B*N, manifold_dim]
        manifold_flat = manifold_features.view(B * N, D)
        
        # Expand metric tensor for all locations: [B*N, manifold_dim, manifold_dim]
        metric_expanded = metric_tensor.unsqueeze(1).expand(B, N, D, D).contiguous()
        metric_flat = metric_expanded.view(B * N, D, D)
        
        # Vectorized geodesic projection using optimized batch forward
        corrected_flat = self.geodesic_projector(manifold_flat, metric_flat)
        
        # Reshape back: [B, N, manifold_dim]
        corrected_features = corrected_flat.view(B, N, D)
        
        # Apply curvature-aware attention
        attended_features = self.curvature_attention(corrected_features, metric_tensor)
        
        # Transform back to original space
        defended_features = self.from_manifold(attended_features)  # [B, N, C]
        defended_features = defended_features.view(original_shape)
        
        # Compute consistency losses with better stability
        reconstruction_loss = F.mse_loss(defended_features, features)
        
        # Riemannian geodesic consistency loss (FIXED)
        geodesic_loss = self._compute_geodesic_consistency_loss(
            manifold_features, corrected_features, metric_tensor
        )
        
        # Metric tensor regularization (FIXED)
        metric_reg_loss = self._compute_metric_regularization(metric_tensor)
        
        # FIXED: Ensure all losses are positive and weighted appropriately
        reconstruction_loss = torch.clamp(reconstruction_loss, min=0.0, max=10.0)
        geodesic_loss = torch.clamp(geodesic_loss, min=0.0, max=10.0)
        metric_reg_loss = torch.clamp(metric_reg_loss, min=0.0, max=10.0)
        
        total_riemannian_loss = (
            reconstruction_loss + 
            0.01 * geodesic_loss +  # Reduced weight
            0.001 * metric_reg_loss  # Much smaller weight
        )
        
        # Final safety check
        total_riemannian_loss = torch.clamp(total_riemannian_loss, min=0.0, max=50.0)
        
        return {
            'defended_features': defended_features,
            'riemannian_loss': total_riemannian_loss,
            'metric_tensor': metric_tensor,
            'manifold_features': corrected_features
        }
    
    def geodesic_correction(self, features: torch.Tensor) -> torch.Tensor:
        """Public method for adversarial correction."""
        result = self.forward(features)
        return result['defended_features']
    
    def _compute_geodesic_consistency_loss(self, original: torch.Tensor, 
                                         projected: torch.Tensor, 
                                         metric_tensor: torch.Tensor) -> torch.Tensor:
        """Compute geodesic consistency loss. FIXED VERSION."""
        # Ensure projected features lie on learned geodesics
        diff = projected - original  # [B, N, manifold_dim]
        B, N, D = diff.shape
        
        # FIXED: Simplified Riemannian norm computation
        try:
            # Compute simple L2 norm as fallback for stability
            l2_norm = torch.norm(diff, p=2, dim=-1)  # [B, N]
            geodesic_consistency = torch.mean(l2_norm)
            
            # Try Riemannian computation only if stable
            if torch.all(torch.isfinite(metric_tensor)):
                # Reshape diff for batch matrix multiplication: [B*N, 1, D]
                diff_reshaped = diff.view(B * N, 1, D)
                
                # Expand metric tensor for all spatial locations: [B*N, D, D]
                metric_expanded = metric_tensor.unsqueeze(1).expand(B, N, D, D).contiguous()
                metric_reshaped = metric_expanded.view(B * N, D, D)
                
                # Compute Riemannian norm: diff^T * G * diff
                riemannian_quad = torch.bmm(
                    diff_reshaped,
                    torch.bmm(metric_reshaped, diff_reshaped.transpose(-2, -1))
                ).squeeze()  # [B*N]
                
                # Ensure positive and take square root for norm
                riemannian_quad = torch.clamp(riemannian_quad, min=0.0)
                riemannian_norm = torch.sqrt(riemannian_quad + 1e-8)  # [B*N]
                
                # Reshape back and take mean
                riemannian_norm = riemannian_norm.view(B, N)
                geodesic_consistency = torch.mean(riemannian_norm)
                
        except Exception as e:
            print(f"Warning: Riemannian computation failed, using L2: {e}")
            # Fallback to simple L2 norm
            l2_norm = torch.norm(diff, p=2, dim=-1)  # [B, N]
            geodesic_consistency = torch.mean(l2_norm)
        
        # Ensure positive and bounded
        return torch.clamp(geodesic_consistency, min=0.0, max=10.0)
    
    def _compute_metric_regularization(self, metric_tensor: torch.Tensor) -> torch.Tensor:
        """Regularize metric tensor for smoothness. FIXED VERSION."""
        # Frobenius norm regularization (simple and stable)
        frobenius_norm = torch.norm(metric_tensor, p='fro', dim=(-2, -1))
        
        # FIXED: Stable condition number regularization
        try:
            eigenvalues = torch.linalg.eigvals(metric_tensor).real
            eigenvalues = torch.clamp(eigenvalues, min=1e-6, max=1e6)  # Clamp to prevent explosion
            
            # Compute condition number safely
            max_eig = torch.max(eigenvalues, dim=-1)[0]
            min_eig = torch.max(torch.min(eigenvalues, dim=-1)[0], torch.tensor(1e-6, device=eigenvalues.device))
            condition_numbers = max_eig / min_eig
            
            # Clamp condition numbers to reasonable range
            condition_numbers = torch.clamp(condition_numbers, min=1.0, max=100.0)
            
        except Exception as e:
            # Fallback: just use small regularization if eigenvalue computation fails
            print(f"Warning: Eigenvalue computation failed: {e}")
            condition_numbers = torch.ones_like(frobenius_norm)
        
        # Return stable regularization loss
        reg_loss = torch.mean(frobenius_norm) + 0.001 * torch.mean(condition_numbers)  # Much smaller weight
        
        # Ensure positive and bounded
        return torch.clamp(reg_loss, min=0.0, max=10.0)


class TemporalEntanglementMatrix(nn.Module):
    """Quantum-inspired temporal correlation matrix."""
    
    def __init__(self, temporal_length: int):
        super().__init__()
        self.temporal_length = temporal_length
        
        # Learnable entanglement parameters
        self.entanglement_weights = nn.Parameter(
            torch.randn(temporal_length, temporal_length) / math.sqrt(temporal_length)
        )
        
        # Phase parameters for quantum-like correlations
        self.phase_params = nn.Parameter(torch.randn(temporal_length))
        
    def forward(self, temporal_features: torch.Tensor) -> torch.Tensor:
        """
        Compute temporal entanglement matrix.
        Args:
            temporal_features: [B, T, H, W, C]
        Returns:
            entanglement_matrix: [B, T, T]
        """
        B, T, H, W, C = temporal_features.shape
        
        # Average spatial dimensions
        temp_feat = temporal_features.mean(dim=(2, 3))  # [B, T, C]
        
        # Apply phase modulation (quantum-like)
        phases = torch.cos(self.phase_params).unsqueeze(0).unsqueeze(-1)  # [1, T, 1]
        modulated_feat = temp_feat * phases
        
        # Compute correlation matrix
        normalized_feat = F.normalize(modulated_feat, p=2, dim=-1)
        correlation_matrix = torch.bmm(normalized_feat, normalized_feat.transpose(-2, -1))
        
        # Apply learnable entanglement weights
        entanglement_matrix = correlation_matrix * torch.sigmoid(self.entanglement_weights)
        
        return entanglement_matrix


class SpatialEntanglementMatrix(nn.Module):
    """Quantum-inspired spatial correlation matrix."""
    
    def __init__(self, spatial_dims: Tuple[int, int]):
        super().__init__()
        self.H, self.W = spatial_dims
        self.num_spatial = self.H * self.W
        
        # Learnable spatial entanglement patterns
        self.spatial_entanglement = nn.Parameter(
            torch.randn(self.num_spatial, self.num_spatial) / math.sqrt(self.num_spatial)
        )
        
        # Positional encoding for spatial awareness
        self.positional_encoding = self._create_positional_encoding()
        
    def _create_positional_encoding(self) -> torch.Tensor:
        """Create 2D positional encoding for spatial positions."""
        pe = torch.zeros(self.H, self.W, 64)  # 64-dim positional encoding
        
        for h in range(self.H):
            for w in range(self.W):
                for i in range(0, 64, 4):
                    pe[h, w, i] = math.sin(h / (10000 ** (i / 64)))
                    pe[h, w, i + 1] = math.cos(h / (10000 ** (i / 64)))
                    pe[h, w, i + 2] = math.sin(w / (10000 ** ((i + 2) / 64)))
                    pe[h, w, i + 3] = math.cos(w / (10000 ** ((i + 2) / 64)))
        
        return pe.view(self.num_spatial, 64)
    
    def forward(self, spatial_features: torch.Tensor) -> torch.Tensor:
        """
        Compute spatial entanglement matrix.
        Args:
            spatial_features: [B, T, H, W, C]
        Returns:
            entanglement_matrix: [B, H*W, H*W]
        """
        B, T, H, W, C = spatial_features.shape
        
        # Average temporal dimension
        spatial_feat = spatial_features.mean(dim=1)  # [B, H, W, C]
        spatial_feat = spatial_feat.view(B, self.num_spatial, C)
        
        # Add positional encoding
        pos_enc = self.positional_encoding.to(spatial_feat.device).unsqueeze(0)  # [1, H*W, 64]
        if C >= 64:
            spatial_feat[:, :, :64] += pos_enc
        
        # Compute spatial correlation
        normalized_feat = F.normalize(spatial_feat, p=2, dim=-1)
        correlation_matrix = torch.bmm(normalized_feat, normalized_feat.transpose(-2, -1))
        
        # Apply learnable entanglement weights
        entanglement_matrix = correlation_matrix * torch.sigmoid(self.spatial_entanglement)
        
        return entanglement_matrix


class QuantumEntanglementRegularizer(nn.Module):
    """Quantum-inspired entanglement regularization for spatiotemporal features."""
    
    def __init__(self, temporal_length: int = 16, spatial_dims: Tuple[int, int] = (10, 10)):
        super().__init__()
        self.temporal_length = temporal_length
        self.spatial_dims = spatial_dims
        
        # Entanglement matrix modules
        self.temporal_correlator = TemporalEntanglementMatrix(temporal_length)
        self.spatial_correlator = SpatialEntanglementMatrix(spatial_dims)
        
        # Entanglement consistency network
        self.consistency_net = nn.Sequential(
            nn.Linear(temporal_length + spatial_dims[0] * spatial_dims[1], 128),
            nn.GELU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
        # Reference entanglement patterns (learned from normal data)
        self.register_buffer('reference_temporal_pattern', 
                           torch.eye(temporal_length))
        self.register_buffer('reference_spatial_pattern', 
                           torch.eye(spatial_dims[0] * spatial_dims[1]))
        
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Compute quantum entanglement regularization loss.
        Args:
            features: [B, T, H, W, C]
        Returns:
            entanglement_loss: scalar tensor
        """
        # Compute current entanglement patterns
        temporal_entanglement = self.temporal_correlator(features)  # [B, T, T]
        spatial_entanglement = self.spatial_correlator(features)    # [B, H*W, H*W]
        
        # Compute entanglement measures
        temporal_entropy = self._compute_entanglement_entropy(temporal_entanglement)
        spatial_entropy = self._compute_entanglement_entropy(spatial_entanglement)
        
        # Adversarial perturbations break entanglement patterns
        temporal_consistency = self._compute_pattern_consistency(
            temporal_entanglement, self.reference_temporal_pattern
        )
        spatial_consistency = self._compute_pattern_consistency(
            spatial_entanglement, self.reference_spatial_pattern
        )
        
        # Combine entanglement features for consistency check
        entanglement_features = torch.cat([
            temporal_entropy.unsqueeze(-1),
            spatial_entropy.unsqueeze(-1),
            temporal_consistency.unsqueeze(-1),
            spatial_consistency.unsqueeze(-1)
        ], dim=-1)  # [B, 4]
        
        # Pad to expected input size
        expected_size = self.temporal_length + self.spatial_dims[0] * self.spatial_dims[1]
        if entanglement_features.shape[-1] < expected_size:
            padding = torch.zeros(entanglement_features.shape[0], 
                                expected_size - entanglement_features.shape[-1],
                                device=entanglement_features.device)
            entanglement_features = torch.cat([entanglement_features, padding], dim=-1)
        
        # Consistency score (should be high for normal, low for adversarial)
        consistency_score = self.consistency_net(entanglement_features)
        
        # Loss encourages high consistency (low loss for consistent patterns)
        entanglement_loss = 1.0 - consistency_score.mean()
        
        return entanglement_loss
    
    def _compute_entanglement_entropy(self, correlation_matrix: torch.Tensor) -> torch.Tensor:
        """Compute von Neumann entropy as entanglement measure."""
        # Eigenvalue decomposition
        eigenvalues = torch.linalg.eigvals(correlation_matrix).real
        eigenvalues = torch.clamp(eigenvalues, min=1e-8)  # Avoid log(0)
        
        # Normalize to get probability distribution
        eigenvalues = eigenvalues / torch.sum(eigenvalues, dim=-1, keepdim=True)
        
        # Von Neumann entropy: -Tr(ρ log ρ)
        entropy = -torch.sum(eigenvalues * torch.log(eigenvalues), dim=-1)
        
        return entropy
    
    def _compute_pattern_consistency(self, current_pattern: torch.Tensor, 
                                   reference_pattern: torch.Tensor) -> torch.Tensor:
        """Compute consistency between current and reference entanglement patterns."""
        # Normalize patterns
        current_norm = F.normalize(current_pattern.view(current_pattern.shape[0], -1), p=2, dim=-1)
        reference_norm = F.normalize(reference_pattern.view(-1), p=2, dim=-1)
        
        # Cosine similarity
        consistency = torch.sum(current_norm * reference_norm.unsqueeze(0), dim=-1)
        
        return consistency
    
    def update_reference_patterns(self, normal_features: torch.Tensor):
        """Update reference patterns using normal data (call during training)."""
        with torch.no_grad():
            temporal_entanglement = self.temporal_correlator(normal_features)
            spatial_entanglement = self.spatial_correlator(normal_features)
            
            # Update with exponential moving average
            alpha = 0.01
            self.reference_temporal_pattern = (
                (1 - alpha) * self.reference_temporal_pattern + 
                alpha * temporal_entanglement.mean(dim=0)
            )
            self.reference_spatial_pattern = (
                (1 - alpha) * self.reference_spatial_pattern + 
                alpha * spatial_entanglement.mean(dim=0)
            )
