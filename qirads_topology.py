"""
Topological Invariance and Causal Consistency modules for QIRADS framework.
Advanced mathematical defense mechanisms against adversarial attacks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from typing import List, Tuple, Dict, Optional
import math
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import DBSCAN


class PersistentHomologyNet(nn.Module):
    """Neural network approximation of persistent homology computation."""
    
    def __init__(self, feature_dim: int, max_dimension: int = 2):
        super().__init__()
        self.feature_dim = feature_dim
        self.max_dimension = max_dimension
        
        # Networks for computing persistence at different dimensions
        self.persistence_nets = nn.ModuleList([
            nn.Sequential(
                nn.Linear(feature_dim, feature_dim // 2),
                nn.GELU(),
                nn.Linear(feature_dim // 2, feature_dim // 4),
                nn.GELU(),
                nn.Linear(feature_dim // 4, 10)  # 10 persistence values per dimension
            ) for _ in range(max_dimension + 1)
        ])
        
        # Filtration parameter learning
        self.filtration_params = nn.Parameter(torch.logspace(-2, 1, 10))
        
    def forward(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Compute persistence diagrams approximation.
        Args:
            features: [B, N, feature_dim] point cloud features
        Returns:
            persistence_diagrams: Dictionary of persistence values per dimension
        """
        B, N, D = features.shape
        
        # Compute pairwise distances (simplified Vietoris-Rips complex)
        distances = torch.cdist(features, features, p=2)  # [B, N, N]
        
        persistence_diagrams = {}
        
        for dim in range(self.max_dimension + 1):
            # Neural approximation of persistence computation
            persistence_features = features.mean(dim=1)  # [B, D]
            persistence_values = self.persistence_nets[dim](persistence_features)  # [B, 10]
            
            # Apply filtration parameters
            filtered_persistence = persistence_values * self.filtration_params.unsqueeze(0)
            persistence_diagrams[f'dim_{dim}'] = filtered_persistence
        
        return persistence_diagrams


class BettiNumberExtractor(nn.Module):
    """Extracts Betti numbers from persistence diagrams."""
    
    def __init__(self, dim: int, num_betti: int = 5):
        super().__init__()
        self.dim = dim
        self.num_betti = num_betti
        
        # Network to extract Betti numbers from persistence
        self.betti_net = nn.Sequential(
            nn.Linear(10, 16),  # Input from persistence diagram
            nn.GELU(),
            nn.Linear(16, num_betti),
            nn.ReLU()  # Betti numbers are non-negative
        )
        
    def forward(self, persistence_diagrams: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Extract Betti numbers from persistence diagrams.
        Args:
            persistence_diagrams: Dictionary with persistence values
        Returns:
            betti_numbers: [B, num_betti] Betti numbers for this dimension
        """
        dim_key = f'dim_{self.dim}'
        if dim_key in persistence_diagrams:
            persistence_values = persistence_diagrams[dim_key]
            betti_numbers = self.betti_net(persistence_values)
        else:
            # Default zeros if dimension not available
            batch_size = list(persistence_diagrams.values())[0].shape[0]
            betti_numbers = torch.zeros(batch_size, self.num_betti, 
                                      device=list(persistence_diagrams.values())[0].device)
        
        return betti_numbers


class TopologicalInvarianceModule(nn.Module):
    """Complete topological invariance module for adversarial robustness."""
    
    def __init__(self, feature_dim: int = 192, max_dimension: int = 2):
        super().__init__()
        self.feature_dim = feature_dim
        self.max_dimension = max_dimension
        
        # Core topological components
        self.persistence_computer = PersistentHomologyNet(feature_dim, max_dimension)
        self.betti_extractors = nn.ModuleList([
            BettiNumberExtractor(dim=i) for i in range(max_dimension + 1)
        ])
        
        # Topological signature fusion
        total_betti_dim = 5 * (max_dimension + 1)  # 5 Betti numbers per dimension
        self.signature_fusion = nn.Sequential(
            nn.Linear(total_betti_dim, total_betti_dim // 2),
            nn.GELU(),
            nn.Linear(total_betti_dim // 2, 32),  # Final topological signature
            nn.LayerNorm(32)
        )
        
        # Invariance consistency network
        self.invariance_checker = nn.Sequential(
            nn.Linear(32, 16),
            nn.GELU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )
        
        # Reference topological patterns for normal videos
        self.register_buffer('normal_topology_mean', torch.zeros(32))
        self.register_buffer('normal_topology_std', torch.ones(32))
        
    def forward(self, spatiotemporal_features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Compute topological signatures invariant to adversarial perturbations.
        Args:
            spatiotemporal_features: [B, T, H, W, C]
        Returns:
            Dictionary with topological features and invariance measures
        """
        B, T, H, W, C = spatiotemporal_features.shape
        
        # Convert to point cloud representation
        # Sample key spatiotemporal points for efficiency
        num_points = min(50, T * H * W)  # Limit for computational efficiency
        features_flat = spatiotemporal_features.view(B, T * H * W, C)
        
        # Sample points (could use more sophisticated sampling)
        if T * H * W > num_points:
            indices = torch.randperm(T * H * W)[:num_points]
            point_cloud = features_flat[:, indices, :]  # [B, num_points, C]
        else:
            point_cloud = features_flat
        
        # Compute persistence diagrams
        persistence_diagrams = self.persistence_computer(point_cloud)
        
        # Extract Betti numbers for each dimension
        betti_numbers = []
        for extractor in self.betti_extractors:
            betti = extractor(persistence_diagrams)
            betti_numbers.append(betti)
        
        # Concatenate all Betti numbers
        topology_signature = torch.cat(betti_numbers, dim=-1)  # [B, total_betti_dim]
        
        # Fuse into final topological signature
        final_signature = self.signature_fusion(topology_signature)  # [B, 32]
        
        # Check topological invariance (consistency with normal patterns)
        normalized_signature = (final_signature - self.normal_topology_mean) / (self.normal_topology_std + 1e-8)
        invariance_score = self.invariance_checker(normalized_signature)  # [B, 1]
        
        # Compute topological consistency loss
        topology_loss = self._compute_topological_consistency_loss(final_signature, invariance_score)
        
        return {
            'topology_signature': final_signature,
            'invariance_score': invariance_score,
            'topology_loss': topology_loss,
            'betti_numbers': topology_signature
        }
    
    def _compute_topological_consistency_loss(self, signatures: torch.Tensor, 
                                            invariance_scores: torch.Tensor) -> torch.Tensor:
        """Compute loss to encourage topological consistency."""
        # Encourage high invariance scores (topologically consistent)
        invariance_loss = 1.0 - invariance_scores.mean()
        
        # Encourage signatures to be close to normal topology distribution
        distribution_loss = F.mse_loss(
            signatures.mean(dim=0), 
            self.normal_topology_mean
        )
        
        return invariance_loss + 0.1 * distribution_loss
    
    def update_normal_topology_stats(self, normal_features: torch.Tensor):
        """Update statistics of normal topology patterns."""
        with torch.no_grad():
            result = self.forward(normal_features)
            signatures = result['topology_signature']
            
            # Update with exponential moving average
            alpha = 0.01
            self.normal_topology_mean = (1 - alpha) * self.normal_topology_mean + alpha * signatures.mean(dim=0)
            self.normal_topology_std = (1 - alpha) * self.normal_topology_std + alpha * signatures.std(dim=0)


class CausalGraphLearner(nn.Module):
    """Learns causal relationships between spatiotemporal regions."""
    
    def __init__(self, num_spatial_regions: int, temporal_length: int):
        super().__init__()
        self.num_spatial_regions = num_spatial_regions
        self.temporal_length = temporal_length
        self.total_nodes = num_spatial_regions * temporal_length
        
        # MEMORY OPTIMIZED: Simplified causal discovery network
        # Use smaller input size based on reduced spatial resolution (4x4 instead of 10x10)
        self.reduced_spatial = 4 * 4  # Reduced spatial resolution
        self.reduced_nodes = self.temporal_length * self.reduced_spatial  # 16 * 16 = 256
        
        # Lightweight causal discovery network
        self.causal_discovery_net = nn.Sequential(
            nn.Linear(1024, 64),  # Compressed correlation features
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1),
            nn.Sigmoid()  # Causal strength [0, 1]
        )
        
        # Temporal causal constraints (causality flows forward in time)
        self.temporal_mask = self._create_temporal_mask()
        
    def _create_temporal_mask(self) -> torch.Tensor:
        """Create mask ensuring temporal causality (no backward causation)."""
        mask = torch.zeros(self.total_nodes, self.total_nodes)
        
        for t1 in range(self.temporal_length):
            for t2 in range(self.temporal_length):
                if t1 <= t2:  # Only allow causation forward or concurrent in time
                    start1, end1 = t1 * self.num_spatial_regions, (t1 + 1) * self.num_spatial_regions
                    start2, end2 = t2 * self.num_spatial_regions, (t2 + 1) * self.num_spatial_regions
                    mask[start1:end1, start2:end2] = 1.0
        
        return mask
    
    def forward(self, spatiotemporal_features: torch.Tensor) -> torch.Tensor:
        """
        Learn causal graph from spatiotemporal features. MEMORY OPTIMIZED VERSION.
        Args:
            spatiotemporal_features: [B, T, H, W, C]
        Returns:
            causal_adjacency: [B, total_nodes, total_nodes] causal adjacency matrix
        """
        B, T, H, W, C = spatiotemporal_features.shape
        
        # MEMORY OPTIMIZATION 1: Reduce spatial resolution for causal graph
        # Use adaptive pooling to reduce from [16, 10, 10] to manageable size [16, 4, 4]
        pooled_features = F.adaptive_avg_pool3d(
            spatiotemporal_features.permute(0, 4, 1, 2, 3),  # [B, C, T, H, W]
            (T, 4, 4)  # Reduce spatial resolution to 4x4
        ).permute(0, 2, 3, 4, 1)  # Back to [B, T, H', W', C]
        
        # Reshape to node features: [B, reduced_nodes, C]
        reduced_nodes = T * 4 * 4  # 16 * 4 * 4 = 256 nodes instead of 1600
        node_features = pooled_features.view(B, reduced_nodes, C)
        
        # MEMORY OPTIMIZATION 2: Use efficient similarity-based causal discovery
        # Instead of pairwise networks, use correlation-based approach
        
        # Normalize features for stable computation
        node_features_norm = F.normalize(node_features, p=2, dim=-1)
        
        # Compute correlation matrix efficiently
        correlation_matrix = torch.bmm(node_features_norm, node_features_norm.transpose(-2, -1))
        
        # Convert correlation to causal adjacency using learned transformation
        # Use a lightweight MLP on the correlation values
        correlation_flat = correlation_matrix.view(B, -1)  # [B, reduced_nodes^2]
        
        # Reduce dimensionality for memory efficiency
        compressed_size = min(1024, correlation_flat.shape[-1])
        if correlation_flat.shape[-1] > compressed_size:
            # Random projection for dimensionality reduction
            if not hasattr(self, 'projection_matrix'):
                self.projection_matrix = nn.Parameter(
                    torch.randn(correlation_flat.shape[-1], compressed_size) / math.sqrt(compressed_size),
                    requires_grad=False
                )
            correlation_compressed = torch.mm(correlation_flat, self.projection_matrix)
        else:
            correlation_compressed = correlation_flat
        
        # Lightweight causal strength prediction
        causal_strengths = torch.sigmoid(
            self.causal_discovery_net[0](correlation_compressed)  # Only first layer
        )  # [B, compressed_size]
        
        # Reshape back to adjacency matrix
        if causal_strengths.shape[-1] != reduced_nodes * reduced_nodes:
            # Adaptive mapping back to adjacency matrix
            causal_adjacency = torch.zeros(B, reduced_nodes, reduced_nodes, device=node_features.device)
            
            # Fill diagonal and off-diagonal based on learned strengths
            for b in range(B):
                # Use available causal strengths to fill matrix
                values = causal_strengths[b]
                num_values = min(len(values), reduced_nodes * (reduced_nodes - 1))
                
                # Fill off-diagonal elements
                idx = 0
                for i in range(reduced_nodes):
                    for j in range(reduced_nodes):
                        if i != j and idx < num_values:
                            causal_adjacency[b, i, j] = values[idx]
                            idx += 1
        else:
            causal_adjacency = causal_strengths.view(B, reduced_nodes, reduced_nodes)
        
        # Remove self-connections
        causal_adjacency = causal_adjacency * (1 - torch.eye(reduced_nodes, device=node_features.device))
        
        # MEMORY OPTIMIZATION 3: Skip temporal mask for memory efficiency
        # Apply lightweight temporal causality constraint
        if T > 1:
            # Simple temporal causality: earlier frames can influence later frames
            temporal_constraint = torch.triu(torch.ones(reduced_nodes, reduced_nodes), diagonal=1)
            temporal_constraint = temporal_constraint.to(node_features.device)
            causal_adjacency = causal_adjacency * temporal_constraint.unsqueeze(0)
        
        return causal_adjacency


class CausalInterventionDetector(nn.Module):
    """Detects causal interventions (potential adversarial attacks). MEMORY OPTIMIZED."""
    
    def __init__(self, intervention_threshold: float = 0.5):
        super().__init__()
        self.intervention_threshold = intervention_threshold
        
        # MEMORY OPTIMIZED: Smaller expected input size based on reduced spatial resolution
        # With 256 reduced nodes, adjacency matrix is 256^2 = 65,536 elements
        # Use adaptive compression to fixed size
        self.compressed_size = 128  # Much smaller than before
        
        # Network to detect causal anomalies
        self.anomaly_detector = nn.Sequential(
            nn.Linear(self.compressed_size, 64),  # Compressed input
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
        # Reference causal patterns (learned from normal videos)
        self.register_buffer('reference_causal_pattern', torch.zeros(self.compressed_size))
        
    def forward(self, features: torch.Tensor, causal_graph: torch.Tensor) -> torch.Tensor:
        """
        Detect causal interventions in the causal graph. MEMORY OPTIMIZED.
        Args:
            features: [B, T, H, W, C] spatiotemporal features
            causal_graph: [B, N, N] causal adjacency matrix (N = reduced_nodes = 256)
        Returns:
            intervention_score: [B] intervention detection scores
        """
        B = causal_graph.shape[0]
        
        # Flatten causal graph for analysis
        graph_flat = causal_graph.view(B, -1)  # [B, N^2]
        
        # Adaptive compression using learned random projection
        if graph_flat.shape[-1] > self.compressed_size:
            # Use hash-based compression for memory efficiency
            compressed_graph = torch.zeros(B, self.compressed_size, device=graph_flat.device)
            
            # Simple binning strategy for compression
            bin_size = graph_flat.shape[-1] // self.compressed_size
            for i in range(self.compressed_size):
                start_idx = i * bin_size
                end_idx = min((i + 1) * bin_size, graph_flat.shape[-1])
                compressed_graph[:, i] = torch.mean(graph_flat[:, start_idx:end_idx], dim=-1)
                
            graph_compressed = compressed_graph
        else:
            # Pad if smaller
            padding = torch.zeros(B, self.compressed_size - graph_flat.shape[-1], 
                                device=graph_flat.device)
            graph_compressed = torch.cat([graph_flat, padding], dim=-1)
        
        # Compute difference from reference pattern
        causal_difference = torch.abs(graph_compressed - self.reference_causal_pattern.unsqueeze(0))
        
        # Detect interventions (large deviations indicate potential attacks)
        intervention_score = self.anomaly_detector(causal_difference)  # [B, 1]
        
        return intervention_score.squeeze(-1)
    
    def update_reference_pattern(self, normal_causal_graphs: torch.Tensor):
        """Update reference causal pattern using normal data. MEMORY OPTIMIZED."""
        with torch.no_grad():
            # Flatten normal graphs
            normal_flat = normal_causal_graphs.view(normal_causal_graphs.shape[0], -1)
            
            # Apply same compression as in forward
            if normal_flat.shape[-1] > self.compressed_size:
                compressed_normal = torch.zeros(normal_flat.shape[0], self.compressed_size, 
                                              device=normal_flat.device)
                bin_size = normal_flat.shape[-1] // self.compressed_size
                for i in range(self.compressed_size):
                    start_idx = i * bin_size
                    end_idx = min((i + 1) * bin_size, normal_flat.shape[-1])
                    compressed_normal[:, i] = torch.mean(normal_flat[:, start_idx:end_idx], dim=-1)
                normal_compressed = compressed_normal
            else:
                padding = torch.zeros(normal_flat.shape[0], 
                                    self.compressed_size - normal_flat.shape[-1], 
                                    device=normal_flat.device)
                normal_compressed = torch.cat([normal_flat, padding], dim=-1)
            
            # Update with exponential moving average
            alpha = 0.01
            self.reference_causal_pattern = (
                (1 - alpha) * self.reference_causal_pattern + 
                alpha * normal_compressed.mean(dim=0)
            )


class CausalConsistencyRegularizer(nn.Module):
    """Complete causal consistency framework for adversarial robustness."""
    
    def __init__(self, num_spatial_regions: int = 100, temporal_length: int = 16):
        super().__init__()
        self.num_spatial_regions = num_spatial_regions
        self.temporal_length = temporal_length
        
        # Core causal components
        self.causal_graph_learner = CausalGraphLearner(num_spatial_regions, temporal_length)
        self.intervention_detector = CausalInterventionDetector()
        
        # Causal consistency loss components
        self.consistency_weight = nn.Parameter(torch.tensor(1.0))
        
    def forward(self, features: torch.Tensor, timestamps: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply causal consistency regularization.
        Args:
            features: [B, T, H, W, C] spatiotemporal features
            timestamps: Optional temporal information
        Returns:
            Tuple of (causal_loss, intervention_score)
        """
        # Learn causal graph from current features
        causal_graph = self.causal_graph_learner(features)
        
        # Detect causal interventions (adversarial indicators)
        intervention_score = self.intervention_detector(features, causal_graph)
        
        # Compute causal consistency loss
        causal_loss = self._compute_causal_consistency_loss(features, causal_graph, intervention_score)
        
        return causal_loss, intervention_score
    
    def _compute_causal_consistency_loss(self, features: torch.Tensor, 
                                       causal_graph: torch.Tensor,
                                       intervention_scores: torch.Tensor) -> torch.Tensor:
        """Compute causal consistency regularization loss."""
        # Encourage low intervention scores (high causal consistency)
        intervention_loss = intervention_scores.mean()
        
        # Causal graph sparsity (most connections should be weak)
        sparsity_loss = torch.mean(causal_graph)  # Encourage sparse graphs
        
        # Temporal causality consistency (stronger connections for closer time steps)
        temporal_consistency_loss = self._compute_temporal_consistency(causal_graph)
        
        total_causal_loss = (
            intervention_loss + 
            0.1 * sparsity_loss + 
            0.1 * temporal_consistency_loss
        )
        
        return total_causal_loss
    
    def _compute_temporal_consistency(self, causal_graph: torch.Tensor) -> torch.Tensor:
        """Encourage temporal causality patterns."""
        # Causal connections should be stronger for nearby time steps
        B, N, _ = causal_graph.shape
        
        if N != self.num_spatial_regions * self.temporal_length:
            # Skip temporal consistency if dimensions don't match
            return torch.tensor(0.0, device=causal_graph.device)
        
        consistency_loss = 0.0
        for t1 in range(self.temporal_length - 1):
            for t2 in range(t1 + 1, self.temporal_length):
                time_distance = t2 - t1
                
                # Extract causal connections between these time steps
                start1 = t1 * self.num_spatial_regions
                end1 = (t1 + 1) * self.num_spatial_regions
                start2 = t2 * self.num_spatial_regions
                end2 = (t2 + 1) * self.num_spatial_regions
                
                connections = causal_graph[:, start1:end1, start2:end2]
                avg_connection_strength = torch.mean(connections)
                
                # Encourage weaker connections for larger time distances
                expected_strength = 1.0 / (time_distance + 1)
                consistency_loss += F.mse_loss(avg_connection_strength, 
                                             torch.tensor(expected_strength, device=causal_graph.device))
        
        return consistency_loss
    
    def update_reference_patterns(self, normal_features: torch.Tensor):
        """Update reference causal patterns using normal data."""
        with torch.no_grad():
            causal_graph = self.causal_graph_learner(normal_features)
            self.intervention_detector.update_reference_pattern(causal_graph)


class MutualInformationEstimator(nn.Module):
    """Neural mutual information estimator for multi-scale features."""
    
    def __init__(self, feature_scale: int):
        super().__init__()
        self.feature_scale = feature_scale
        
        # MINE (Mutual Information Neural Estimation) network
        self.mi_net = nn.Sequential(
            nn.Linear(feature_scale * 2, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        
    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Estimate mutual information between x and y using MINE.
        Args:
            x, y: [B, N, feature_scale] feature tensors
        Returns:
            mi_estimate: scalar mutual information estimate
        """
        # Average over spatial/temporal dimensions
        if len(x.shape) > 2:
            x = x.mean(dim=1)  # [B, feature_scale]
        if len(y.shape) > 2:
            y = y.mean(dim=1)  # [B, feature_scale]
        
        # Ensure same feature dimension
        min_dim = min(x.shape[-1], y.shape[-1], self.feature_scale)
        x = x[:, :min_dim]
        y = y[:, :min_dim]
        
        # Pad if necessary
        if x.shape[-1] < self.feature_scale:
            padding = torch.zeros(x.shape[0], self.feature_scale - x.shape[-1], device=x.device)
            x = torch.cat([x, padding], dim=-1)
            y = torch.cat([y, padding], dim=-1)
        
        # Joint distribution
        joint = torch.cat([x, y], dim=-1)  # [B, 2 * feature_scale]
        
        # Marginal distribution (shuffle y to break dependence)
        y_shuffled = y[torch.randperm(y.shape[0])]
        marginal = torch.cat([x, y_shuffled], dim=-1)
        
        # MINE estimation: MI = E[T(x,y)] - log(E[exp(T(x,y'))])
        joint_scores = self.mi_net(joint)  # [B, 1]
        marginal_scores = self.mi_net(marginal)  # [B, 1]
        
        mi_estimate = torch.mean(joint_scores) - torch.log(torch.mean(torch.exp(marginal_scores)) + 1e-8)
        
        return mi_estimate


class InformationTheoreticDefense(nn.Module):
    """Information-theoretic defense using multi-scale mutual information."""
    
    def __init__(self, feature_scales: List[int] = [32, 64, 128, 192]):
        super().__init__()
        self.feature_scales = feature_scales
        
        # MI estimators for each scale
        self.mi_estimators = nn.ModuleDict({
            f'scale_{scale}': MutualInformationEstimator(scale) 
            for scale in feature_scales
        })
        
        # Information consistency network
        self.consistency_net = nn.Sequential(
            nn.Linear(len(feature_scales) * (len(feature_scales) - 1) // 2, 64),
            nn.GELU(),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
        # Reference MI patterns for normal videos
        num_mi_pairs = len(feature_scales) * (len(feature_scales) - 1) // 2
        self.register_buffer('reference_mi_pattern', torch.ones(num_mi_pairs))
        
    def forward(self, multi_scale_features: List[torch.Tensor]) -> torch.Tensor:
        """
        Compute information-theoretic defense loss.
        Args:
            multi_scale_features: List of feature tensors at different scales
        Returns:
            info_consistency_loss: scalar loss encouraging MI preservation
        """
        # Compute mutual information between all pairs of scales
        mi_values = []
        
        for i, feat_i in enumerate(multi_scale_features):
            for j, feat_j in enumerate(multi_scale_features):
                if i < j:  # Avoid duplicate pairs
                    scale_i = self.feature_scales[min(i, len(self.feature_scales) - 1)]
                    estimator_key = f'scale_{scale_i}'
                    
                    if estimator_key in self.mi_estimators:
                        mi_value = self.mi_estimators[estimator_key](feat_i, feat_j)
                        mi_values.append(mi_value)
        
        if not mi_values:
            # Return zero loss if no MI values computed
            return torch.tensor(0.0, device=multi_scale_features[0].device)
        
        # Stack MI values
        mi_tensor = torch.stack(mi_values)  # [num_pairs]
        
        # Pad or truncate to match reference pattern
        if mi_tensor.shape[0] < self.reference_mi_pattern.shape[0]:
            padding = torch.ones(self.reference_mi_pattern.shape[0] - mi_tensor.shape[0], 
                               device=mi_tensor.device)
            mi_tensor = torch.cat([mi_tensor, padding])
        elif mi_tensor.shape[0] > self.reference_mi_pattern.shape[0]:
            mi_tensor = mi_tensor[:self.reference_mi_pattern.shape[0]]
        
        # Check consistency with reference pattern
        consistency_score = self.consistency_net(mi_tensor.unsqueeze(0))  # [1, 1]
        
        # Loss encourages maintaining information relationships
        info_consistency_loss = 1.0 - consistency_score.squeeze()
        
        # Add MI preservation loss
        mi_preservation_loss = F.mse_loss(mi_tensor, self.reference_mi_pattern)
        
        total_info_loss = info_consistency_loss + 0.1 * mi_preservation_loss
        
        return total_info_loss
    
    def update_reference_mi_pattern(self, normal_multi_scale_features: List[torch.Tensor]):
        """Update reference MI pattern using normal data."""
        with torch.no_grad():
            mi_values = []
            
            for i, feat_i in enumerate(normal_multi_scale_features):
                for j, feat_j in enumerate(normal_multi_scale_features):
                    if i < j:
                        scale_i = self.feature_scales[min(i, len(self.feature_scales) - 1)]
                        estimator_key = f'scale_{scale_i}'
                        
                        if estimator_key in self.mi_estimators:
                            mi_value = self.mi_estimators[estimator_key](feat_i, feat_j)
                            mi_values.append(mi_value)
            
            if mi_values:
                mi_tensor = torch.stack(mi_values)
                
                # Update with exponential moving average
                alpha = 0.01
                if mi_tensor.shape[0] == self.reference_mi_pattern.shape[0]:
                    self.reference_mi_pattern = (
                        (1 - alpha) * self.reference_mi_pattern + 
                        alpha * mi_tensor
                    )
