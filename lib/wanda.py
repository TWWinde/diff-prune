import math
import time

import torch
import torch.nn as nn
import transformers

def reciprocal_rank_fusion(rankings: list, k: int = 60):
    """
    Merge multiple ranking lists using Reciprocal Rank Fusion (RRF).
    This function is primarily used in the joint attention processing of structured pruning,
    combining importance scores from multiple heads or modules to derive a comprehensive and smoothed channel importance ranking.
    
    Args:
        rankings (list): A list containing multiple ranking lists.
        k (int): Smoothing constant, defaulting to 60, used to mitigate excessive weight for top-ranked elements.
        
    Returns:
        dict: Keys are original items, values are fused scores (higher score means it ranks higher overall).
    """
    fused_scores = {}
    for rank_list in rankings:
        for rank, item in enumerate(rank_list):
            if item not in fused_scores:
                fused_scores[item] = 0
            fused_scores[item] += 1 / (k + rank + 1)
    return fused_scores

class Wanda:
    """
    Unstructured Wanda (Pruning by Weights and activations) base class.
    Adapted for the OBS-Diff execution pipeline. Primarily determines weight survival priority 
    by calculating the product of absolute weight values and input activation norms: S = |W| * ||X||_2
    Supports both unstructured pruning (sparse points) and N:M semi-structured pruning.
    """

    def __init__(self, layer, args):
        """
        Initialize the Wanda object.
        Args:
            layer (nn.Module): Target layer to prune (nn.Linear or Conv1D).
            args (Namespace): Command-line arguments.
        """
        self.layer = layer
        self.dev = self.layer.weight.device
        W = layer.weight.data.clone()
        
        # Flatten convolutional and other layer structures into 2D matrices for computation
        if isinstance(self.layer, nn.Conv2d):
            W = W.flatten(1)
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
            
        self.rows = W.shape[0]     # out_features
        self.columns = W.shape[1]  # in_features
        
        # Pre-allocate statistical vector to accumulate input channel L2 norms
        self.scaler_row = torch.zeros((self.columns,), device=self.dev)
        self.nsamples = 0
        
        # New Gate Mod-Wanda extensions
        self.gate_row = torch.zeros((self.rows,), device=self.dev)
        self.gate_nsamples = 0
        
        self.arg = args
        self.sum_weight = 0

    def add_batch(self, inp, out, W_new, blocksize=1024, gate=None):
        """
        Intercept incoming activation data during each diffusion generation step via forward_hook.
        
        Args:
            inp (Tensor): Input activation feature tensor for the current layer.
            out (Tensor): Output feature tensor for the current layer.
            W_new (float): Timestep scaling weight for the current step; the incoming inp is actually already multiplied by the square root of this value.
            gate (Tensor, optional): The modulation AdaLN gate scalar/vector intercepted from the block envelope.
        """
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        tmp = inp.shape[0] # Number of samples in the current batch
        
        # Flatten the input tensor to [N, in_features]
        if isinstance(self.layer, nn.Linear) or isinstance(self.layer, transformers.Conv1D):
            if len(inp.shape) == 3:
                inp = inp.reshape((-1, inp.shape[-1]))

        # Accumulator: Unbiased accumulation of current weight ratios and total samples across all steps
        self.sum_weight += W_new
        self.nsamples += tmp
        
        self.scaler_row += torch.sum(inp.float() ** 2, dim=0)
        
        if gate is not None:
            if gate.dim() == 3:
                gate = gate.mean(dim=1) # average along seq length
            self.gate_row += torch.sum(torch.abs(gate).float(), dim=0) * W_new
            self.gate_nsamples += tmp

    def fasterprune(self, sparsity, prunen=0, prunem=0, blocksize=128, percdamp=0.01):
        """
        Method that physically executes pruning once all calibrations are complete.
        
        Args:
            sparsity (float): Target unstructured pruning sparsity ratio (e.g., 0.5).
            prunen, prunem (int): When > 0, activates N:M semi-structured sparsity (e.g., 2:4).
        """
        W = self.layer.weight.data.clone()
        if isinstance(self.layer, nn.Conv2d):
            W = W.flatten(1)
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
            
        W = W.float()
        tick = time.time()
        
        # Take the mean (removing sample size bias) and compute square root to obtain final input L2 norm expectation
        scaling = torch.sqrt(self.scaler_row / max(self.nsamples, 1e-8))
        
        # Compute core Wanda metric matrix, broadcasting feature dimension weights to the entire parameter matrix
        W_metric = torch.abs(W) * scaling.unsqueeze(0)
        
        # Inject Gate-Wanda knowledge into the metric safely
        if self.gate_nsamples > 0:
            gate_scaling = self.gate_row / max(self.gate_nsamples, 1e-8)
            W_metric = W_metric * gate_scaling.unsqueeze(1)

        if prunen == 0:
            # Unstructured pruning: Flatten the metric matrix, globally find points below the boundary threshold and zero them out!
            W_metric_flat = W_metric.flatten()
            thresh = torch.sort(W_metric_flat)[0][int(W_metric_flat.numel() * sparsity)]
            mask = (W_metric <= thresh)
        else:
            # Semi-structured pruning (N:M): Chunk row-wise by size M (prunem), select N (prunen) smallest values to prune.
            mask = (torch.zeros_like(W_metric) == 1)
            for i in range(W.shape[1] // prunem):
                tmp = W_metric[:, i*prunem:(i+1)*prunem]
                mask.scatter_(1, i*prunem + torch.topk(tmp, prunen, dim=1, largest=False)[1], True)

        # Core truncation: Connections assigned mask (lower metric) become static zeros
        W[mask] = 0

        torch.cuda.synchronize()
        print('Wanda prune time %.2f' % (time.time() - tick))

        # Reshape parameters back to original state and bind back to model
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
        self.layer.weight.data = W.reshape(self.layer.weight.shape).to(self.layer.weight.data.dtype)

    def free(self):
        """Clear cache to release GPU VRAM holding heavy statistical scales!"""
        self.scaler_row = None
        torch.cuda.empty_cache()


class Wanda_Structured(object):
    """
    Wanda Structured Pruning Implementation Base.
    Instead of clearing discrete points, it aggregates scores across each column (i.e., over output channels),
    physically truncating and obliterating channels by directly comparing entire column scores (representing complete inflow channel structures).
    """
    def __init__(self, layer, layer_idx, args):
        self.layer = layer
        self.dev = self.layer.weight.device
        W = layer.weight.data.clone()
        if isinstance(self.layer, nn.Conv2d):
            W = W.flatten(1)
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
        self.rows = W.shape[0]     # out_features
        self.columns = W.shape[1]  # in_features
        
        # Track norm statistics for each inflow channel across global diffusion time
        self.scaler_row = torch.zeros((self.columns,), device=self.dev)
        self.nsamples = 0
        
        self.gate_row = torch.zeros((self.rows,), device=self.dev)
        self.gate_nsamples = 0
        
        self.args = args
        self.sum_weight = 0

    def add_batch(self, inp, out, W_new, blocksize=1024, gate=None):
        """Similar to standard Wanda, gathers activation information of layer features."""
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        tmp = inp.shape[0]
        if isinstance(self.layer, nn.Linear) or isinstance(self.layer, transformers.Conv1D):
            if len(inp.shape) == 3:
                inp = inp.reshape((-1, inp.shape[-1]))

        self.sum_weight += W_new
        self.nsamples += tmp
        
        # Accumulate activation data features across the batch dimension
        self.scaler_row += torch.sum(inp.float() ** 2, dim=0)
        
        if gate is not None:
            if gate.dim() == 3:
                gate = gate.mean(dim=1)
            self.gate_row += torch.sum(torch.abs(gate).float(), dim=0) * W_new
            self.gate_nsamples += tmp

    def struct_prune(self, sparsity, headsize=1, percdamp=0.0, layer_idx=None):
        """
        Structurally prunes the least critical feature channels.
        When processing split features based on multi-head attention blocks (headsize > 1), 
        the algorithm binds and evaluates the unified capability of all weights inside a head.
        
        Returns:
            pruned_idx (Tensor): List of specific channel indices destined for termination, 
            passed down to `torch_pruning` for underlying graph reduction updates.
        """
        assert self.columns % headsize == 0
        W = self.layer.weight.data.clone().float()
        if isinstance(self.layer, nn.Conv2d):
            W = W.flatten(1)
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
            
        scaling = torch.sqrt(self.scaler_row / max(self.nsamples, 1e-8))
        W_metric = torch.abs(W) * scaling.unsqueeze(0)
        
        if self.gate_nsamples > 0:
            gate_scaling = self.gate_row / max(self.gate_nsamples, 1e-8)
            W_metric = W_metric * gate_scaling.unsqueeze(1)
        
        # For structured deletion: score sum along the output channels (dim=0) 
        # (forming aggregated expectation of each input channel's overall importance)
        error = W_metric.sum(dim=0)
        
        target_columns = round(self.columns // headsize * sparsity) * headsize
        column_mask = torch.zeros(self.columns, dtype=torch.bool, device=self.dev)
        
        if headsize > 1:
            # If bound by head splits (Attention layers), force-aggregate scores across entire Head for unified assessment
            head_sort_idx = error.view(-1, headsize).sum(1).argsort()
            column_sort_idx = torch.hstack([torch.arange(x * headsize, x * headsize + headsize) for x in head_sort_idx])
        else:
            column_sort_idx = error.argsort()
            
        # Select the lowest-performing input columns
        pruned_idx = column_sort_idx[:target_columns]
        
        # Temporarily zero out within internal matrix (the actual structure elimination logic is primarily handled by the subsequent downstream framework)
        W[:, pruned_idx] = 0
        column_mask[pruned_idx] = True

        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
        self.layer.weight.data = W.reshape(self.layer.weight.shape).to(self.layer.weight.data.dtype)
        
        print('Wanda Structured pruned columns %d/%d' % ((self.layer.weight.sum(0) == 0).sum().item(), self.layer.weight.size(1)))
        
        return torch.where(column_mask)[0]

    def free(self):
        """Release statistical tracking resources"""
        self.scaler_row = None
        torch.cuda.empty_cache()


class Wanda_Structured_Joint_Attn(object):
    """
    Wanda Joint Attention Structural Aggregator.
    Specifically designed for bounding evaluations on tightly coupled projection blocks like 
    attn.to_out.0 and attn.to_add_out that share identical input node origins or non-separable output behaviors.
    """
    def __init__(self, layer, layer_2, layer_idx, args):
        self.layer_to_out = layer
        self.layer_to_add_out = layer_2
        self.dev = self.layer_to_out.weight.device
        
        self.to_out_columns = layer.weight.data.shape[1]
        self.to_add_out_columns = layer_2.weight.data.shape[1]
        
        self.to_out_rows = layer.weight.data.shape[0]
        self.to_add_out_rows = layer_2.weight.data.shape[0]
        
        # Instantiate separate baseline trackers for two tensor streams
        self.scaler_row_1 = torch.zeros((self.to_out_columns,), device=self.dev)
        self.scaler_row_2 = torch.zeros((self.to_add_out_columns,), device=self.dev)
        
        self.gate_row_1 = torch.zeros((self.to_out_rows,), device=self.dev)
        self.gate_row_2 = torch.zeros((self.to_add_out_rows,), device=self.dev)
        
        self.nsamples_1 = 0
        self.nsamples_2 = 0
        self.gate_nsamples_1 = 0
        self.gate_nsamples_2 = 0
        
        self.sum_weight_1 = 0
        self.sum_weight_2 = 0
        self.args = args

    def add_batch(self, inp, out, layer_name, W_new, gate=None):
        """Categorize and dispatch intercepted batch states to corresponding trackers by layer_name."""
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        tmp = inp.shape[0]
        
        if layer_name == "attn.to_out.0":
            if isinstance(self.layer_to_out, nn.Linear) or isinstance(self.layer_to_out, transformers.Conv1D):
                if len(inp.shape) == 3:
                    inp = inp.reshape((-1, inp.shape[-1]))
            # Track L2 metric for core attention outcome projection
            self.sum_weight_1 += W_new
            self.nsamples_1 += tmp
            self.scaler_row_1 += torch.sum(inp.float() ** 2, dim=0)
            
            if gate is not None:
                if gate.dim() == 3:
                    gate = gate.mean(dim=1)
                self.gate_row_1 += torch.sum(torch.abs(gate).float(), dim=0) * W_new
                self.gate_nsamples_1 += tmp
            
        elif layer_name == "attn.to_add_out":
            if isinstance(self.layer_to_add_out, nn.Linear) or isinstance(self.layer_to_add_out, transformers.Conv1D):
                if len(inp.shape) == 3:
                    inp = inp.reshape((-1, inp.shape[-1]))
            # Track L2 metric for shortcut (additional injection pathway) projection
            self.sum_weight_2 += W_new
            self.nsamples_2 += tmp
            self.scaler_row_2 += torch.sum(inp.float() ** 2, dim=0)
            
            if gate is not None:
                if gate.dim() == 3:
                    gate = gate.mean(dim=1)
                self.gate_row_2 += torch.sum(torch.abs(gate).float(), dim=0) * W_new
                self.gate_nsamples_2 += tmp

    def struct_prune(self, sparsity, headsize=1, percdamp=0.0, layer_idx=None):
        """
        Structured and heavily fused dual-branch pruning discriminator. The central aim is applying Reciprocal Rank Fusion (RRF) 
        methodology correctly, ensuring perfectly aligned branch elimination decisions when facing un-splittable head/feature maps.
        """
        assert self.to_out_columns % headsize == 0
        assert self.to_add_out_columns % headsize == 0
        
        W1 = self.layer_to_out.weight.data.clone().float()
        W2 = self.layer_to_add_out.weight.data.clone().float()
        
        scaling_1 = torch.sqrt(self.scaler_row_1 / max(self.nsamples_1, 1e-8))
        scaling_2 = torch.sqrt(self.scaler_row_2 / max(self.nsamples_2, 1e-8))
        
        W_metric_1 = torch.abs(W1) * scaling_1.unsqueeze(0)
        W_metric_2 = torch.abs(W2) * scaling_2.unsqueeze(0)
        
        if self.gate_nsamples_1 > 0:
            gate_scaling_1 = self.gate_row_1 / max(self.gate_nsamples_1, 1e-8)
            W_metric_1 = W_metric_1 * gate_scaling_1.unsqueeze(1)
            
        if self.gate_nsamples_2 > 0:
            gate_scaling_2 = self.gate_row_2 / max(self.gate_nsamples_2, 1e-8)
            W_metric_2 = W_metric_2 * gate_scaling_2.unsqueeze(1)
        
        # Sub-components evaluate their Wanda Metric expectations individually
        error_1 = W_metric_1.sum(dim=0)
        error_2 = W_metric_2.sum(dim=0)
        
        target_columns_1 = round(self.to_out_columns // headsize * sparsity) * headsize
        target_columns_2 = round(self.to_add_out_columns // headsize * sparsity) * headsize
        assert target_columns_1 == target_columns_2
        target_columns = target_columns_1
        
        column_mask = torch.zeros(self.to_out_columns, dtype=torch.bool, device=self.dev)
        
        if headsize > 1:
            head_sort_idx_1 = error_1.view(-1, headsize).sum(1).argsort()
            head_sort_idx_2 = error_2.view(-1, headsize).sum(1).argsort()
            
            # Using RRF to fuse dual attention group (Head) scores into unified deployment discard list
            head_merge_sort_idx = reciprocal_rank_fusion([head_sort_idx_1.tolist(), head_sort_idx_2.tolist()]) 
            sorted_heads = sorted(head_merge_sort_idx.keys(), key=lambda h: head_merge_sort_idx[h], reverse=True)
            
            column_sort_idx = torch.hstack([torch.arange(x * headsize, x * headsize + headsize) for x in sorted_heads])
        else:
            # Operating on raw individual dimension spaces without Head bindings via normal reciprocal rank fusion integration
            merge_sort_idx = reciprocal_rank_fusion([error_1.argsort().tolist(), error_2.argsort().tolist()])
            sorted_columns = sorted(merge_sort_idx.keys(), key=lambda h: merge_sort_idx[h], reverse=True)
            column_sort_idx = torch.tensor(sorted_columns, device=self.dev)
            
        pruned_idx = column_sort_idx[:target_columns]
        
        # Effectuate physical index clipping down to zero
        W1[:, pruned_idx] = 0
        W2[:, pruned_idx] = 0
        column_mask[pruned_idx] = True
        
        if isinstance(self.layer_to_out, transformers.Conv1D):
             W1 = W1.t()
        if isinstance(self.layer_to_add_out, transformers.Conv1D):
             W2 = W2.t()
             
        self.layer_to_out.weight.data = W1.reshape(self.layer_to_out.weight.shape).to(self.layer_to_out.weight.data.dtype)
        self.layer_to_add_out.weight.data = W2.reshape(self.layer_to_add_out.weight.shape).to(self.layer_to_add_out.weight.data.dtype)
        
        print('Joint pruned to_out columns %d/%d' % ((self.layer_to_out.weight.sum(0) == 0).sum().item(), self.layer_to_out.weight.size(1)))
        print('Joint pruned to_add_out columns %d/%d' % ((self.layer_to_add_out.weight.sum(0) == 0).sum().item(), self.layer_to_add_out.weight.size(1)))
        
        return torch.where(column_mask)[0]

    def free(self):
        """Unmount both tracker statistical states securely."""
        self.scaler_row_1 = None
        self.scaler_row_2 = None
        torch.cuda.empty_cache()
