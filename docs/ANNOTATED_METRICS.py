"""
HEAVILY ANNOTATED VERSION OF: core/metrics.py
==============================================

PURPOSE:
--------
This file provides utilities for logging training metrics, monitoring GPU memory,
and integrating with experiment tracking tools like WandB (Weights & Biases).

KEY COMPONENTS:
--------------
1. MetricLogger - Logs metrics to JSONL files and WandB
2. GPUMemoryMonitor - Tracks GPU memory usage
3. Model parameter counting utilities
4. WandB integration helpers

WHY THIS EXISTS:
---------------
During training, you need to:
- Track loss, accuracy, learning rate, etc.
- Monitor GPU memory to avoid OOM errors
- Visualize training progress
- Compare different experiments
- Reproduce results

This module provides all these capabilities.
"""

# ============================================================================
# IMPORTS
# ============================================================================

import json
import logging
from collections import namedtuple
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
import torch.distributed as dist
import torch.nn as nn
import wandb  # Weights & Biases for experiment tracking

from core.distributed import get_is_master  # Check if this is the master process

# Type alias for scalar values
Scalar = Union[int, float]

logger = logging.getLogger()


# ============================================================================
# WANDB CONFIGURATION
# ============================================================================

@dataclass
class WandbArgs:
    """
    WANDB (WEIGHTS & BIASES) CONFIGURATION
    ======================================
    
    WandB is a tool for experiment tracking, visualization, and collaboration.
    This dataclass contains all the configuration options for initializing WandB.
    
    For more info: https://wandb.ai/
    """
    
    job_type: Optional[str] = None
    """
    Type of job (e.g., "train", "eval", "inference")
    Used to group related runs in WandB UI
    """
    
    dir: Optional[str] = None
    """
    Directory to store WandB files locally
    Default: ./wandb/
    """
    
    project: Optional[str] = None
    """
    Project name in WandB
    Example: "perception-encoder", "clip-training"
    All runs in the same project appear together
    """
    
    entity: Optional[str] = None
    """
    WandB entity (username or team name)
    Example: "my-team", "research-group"
    """
    
    tags: Optional[List] = None
    """
    Tags for organizing runs
    Example: ["baseline", "large-model", "experiment-1"]
    """
    
    group: Optional[str] = None
    """
    Group name for organizing related runs
    Example: "sweep-001", "ablation-study"
    """
    
    name: Optional[str] = None
    """
    Run name (displayed in WandB UI)
    Example: "pe-core-l14-336-baseline"
    """
    
    notes: Optional[str] = None
    """
    Notes/description for this run
    Example: "Baseline training with default hyperparameters"
    """
    
    config_exclude_keys: Optional[List[str]] = None
    """
    Config keys to exclude from WandB
    Useful for hiding sensitive or irrelevant config
    """
    
    config_include_keys: Optional[List[str]] = None
    """
    Config keys to include (if specified, only these are logged)
    """
    
    anonymous: Optional[str] = None
    """
    Anonymous mode: "allow", "must", or None
    "allow": Can run without WandB account
    """
    
    mode: Optional[str] = None
    """
    WandB mode: "online", "offline", or "disabled"
    - online: Sync to WandB servers
    - offline: Store locally, sync later
    - disabled: Don't use WandB
    """
    
    allow_val_change: Optional[bool] = None
    """
    Allow changing config values after initialization
    """
    
    resume: Optional[Union[bool, str]] = None
    """
    Resume a previous run
    - True: Auto-resume
    - "must": Must resume (error if run doesn't exist)
    - "allow": Resume if exists
    - "never": Never resume
    """
    
    force: Optional[bool] = None
    """
    Force initialization even if run exists
    """
    
    tensorboard: Optional[bool] = None
    """
    Also log to TensorBoard
    """
    
    sync_tensorboard: Optional[bool] = None
    """
    Sync TensorBoard logs to WandB
    """
    
    monitor_gym: Optional[bool] = None
    """
    Monitor system resources (GPU, CPU, memory)
    """
    
    save_code: Optional[bool] = None
    """
    Save code snapshot to WandB
    Useful for reproducibility
    """
    
    id: Optional[str] = None
    """
    Unique run ID (for resuming)
    """
    
    fork_from: Optional[str] = None
    """
    Fork (copy) settings from another run
    """
    
    resume_from: Optional[str] = None
    """
    Resume from a specific run ID
    """


# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================

@dataclass
class LoggingArgs:
    """
    LOGGING CONFIGURATION
    ====================
    
    Controls how often and where metrics are logged.
    """
    
    freq: int = 10
    """
    Log every N optimizer steps
    Example: freq=10 means log every 10 steps
    Too frequent = too much data, too slow
    Too infrequent = miss important changes
    """
    
    level: str = "INFO"
    """
    Logging level: "DEBUG", "INFO", "WARNING", "ERROR"
    DEBUG: Most verbose (everything)
    INFO: Normal level (default)
    WARNING: Only warnings and errors
    ERROR: Only errors
    """
    
    acc_freq: Optional[int] = None
    """
    Log every N gradient accumulation steps
    Useful when using gradient accumulation
    If None, uses freq instead
    """
    
    wandb: Optional[WandbArgs] = None
    """
    WandB configuration (if using WandB)
    If None, WandB is not used
    """


# ============================================================================
# METRIC LOGGER
# ============================================================================

class MetricLogger:
    """
    METRIC LOGGER CLASS
    ===================
    
    Logs training metrics to:
    1. JSONL file (JSON Lines format - one JSON object per line)
    2. WandB (if configured)
    
    JSONL Format:
    -------------
    Each line is a separate JSON object:
    {"global_step": 100, "loss": 0.5, "lr": 1e-4}
    {"global_step": 110, "loss": 0.48, "lr": 1e-4}
    
    Why JSONL?
    - Easy to parse line by line
    - Can append new metrics without rewriting file
    - Human readable
    - Works well with streaming
    
    Usage:
    ------
    logger = MetricLogger(Path("metrics.jsonl"), args=config)
    
    with logger:
        for step in range(num_steps):
            # ... training ...
            logger.log({
                "global_step": step,
                "loss": loss.item(),
                "accuracy": acc.item(),
            })
    """
    
    def __init__(self, outdir: Path, args: Optional[Any] = None):
        """
        Initialize metric logger.
        
        Args:
        -----
        outdir: Path to output JSONL file
        args: Configuration object (contains logging.wandb if using WandB)
        """
        self.outdir = outdir
        self.jsonl_writer = None  # File handle (opened in open())
        self.args = args
    
    def open(self):
        """
        OPEN LOGGING
        ===========
        
        Opens the JSONL file and initializes WandB (if configured).
        Called automatically when using context manager (with statement).
        """
        # Open JSONL file for appending
        if self.jsonl_writer is None:
            # 'a' mode = append (adds to end of file)
            # This allows resuming training without losing previous logs
            self.jsonl_writer = open(self.outdir, "a")
        
        # Initialize WandB if configured
        if (
            self.args is not None
            and self.args.logging.wandb is not None
            and get_is_master()  # Only master process logs to WandB
        ):
            # wandb.init() starts a new run
            # It uploads config and sets up tracking
            run = wandb.init(
                config=asdict(self.args),  # Log full config
                **asdict(self.args.logging.wandb),  # WandB-specific settings
            )
            # After this, wandb.log() will send metrics to WandB servers
    
    def log(self, metrics: Dict[str, Any]):
        """
        LOG METRICS
        ===========
        
        Logs a dictionary of metrics to both JSONL file and WandB.
        
        Args:
        -----
        metrics: Dictionary of metric names to values
                 Must contain "global_step" key
        
        Example:
        --------
        logger.log({
            "global_step": 100,
            "loss": 0.5,
            "accuracy": 0.85,
            "learning_rate": 1e-4,
            "gpu_memory_gb": 12.5,
        })
        """
        # Log to WandB if configured and initialized
        if (
            self.args is not None
            and self.args.logging.wandb is not None
            and (wandb.run is not None)  # WandB is initialized
        ):
            # wandb.log() sends metrics to WandB servers
            # step parameter tells WandB which training step this is
            wandb.log(metrics, step=metrics["global_step"])
            # Metrics appear in WandB dashboard in real-time
        
        # Add timestamp to metrics
        metrics.update({
            "created_at": datetime.now(timezone.utc).isoformat()
        })
        
        # Write to JSONL file
        # json.dumps() converts dict to JSON string
        # print() with file parameter writes to file
        # flush=True ensures data is written immediately (not buffered)
        print(json.dumps(metrics), file=self.jsonl_writer, flush=True)
        # Format: {"global_step": 100, "loss": 0.5, ...}\n
    
    def close(self):
        """
        CLOSE LOGGING
        =============
        
        Closes the JSONL file and finishes WandB run.
        Called automatically when exiting context manager.
        """
        if self.jsonl_writer is not None:
            self.jsonl_writer.close()
            self.jsonl_writer = None
        
        # WandB run is finished automatically when process exits
        # Or call wandb.finish() explicitly
    
    def __enter__(self):
        """
        CONTEXT MANAGER ENTRY
        ====================
        
        Allows using: with MetricLogger(...) as logger:
        Automatically calls open()
        """
        self.open()
        return self
    
    def __exit__(self, exc_type, exc_value, traceback):
        """
        CONTEXT MANAGER EXIT
        ====================
        
        Called when exiting 'with' block.
        Automatically calls close(), even if exception occurs.
        """
        self.close()
    
    def __del__(self):
        """
        DESTRUCTOR
        ==========
        
        Called when object is garbage collected.
        Ensures file is closed even if close() wasn't called explicitly.
        """
        self.close()


# ============================================================================
# GPU MEMORY MONITORING
# ============================================================================

GPUMemStats = namedtuple(
    "GPUMemStats",
    [
        "max_active_gib",      # Maximum active memory in GiB
        "max_active_pct",      # Maximum active memory as percentage
        "max_reserved_gib",    # Maximum reserved memory in GiB
        "max_reserved_pct",    # Maximum reserved memory as percentage
        "num_alloc_retries",   # Number of allocation retries (indicates memory pressure)
        "num_ooms",            # Number of Out-Of-Memory errors
        "power_draw",          # GPU power consumption (if available)
    ],
)
"""
NAMED TUPLE FOR GPU MEMORY STATISTICS
=====================================

This is a structured way to return multiple values.
Access like: stats.max_active_gib, stats.num_ooms

Why namedtuple?
- More readable than regular tuple
- Can access by name: stats.max_active_gib
- Immutable (can't accidentally modify)
- Lightweight (no overhead)
"""


class GPUMemoryMonitor:
    """
    GPU MEMORY MONITOR
    ==================
    
    Tracks GPU memory usage during training.
    Useful for:
    - Debugging OOM (Out-Of-Memory) errors
    - Optimizing batch size
    - Understanding memory usage patterns
    - Detecting memory leaks
    
    How GPU Memory Works:
    --------------------
    - Reserved: Memory allocated by PyTorch (may not all be used)
    - Active: Memory actually being used for tensors
    - Peak: Maximum values reached during execution
    
    Example:
    --------
    monitor = GPUMemoryMonitor(device="cuda:0")
    
    # Before operation
    stats_before = monitor.get_peak_stats()
    
    # Do something (load model, forward pass, etc.)
    model = load_model()
    
    # After operation
    stats_after = monitor.get_peak_stats()
    print(f"Memory used: {stats_after.max_reserved_gib:.2f} GiB")
    """
    
    def __init__(self, device: str = "cuda:0"):
        """
        Initialize GPU memory monitor.
        
        Args:
        -----
        device: GPU device string (e.g., "cuda:0", "cuda:1")
        """
        self.device = torch.device(device)
        self.device_name = torch.cuda.get_device_name(self.device)  # e.g., "NVIDIA A100"
        self.device_index = torch.cuda.current_device()
        
        # Get total GPU memory capacity
        self.device_capacity = torch.cuda.get_device_properties(
            self.device
        ).total_memory  # In bytes
        self.device_capacity_gib = self._to_gib(self.device_capacity)
        
        # Reset statistics and clear cache
        # This ensures we start with clean measurements
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()  # Free unused cached memory
    
    def _to_gib(self, memory_in_bytes):
        """
        CONVERT BYTES TO GIBIBYTES (GiB)
        =================================
        
        GiB (gibibyte) = 1024^3 bytes = 1,073,741,824 bytes
        GB (gigabyte) = 1000^3 bytes = 1,000,000,000 bytes
        
        Why GiB?
        - More accurate for binary systems (computers use base 2)
        - Standard in computing (RAM, storage)
        """
        _gib_in_bytes = 1024 * 1024 * 1024  # 1024^3
        memory_in_gib = memory_in_bytes / _gib_in_bytes
        return memory_in_gib
    
    def _to_pct(self, memory):
        """
        CONVERT MEMORY TO PERCENTAGE OF TOTAL
        =====================================
        """
        return 100 * memory / self.device_capacity
    
    def get_peak_stats(self):
        """
        GET PEAK MEMORY STATISTICS
        ==========================
        
        Returns the maximum memory usage since last reset.
        
        Returns:
        --------
        GPUMemStats: Named tuple with memory statistics
        
        What each stat means:
        ---------------------
        - max_active_gib: Peak active memory (actual tensor data)
        - max_reserved_gib: Peak reserved memory (allocated by PyTorch)
        - num_alloc_retries: Times PyTorch had to retry allocation (memory pressure)
        - num_ooms: Number of OOM errors (very bad!)
        - power_draw: GPU power consumption in watts
        """
        # Get CUDA memory statistics
        cuda_info = torch.cuda.memory_stats(self.device)
        
        # Active memory: actually used for tensors
        max_active = cuda_info["active_bytes.all.peak"]
        max_active_gib = self._to_gib(max_active)
        max_active_pct = self._to_pct(max_active)
        
        # Reserved memory: allocated by PyTorch (may include unused)
        max_reserved = cuda_info["reserved_bytes.all.peak"]
        max_reserved_gib = self._to_gib(max_reserved)
        max_reserved_pct = self._to_pct(max_reserved)
        
        # Allocation retries: indicates memory fragmentation or pressure
        num_retries = cuda_info["num_alloc_retries"]
        
        # OOM errors: out of memory (very bad!)
        num_ooms = cuda_info["num_ooms"]
        
        # Power draw: GPU power consumption (if supported)
        power_draw = torch.cuda.power_draw()
        
        # Warn if there were issues
        if num_retries > 0:
            logger.warning(f"{num_retries} CUDA memory allocation retries.")
            # This means PyTorch had to try multiple times to allocate memory
            # Could indicate fragmentation or high memory usage
        
        if num_ooms > 0:
            logger.warning(f"{num_ooms} CUDA OOM errors thrown.")
            # This is very bad - means training crashed due to memory
        
        return GPUMemStats(
            max_active_gib,
            max_active_pct,
            max_reserved_gib,
            max_reserved_pct,
            num_retries,
            num_ooms,
            power_draw,
        )
    
    def reset_peak_stats(self):
        """
        RESET PEAK STATISTICS
        =====================
        
        Resets the peak memory counters.
        Useful when you want to measure memory for a specific operation.
        
        Example:
        --------
        monitor.reset_peak_stats()
        # Do something
        stats = monitor.get_peak_stats()  # Only measures the "something"
        """
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.reset_accumulated_memory_stats()
    
    def __str__(self):
        """
        STRING REPRESENTATION
        =====================
        
        Returns human-readable summary of GPU and memory stats.
        """
        mem_stats = self.get_peak_stats()
        display_str = (
            f"{self.device_name} ({self.device_index}): "
            f"{self.device_capacity_gib} GiB capacity, "
            f"{mem_stats.max_reserved_gib} GiB peak, "
            f"{mem_stats.max_reserved_pct}% peak"
        )
        return display_str


# ============================================================================
# WANDB UPLOAD UTILITY
# ============================================================================

def upload_train_to_wandb(
    ckpt_dir, project="perception", entity="codegen-team", train=True, eval=True
):
    """
    UPLOAD EXISTING TRAINING LOGS TO WANDB
    =======================================
    
    Useful when you trained without WandB but want to visualize later.
    
    Args:
    -----
    ckpt_dir: Directory containing checkpoints and logs
    project: WandB project name
    entity: WandB entity (team/user)
    train: Upload training metrics
    eval: Upload evaluation metrics
    
    What it does:
    ------------
    1. Loads config from checkpoint directory
    2. Creates WandB run with that config
    3. Reads metrics.jsonl line by line
    4. Uploads each metric to WandB
    5. Does the same for eval metrics if requested
    """
    import json
    from pathlib import Path
    
    import wandb
    from omegaconf import OmegaConf
    
    # Load config
    cfg = OmegaConf.load(Path(ckpt_dir) / "config.yaml")
    cfg = OmegaConf.to_container(cfg)
    
    # Upload training metrics
    if train:
        wandb.init(config=cfg, name=cfg["name"], project=project, entity=entity)
        
        # Read metrics.jsonl line by line
        with open(Path(ckpt_dir) / "metrics.jsonl") as f:
            for line in f:
                # Each line is a JSON object
                metric = json.loads(line)
                # Upload to WandB
                wandb.log(metric, step=metric["global_step"])
        
        wandb.finish()
    
    # Upload evaluation metrics
    if eval:
        wandb.init(config=cfg, name=cfg["name"], project=project, entity=entity)
        
        # Read eval metrics
        with open(Path(ckpt_dir) / "metrics.eval.jsonl") as f:
            for line in f:
                metric = json.loads(line)
                # Filter and format eval metrics
                # Eval metrics often have "/" in names (e.g., "eval/accuracy")
                wandb.log(
                    {
                        f"evals/{name.replace('/','.')}": value
                        for name, value in metric.items()
                        if "/" in name
                    },
                    step=metric["global_step"],
                )
        
        wandb.finish()


# ============================================================================
# MODEL PARAMETER UTILITIES
# ============================================================================

def get_num_params(model: nn.Module) -> int:
    """
    COUNT TOTAL MODEL PARAMETERS
    ============================
    
    Args:
    -----
    model: PyTorch model
    
    Returns:
    --------
    Total number of parameters (trainable + frozen)
    
    Example:
    --------
    model = CLIP.from_config("PE-Core-L14-336", pretrained=True)
    num_params = get_num_params(model)
    print(f"Model has {num_params:,} parameters")
    # Output: Model has 500,000,000 parameters
    """
    # numel() = number of elements in tensor
    # This counts all parameters (frozen and trainable)
    numel = {n: p.numel() for n, p in model.named_parameters()}
    return sum(numel.values())


def log_model_params(model):
    """
    LOG DETAILED PARAMETER INFORMATION
    ==================================
    
    Logs:
    - Total parameters
    - Trainable parameters
    - Frozen parameters
    - Lists of parameter names (in debug mode)
    
    Useful for:
    - Understanding model size
    - Debugging frozen/unfrozen parameters
    - Verifying fine-tuning setup
    
    Example output:
    ---------------
    INFO: Params total: 500,000,000, Learnable: 100,000,000, Frozen: 400,000,000.
    """
    frozen_params, unfrozen_params = [], []
    num_frozen_params, num_unfrozen_params = 0, 0
    
    def _fn(_model):
        """Helper to count parameters in a model"""
        num_frozen_params, num_unfrozen_params = 0, 0
        for pname, pval in _model.named_parameters():
            if pval.requires_grad:
                # Trainable parameter
                unfrozen_params.append(pname)
                num_unfrozen_params += pval.numel()
            else:
                # Frozen parameter
                frozen_params.append(pname)
                num_frozen_params += pval.numel()
        return num_frozen_params, num_unfrozen_params
    
    # Handle ModuleList (multiple models)
    if isinstance(model, torch.nn.ModuleList):
        for m in model:
            _num_frozen_params, _num_unfrozen_params = _fn(m)
            num_frozen_params += _num_frozen_params
            num_unfrozen_params += _num_unfrozen_params
    else:
        num_frozen_params, num_unfrozen_params = _fn(model)
    
    # Log results
    logger.info(f"Logging Trainable Parameters after first step.")
    logger.debug(f"Frozen params: {frozen_params}")  # Only in DEBUG mode
    logger.debug(f"Trainable params: {unfrozen_params}")  # Only in DEBUG mode
    logger.info(
        f"Params total: {num_frozen_params + num_unfrozen_params:,}, "
        f"Learnable: {num_unfrozen_params:,}, "
        f"Frozen: {num_frozen_params:,}."
    )


# ============================================================================
# SUMMARY
# ============================================================================
"""
KEY TAKEAWAYS:
-------------
1. MetricLogger: Logs metrics to JSONL and WandB
2. GPUMemoryMonitor: Tracks GPU memory usage
3. get_num_params: Counts model parameters
4. log_model_params: Detailed parameter breakdown

USAGE PATTERNS:
--------------
# Basic logging
logger = MetricLogger(Path("metrics.jsonl"), args=config)
with logger:
    logger.log({"global_step": step, "loss": loss.item()})

# Memory monitoring
monitor = GPUMemoryMonitor("cuda:0")
stats = monitor.get_peak_stats()
print(f"Peak memory: {stats.max_reserved_gib:.2f} GiB")

# Parameter counting
num_params = get_num_params(model)
print(f"Model size: {num_params:,} parameters")
"""
