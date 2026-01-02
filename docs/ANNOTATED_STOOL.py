"""
HEAVILY ANNOTATED VERSION OF: core/stool.py
===========================================

PURPOSE:
--------
This file implements "stool" (SLURM Tool) - a utility for submitting machine learning
training jobs to SLURM clusters. SLURM (Simple Linux Utility for Resource Management)
is a job scheduler used on high-performance computing clusters.

WHY THIS TOOL EXISTS:
--------------------
When training large models like Perception Encoder, you need:
1. Multiple GPUs (often 8+ per node)
2. Multiple nodes (distributed training)
3. Long-running jobs (days or weeks)
4. Reproducibility (exact code version)
5. Logging and monitoring

This tool automates the tedious process of:
- Creating SLURM job scripts
- Copying code to a snapshot directory (for reproducibility)
- Setting up conda environments
- Configuring resource requests
- Managing job submission

WHAT IT DOES:
-------------
1. Takes a configuration file and job parameters
2. Creates a directory structure for the job
3. Copies code to ensure reproducibility
4. Generates a SLURM SBATCH script
5. Submits the job to the cluster

TYPICAL USAGE:
--------------
python -m core.stool config=path/to/config.yaml nodes=2 ngpu=8

This would:
- Load config.yaml
- Request 2 nodes with 8 GPUs each (16 GPUs total)
- Copy code to dump directory
- Submit job to SLURM
"""

# ============================================================================
# IMPORTS
# ============================================================================

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from typing import Any, Dict

from omegaconf import OmegaConf  # Configuration management library

from core.args import dataclass_from_dict  # Helper to convert dict to dataclass


# ============================================================================
# CONFIGURATION DATACLASS
# ============================================================================

@dataclass
class StoolArgs:
    """
    ARGUMENTS FOR SLURM JOB SUBMISSION
    ===================================
    
    This dataclass defines all the parameters needed to submit a training job
    to a SLURM cluster. Each field corresponds to a SLURM option or tool behavior.
    """
    
    # ========================================================================
    # JOB CONFIGURATION
    # ========================================================================
    
    config: Any = None
    """
    The main configuration file (YAML format) containing:
    - Model architecture settings
    - Training hyperparameters
    - Dataset paths
    - Output directory (dump_dir)
    - Job name
    This is loaded using OmegaConf and passed to the training script.
    """
    
    launcher: str = "sbatch"
    """
    How to launch the job:
    - "sbatch": Submit as a new SLURM job (default)
    - "bash": Run directly (if already in an salloc session)
    
    salloc = interactive SLURM session (like ssh into a compute node)
    sbatch = batch job submission (runs in background)
    """
    
    script: str = "apps.main.train"
    """
    The Python module to run. This uses Python's -m flag, so:
    "apps.main.train" means: python -m apps.main.train
    
    This is the entry point for training. The actual training code
    is in apps/plm/train.py or similar.
    """
    
    # ========================================================================
    # CODE MANAGEMENT
    # ========================================================================
    
    copy_code: bool = True
    """
    Whether to copy the entire codebase to the dump directory.
    
    Why copy code?
    - Ensures reproducibility: exact code version used for training
    - Allows running experiments even if code changes later
    - Makes it easy to see what code was used for each experiment
    
    The code is copied to {dump_dir}/code/ using rsync.
    """
    
    dirs_exists_ok: bool = False
    """
    Whether to allow the dump directory to already exist.
    
    If False: Will fail if directory exists (prevents accidental overwrites)
    If True: Will use existing directory (useful for resuming/continuing)
    """
    
    override: bool = False
    """
    Whether to delete existing dump directory and start fresh.
    
    If True: Asks for confirmation, then deletes the entire directory.
    Use with caution! This deletes all previous results, logs, checkpoints.
    """
    
    # ========================================================================
    # CLUSTER RESOURCE REQUESTS
    # ========================================================================
    
    nodes: int = -1
    """
    Number of compute nodes to request.
    
    A node = one physical machine in the cluster
    Each node typically has multiple GPUs (often 8)
    
    Example:
    - nodes=1: Single node training (8 GPUs if ngpu=8)
    - nodes=4: Distributed training across 4 nodes (32 GPUs if ngpu=8)
    
    -1 means: will be set based on config or defaults
    """
    
    ngpu: int = 8
    """
    Number of GPUs per node.
    
    Typical values:
    - 1: Single GPU (for debugging)
    - 4: Half a node (if node has 8 GPUs)
    - 8: Full node (most common)
    
    Total GPUs = nodes * ngpu
    Example: nodes=4, ngpu=8 → 32 GPUs total
    """
    
    ncpu: int = 16
    """
    Number of CPUs allocated per GPU.
    
    Why CPUs per GPU?
    - Data loading (preprocessing, I/O)
    - Data augmentation
    - Gradient computation coordination
    
    Typical ratio: 2-4 CPUs per GPU
    16 is generous, allows for heavy data processing
    """
    
    mem: str = ""
    """
    Memory allocation per node (in SLURM format).
    
    Examples:
    - "": Use default (0 = no limit, uses partition default)
    - "64G": 64 gigabytes per node
    - "128G": 128 gigabytes per node
    
    For large models, you might need 128G+ per node.
    """
    
    # ========================================================================
    # ENVIRONMENT SETUP
    # ========================================================================
    
    anaconda: str = "default"
    """
    Path to conda environment.
    
    Options:
    - "default": Auto-detect from current Python executable
    - "/path/to/conda/env": Explicit path to conda environment
    
    The tool will activate this environment in the SLURM script.
    This ensures the job uses the correct Python version and packages.
    """
    
    # ========================================================================
    # SLURM-SPECIFIC OPTIONS
    # ========================================================================
    
    constraint: str = ""
    """
    Node constraints (hardware requirements).
    
    Examples:
    - "gpu_v100": Only use V100 GPUs
    - "gpu_a100": Only use A100 GPUs
    - "high_mem": Only use high-memory nodes
    
    Useful when you need specific hardware (e.g., A100 for large models).
    """
    
    exclude: str = ""
    """
    Nodes to exclude from job allocation.
    
    Example: "node001,node002"
    
    Useful if certain nodes are known to have issues.
    """
    
    time: int = -1
    """
    Maximum job runtime in minutes.
    
    Examples:
    - 60: 1 hour
    - 1440: 1 day (24 * 60)
    - 10080: 1 week (7 * 24 * 60)
    
    -1 means: Auto-detect maximum for the partition
    
    If job exceeds this time, SLURM will kill it.
    For long training runs, set this high (e.g., 7 days).
    """
    
    account: str = ""
    """
    SLURM account to charge resources to.
    
    Clusters often have multiple accounts (research groups, projects).
    This determines who gets billed for the compute time.
    """
    
    qos: str = ""
    """
    Quality of Service (QOS) level.
    
    Examples:
    - "normal": Standard priority
    - "high": Higher priority (may have limits)
    - "low": Lower priority (may allow longer jobs)
    
    Different QOS levels have different limits and priorities.
    """
    
    partition: str = "learn"
    """
    SLURM partition (queue) to submit to.
    
    Partitions are like different queues:
    - "learn": Learning/development partition (often shorter time limits)
    - "scavenge": Lower priority, longer time limits
    - "gpu": GPU-specific partition
    
    Each partition has different:
    - Time limits
    - Resource availability
    - Priority
    """
    
    stdout: bool = False
    """
    Whether to print output to stdout instead of log files.
    
    If False: Output goes to {dump_dir}/logs/%j/%j.stdout
    If True: Output goes to stdout (useful for debugging)
    
    %j = job ID (SLURM variable)
    """


# ============================================================================
# SLURM SBATCH SCRIPT TEMPLATE
# ============================================================================

SBATCH_COMMAND = """#!/bin/bash
"""
"""
SBATCH SCRIPT TEMPLATE
=====================

This is a template for the SLURM batch script that will be generated.
SLURM scripts start with #!/bin/bash and use #SBATCH directives to
configure the job.

The {variable} syntax is Python string formatting - these will be filled in
by the launch_job() function.

BREAKDOWN OF SBATCH DIRECTIVES:
-------------------------------
"""

# Lines 41-44: Optional directives (only added if specified)
"""
{exclude}      - Exclude specific nodes
{qos}          - Quality of Service level
{account}      - Account to charge
{constraint}   - Hardware constraints
"""

# Line 45: Job name
"""
#SBATCH --job-name={name}
    Sets the job name (visible in squeue, job listings)
    Example: "pe-training-run-001"
"""

# Line 46: Number of nodes
"""
#SBATCH --nodes={nodes}
    Number of compute nodes to allocate
    Example: nodes=4 means 4 physical machines
"""

# Line 47: GPUs per node
"""
#SBATCH --gres=gpu:{ngpus}
    GPUs (Graphics Processing Units) to allocate per node
    gres = Generic RESources
    Example: gres=gpu:8 means 8 GPUs per node
"""

# Line 48: CPUs per GPU
"""
#SBATCH --cpus-per-gpu={ncpu}
    CPUs allocated per GPU
    Example: cpus-per-gpu=16 means 16 CPUs for each GPU
    Total CPUs = nodes * ngpu * ncpu
"""

# Line 49: Time limit
"""
#SBATCH --time={time}
    Maximum runtime in format: MM or HH:MM:SS or DD-HH:MM:SS
    Example: time=1440 (minutes) = 1 day
    If job exceeds this, SLURM kills it
"""

# Line 50: Partition
"""
#SBATCH --partition={partition}
    Which partition/queue to use
    Different partitions have different resources and limits
"""

# Line 51: Memory
"""
#SBATCH --mem={mem}
    Memory per node (if specified)
    Example: mem=128G means 128 gigabytes per node
"""

# Lines 53-54: Output files
"""
#SBATCH --output={dump_dir}/logs/%j/%j.stdout
#SBATCH --error={dump_dir}/logs/%j/%j.stderr
    Where to write stdout and stderr
    %j = job ID (SLURM variable)
    Example: logs/12345/12345.stdout
"""

# Line 56: Append mode
"""
#SBATCH --open-mode=append
    Append to log files instead of overwriting
    Useful if job is restarted
"""

# Line 57: Signal handling
"""
#SBATCH --signal=USR2@120
    Send USR2 signal 120 seconds before time limit
    Allows job to save checkpoints before being killed
"""

# Line 58: Task distribution
"""
#SBATCH --distribution=block
    How to distribute tasks across nodes
    block = fill one node before moving to next
    Alternative: cyclic (round-robin)
"""

# Lines 60-62: Conda environment setup
"""
# Mimic the effect of "conda init", which doesn't work for scripts
eval "$({conda_exe} shell.bash hook)"
source activate {conda_env_path}

    Sets up conda environment in the SLURM script
    conda init doesn't work in non-interactive scripts, so we manually
    initialize conda and activate the environment
"""

# Line 64: Change to code directory
"""
{go_to_code_dir}
    If copy_code=True, this becomes: cd {dump_dir}/code/
    Ensures we're in the right directory when running the script
"""

# Line 66: Threading
"""
export OMP_NUM_THREADS=1
    OpenMP thread count (for CPU parallelism)
    Set to 1 to avoid oversubscription (we have many processes)
"""

# Line 67: Environment variable
"""
export LAUNCH_WITH="SBATCH"
    Tells the training script it was launched via SLURM
    Training code can check this to adjust behavior
"""

# Line 68: Dump directory
"""
export DUMP_DIR={dump_dir}
    Where all outputs, logs, checkpoints go
    Training script reads this to know where to save
"""

# Line 69: Actual command execution
"""
srun {log_output} -n {tasks} -N {nodes_per_run} python -u -m {script} config=$DUMP_DIR/base_config.yaml

    srun: SLURM command to run parallel tasks
    -n {tasks}: Total number of tasks (processes) = nodes * ngpu
    -N {nodes_per_run}: Number of nodes to use
    python -u: Unbuffered output (see logs immediately)
    -m {script}: Run as module (e.g., apps.main.train)
    config=...: Path to config file (OmegaConf format)
    
    Example:
    srun -n 32 -N 4 python -u -m apps.main.train config=/path/to/config.yaml
    This runs 32 processes across 4 nodes
"""


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def copy_dir(input_dir: str, output_dir: str) -> None:
    """
    COPY DIRECTORY USING RSYNC
    ==========================
    
    Purpose:
    --------
    Copies code from current directory to dump directory using rsync.
    Only copies Python files (.py) and YAML configs (.yaml), ignoring
    everything else (data, checkpoints, etc.).
    
    Why rsync?
    ----------
    - More efficient than shutil for large directories
    - Can preserve symlinks (--copy-links)
    - Can filter files (--include/--exclude)
    - Faster than Python's shutil for many files
    
    Args:
    -----
    input_dir: Source directory (usually current working directory)
    output_dir: Destination directory (usually {dump_dir}/code)
    
    Process:
    -------
    1. Validates both directories exist
    2. Builds rsync command with filters
    3. Executes rsync via subprocess
    4. Prints status
    
    Line-by-line:
    ------------
    """
    # Print what we're doing
    print(f"Copying : {input_dir}\n" f"to      : {output_dir} ...")
    
    # Safety checks: ensure directories exist
    assert os.path.isdir(input_dir), f"{input_dir} is not a directory"
    assert os.path.isdir(output_dir), f"{output_dir} is not a directory"
    
    # Build rsync command
    # -a: Archive mode (preserves permissions, timestamps, etc.)
    # -r: Recursive
    # -m: Prune empty directories
    # --copy-links: Follow symlinks and copy the target
    # --include '**/': Include all directories (needed for recursive)
    # --include '*.py': Include Python files
    # --include '*.yaml': Include YAML config files
    # --exclude='*': Exclude everything else (data, logs, etc.)
    rsync_cmd = (
        f"rsync -arm --copy-links "
        f"--include '**/' "           # Include directory structure
        f"--include '*.py' "          # Include Python files
        f"--include '*.yaml' "        # Include YAML configs
        f"--exclude='*' "             # Exclude everything else
        f"{input_dir}/ {output_dir}"  # Source and destination
    )
    
    print(f"Copying command: {rsync_cmd}")
    
    # Execute rsync
    # shell=True allows shell expansion (needed for wildcards)
    subprocess.call([rsync_cmd], shell=True)
    
    print("Copy done.")


def retrieve_max_time_per_partition() -> Dict[str, int]:
    """
    GET MAXIMUM TIME LIMITS FOR EACH PARTITION
    ===========================================
    
    Purpose:
    --------
    Queries SLURM to find the maximum time limit for each partition.
    This is used to set a default time limit if user doesn't specify one.
    
    How it works:
    ------------
    1. Runs 'sinfo --json' to get partition information
    2. Parses JSON output
    3. Extracts time limits for each partition
    4. Returns dictionary: {partition_name: max_time_in_minutes}
    
    Returns:
    -------
    Dict[str, int]: Mapping of partition names to max time (in minutes)
    
    Example:
    --------
    {
        "learn": 1440,      # 1 day
        "scavenge": 10080,  # 1 week
        "gpu": 2880         # 2 days
    }
    
    Line-by-line:
    ------------
    """
    # Retrieve partition information from SLURM
    # sinfo = SLURM info command
    # --json = output in JSON format (easier to parse)
    sinfo = json.loads(subprocess.check_output("sinfo --json", shell=True))["sinfo"]
    
    # Dictionary to store max times
    max_times: Dict[str, int] = {}
    
    # Iterate through each partition's information
    for info in sinfo:
        partition_name = info["partition"]["name"]
        
        # Check if partition has infinite time limit
        if info["partition"]["maximums"]["time"]["infinite"]:
            # If infinite, set to 14 days (reasonable maximum)
            max_times[partition_name] = 14 * 24 * 60  # 14 days in minutes
        else:
            # Otherwise, use the actual maximum time
            max_times[partition_name] = info["partition"]["maximums"]["time"]["number"]
            # Time is already in minutes from SLURM
    
    return max_times


def validate_args(args) -> None:
    """
    VALIDATE AND SET DEFAULT ARGUMENTS
    ===================================
    
    Purpose:
    --------
    Validates all arguments and sets defaults where needed.
    This ensures the job submission will work correctly.
    
    What it does:
    ------------
    1. Sets default time limit if not specified
    2. Formats SLURM directives (constraint, account, qos, exclude)
    3. Finds conda environment path
    4. Validates all required fields are set
    
    Modifies args in-place (mutates the args object).
    
    Line-by-line:
    ------------
    """
    # ========================================================================
    # TIME LIMIT
    # ========================================================================
    
    # If time not specified (-1), set to partition maximum
    if args.time == -1:
        # Get max times for all partitions (this queries SLURM, can be slow)
        max_times = retrieve_max_time_per_partition()
        
        # Use max time for the requested partition, or default to 3 days
        args.time = max_times.get(
            args.partition, 3 * 24 * 60  # 3 days in minutes
        )
        
        print(
            f"No time limit specified, using max time for partitions: {args.time} minutes"
        )
    
    # ========================================================================
    # FORMAT SLURM DIRECTIVES
    # ========================================================================
    # These are optional SLURM options. If specified, format them as
    # #SBATCH directives for the script.
    
    if args.constraint:
        # Format: #SBATCH --constraint=gpu_v100
        args.constraint = f"#SBATCH --constraint={args.constraint}"
    
    if args.account:
        # Format: #SBATCH --account=research_group
        args.account = f"#SBATCH  --account={args.account}"
    
    if args.qos:
        # Format: #SBATCH --qos=high
        args.qos = f"#SBATCH --qos={args.qos}"
    
    # exclude might not exist as attribute, so use getattr with default
    if getattr(args, "exclude", ""):
        # Format: #SBATCH --exclude=node001,node002
        args.exclude = f"#SBATCH --exclude={args.exclude}"
    
    # ========================================================================
    # CONDA ENVIRONMENT
    # ========================================================================
    
    if hasattr(args, "anaconda") and args.anaconda:
        if args.anaconda == "default":
            # Auto-detect: find current Python executable
            # "which python" finds the path to Python
            args.anaconda = (
                subprocess.check_output("which python", shell=True)
                .decode("ascii")  # Convert bytes to string
                .strip()          # Remove whitespace
            )
            # Example output: "/home/user/anaconda3/envs/myenv/bin/python"
        else:
            # User provided path, assume it's conda env root
            # Add /bin/python to get Python executable
            args.anaconda = f"{args.anaconda}/bin/python"
        
        # Verify Python executable exists
        assert os.path.isfile(args.anaconda), \
            f"Conda Python not found: {args.anaconda}"
    
    # ========================================================================
    # MEMORY
    # ========================================================================
    
    # If memory not specified, use "0" (no limit, use partition default)
    args.mem = args.mem or "0"
    
    # ========================================================================
    # VALIDATION CHECKS
    # ========================================================================
    # Ensure all required fields are set and valid
    
    assert args.partition, "Partition must be specified"
    assert args.ngpu > 0, "Number of GPUs must be positive"
    assert args.ncpu > 0, "CPUs per GPU must be positive"
    assert args.nodes > 0, "Number of nodes must be positive"
    assert args.time > 0, "Time limit must be positive"
    assert args.partition, "Partition must be specified (duplicate check)"


def launch_job(args: StoolArgs):
    """
    MAIN FUNCTION: LAUNCH SLURM JOB
    ===============================
    
    Purpose:
    --------
    This is the main orchestrator function. It:
    1. Validates arguments
    2. Creates directory structure
    3. Copies code (if requested)
    4. Saves configuration
    5. Generates SLURM script
    6. Submits job
    
    Workflow:
    --------
    User calls → validate → setup dirs → copy code → generate script → submit
    
    Args:
    ----
    args: StoolArgs dataclass with all job parameters
    
    Line-by-line breakdown:
    -----------------------
    """
    
    # ========================================================================
    # STEP 1: VALIDATE ARGUMENTS
    # ========================================================================
    # This sets defaults and ensures all required fields are present
    validate_args(args)
    
    # ========================================================================
    # STEP 2: EXTRACT CONFIG VALUES
    # ========================================================================
    # Get output directory and job name from config file
    dump_dir = args.config["dump_dir"]  # Where everything will be saved
    job_name = args.config["name"]      # Name for the job
    
    # ========================================================================
    # STEP 3: CREATE DIRECTORY STRUCTURE
    # ========================================================================
    print("Creating directories...")
    
    # Create dump directory
    # exist_ok=True if dirs_exists_ok or override is set
    os.makedirs(dump_dir, exist_ok=args.dirs_exists_ok or args.override)
    
    # ========================================================================
    # STEP 4: HANDLE OVERRIDE (DELETE EXISTING DIRECTORY)
    # ========================================================================
    if args.override:
        # Safety check: ask for confirmation before deleting
        confirm = input(
            f"Are you sure you want to delete the directory '{dump_dir}'? "
            f"This action cannot be undone. (yes/no): "
        )
        if confirm.lower() == "yes":
            # Delete entire directory tree
            shutil.rmtree(dump_dir)
            print(f"Directory '{dump_dir}' has been deleted.")
        else:
            print("Operation cancelled.")
            return  # Exit early if user cancels
    
    # ========================================================================
    # STEP 5: COPY CODE (FOR REPRODUCIBILITY)
    # ========================================================================
    if args.copy_code:
        # Create code subdirectory
        os.makedirs(f"{dump_dir}/code", exist_ok=args.dirs_exists_ok)
        print("Copying code ...")
        
        # Copy current directory to dump_dir/code
        # os.getcwd() = current working directory (where script is run from)
        copy_dir(os.getcwd(), f"{dump_dir}/code")
    
    # ========================================================================
    # STEP 6: SAVE CONFIGURATION FILE
    # ========================================================================
    print("Saving config file ...")
    
    # Save config as YAML file in dump directory
    # Training script will load this: config=$DUMP_DIR/base_config.yaml
    with open(f"{dump_dir}/base_config.yaml", "w") as cfg:
        # OmegaConf.to_yaml() converts config object to YAML string
        cfg.write(OmegaConf.to_yaml(args.config))
    
    # ========================================================================
    # STEP 7: SET UP CONDA ENVIRONMENT PATHS
    # ========================================================================
    
    # Get conda executable path
    # CONDA_EXE is environment variable set by conda
    # Default to "conda" if not set
    conda_exe = os.environ.get("CONDA_EXE", "conda")
    
    # Extract conda environment path from Python executable
    # args.anaconda = /path/to/env/bin/python
    # os.path.dirname twice removes /bin/python → /path/to/env
    conda_env_path = os.path.dirname(os.path.dirname(args.anaconda))
    
    # ========================================================================
    # STEP 8: SET UP LOGGING
    # ========================================================================
    
    # Determine log output redirection for srun
    if not args.stdout:
        # Redirect stdout and stderr to files
        # %j = job ID, %t = task ID (for multi-GPU jobs)
        log_output = (
            "-o $DUMP_DIR/logs/%j/%j_%t.out "  # stdout per task
            "-e $DUMP_DIR/logs/%j/%j_%t.err"    # stderr per task
        )
    else:
        # No redirection, output to stdout (for debugging)
        log_output = ""
    
    # ========================================================================
    # STEP 9: GENERATE SLURM SCRIPT
    # ========================================================================
    
    # Fill in the SBATCH template with actual values
    sbatch = SBATCH_COMMAND.format(
        name=job_name,                    # Job name
        script=args.script,               # Python module to run
        dump_dir=dump_dir,                # Output directory
        nodes=args.nodes,                  # Number of nodes
        tasks=args.nodes * args.ngpu,     # Total tasks = nodes * GPUs per node
        nodes_per_run=args.nodes,         # Nodes for this run
        ngpus=args.ngpu,                  # GPUs per node
        ncpu=args.ncpu,                   # CPUs per GPU
        mem=args.mem,                     # Memory per node
        qos=args.qos,                     # Quality of Service (formatted)
        account=args.account,             # Account (formatted)
        constraint=args.constraint,        # Constraints (formatted)
        exclude=args.exclude,             # Excluded nodes (formatted)
        time=args.time,                   # Time limit in minutes
        partition=args.partition,         # Partition name
        conda_exe=conda_exe,             # Conda executable
        conda_env_path=conda_env_path,    # Conda environment path
        log_output=log_output,             # Log redirection
        go_to_code_dir=f"cd {dump_dir}/code/" if args.copy_code else "",
        # If code was copied, change to that directory
    )
    
    # ========================================================================
    # STEP 10: WRITE SLURM SCRIPT TO FILE
    # ========================================================================
    print("Writing sbatch command ...")
    
    # Save generated script to file
    # submit.slurm is the standard name for SLURM batch scripts
    with open(f"{dump_dir}/submit.slurm", "w") as f:
        f.write(sbatch)
    
    # ========================================================================
    # STEP 11: SUBMIT JOB TO SLURM
    # ========================================================================
    print("Submitting job ...")
    
    # Execute sbatch command
    # args.launcher is usually "sbatch"
    # This submits the job to the SLURM queue
    os.system(f"{args.launcher} {dump_dir}/submit.slurm")
    
    # ========================================================================
    # DONE!
    # ========================================================================
    print("Done.")
    # Job is now in the queue. Use 'squeue' to check status.


# ============================================================================
# COMMAND-LINE INTERFACE
# ============================================================================

if __name__ == "__main__":
    """
    COMMAND-LINE ENTRY POINT
    ========================
    
    This runs when you execute: python -m core.stool ...
    
    Uses OmegaConf for flexible command-line argument parsing.
    OmegaConf allows nested configuration via dot notation.
    
    Example usage:
    --------------
    python -m core.stool \
        config=configs/train.yaml \
        nodes=4 \
        ngpu=8 \
        partition=gpu \
        time=10080
    
    How it works:
    ------------
    1. OmegaConf.from_cli() parses command-line arguments
    2. Loads the config file specified by 'config' argument
    3. Converts to StoolArgs dataclass
    4. Calls launch_job()
    
    OmegaConf dot notation:
    -----------------------
    If you have nested configs, you can use dots:
    
    config.yaml:
    model:
      dim: 768
    
    Command line:
    python -m core.stool config=config.yaml model.dim=1024
    
    This overrides model.dim to 1024.
    """
    
    # Parse command-line arguments using OmegaConf
    # This handles dot notation and type conversion
    args = OmegaConf.from_cli()
    
    # Load the main config file (YAML format)
    # args.config is the path to the config file
    args.config = OmegaConf.load(args.config)
    
    # Convert to StoolArgs dataclass
    # This validates types and sets defaults
    args = dataclass_from_dict(StoolArgs, args)
    
    # Launch the job!
    launch_job(args)


# ============================================================================
# SUMMARY
# ============================================================================
"""
WHAT THIS FILE DOES:
-------------------
1. Provides a Python interface for submitting SLURM jobs
2. Automates the creation of SLURM batch scripts
3. Handles code copying for reproducibility
4. Manages configuration and environment setup
5. Validates arguments and sets sensible defaults

WHY IT'S USEFUL:
---------------
- Saves time: No need to write SLURM scripts manually
- Reduces errors: Validates arguments and sets defaults
- Ensures reproducibility: Copies exact code version
- Flexible: Supports many SLURM options
- User-friendly: Simple command-line interface

TYPICAL WORKFLOW:
---------------
1. User creates config.yaml with training settings
2. User runs: python -m core.stool config=config.yaml nodes=4 ngpu=8
3. Tool creates directory, copies code, generates SLURM script
4. Tool submits job to cluster
5. Job runs on cluster, saves results to dump_dir
6. User monitors with: squeue, tail -f logs/...

LEARNING POINTS:
---------------
- SLURM job scheduling system
- Distributed training setup
- Reproducibility in ML experiments
- Configuration management (OmegaConf)
- System administration (conda, environment setup)
"""
