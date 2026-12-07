# Copyright 2025-2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
""" akg launch and compile utils """

__all__ = [
    "REG_BASED_ARCH_PREFIXES",
    "write_code",
    "get_block_dim_from_mlir",
    "set_ascend_info",
    "get_akg_opt_path",
    "akg_opt",
    "check_ascend_compile",
    "bisheng_compile",
    "ascend_compile",
    "benchmark_launch",
    "dump_ascend_meta_data",
    "clear_pypto_runtime_cache",
]

import os
import atexit
import threading
import sys
import re
import hashlib
import pathlib
import json
import logging
import subprocess
import shlex
import runpy
from dataclasses import dataclass
from typing import Optional
import numpy as np

from ..ascend_launch import akg_ascend_run, get_device_function, get_host_functions, torch_launch
from ..utils.dynamic_utils import get_device_shape

REG_BASED_ARCH_PREFIXES = ("Ascend910_95", "Ascend950DT", "Ascend950PR")
# Matches device func attrs like: hacc.block_dim = 40 : i64
_BLOCK_DIM_MLIR_RE = re.compile(r"hacc\.block_dim\s*=\s*(\d+)\s*:\s*i64")


@dataclass
class KernelLaunch:
    """Launcher and cached paths returned to Kernel.compile."""
    path: str
    launcher: object
    binary_path: Optional[str] = None
    metadata_path: Optional[str] = None
    supports_autotune: bool = True


def _load_bisheng_launch(kernel_name, output_dir, **_options):
    """Reuse the existing binary launcher, loading functions on first execution."""
    dynamic = _options.get("dynamic", False)
    torch_path = _options.get("torch_path")
    binary_path = os.path.join(output_dir, f"lib{kernel_name}.so" if dynamic else f"{kernel_name}.o")
    metadata_path = os.path.join(output_dir, kernel_name + ".json")
    check_ascend_compile(binary_path)
    block_dim = int(json.loads(pathlib.Path(metadata_path).read_text(encoding="utf-8"))["blockDim"])
    functions = None

    def launch(*args, stream=None):
        nonlocal functions
        if functions is None:
            if dynamic:
                kernel, tiling, _, size = get_host_functions(kernel_name, binary_path)
                functions = (kernel, tiling, size)
            else:
                functions = (get_device_function(kernel_name, binary_path), 0, 0)
        if torch_path is None or stream is None:
            import torch_npu  # pylint: disable=import-outside-toplevel
            library_path = torch_path or str(pathlib.Path(torch_npu.__file__).parent)
            if stream is None:
                stream = torch_npu.npu.current_stream().npu_stream
        else:
            library_path = torch_path
        torch_launch(kernel_name, library_path, *functions, block_dim, stream, dynamic, *args)

    return {"path": binary_path, "launcher": launch, "binary_path": binary_path, "metadata_path": metadata_path}


def pypto_numpy_dtype(dtype):
    """Return the host storage dtype for a compiled PyPTO parameter."""
    from ..utils.torch_mlir_utils import torch_normalize_dtype  # pylint: disable=import-outside-toplevel

    name = str(dtype)
    name = {"fp16": "float16", "fp32": "float32", "fp64": "float64", "index": "int64",
            "fp8e4m3fn": "float8_e4m3fn", "fp8e5m2": "float8_e5m2",
            "fp8e8m0": "float8_e8m0fnu"}.get(name, name)
    return np.dtype(torch_normalize_dtype(name))


def _pack_pypto_host_arguments(kernel_name, parameters, arguments, host_tensor_indices):
    """Borrow contiguous NumPy storage until the synchronous runtime call returns."""
    # pylint: disable=import-outside-toplevel
    from pypto.ir.param_info import _DATATYPE_TO_CTYPE, bind_complete_args
    from pypto.pypto_core.ir import ParamDirection
    from simpler.buffer import AddressSpace, TensorTransfer
    from simpler.task_interface import ChipStorageTaskArgs, ChipTensor, DataType, scalar_to_uint64

    arguments = bind_complete_args(arguments, parameters, caller_name=kernel_name)
    packed = ChipStorageTaskArgs()
    tensor_index = 0
    for argument, parameter in zip(arguments, parameters):
        if parameter.shape is None:
            continue
        dtype = pypto_numpy_dtype(parameter.dtype)
        if not isinstance(argument, np.ndarray) or argument.dtype != dtype:
            raise TypeError(f"Parameter {parameter.name!r} requires a NumPy array with dtype {dtype}")
        if tuple(argument.shape) != tuple(parameter.shape):
            raise ValueError(f"Parameter {parameter.name!r} expects shape {parameter.shape}, got {argument.shape}")
        if not argument.flags.c_contiguous:
            raise ValueError(f"Parameter {parameter.name!r} requires contiguous host storage")
        if parameter.direction != ParamDirection.In and not argument.flags.writeable:
            raise ValueError(f"Output parameter {parameter.name!r} requires writable host storage")
        # BOOL shares the runtime's byte storage representation.
        dtype_name = {"bool": "UINT8", "float8_e4m3fn": "FP8E4M3FN",
                      "float8_e8m0fnu": "FP8E8M0"}.get(dtype.name, dtype.name.upper())
        runtime_dtype = getattr(DataType, dtype_name, None)
        if runtime_dtype is None:
            raise TypeError(f"Unsupported PyPTO host tensor dtype: {parameter.dtype}")
        shape = tuple(argument.shape)
        if not 1 <= len(shape) <= 5:
            shape = (argument.size,)
        transfer = TensorTransfer.NONE if tensor_index in host_tensor_indices else TensorTransfer.H2D
        packed.add_tensor(ChipTensor.make(argument.ctypes.data, shape, runtime_dtype,
                                          address_space=AddressSpace.HOST), transfer=transfer)
        tensor_index += 1
    for argument, parameter in zip(arguments, parameters):
        if parameter.shape is None:
            from pypto.torch.interop import _scalar_value

            value = _scalar_value(argument, parameter)
            packed.add_scalar(scalar_to_uint64(_DATATYPE_TO_CTYPE[str(parameter.dtype)](value)))
    return packed


_PYPTO_RUNTIMES = threading.local()


class _PyptoRuntime:
    """One thread/device/stream runtime, shared by its compiled kernels."""
    def __init__(self, device, binaries):
        # Keep optional runtime dependencies lazy, as in _load_pypto_launch.
        # pylint: disable=import-outside-toplevel
        from simpler.task_interface import _ChipWorker, _initialize_chip_runtime

        self.device, self.pid = device, os.getpid()
        self.handles = {}
        self.worker = _ChipWorker()
        try:
            _initialize_chip_runtime(self.worker, device, binaries, borrowed_context_generation=1)
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.worker is not None:
            import torch_npu  # pylint: disable=import-outside-toplevel

            with torch_npu.npu.device(self.device):
                self.worker.finalize()
            self.worker = None
            self.handles.clear()

    def __del__(self):
        try:
            if self.pid == os.getpid():
                self.close()
        except Exception:  # pylint: disable=broad-exception-caught
            pass  # Explicit cleanup reports errors; destructor cleanup is best effort.


def clear_pypto_runtime_cache():
    """Release this thread's runtimes before resetting its NPU/context."""
    entries = getattr(_PYPTO_RUNTIMES, "entries", {})
    for key in list(entries):
        entries[key].close()
        del entries[key]


def _prepare_pypto_device_arguments(args, parameters):
    """Adapt Torch storage to the lowered PyPTO ABI without copying outputs."""
    import torch  # pylint: disable=import-outside-toplevel
    import torch_npu  # pylint: disable=import-outside-toplevel

    ncdhw_tensors = {
        id(arg): arg
        for arg, param in zip(args, parameters)
        if param.shape is not None
        and isinstance(arg, torch.Tensor)
        and torch_npu.get_npu_format(arg) == torch_npu.Format.NCDHW
    }
    converted = {
        key: torch_npu.npu_format_cast(arg, torch_npu.Format.ND)
        for key, arg in ncdhw_tensors.items()
    }
    prepared = [converted.get(id(arg), arg) for arg in args]
    for index, (argument, parameter) in enumerate(zip(prepared, parameters)):
        # LegalizeBool lowers bool storage to i8, and signless i8 (including
        # unsigned Torch bytes) is emitted as pl.INT8. Preserve the bytes; the
        # generated operations retain logical/unsigned arithmetic semantics.
        # This must also cover Out/InOut: .to(int8) would allocate a separate
        # output and discard writes to the caller's original bool/uint8 tensor.
        if (
            parameter.shape is not None
            and str(parameter.dtype) == "int8"
            and isinstance(argument, torch.Tensor)
            and argument.dtype in (torch.bool, torch.uint8)
        ):
            prepared[index] = argument.view(torch.int8)
    return prepared


def _load_pypto_launch(kernel_name, output_dir, **_options):
    """Load PyPTO kernels; device workers persist until clear_pypto_runtime_cache()."""
    num_outputs = _options.get("num_outputs")
    simulator = _options.get("simulator", False)
    profiling = _options.get("profiling", False)
    # Keep optional PyPTO dependencies out of the binary backend's import path.
    # pylint: disable=import-outside-toplevel
    from pypto.ir.compiled_artifact import CompiledArtifact

    build_dir = _pypto_build_dir(kernel_name, output_dir)
    artifact = CompiledArtifact.from_dir(build_dir)
    if simulator:
        def launch_simulator(*args, stream=None):  # pylint: disable=unused-argument
            _execute_pypto_simulator(artifact, list(args))

        return {"path": str(artifact.output_dir), "launcher": launch_simulator, "supports_autotune": False}

    from pypto._artifact_contract import ArtifactExecutionMode
    from pypto.ir.param_info import _DATATYPE_TO_CTYPE
    from pypto.jit._artifact_manifest import BuildKind
    from pypto.runtime._prebuilt import load_prebuilt
    from simpler.buffer import AddressSpace, TensorTransfer
    from simpler.task_interface import CallConfig, ChipStorageTaskArgs, ChipTensor, ChipWorker, scalar_to_uint64
    from simpler_setup.runtime_builder import RuntimeBuilder

    artifact.execution_capabilities.require(ArtifactExecutionMode.KERNEL)
    platform = artifact.platform
    actual_outputs = len(artifact.metadata.return_aliases)
    if num_outputs is not None and actual_outputs != num_outputs:
        raise ValueError(f"PyPTO kernel {kernel_name}: expected {num_outputs} outputs, got {actual_outputs}")
    chip_callable, runtime_name, runtime_config = load_prebuilt(
        artifact.output_dir, platform, BuildKind.SINGLE_CHIP)["."]
    signature = None
    binaries = RuntimeBuilder(platform).get_binaries(runtime_name)
    config = CallConfig()
    config.aicpu_thread_num = runtime_config.get("aicpu_thread_num", 0)
    config.enable_chip_swimlane = 4 if profiling else 0
    config.enable_dep_gen = bool(profiling)
    if profiling:
        config.output_prefix = str(pathlib.Path(output_dir) / "swimlane")
    runtime_key = (platform, runtime_name, tuple(str(getattr(binaries, name, None)) for name in (
        "host_path", "aicpu_path", "aicore_path", "dispatcher_path",
        "sim_context_path", "sdma_warmup_path")))

    def launch(*args, stream=None, device_id=None):
        nonlocal signature
        if any(isinstance(arg, np.ndarray) for arg in args) or all(
                parameter.shape is None for parameter in artifact.metadata.parameters):
            if stream is not None:
                raise ValueError("PyPTO host launch owns its stream; do not supply a device stream")
            packed = _pack_pypto_host_arguments(
                kernel_name, artifact.metadata.parameters, args, runtime_config.get("host_tensor_indices", ()))
            worker = ChipWorker()
            try:
                worker.init(device_id=int(os.environ.get("DEVICE_ID", "0")) if device_id is None else device_id,
                            bins=binaries)
                handle = worker.register_callable(chip_callable)
                worker.run(handle, packed, config=config)
            finally:
                worker.finalize()
            return

        from pypto.torch.interop import CallSignature
        from simpler_setup.torch_interop import torch_dtype_to_datatype

        if signature is None:
            signature = CallSignature(artifact.metadata.parameters, return_aliases=artifact.metadata.return_aliases,
                                      caller_name=kernel_name, platform=platform)
        if stream is None:
            raise ValueError("PyPTO device tensor launch requires a device stream")
        caller_stream = int(stream)
        launch_args = _prepare_pypto_device_arguments(args, artifact.metadata.parameters)
        frame = signature.describe_call(launch_args)
        packed = ChipStorageTaskArgs()
        for argument in frame.tensors:
            tensor = argument.tensor
            shape = tuple(tensor.shape)
            if not 1 <= len(shape) <= 5:
                shape = (tensor.numel(),)
            packed.add_tensor(ChipTensor.make(tensor.data_ptr(), shape,
                                             torch_dtype_to_datatype(tensor.dtype),
                                             address_space=AddressSpace.DEVICE), transfer=TensorTransfer.NONE)
        for scalar in frame.scalars:
            packed.add_scalar(scalar_to_uint64(_DATATYPE_TO_CTYPE[str(scalar.dtype)](scalar.value)))
        if not hasattr(_PYPTO_RUNTIMES, "entries"):
            _PYPTO_RUNTIMES.entries = {}
            atexit.register(clear_pypto_runtime_cache)  # After TorchNPU initialization.
        entries = _PYPTO_RUNTIMES.entries
        key = (runtime_key, frame.device_index, caller_stream)
        if key not in entries:
            entries[key] = _PyptoRuntime(frame.device_index, binaries)
        runtime = entries[key]
        if runtime.pid != os.getpid():
            raise RuntimeError("Cannot reuse a PyPTO runtime after fork; use spawn/exec")
        try:
            # Retain the callable as well as its handle to prevent object-ID reuse.
            if id(chip_callable) not in runtime.handles:
                runtime.handles[id(chip_callable)] = (chip_callable, runtime.worker.register_callable(chip_callable))
            handle = runtime.handles[id(chip_callable)][1]
            run = runtime.worker._submit_chip_run_direct(  # pylint: disable=protected-access
                handle, packed, config, caller_stream=caller_stream)
            run.wait()
        except BaseException:
            entries.pop(key).close()
            raise

    return {"path": build_dir, "launcher": launch, "supports_autotune": False}


def write_code(js_dict, fname):
    """
    Export kernel config files.

    Args:
        js_dict: dict of kernel information.
        fname: the name of json file to be generated.
    """
    if os.path.exists(fname):
        os.remove(fname)
    with os.fdopen(os.open(fname, os.O_WRONLY | os.O_CREAT, 0o400), "w") as f:
        json.dump(js_dict, f, sort_keys=True, indent=4, separators=(",", ":"))


def get_block_dim_from_mlir(mlir_path):
    """Read ``hacc.block_dim`` from an MLIR file on disk.

    Args: mlir_path (str): Path to the MLIR file.

    Returns: int: Parsed block dimension.

    Raises:
        FileNotFoundError: If ``mlir_path`` is not a file.
        ValueError: If no ``hacc.block_dim = <n> : i64`` line is found.
    """
    if not os.path.isfile(mlir_path):
        raise FileNotFoundError(f"MLIR file not found: {mlir_path}")
    with open(mlir_path, "r", encoding="utf-8") as f:
        text = f.read()
    match = _BLOCK_DIM_MLIR_RE.search(text)
    if not match:
        logging.error("get block number failed, No hacc.block_dim = <n> : i64 attribute found in %s, "
                      "using 48 as default", mlir_path)
        return 48
    return int(match.group(1))


def set_ascend_info(core_type, title_dict):
    """Set ascend binary metadata (magic, coreType, etc.) in title_dict by core type.

    Args:
        core_type: Core type ("MIX", "AiCore", or "VectorCore")
        title_dict: Dict to update in-place with magic, coreType, etc.
    """
    if len(core_type) == 0:
        return
    if core_type == "MIX":
        title_dict["magic"] = "RT_DEV_BINARY_MAGIC_ELF"
        title_dict["coreType"] = "MIX"
        title_dict["intercoreSync"] = 1
        title_dict["taskRation"] = "1:2"
    elif core_type == "AiCore":
        title_dict["coreType"] = "AiCore"
        title_dict["magic"] = "RT_DEV_BINARY_MAGIC_ELF_AICUBE"
    elif core_type == "VectorCore":
        title_dict["coreType"] = "VectorCore"
        title_dict["magic"] = "RT_DEV_BINARY_MAGIC_ELF_AIVEC"


def get_akg_opt_path(akg_tools_dir=None):
    """Get the path of akg-opt executable."""
    if akg_tools_dir is None:
        # Default to the directory containing this file
        akg_tools_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(akg_tools_dir, "bin", "akg-opt")


def get_akg_translate_path():
    """Use the translator shipped alongside akg-opt."""
    return str(pathlib.Path(get_akg_opt_path()).with_name("akg-translate"))


def _resolve_arch(arch):
    """Resolve an omitted architecture from the current Ascend device."""
    if not arch:
        try:
            import acl  # pylint: disable=import-outside-toplevel
            arch = acl.get_soc_name()
        except ImportError as err:
            raise ImportError("Please run 'source set_env.sh' in the CANN installation path.") from err
    return arch


def _build_ascend_opt_option(dyn_shape, enable_loop_fusion, arch, opt_level=2, backend="bisheng"):
    """Build the --ascend-opt option string, resolving arch if needed."""
    if backend not in ("pypto", "bisheng"):
        raise ValueError(f"Unknown Ascend backend: {backend}")
    options = []
    if backend == "pypto":
        options.append("enable-emitpypto=true")
    if dyn_shape:
        options.append("dynamic-shape=true")
    if not enable_loop_fusion:
        options.append("enable-loop-fusion=false")
    options.append(f"opt-level={opt_level}")
    options.append(f"arch={_resolve_arch(arch)}")
    ascend_opt_option = "--ascend-opt"
    if options:
        ascend_opt_option += "=" + " ".join(options)
    return ascend_opt_option


def akg_opt(
    input_file,
    output_file,
    dyn_shape=False,
    enable_loop_fusion=True,
    enable_hivm_compile=False,
    arch=None,
    dump_ir=False,
    mlir_timing=False,
    dump_ir_path=None,
    opt_level=2,
    backend="bisheng",
):
    """
    Run akg-opt to optimize MLIR for Ascend backend.

    Args:
        input_file: Input MLIR file path
        output_file: Output MLIR file path
        dyn_shape: Whether to enable dynamic shape optimization
        enable_loop_fusion: Whether to enable loop fusion
        arch: Architecture specification (optional)
        dump_ir: Whether to dump IR after all passes
        mlir_timing: Whether to print every pass time
        dump_ir_path: Path to dump log file (optional)
        opt_level: Ascend optimization level passed to the C++ pipeline
        backend: Compiler backend, either "bisheng" or "pypto"

    Raises:
        RuntimeError: If akg-opt execution fails
    """
    dump_ir = dump_ir or (os.environ.get("AKG_DUMP_IR", "0") == "1")

    ascend_opt_option = _build_ascend_opt_option(
        dyn_shape, enable_loop_fusion, arch, opt_level=opt_level, backend=backend)

    cmd = [get_akg_opt_path(), input_file, ascend_opt_option, "-o", output_file]

    if dump_ir:
        cmd.append("--mlir-print-ir-after-all")
    if mlir_timing:
        cmd.append("--mlir-timing")

    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        if dump_ir:
            if not dump_ir_path:
                dump_ir_path = pathlib.Path(output_file).with_suffix(".log")
            with os.fdopen(os.open(dump_ir_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644), "a") as f:
                f.write("COMMAND: " + shlex.join(map(str, cmd)) + "\n\n" + result.stderr)
        logging.debug("akg-opt pipeline success")
    except subprocess.CalledProcessError as e:
        if dump_ir:
            pathlib.Path(dump_ir_path or pathlib.Path(output_file).with_suffix(".log")).write_text(
                "COMMAND: " + shlex.join(map(str, cmd)) + "\n\n" + e.stderr, encoding="utf-8")
        logging.error("run akg-opt failed! cmd:\n %s \nerror message:\n %s", e.cmd, e.stderr)
        raise RuntimeError("mlir pipeline failed in case: " + os.path.basename(input_file) + "!\n") from e


def check_ascend_compile(output_file):
    """Assert bishengir output exists: non-empty ``.o`` or ``.so`` for the ``-o`` path.

    Checks ``-o`` target first, then same-stem ``.so``/``.o`` alternate.

    Args:
        output_file: Path passed to bishengir ``-o`` (same stem as ``.o``/``.so``).

    Raises:
        RuntimeError: If neither artifact exists or both are empty.
    """
    root, ext = os.path.splitext(output_file)
    ext = ext.lower()
    cands = [output_file]
    if ext == ".so":
        cands.append(root + ".o")
    elif ext == ".o":
        cands.append(root + ".so")
    for p in cands:
        if os.path.isfile(p) and os.path.getsize(p) > 0:
            return
    logging.error("bishengir-compile: .o/.so not found at %s", output_file)
    raise RuntimeError(
        "generate ascend binary: .o or .so not found at " + output_file
    ) from None


def _is_reg_based_arch(arch):
    return isinstance(arch, str) and any(arch.startswith(p) for p in REG_BASED_ARCH_PREFIXES)


def _build_compile_cmd(input_file, output_file, block_dim,
                       enable_hfusion_compile, enable_hivm_compile,
                       enable_auto_multi_buffer, enable_bin_relocation,
                       dump_ir, arch):
    """Build bishengir-compile command list."""
    if not arch:
        try:
            import acl  # pylint: disable=import-outside-toplevel
            arch = acl.get_soc_name()
        except ImportError:
            pass
    compile_cmd = [
        "bishengir-compile",
        input_file,
        "-o",
        output_file,
        f"-block-dim={block_dim}"
    ]

    if enable_hfusion_compile:
        compile_cmd.append("-enable-hfusion-compile")
    else:
        compile_cmd.append("-disable-hivm-tensor-compile")
    if enable_hivm_compile:
        compile_cmd.append("-enable-hivm-compile")
    if enable_auto_multi_buffer:
        compile_cmd.append("-enable-auto-multi-buffer")
    if not enable_bin_relocation:
        compile_cmd.append("-enable-bin-relocation=false")
    if dump_ir:
        compile_cmd.append("-mlir-print-ir-after-all")

    if _is_reg_based_arch(arch):
        compile_cmd.append(f"-target={arch}")
    else:
        compile_cmd.append("-disable-auto-cv-work-space-manage")

    return compile_cmd


def _write_dump_ir(dump_ir_path, content):
    """Write content to dump_ir log file."""
    with os.fdopen(os.open(dump_ir_path, os.O_WRONLY | os.O_CREAT, 0o644), "a") as f:
        f.write(content)


def _handle_dump_ir(result, dump_ir, dump_ir_path, output_file):
    """Handle dump_ir output after successful compile."""
    if not dump_ir:
        return
    if not dump_ir_path:
        dump_ir_path = pathlib.Path(output_file).with_suffix(".log")
    _write_dump_ir(dump_ir_path, result.stderr)


def bisheng_compile(input_file, output_dir, kernel_name, **_options):
    """Using bishengir-compile to generate Ascend binary.

    Args:
        input_file: Input MLIR file path
        output_dir: Cache directory for compiled binaries and metadata
        kernel_name: Name of the kernel
        enable_hfusion_compile: Whether hfusion compile pipeline
        enable_hivm_compile: Whether hivm compile pipeline
        enable_auto_multi_buffer: Whether enabled auto mulit buffer in hivm compile pipeline
        enable_bin_relocation: Whether enabled relocation,
        dump_ir: Whether to dump bishengir-compile stderr log
        dump_ir_path: Optional path to dump bishengir-compile log.
        dyn_shape: Whether to generate a shared library in the cache directory.

    """
    enable_hfusion_compile = _options.get("enable_hfusion_compile", False)
    enable_hivm_compile = _options.get("enable_hivm_compile", True)
    enable_auto_multi_buffer = _options.get("enable_auto_multi_buffer", True)
    enable_bin_relocation = _options.get("enable_bin_relocation", False)
    dump_ir = _options.get("dump_ir", False)
    dump_ir_path = _options.get("dump_ir_path")
    arch = _options.get("arch")
    dyn_shape = _options.get("dyn_shape", False)
    output_file = os.path.join(output_dir, f"lib{kernel_name}.so" if dyn_shape else f"{kernel_name}.o")
    block_dim = get_block_dim_from_mlir(input_file)
    dump_ir = dump_ir or (os.environ.get("AKG_DUMP_IR", "0") == "1")

    compile_cmd = _build_compile_cmd(
        input_file, output_file, block_dim,
        enable_hfusion_compile, enable_hivm_compile,
        enable_auto_multi_buffer, enable_bin_relocation,
        dump_ir, arch
    )

    logging.debug("exec command: %s", compile_cmd)
    try:
        result = subprocess.run(
            compile_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        _handle_dump_ir(result, dump_ir, dump_ir_path, output_file)
        check_ascend_compile(output_file)
    except subprocess.CalledProcessError as e:
        logging.error("run bishengir-compile failed! cmd:\n %s \nerror message:\n %s", e.cmd, e.stderr)
        raise RuntimeError("generate ascend binary: " + input_file + "!\n") from e
    logging.debug("generate ascend binary success")

    dump_ascend_meta_data(output_dir, kernel_name, block_dim=block_dim)


def _pypto_build_dir(kernel_name, output_dir):
    return os.path.join(output_dir, kernel_name + "_build")


def pypto_compile(input_file, output_dir, kernel_name, **_options):
    """Translate optimized AKG IR and save the compiled PyPTO kernel."""
    arch = _options.get("arch")
    dump_ir = _options.get("dump_ir", False)
    simulator = _options.get("simulator", False)
    # pylint: disable=import-outside-toplevel
    from pypto._artifact_contract import ArtifactExecutionMode
    from pypto.ir.compile import _compile_artifact
    from pypto.jit._artifact_manifest import BuildKind
    from pypto.runtime._prebuilt import BINARY_MANIFEST, prepare_prebuilt

    output_file = os.path.join(output_dir, kernel_name + ".py")
    command = [get_akg_translate_path(), input_file, "--mlir-to-pypto", "-o", output_file]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"akg-translate --mlir-to-pypto failed: {error.stderr}") from error
    except OSError as error:
        raise RuntimeError(f"Cannot execute {command[0]}; ensure akg-translate is installed and executable") from error
    function = runpy.run_path(output_file)[kernel_name]
    platform = "a5" if _is_reg_based_arch(arch) else "a2a3"
    if simulator:
        platform += "sim"
    build_dir = _pypto_build_dir(kernel_name, output_dir)
    # A failed rebuild must not pair fresh metadata with stale binaries.
    (pathlib.Path(build_dir) / BINARY_MANIFEST).unlink(missing_ok=True)
    artifact = _compile_artifact(
        function.specialize(), contract=ArtifactExecutionMode.KERNEL, platform=platform,
        output_dir=build_dir, dump_passes=dump_ir)
    if not simulator:
        prepare_prebuilt(pathlib.Path(artifact.output_dir), platform, BuildKind.SINGLE_CHIP)


def _execute_pypto_simulator(artifact, arguments):
    """Prefer the host C++ compiler installed alongside the benchmark's Python."""
    from pypto.runtime.runner import execute_compiled  # pylint: disable=import-outside-toplevel

    if any(isinstance(argument, np.ndarray) for argument in arguments):
        import torch  # pylint: disable=import-outside-toplevel
        from pypto.ir.param_info import _to_torch_dtype  # pylint: disable=import-outside-toplevel

        # The simulator accepts CPU Torch tensors. These views share the host
        # arrays, including BF16/FP8 storage, so output writes reach the caller.
        converted = []
        for argument, parameter in zip(arguments, artifact.metadata.parameters):
            if isinstance(argument, np.ndarray):
                if argument.dtype.name == "bfloat16":
                    argument = torch.from_numpy(argument.view(np.uint16)).view(_to_torch_dtype(parameter.dtype))
                elif argument.dtype.name.startswith("float8_"):
                    argument = torch.from_numpy(argument.view(np.uint8)).view(_to_torch_dtype(parameter.dtype))
                else:
                    argument = torch.from_numpy(argument)
            converted.append(argument)
        arguments = converted

    prefix = pathlib.Path(sys.prefix)
    compiler = prefix / "bin" / "g++"
    if not (prefix / "conda-meta").is_dir() or not compiler.is_file() or not os.access(compiler, os.X_OK):
        execute_compiled(artifact.output_dir, arguments, platform=artifact.platform, device_id=0)
        return

    from simpler_setup.toolchain import Gxx15Toolchain  # pylint: disable=import-outside-toplevel

    original_init = Gxx15Toolchain.__init__

    def init_with_compiler(toolchain):
        original_init(toolchain)
        toolchain.cxx_path = str(compiler)

    Gxx15Toolchain.__init__ = init_with_compiler
    try:
        execute_compiled(artifact.output_dir, arguments, platform=artifact.platform, device_id=0)
    finally:
        Gxx15Toolchain.__init__ = original_init


def ascend_compile(
    input_file,
    output_dir,
    dyn_shape=False,
    enable_loop_fusion=True,
    arch=None,
    dump_ir=False,
    mlir_timing=False,
    dump_ir_path=None,
    opt_level=2,
    backend="bisheng",
    need_compile=True,
    kernel_name=None,
    torch_path=None,
    num_outputs=None,
    simulator=False,
    profiling=False):
    """
    Run MLIR compile for Ascend backend.

    Args:
        input_file: Input MLIR file path
        output_dir: Cache directory; compiled files are resolved by the backend.
        dyn_shape: Whether to enable dynamic shape optimization
        arch: Architecture specification (optional)
        dump_ir: Whether to dump IR after all passes
        mlir_timing: Whether to print every pass time
        dump_ir_path: Path to dump log file (optional)
        opt_level: Ascend optimization level passed to the C++ pipeline
        simulator: Compile and launch a static PyPTO kernel on the CPU simulator
        profiling: Collect PyPTO chip swimlane and dependencies under output_dir/swimlane.

    Returns:
        KernelLaunch with a callable and optional binary paths.

    Raises:
        RuntimeError: If compile execution fails
    """

    if simulator and (backend != "pypto" or dyn_shape):
        raise ValueError("Simulator mode requires the PyPTO backend and static shapes")
    if backend == "pypto":
        compile_backend = pypto_compile
        load_backend = _load_pypto_launch
    elif backend == "bisheng":
        compile_backend, load_backend = bisheng_compile, _load_bisheng_launch
    else:
        raise ValueError(f"Unknown Ascend backend: {backend}")
    if simulator:
        arch = arch or "Ascend910B1"
    name = kernel_name or pathlib.Path(input_file).stem
    opt_file = os.path.join(output_dir, name + "_opt.mlir")
    if need_compile:
        arch = _resolve_arch(arch)
        akg_opt(input_file, opt_file, dyn_shape=dyn_shape, enable_loop_fusion=enable_loop_fusion,
                arch=arch, dump_ir=dump_ir, mlir_timing=mlir_timing, dump_ir_path=dump_ir_path,
                opt_level=opt_level, backend=backend)
        compile_options = {"simulator": True} if simulator else {}
        compile_backend(opt_file, output_dir, kernel_name=name,
                        arch=arch, dump_ir=dump_ir, dyn_shape=dyn_shape,
                        enable_hfusion_compile=not enable_loop_fusion, dump_ir_path=dump_ir_path,
                        **compile_options)
    return KernelLaunch(**load_backend(
        name, output_dir, dynamic=dyn_shape, torch_path=torch_path,
        num_outputs=num_outputs, simulator=simulator,
        profiling=profiling))


def _get_device_shape_for_dyn(data, kernel_name, work_dir):
    """Get device shape for dynamic shape. Returns None if not dynamic."""
    cur_dir = os.path.dirname(work_dir) if work_dir else ""
    try:
        device_shape, _, _ = get_device_shape(data, kernel_name, True, cur_dir=cur_dir)
        return device_shape
    except (ValueError, RuntimeError):
        return [
            d.shape if hasattr(d, 'shape') and not isinstance(d, (int, float, bool)) else ()
            for d in data
        ]


def _build_output_idx_set(output_indexes, data_len):
    """Build set of output indices from output_indexes list."""
    output_idx_set = set()
    for idx in output_indexes or []:
        output_idx_set.add(idx if idx >= 0 else idx + data_len)
    return output_idx_set


def _process_numpy_arg(d, data_idx, data, is_output, device_shape):
    """Process numpy array: bf16, float16, contiguous, shape.
    Returns (processed_d, shape). May modify data[data_idx] in place.
    """
    if d.dtype == np.float16 or (hasattr(d.dtype, 'char') and d.dtype.char in ('e', 'E')):
        d = d.view(np.uint16)
    if not is_output and not d.flags.c_contiguous:
        d = np.ascontiguousarray(d)
        data[data_idx] = d
    if device_shape is not None and data_idx < len(device_shape):
        s = device_shape[data_idx]
        shape = list(s) if isinstance(s, (tuple, list)) else []
    else:
        shape = list(d.shape)
    return (d, shape)


def _prepare_ascend_args(data, kernel_name, output_indexes, is_dyn_shape, work_dir=""):
    """Preprocess in Python: bf16, output_indexes, device_shape.
    Returns list of (numpy_or_tensor, is_output, is_bf16, shape) - still passing numpy/tensor.
    """
    if len(data) == 0:
        return []

    device_shape = _get_device_shape_for_dyn(data, kernel_name, work_dir) if is_dyn_shape else None
    output_idx_set = _build_output_idx_set(output_indexes, len(data))

    result = []
    for data_idx, d in enumerate(data):
        if isinstance(d, (int, float, bool, complex)):
            result.append((d, False, False, None))
            continue

        is_output = data_idx in output_idx_set
        if isinstance(d, np.ndarray):
            d, shape = _process_numpy_arg(d, data_idx, data, is_output, device_shape)
        else:
            shape = list(d.shape) if hasattr(d, 'shape') else []
        result.append((d, is_output, shape))
    return result


def benchmark_launch(
    work_dir,
    kernel_name,
    device_id,
    is_dyn_shape,
    *input_for_mod,
    use_mem_pool=False,
    stream=None,
    output_indexes=None
):
    """Launch .so file by akg_ascend_backend.

    All preprocessing (bf16, output_indexes, device_shape) done in Python.
    Interface: *input_for_mod (numpy/tensor), stream. No kwargs.
    """
    data_list = list(input_for_mod)
    processed = _prepare_ascend_args(
        data_list, kernel_name, output_indexes or [], is_dyn_shape, work_dir
    )

    akg_ascend_run(
        work_dir,
        kernel_name,
        device_id,
        is_dyn_shape,
        use_mem_pool,
        processed_args=processed,
        stream=stream
    )


def dump_ascend_meta_data(output_dir, kernel_name, block_dim):
    """
    Dump ascend meta data to JSON file.

    Args:
        output_dir: Directory where the binary file and JSON file will be saved
        kernel_name: Name of the kernel
        block_dim: Block dimension
    """
    logging.debug("dump ascend meta data:")
    title_dict = {}
    # ascend info
    set_ascend_info("VectorCore", title_dict)
    title_dict["kernelName"] = kernel_name
    # thread info
    title_dict["blockDim"] = block_dim
    # bin file info
    bin_file_suffix = ".o"
    title_dict["binFileSuffix"] = bin_file_suffix
    bin_file_name = kernel_name
    title_dict["binFileName"] = bin_file_name
    # sha256
    buf_size = 64 * 1024  # once read 64kb
    sha256 = hashlib.sha256()
    kernel_file_name = os.path.join(output_dir, bin_file_name + bin_file_suffix)
    with open(kernel_file_name, "rb") as kf:
        while True:
            data = kf.read(buf_size)
            if not data:
                break
            sha256.update(data)
    title_dict["sha256"] = sha256.hexdigest()

    json_file = os.path.join(output_dir, kernel_name + ".json")
    write_code(title_dict, json_file)
