/**
 * Copyright 2024-2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "akg/Pipelines/AscendPipelines/AscendOpt.h"

#include <cstdlib>

#include <nlohmann/json.hpp>
#include "akg/Dialect/Pypto/Passes.h"
#include "akg/Conversion/Passes.h"
#include "akg/Dialect/Affine/Passes.h"
#include "akg/Dialect/Linalg/Passes.h"
#include "akg/Dialect/LLVMIR/Passes.h"
#include "akg/Dialect/MindSpore/Passes.h"
#include "akg/Dialect/NPUVector/Passes.h"
#include "akg/Dialect/SCF/Passes.h"
#include "akg/Dialect/Tensor/Passes.h"
#include "akg/Dialect/Vector/Passes.h"
#include "akg/Transforms/Passes.h"
#include "akg/Utils/AnalysisForNpu.hpp"
#include "akg/Utils/GlobalVars.hpp"
#include "bishengir/Conversion/ArithToAffine/ArithToAffine.h"
#include "bishengir/Conversion/HIVMToStandard/HIVMToStandard.h"
#include "bishengir/Dialect/Annotation/Transforms/Passes.h"
#include "bishengir/Dialect/HACC/Transforms/Passes.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "bishengir/Dialect/SCF/Transforms/Passes.h"
#include "bishengir/Dialect/Scope/Transforms/Passes.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Dialect/Affine/Passes.h"
#include "mlir/Dialect/Arith/Transforms/Passes.h"
#include "mlir/Dialect/Tensor/Transforms/Passes.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassOptions.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/ToolUtilities.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "mlir/Transforms/Passes.h"

namespace mlir {
namespace {

// Minimum opt-level required to enable type legalization for Ascend.
static constexpr unsigned kLegalizeTypeOptLevel = 2;

void canonicalizationPipeline(OpPassManager &pm) {
  pm.addPass(createArithToAffineConversionPass());
  pm.nest<func::FuncOp>().addPass(scf::createCanonicalizeIterArgPass());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createSCFForLoopCanonicalizationPass());
  pm.addPass(createCSEPass());
  pm.addPass(createCanonicalizerPass());
  pm.nest<func::FuncOp>().addPass(hivm::createHIVMOptSinglePointPass());
  pm.addPass(createCanonicalizerPass());
}

void createHIVMPipeline(OpPassManager &pm, const AscendOptPipelineOptions &options) {
  pm.addPass(hivm::createInferFuncCoreTypePass());
  pm.nest<func::FuncOp>().addPass(hivm::createInitEntryKernelPass());

  pm.nest<func::FuncOp>().addPass(hivm::createLiftZeroRankPass());
  pm.nest<func::FuncOp>().addPass(scf::createMapForToForallPass());
  pm.nest<func::FuncOp>().addPass(hivm::createHIVMMapForallToBlocksPass());
  // Op decompose, need mark buffer size for newly allocated buffer.
  pm.nest<func::FuncOp>().addPass(hivm::createHIVMDecomposeOpPass());
  pm.nest<func::FuncOp>().addPass(hivm::createSyncBlockHoistingPass());
  pm.nest<func::FuncOp>().addPass(hivm::createBindSyncBlockLockArgPass());
  pm.nest<func::FuncOp>().addPass(hivm::createInsertInferSyncBlockLockNumAndInitFuncPass());
  pm.nest<func::FuncOp>().addPass(hivm::createSyncBlockLockLoweringPass());
  // Convert non-contiguous reshape to hivm.copy
  // Call this before infer mem scope. Otherwise, there might be UB allocs in AIC function.
  pm.addPass(hivm::createNonContiguousReshapeToCopyPass());
  pm.addPass(hivm::createInferHIVMMemScopePass());
  // Decompose copy_ub_to_ub after inferHIVMMemScope
  pm.nest<func::FuncOp>().addPass(hivm::createHIVMDecomposeOpPass());
  HIVMAggregatedDecomposeOpOptions decomposeOption;
  // Currently no Ops decompose in this phase
  decomposeOption.decomposePhase = bishengir::DecomposePhase::BEFORE_HIVM_STRIDE_ALIGNMENT;
  pm.nest<func::FuncOp>().addPass(hivm::createHIVMAggregatedDecomposeOpPass(decomposeOption));

  // Transform uncontinuous access to deinterleave op
  pm.nest<func::FuncOp>().addPass(hivm::createHIVMRecognizeDeinterleaveOpPass());
  decomposeOption.decomposePhase = bishengir::DecomposePhase::AFTER_RECOGNIZE_DEINTERLEAVE;
  pm.nest<func::FuncOp>().addPass(hivm::createHIVMAggregatedDecomposeOpPass(decomposeOption));
  decomposeOption.decomposePhase = bishengir::DecomposePhase::AFTER_RECOGNIZE_BROADCAST;
  pm.nest<func::FuncOp>().addPass(hivm::createHIVMAggregatedDecomposeOpPass(decomposeOption));

  // align alloc size for special hivm op
  pm.nest<func::FuncOp>().addPass(hivm::createAlignAllocSizePass());
  if (options.enableAutoStorageAlign) {
    pm.nest<func::FuncOp>().addPass(hivm::createMarkStrideAlignPass());
  }
  pm.nest<func::FuncOp>().addPass(hivm::createEnableStrideAlignPass());

  // Decompose {vconcat} after stride alignment
  decomposeOption.decomposePhase = bishengir::DecomposePhase::AFTER_HIVM_STRIDE_ALIGNMENT;
  pm.nest<func::FuncOp>().addPass(hivm::createHIVMAggregatedDecomposeOpPass(decomposeOption));

  // convert copyOp to nd2nzOp
  pm.nest<func::FuncOp>().addPass(hivm::createInferHIVMDataLayoutPass());
  decomposeOption.decomposePhase = bishengir::DecomposePhase::AFTER_INFER_HIVM_DATA_LAYOUT;
  pm.nest<func::FuncOp>().addPass(hivm::createHIVMAggregatedDecomposeOpPass(decomposeOption));

  pm.addPass(createCanonicalizerPass());
  pm.nest<func::FuncOp>().addPass(hivm::createAutoInferBufferSizePass());
  pm.addPass(createArithToAffineConversionPass());
  pm.nest<func::FuncOp>().addPass(hivm::createConstantizeBufferSizePass());
  pm.nest<func::FuncOp>().addPass(hivm::createSetBufferSizePass());
  pm.nest<func::FuncOp>().addPass(hivm::createFlattenOpsPass());
  decomposeOption.decomposePhase = bishengir::DecomposePhase::AFTER_HIVM_FLATTEN_OPS;
  pm.nest<func::FuncOp>().addPass(hivm::createHIVMAggregatedDecomposeOpPass(decomposeOption));
  pm.nest<func::FuncOp>().addPass(hivm::createReduceRankSubviewPass());
  pm.nest<func::FuncOp>().addPass(hivm::createLiftLowestStridePass());
  decomposeOption.decomposePhase = bishengir::DecomposePhase::AFTER_LIFT_LOWEST_STRIDE;
  pm.nest<func::FuncOp>().addPass(hivm::createHIVMAggregatedDecomposeOpPass(decomposeOption));
  pm.nest<func::FuncOp>().addPass(hivm::createAllocExtraBufferPass());
  // Infer memory scope for newly allocated extra buffer
  pm.addPass(hivm::createInferHIVMMemScopePass());
  canonicalizationPipeline(pm);
  pm.nest<func::FuncOp>().addPass(hivm::createInlineLoadCopyPass());

  MarkMultiBufferOptions multiBufferOptions;
  multiBufferOptions.enableAuto = options.enableAutoMultiBuffer;
  // Limit auto multi buffer only work for local buffer at this stage
  multiBufferOptions.limitAutoMultiBufferOnlyForLocalBuffer = true;
  multiBufferOptions.limitAutoMultiBufferOfLocalBuffer = MultiBufferStrategy::CUBE_NO_L0C;
  multiBufferOptions.limitMixAutoMultiBufferBuffer = MultiBufferStrategy::ONLY_CUBE;
  pm.nest<func::FuncOp>().addPass(hivm::createMarkMultiBufferPass(multiBufferOptions));
  PlanMemoryOptions planMemoryOption;
  planMemoryOption.enableMemoryDisplay = options.enableMemoryDisplay;
  pm.nest<func::FuncOp>().addPass(hivm::createPlanMemoryPass(planMemoryOption));

  // Lower hivm ops to loops
  pm.nest<func::FuncOp>().addPass(hivm::createHIVMLowerToLoopsPass());
  pm.nest<func::FuncOp>().addPass(hivm::createHIVMDecomposeOpPass());
  // Normal sync (inject-sync, graph-sync-solver) passes.
  bool enableHIVMUnitFlagSync = false;
  bool enableHIVMAssumeAliveLoops = false;
  if (options.enableGraphSyncSolver && !options.enableInjectBarrierAllSync && !options.enableAutoInjectSync) {
    GraphSyncSolverOptions gssOptions;
    gssOptions.enableUnitFlag = enableHIVMUnitFlagSync;
    pm.nest<func::FuncOp>().addPass(hivm::createGraphSyncSolverPass(gssOptions));
  } else if (options.enableAutoInjectSync) {
    InjectSyncOptions syncOptions;
    syncOptions.enableUnitFlag = enableHIVMUnitFlagSync;
    syncOptions.assumeAliveLoops = enableHIVMAssumeAliveLoops;
    if (options.enableInjectBarrierAllSync) {
      syncOptions.syncMode = hivm::SyncMode::BARRIERALL;
    }
    pm.nest<func::FuncOp>().addPass(hivm::createInjectSyncPass(syncOptions));
  }
  pm.nest<func::FuncOp>().addPass(hivm::createAddFFTSToSyncBlockSetOpPass());
  pm.nest<func::FuncOp>().addPass(hivm::createEnableMultiBufferPass());
  pm.nest<func::FuncOp>().addPass(hivm::createLiftLowestStridePass());
  // Optimizations that relies on scope should be done after this point. Inline
  // all `scope.scope` ops.
  // forceInline = true
  pm.addPass(scope::createInlineScopePass(InlineScopeOptions{true}));
  pm.addPass(hivm::createEnableHIVMCCompatiblePrintPass());
  pm.addPass(annotation::createAnnotationLoweringPass());
  pm.nest<func::FuncOp>().addPass(hivm::createMarkDisableLoadPass());
  pm.addPass(hivm::createMarkSyncBlockLockWithSubblockPass());
  pm.addPass(hivm::createInsertFreeLockVarBeforeReturnPass());
  pm.addPass(createConvertHIVMToStandardPass());
}

void createPyptoPipeline(OpPassManager &pm, const std::string &arch) {
  // The EmitPy backend consumes the vectorized (npuvector) IR directly
  // and stops after the pypto kernel IR conversion: the executable
  // Python is produced downstream by 'akg-translate --mlir-to-pypto',
  // replacing the HIVM/bishengir lowering entirely (register-tile
  // splitting, device specs and binary codegen all belong to that
  // path).
  // Expand the remaining affine.apply/min/max (loop bounds and dynamic
  // vector sizes) into arith first: the conversion below has no
  // legalization for affine ops.
  pm.addPass(createLowerAffinePass());
  // Two stages: tile-level ops first become typed pypto ops, then the
  // pypto layer is lowered to the emitpy call_opaque forms. Keeping the
  // stages as separate passes makes the intermediate pypto IR visible
  // in the pass dumps.
  pm.nest<func::FuncOp>().addPass(npuvector::createLegalizeComparisonBroadcastPass());
  pm.nest<func::FuncOp>().addPass(createVectorToPyptoConversionPass());
  pm.nest<func::FuncOp>().addPass(createCanonicalizerPass());
  // Tile values defined before a `pypto.spmd` but used only inside it would
  // be captured as InCore parameters, which must be TensorType: move them
  // into the region before shape alignment treats them like the rest.
  pm.nest<func::FuncOp>().addPass(createPyptoSinkTilePass());
  pm.nest<func::FuncOp>().addPass(createPyptoAlignShapePass());
  pm.nest<func::FuncOp>().addPass(createPyptoNormalizeTileRankPass(arch));
  pm.nest<func::FuncOp>().addPass(createPyptoToEmitPyConversionPass());
  // Drop module-level constant buffers left dead by the conversion.
  pm.addPass(createSymbolDCEPass());
}

void addVectorCanonicalizerPass(OpPassManager &pm, const std::string &arch) {
  GreedyRewriteConfig canonicalizerConfig;
  SmallVector<std::string> disabledPatterns;
  if (!akg::NpuInfo::getInstance(arch).isRegBasedArch()) {
    disabledPatterns.push_back("CmpFIntToFPConst");
  }
  pm.addPass(createCanonicalizerPass(canonicalizerConfig, disabledPatterns));
}

void createAscendOptPipelineImpl(OpPassManager &pm, const AscendOptPipelineOptions &options) {
  pm.addPass(createAKGOperatorIdentifyPass());
  pm.addPass(createHoistTensorSlicePass());
  pm.addPass(createMindsporeMakeBroadcastablePass());
  pm.addPass(createEliminateDimensionPass());
  pm.addPass(createLegalizeTypePass());
  if (options.enableLoopFusion) {
    pm.addPass(createMindSporeToLinalgNamedPass(options.dynamicShape, !options.enableLoopFusion));
    pm.addPass(createCopyReturnedFuncArgsPass());
    pm.addPass(createLinalgGeneralizeNamedOpsPass());
    pm.addPass(createMindSporeToTosaPass());
    pm.addPass(createMindSporeToLinalgPass());
    pm.addPass(createCloneTensorEmptyPass());
  } else {
    pm.addPass(createMindSporeToLinalgNamedPass(options.dynamicShape));
    pm.addPass(createMindSporeToTosaPass());
  }
  OpPassManager &nestedFunctionPM = pm.nest<func::FuncOp>();
  nestedFunctionPM.addPass(tosa::createTosaToLinalg());
  // Erase unused linalg.generic operands/results before bufferization.
  nestedFunctionPM.addPass(createEraseUnusedOperandsAndResultsPass());
  // Narrow wide integer ops (compares, selects, bitwise) back to the element type where it is value-exact.
  nestedFunctionPM.addPass(createLegalizeIntWidthPass());

  if (options.enableLoopFusion) {
    pm.addPass(createDecomposeTensorPass());
    pm.addPass(bufferization::createEmptyTensorToAllocTensorPass());

    bufferization::OneShotBufferizationOptions bufferizationOpts;
    bufferizationOpts.allowReturnAllocsFromLoops = true;
    bufferizationOpts.bufferizeFunctionBoundaries = true;
    bufferizationOpts.setFunctionBoundaryTypeConversion(bufferization::LayoutMapOption::IdentityLayoutMap);
    pm.addPass(bufferization::createOneShotBufferizePass(bufferizationOpts));
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createMemrefCopyToLoopsPass());
    pm.addPass(createShapeNormalizationPass());

    OpPassManager &nestedFusionPM = pm.nest<func::FuncOp>();
    nestedFusionPM.addPass(createConvertLinalgToAffineLoopsPass());

    // pre-process
    nestedFusionPM.addPass(createStoreLoadElimPass());
    nestedFusionPM.addPass(createCSEPass());
    bool promoteSingleIter = true;
    nestedFusionPM.addPass(affine::createAffineLoopNormalizePass(promoteSingleIter));
    nestedFusionPM.addPass(createCanonicalizerPass());
    nestedFusionPM.addPass(createCopyElisionPass());
    nestedFusionPM.addPass(createUnifyShapePass());
    nestedFusionPM.addPass(createCopyRemovalPass());
    nestedFusionPM.addPass(createCSEPass());
    nestedFusionPM.addPass(createCanonicalizerPass());

    pm.addPass(createSymbolicRemovalPass());
    pm.addPass(createFoldMemRefSubViewOnlyPass());

    // fusion
    OpPassManager &fusionPM = pm.nest<func::FuncOp>();
    fusionPM.addPass(createRemoveRedundantLoopsPass());
    fusionPM.addPass(createCanonicalizerPass());
    fusionPM.addPass(affine::createAffineReductionAnnotationPass());
    fusionPM.addPass(createLoopSliceSplitPass());
    // No forall hoisting on the emitpy path: lifted values would escape the
    // pypto.spmd scope the conversion builds around scf.forall.
    fusionPM.addPass(createHoistLoopIndependentOpsPass(!options.enableEmitPypto));
    fusionPM.addPass(createAKGLoopFusionPass());
    fusionPM.addPass(createStoreLoadElimPass());
    fusionPM.addPass(affine::createAffineLoopInvariantCodeMotionPass());
    fusionPM.addPass(createCanonicalizerPass());

    fusionPM.addPass(createReductionSiblingRecomputePass());
    fusionPM.addPass(createAffineIteratorConversionPass());
    fusionPM.addPass(createStoreLoadElimPass());
    fusionPM.addPass(createLegalizeBoolPass());
    fusionPM.addPass(createLegalizeTypeForAscendPass(options.optLevel >= kLegalizeTypeOptLevel, options.arch));
    // The pypto backend keeps math.rsqrt (first-class pypto.rsqrt); the
    // 1/sqrt expansion only serves the HIVM lowering.
    fusionPM.addPass(createNormalizePass(!options.enableEmitPypto));
    fusionPM.addPass(createConvertAffineToSCFPass());

    pm.addPass(createAddOutParameterPass());
    addVectorCanonicalizerPass(pm, options.arch);
    // tiling
    pm.addPass(createNPUAutoTilingPass(options.arch, options.enableEmitPypto));
    pm.addPass(createAllocBufferShrinkPass());
    // vector
    pm.addPass(createSCFForLoopCanonicalizationPass());
    addVectorCanonicalizerPass(pm, options.arch);
    pm.addPass(scf::createNPUVectorVectorizePass());
    pm.addPass(npuvector::createElimScfIterArgsPass());
    pm.addPass(createCanonicalizerPass());
    // Same emitpy restriction as the fusion instance above.
    pm.addPass(createHoistLoopIndependentOpsPass(!options.enableEmitPypto));
    pm.addPass(npuvector::createRefineNPUVectorStaticShapePass());
    pm.addPass(npuvector::createEliminateNPUVectorRedundantOpsPass());
    pm.addPass(createCSEPass());
    if (options.enableEmitPypto) {
      createPyptoPipeline(pm, options.arch);
      return;
    }
    if (akg::NpuInfo::getInstance(options.arch).isRegBasedArch()) {
      pm.addPass(npuvector::createOutlineVectorFunctionPass());
      pm.addPass(createNPUVectorToVectorPass());
      pm.addPass(vector::createVectorLegalizeTypePass());
    }
    pm.addPass(createArithToHIVMConversionPass());
    pm.addPass(createCanonicalizerPass());
  }

  pm.addPass(hacc::createAppendDeviceSpecPass());

  // hivm optimize pipeline
  if (options.enableHIVMCompile) {
    createHIVMPipeline(pm, options);
  } else {
    pm.addPass(hivm::createInferFuncCoreTypePass());
    // Lower block-mapped forall scopes before handing IR to bishengir-compile:
    // its initial memref.copy legalization does not handle these scopes.
    pm.nest<func::FuncOp>().addPass(hivm::createHIVMMapForallToBlocksPass());
  }
}
}  // namespace

void createAscendOptPipeline(OpPassManager &pm, const AscendOptPipelineOptions &options) {
  createAscendOptPipelineImpl(pm, options);
}
}  // namespace mlir
