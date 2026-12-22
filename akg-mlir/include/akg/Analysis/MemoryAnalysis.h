/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 */

#ifndef COMPILER_INCLUDE_AKG_ANALYSIS_MEMORY_ANALYSIS_H_
#define COMPILER_INCLUDE_AKG_ANALYSIS_MEMORY_ANALYSIS_H_

#include <memory>
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace mlir {

enum class PtoArch { Unknown, Vector, Register };

//  peak estimation (implemented in MemoryAnalysis.cpp).
struct PeakAnalysisInput {
  func::FuncOp func;
  llvm::DenseMap<scf::ForOp, int64_t> tileUpperBoundPerLoop;
  llvm::DenseMap<scf::ForOp, int64_t> outerTileSizePerLoop;
  llvm::DenseMap<scf::ForOp, bool> isReduceXorAllVectorizeLoop;
  llvm::DenseMap<scf::ForOp, bool> isWholeTiledLoop;
  llvm::DenseSet<scf::ForOp> unitParallelLoops;
  scf::ForOp taskPipelineRoot;
  bool enablePto = false;
  bool singleAxisStaticLoop = false;
  PtoArch ptoArch = PtoArch::Unknown;
  bool planVecAllocations = false;
  int64_t vecUbLimitBytes = 0;
  bool enableMultibuffer = true;
  bool separateLoopScopes = false;
  bool alignBufferSizeTo256Bits = true;
};

struct PeakAnalysisResult {
  int64_t PeakBits{-1};
  bool valid{false};
  bool hasVecAllocations{false};
  // Simultaneously live storage, in bits per column of the main and peeled tiles.
  int64_t mainBits = 0;
  int64_t tailBits = 0;
};

class MemoryPeakEstimator;
using PeakAnalysisCache = std::shared_ptr<const MemoryPeakEstimator>;

void estimatePeakForTiling(const PeakAnalysisInput &input, PeakAnalysisResult &out, PeakAnalysisCache *cache = nullptr);

void setTileUpperBoundForLoop(PeakAnalysisInput &input, scf::ForOp forOp, int64_t tileUpperBound);

void fillTileUpperBoundsByWalkOrder(PeakAnalysisInput &input, llvm::ArrayRef<int64_t> bounds);

// Debug: set each `scf.for` tile bound to its full static trip count (no splitting). Skips
// loops whose lb/ub/step are not constant integers.
void fillTileUpperBoundPerLoopWithFullAxisExtents(PeakAnalysisInput &input);

// Unit tile for all loops, run  peak analysis, print and return peak bits.
int64_t estimateAndPrintPeakWithUnitTileSize(func::FuncOp func);

}  // namespace mlir

#endif  // COMPILER_INCLUDE_AKG_ANALYSIS_MEMORY_ANALYSIS_H_
