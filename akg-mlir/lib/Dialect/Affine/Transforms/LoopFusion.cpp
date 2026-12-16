/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "akg/Dialect/Affine/Transforms/LoopFusion.h"

#include <regex>
#include <sstream>
#include <string>
#include <vector>

#include "akg/Dialect/Affine/Analysis/DependenceAnalysis.h"
#include "akg/Dialect/Affine/Analysis/LoopFusionAnalyzer.h"
#include "akg/Dialect/Affine/Analysis/LoopFusionBuilder.h"
#include "akg/Dialect/MindSpore/IR/MindSporeOps.h"
#include "akg/Utils/AnalysisCommon.hpp"
#include "akg/Analysis/SymbolicShapeAnalysis.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
#include "mlir/Dialect/Affine/Analysis/AffineAnalysis.h"
#include "mlir/Dialect/Affine/Analysis/AffineStructures.h"
#include "mlir/Dialect/Affine/Analysis/LoopAnalysis.h"
#include "mlir/Dialect/Affine/Analysis/Utils.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/LoopUtils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Utils/VectorUtils.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "akg/Utils/Constants.h"

namespace mlir {
#define GEN_PASS_DEF_AKGLOOPFUSION
#define GEN_PASS_DECL_AKGLOOPFUSION
#include "akg/Dialect/Affine/Passes.h.inc"

}  // namespace mlir

#define DEBUG_TYPE "akg-loop-fusion"

namespace mlir {
namespace {

struct AKGLoopFusion : public impl::AKGLoopFusionBase<AKGLoopFusion> {
  AKGLoopFusion() {}

  void runOnOperation() override;

 private:
  void runOnBlock(Block *block, OperatorTemplate &curOpTemplate);
  void runPreProcess();
  void runOnLoopFusion();
  void runPostProcess();

  void replaceDimWithPrimes(func::FuncOp funcOp);
  void restoreDimFromPrimes();
  void repairLoopAttrs(func::FuncOp funcOp);

  std::optional<SmallVector<std::string>> getSymShapeAttrFromValue(Value source);
  std::optional<int64_t> getConstantDimIndex(Value dimIndex);
  SmallVector<int64_t> getDynamicDimIndicesOfValue(Value v);
  void collectDimOperationsFromLoops(func::FuncOp funcOp, llvm::StringMap<SmallVector<Value>> &axisToDimValues);

  // Map: prime constant -> representative dim value (first dim in the group)
  llvm::DenseMap<Value, Value> primeToDimMap;
  // Whether to print fusion information
  bool printFusionInfo{false};
  // Create new symbol
  static int64_t newSymbolCount;
  static constexpr auto NEW_SYMBOL = "si";
  // Large primes for replacing dim values
  static constexpr int64_t kPrimes[] = {1000003, 1000033, 1000037, 1000039, 1000081,
                                        1000099, 1000117, 1000121, 1000133, 1000139};
  static constexpr size_t kNumPrimes = sizeof(kPrimes) / sizeof(kPrimes[0]);
};

int64_t AKGLoopFusion::newSymbolCount = 0;

// Trace back through operations to find the SymShapeAttr for a Value.
// Handles block arguments, bufferization.to_memref, etc.
std::optional<SmallVector<std::string>> AKGLoopFusion::getSymShapeAttrFromValue(Value source) {
  // Get SymShapeAttr from a RankedTensorType.
  auto getSymShape = [](Type type) -> std::optional<SmallVector<std::string>> {
    // RankedTensorType stores SymShapeAttr in its encoding
    // MemRefType stores SymShapeAttr in its memorySpace
    if (isa<RankedTensorType, MemRefType>(type)) {
      return SymbolicShapeAnalysis::getInstance().getSymbolicShape(type);
    }
    return std::nullopt;
  };
  // Case 1: Direct type has SymShapeAttr
  if (auto symShape = getSymShape(source.getType())) {
    return symShape;
  }

  // Case 2: Block argument (e.g., function argument)
  if (auto blockArg = dyn_cast<BlockArgument>(source)) {
    if (auto funcOp = dyn_cast<func::FuncOp>(blockArg.getOwner()->getParentOp())) {
      Type argType = funcOp.getFunctionType().getInput(blockArg.getArgNumber());
      return getSymShape(argType);
    }
    return std::nullopt;
  }

  // Case 3: MemRef created from tensor via bufferization.to_memref
  if (auto *defOp = source.getDefiningOp()) {
    if (auto toMemref = dyn_cast<bufferization::ToMemrefOp>(defOp)) {
      Value tensor = toMemref.getTensor();
      if (auto symShape = getSymShape(tensor.getType())) {
        return symShape;
      }
      // Recursively trace back
      return getSymShapeAttrFromValue(tensor);
    }
  }

  return std::nullopt;
}

// Extract constant dimension index from a dim operation's index operand.
std::optional<int64_t> AKGLoopFusion::getConstantDimIndex(Value dimIndex) {
  if (auto constOp = dimIndex.getDefiningOp<arith::ConstantIndexOp>()) {
    return constOp.value();
  }
  if (auto constOp = dimIndex.getDefiningOp<arith::ConstantOp>()) {
    if (auto intAttr = dyn_cast<IntegerAttr>(constOp.getValue())) {
      return intAttr.getInt();
    }
  }
  return std::nullopt;
}

SmallVector<int64_t> AKGLoopFusion::getDynamicDimIndicesOfValue(Value v) {
  SmallVector<int64_t> dynDims;
  auto st = dyn_cast<ShapedType>(v.getType());
  if (!st || !st.hasRank()) {
    return dynDims;
  }

  auto shape = st.getShape();
  for (int64_t i = 0; i < static_cast<int64_t>(shape.size()); ++i) {
    if (shape[i] == ShapedType::kDynamic) {
      dynDims.push_back(i);
    }
  }
  return dynDims;
}

// Collect dim operations from affine.for loop bounds and group them by axis.
void AKGLoopFusion::collectDimOperationsFromLoops(func::FuncOp funcOp,
                                                  llvm::StringMap<SmallVector<Value>> &axisToDimValues) {
  funcOp.walk([this, &axisToDimValues](affine::AffineForOp forOp) {
    // Process a single operand from loop bounds
    auto processBoundOperand = [this, &axisToDimValues](Value operand) {
      auto *defOp = operand.getDefiningOp();

      if (defOp && isa<memref::DimOp>(defOp)) {
        // Extract source and dimension index from dim operation
        Value source = defOp->getOperand(0);
        Value dimIndexValue = defOp->getOperand(1);

        auto constIndex = getConstantDimIndex(dimIndexValue);
        if (!constIndex.has_value()) {
          return;  // Skip non-constant dimension index
        }

        // Get symbolic shape and extract axis key (symbol name only)
        auto symShape = getSymShapeAttrFromValue(source);
        // Skip if no SymShapeAttr or index out of range
        if (!symShape.has_value() || *constIndex >= static_cast<int64_t>(symShape->size())) {
          return;
        }

        // Group by axis key: symbolic dimension symbol only
        std::string axisKey = (*symShape)[*constIndex];
        axisToDimValues[axisKey].push_back(operand);
      } else {
        Value useOp;
        int64_t userIndex;
        for (auto &use : defOp->getResult(0).getUses()) {
          Operation *userOp = use.getOwner();
          if (auto allocOp = dyn_cast<memref::AllocOp>(userOp)) {
            useOp = allocOp.getResult();
            userIndex = static_cast<int64_t>(use.getOperandNumber());
            break;
          }
        }

        if (!useOp) {
          std::string axisKey = std::string(NEW_SYMBOL) + std::to_string(newSymbolCount);
          ++newSymbolCount;
          axisToDimValues[axisKey].push_back(operand);
          return;
        }

        auto dynDims = getDynamicDimIndicesOfValue(useOp);
        if (dynDims.empty()) {
          llvm::errs() << "This op has no dynamic shape\n";
          return;
        }
        int64_t dynamicIndex = dynDims[userIndex];
        auto symShape = getSymShapeAttrFromValue(useOp);
        if (!symShape.has_value() || dynamicIndex >= static_cast<int64_t>(symShape->size())) {
          return;
        }

        std::string axisKey = (*symShape)[dynamicIndex];
        axisToDimValues[axisKey].push_back(operand);
      }
    };

    // Process both upper and lower bound operands
    for (Value operand : forOp.getUpperBoundOperands()) {
      processBoundOperand(operand);
    }
    for (Value operand : forOp.getLowerBoundOperands()) {
      processBoundOperand(operand);
    }
  });
}

// Replace dynamic dim values with large prime constants before fusion.
// This allows the fusion analysis to treat loops with the same symbolic dimension as having identical bounds.
void AKGLoopFusion::replaceDimWithPrimes(func::FuncOp funcOp) {
  // Step 1: Collect dim operations and group by axis
  llvm::StringMap<SmallVector<Value>> axisToDimValues;
  collectDimOperationsFromLoops(funcOp, axisToDimValues);

  if (axisToDimValues.empty()) {
    return;
  }

  // Step 2: Replace each axis group with a unique prime constant
  OpBuilder builder(funcOp.getContext());
  size_t primeIndex = 0;

  for (auto &entry : axisToDimValues) {
    if (primeIndex >= kNumPrimes) {
      llvm::errs() << "Warning: Not enough primes for all dim axes\n";
      break;
    }

    auto &dimValues = entry.getValue();
    // Select first dim as representative (will be used when restoring)
    Value earliestDim;
    for (Value dimVal : dimValues) {
      if (!earliestDim) {
        earliestDim = dimVal;
        continue;
      }

      // if dimVal is BlockArgument, getDefiningOp() is nullptr
      auto *op1 = earliestDim.getDefiningOp();
      if (op1 == nullptr) {
        break;
      }

      auto *op2 = dimVal.getDefiningOp();
      if (op2 == nullptr) {
        earliestDim = dimVal;
        break;
      }

      if (op1->getBlock() == op2->getBlock()) {
        if (op2->isBeforeInBlock(op1)) {
          earliestDim = dimVal;
        }
      } else {
        return;
      }
    }

    Value representativeDim = earliestDim ? earliestDim : dimValues.front();
    builder.setInsertionPointAfterValue(representativeDim);
    auto primeConst = builder.create<arith::ConstantIndexOp>(representativeDim.getLoc(), kPrimes[primeIndex]);

    // Directly map prime constant to representative dim
    primeToDimMap[primeConst] = representativeDim;

    // Replace all dim values in this group with the same prime
    for (Value dimValue : dimValues) {
      dimValue.replaceAllUsesWith(primeConst);
    }

    primeIndex++;
  }
}

// Restore the original dim values after fusion is complete.
// All dim values in the same axis group are replaced with a single representative dim value.
void AKGLoopFusion::restoreDimFromPrimes() {
  // Build a lookup from prime integer value to representative dim, so that
  // static constants folded into affine maps can be matched back.
  llvm::DenseMap<int64_t, Value> primeValueToDim;
  for (auto &[primeConst, representativeDim] : primeToDimMap) {
    if (auto constOp = primeConst.getDefiningOp<arith::ConstantIndexOp>()) {
      primeValueToDim[constOp.value()] = representativeDim;
    }
  }

  // Step 1: Replace SSA uses of prime constants with representative dims.
  for (auto &[primeConst, representativeDim] : primeToDimMap) {
    primeConst.replaceAllUsesWith(representativeDim);

    // Clean up unused prime constant
    if (auto constOp = primeConst.getDefiningOp<arith::ConstantIndexOp>()) {
      if (constOp.use_empty()) {
        constOp.erase();
      }
    }
  }

  // Step 2: Restore prime constants that were constant-folded into affine.for
  // bounds during fusion. When the codegen creates a new loop whose bound
  // operand is a prime constant, MLIR may fold it into a fully static affine
  // map (e.g. "0 to 1000003" instead of "0 to %c1000003"). These are not SSA
  // uses and are missed by replaceAllUsesWith above.
  if (!primeValueToDim.empty()) {
    func::FuncOp funcOp = getOperation();
    Builder builder(funcOp.getContext());

    funcOp.walk([&primeValueToDim, &builder](affine::AffineForOp forOp) {
      auto restoreStaticBound = [&primeValueToDim, &builder](affine::AffineForOp targetForOp, bool isUpper) {
        AffineMap boundMap = isUpper ? targetForOp.getUpperBoundMap() : targetForOp.getLowerBoundMap();
        auto operands = isUpper ? targetForOp.getUpperBoundOperands() : targetForOp.getLowerBoundOperands();
        // Only fully-static single-result bounds (no operands) can be folded primes.
        if (!operands.empty() || boundMap.getNumResults() != 1) {
          return;
        }

        auto constExpr = dyn_cast<AffineConstantExpr>(boundMap.getResult(0));
        if (!constExpr) {
          return;
        }

        auto it = primeValueToDim.find(constExpr.getValue());
        if (it == primeValueToDim.end()) {
          return;
        }

        // Convert to an operand-based bound: (s0) -> (s0).
        auto newMap = AffineMap::get(0, 1, builder.getAffineSymbolExpr(0));
        if (isUpper) {
          targetForOp.setUpperBound(ValueRange(it->second), newMap);
        } else {
          targetForOp.setLowerBound(ValueRange(it->second), newMap);
        }
      };

      restoreStaticBound(forOp, true);
      restoreStaticBound(forOp, false);
    });
  }

  // Clear state for next run
  primeToDimMap.clear();
}

// Give scalar memory accesses a loop group before building the dependence graph.
static void wrapScalarOps(ArrayRef<Operation *> ops) {
  if (!llvm::any_of(ops, [](Operation *op) {
        return isa<affine::AffineLoadOp, affine::AffineStoreOp>(op);
      })) {
    return;
  }
  OpBuilder builder(ops.front());
  auto loop = builder.create<affine::AffineForOp>(ops.front()->getLoc(), 0, 1);
  for (Operation *op : ops) {
    op->moveBefore(loop.getBody()->getTerminator());
  }

  // Expose escaping scalars as store/load dependencies between loop groups.
  for (Operation *op : ops) {
    for (Value result : op->getResults()) {
      Value slot;
      for (OpOperand &use : llvm::make_early_inc_range(result.getUses())) {
        Operation *user = use.getOwner();
        if (loop->isAncestor(user)) {
          continue;
        }
        if (!slot) {
          builder.setInsertionPointToStart(loop->getBlock());
          slot = builder.create<memref::AllocOp>(op->getLoc(), MemRefType::get({}, result.getType()));
          builder.setInsertionPoint(loop.getBody()->getTerminator());
          builder.create<affine::AffineStoreOp>(op->getLoc(), result, slot, ValueRange{});
        }
        builder.setInsertionPoint(user);
        use.set(builder.create<affine::AffineLoadOp>(user->getLoc(), slot, ValueRange{}));
      }
    }
  }
}

static void wrapInterLoopScalarOps(Block *block) {
  SmallVector<affine::AffineForOp> loops(block->getOps<affine::AffineForOp>());
  for (size_t i = 1; i < loops.size(); ++i) {
    SmallVector<Operation *> ops;
    for (Operation *op = loops[i - 1]->getNextNode(); op != loops[i]; op = op->getNextNode()) {
      if ((isa<affine::AffineLoadOp, affine::AffineStoreOp>(op) ||
           (op->getNumRegions() == 0 && isPure(op) && !op->hasTrait<OpTrait::ConstantLike>())) &&
          llvm::all_of(op->getResultTypes(), [](Type type) { return type.isIntOrFloat(); })) {
        ops.push_back(op);
      } else {
        wrapScalarOps(ops);
        ops.clear();
      }
    }
    wrapScalarOps(ops);
  }
}

void AKGLoopFusion::runOnBlock(Block *block, OperatorTemplate &curOpTemplate) {
  // build dependence graph
  auto dependenceGraph = akg::MemRefDependenceGraphForFusion(block);
  if (!dependenceGraph.init()) {
    return;
  }

  curOpTemplate = dependenceGraph.funcOperatorType;

  if (printFusionInfo) {
    dependenceGraph.dump();
  }

  func::FuncOp funcOp = getOperation();
  akg::FusionAnalyzer analyzer(dependenceGraph, funcOp);
  // Plan the fusion strategy based on analysis
  analyzer.plan();
  if (analyzer.fusionPlans.empty()) {
    return;
  }

  if (printFusionInfo) {
    analyzer.dump();
  }

  akg::FusionCodeGenHelper codegenerator = akg::FusionCodeGenHelper(dependenceGraph);

  // Process each fusion plan
  for (size_t i = 0; i < analyzer.fusionPlans.size(); ++i) {
    auto &plan = analyzer.fusionPlans[i];

    // Apply node alias resolution to get the actual current node IDs
    auto actualSrcId = codegenerator.getAliasId(plan.fusedBand.from);
    auto actualDstId = codegenerator.getAliasId(plan.fusedBand.to);
    // Skip if source node has been fused into destination (alias exists)
    if (actualSrcId == actualDstId) {
      continue;
    }

    // Check for conflicts with subsequent fusion plans
    bool hasConflict = false;
    for (size_t j = i + 1; j < analyzer.fusionPlans.size(); ++j) {
      auto &futurePlan = analyzer.fusionPlans[j];
      auto futureSrcId = codegenerator.getAliasId(futurePlan.fusedBand.from);
      auto futureDstId = codegenerator.getAliasId(futurePlan.fusedBand.to);
      // Check for bidirectional conflict: current (src->dst) conflicts with future (dst->src)
      if ((actualSrcId == futureDstId && actualDstId == futureSrcId) ||
          (actualSrcId == futureSrcId && actualDstId == futureDstId)) {
        hasConflict = true;
        break;
      }
    }

    if (hasConflict) {
      continue;
    }

    // Get source and destination affine::AffineForOp operations from the dependence graph
    auto srcFor = dyn_cast<affine::AffineForOp>(dependenceGraph.getNode(actualSrcId)->op);
    auto dstFor = dyn_cast<affine::AffineForOp>(dependenceGraph.getNode(actualDstId)->op);

    auto actualSrcGroupId = plan.fusedGroup.from;
    auto actualDstGroupId = plan.fusedGroup.to;
    if (srcFor && dstFor) {
      if (plan.fusionType == "V" || plan.fusionType == "H" || plan.fusionType == "I") {
        codegenerator.doFuse(actualSrcGroupId, actualDstGroupId, srcFor, dstFor, plan);
      } else {
        llvm::outs() << "Warning: Could not find valid operations for fusion plan: node " << plan.fusedBand.from
                     << " to " << plan.fusedBand.to << "\n";
      }
    } else {
      llvm::outs() << "Warning: Could not find valid operations for fusion plan: node " << plan.fusedBand.from << " to "
                   << plan.fusedBand.to << "\n";
    }
  }
}

/// Prepare dynamic dimensions and scalar accesses before fusion analysis.
void AKGLoopFusion::runPreProcess() {
  func::FuncOp funcOp = getOperation();

  // Replace dim values with large primes before fusion
  replaceDimWithPrimes(funcOp);
  for (Block &block : funcOp.getBody()) {
    wrapInterLoopScalarOps(&block);
  }
}

void AKGLoopFusion::runOnOperation() {
  runPreProcess();
  runOnLoopFusion();
  runPostProcess();
}

void AKGLoopFusion::runPostProcess() {
  auto funcOp = getOperation();
  repairLoopAttrs(funcOp);
  restoreDimFromPrimes();
}

// After fusion, loop attributes (reduction, broadcast, etc.) may be lost
// because a loop body was merged into another loop. Re-apply them.
// Rule: if an axis is reduction, only the reduction attr is applied (no others).
void AKGLoopFusion::repairLoopAttrs(func::FuncOp funcOp) {
  OpBuilder builder(funcOp.getContext());
  // Step 1: Collect reduction loops from reduction_axes on reduction ops
  llvm::SmallSet<Operation *, kSmallVectorSizeEight> reductionLoops;
  if (CommonUtils::getOperatorType(funcOp) == OperatorTemplate::Reduction) {
    funcOp.walk([this, &builder, &reductionLoops](Operation *op) {
      if (!op->hasAttr(kReductionTypeStr)) {
        return;
      }
      auto axesAttr = op->getAttrOfType<ArrayAttr>(kReductionAxesStr);
      if (!axesAttr) {
        return;
      }

      SmallVector<affine::AffineForOp, kSmallVectorSizeFour> enclosingLoops;
      affine::getAffineForIVs(*op, &enclosingLoops);

      for (auto axis : axesAttr) {
        auto idx = cast<IntegerAttr>(axis).getInt();
        if (idx < 0 || idx >= static_cast<int64_t>(enclosingLoops.size())) {
          continue;
        }
        auto forOp = enclosingLoops[idx];
        forOp->setAttr(kReductionLoopAttr, builder.getUnitAttr());
        (void)reductionLoops.insert(forOp.getOperation());
      }
    });
  }

  // Step 2: Collect broadcast loops via analysis
  llvm::SmallSet<Operation *, kSmallVectorSizeEight> broadcastLoops;
  CommonUtils::collectBroadcastAxes(funcOp, broadcastLoops);
  for (auto *loop : broadcastLoops) {
    // Skip if this axis is a reduction axis
    if (reductionLoops.count(loop) != 0u) {
      continue;
    }
    loop->setAttr(kBroadcastLoopAttr, builder.getUnitAttr());
  }
}

void AKGLoopFusion::runOnLoopFusion() {
  auto funcOp = getOperation();

  OperatorTemplate curOpTemplate = OperatorTemplate::Default;
  for (Region &region : funcOp->getRegions()) {
    for (Block &block : region.getBlocks()) {
      OperatorTemplate opTemplate = OperatorTemplate::Default;
      runOnBlock(&block, opTemplate);
      if (opTemplate > curOpTemplate) {
        curOpTemplate = opTemplate;
      }
    }
  }

  // modify func operatorType
  auto iter = operatorTemplateMap.find((int)curOpTemplate);
  if (iter == operatorTemplateMap.end()) {
    return;
  }
  OpBuilder builder(funcOp.getContext());
  Attribute opType = builder.getStringAttr(iter->second);
  funcOp->setAttr(kOperatorTypeStr, opType);
}

}  // namespace

std::unique_ptr<OperationPass<func::FuncOp>> createAKGLoopFusionPass() { return std::make_unique<AKGLoopFusion>(); }

}  // namespace mlir
