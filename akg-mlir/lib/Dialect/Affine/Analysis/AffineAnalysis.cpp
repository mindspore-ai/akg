/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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
//===- AffineAnalysis.cpp - Affine structures analysis routines -----------===//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===----------------------------------------------------------------------===//
// This file implements miscellaneous analysis routines for affine structures
// (expressions, maps, sets), and other utilities relying on such analysis.
//===----------------------------------------------------------------------===//
#include "akg/Dialect/Affine/Analysis/AffineAnalysis.h"

#include <algorithm>
#include <optional>
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Analysis/Presburger/IntegerRelation.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Affine/Analysis/AffineAnalysis.h"
#include "mlir/Dialect/Affine/Analysis/LoopAnalysis.h"
#include "mlir/Dialect/Affine/Analysis/Utils.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/IR/AffineValueMap.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/AffineExprVisitor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IntegerSet.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "akg/Utils/Constants.h"

#define DEBUG_TYPE "akg-affine-analysis"

namespace mlir {
namespace affine {

using presburger::BoundType;
using presburger::Identifier;
using presburger::IntegerPolyhedron;
using presburger::IntegerRelation;
using presburger::PresburgerSpace;
using presburger::VarKind;

static constexpr unsigned kDepDepthIncrement = 1;
static constexpr int64_t kConstraintCoeffZero = 0;
static constexpr int64_t kConstraintCoeffOne = 1;
static constexpr int64_t kConstraintCoeffNegOne = -1;
static constexpr unsigned kConstantColOffset = 1;
static constexpr unsigned kZeroDimCount = 0;
static constexpr unsigned kZeroSymbolCount = 0;
static constexpr unsigned kSingleDimCount = 1;
static constexpr unsigned kSingleMapResult = 1;
static constexpr int64_t kSingleIterationCount = 1;
static constexpr int64_t kZeroAffineExpr = 0;
static constexpr unsigned kStartPos = 0;
static constexpr unsigned kEmptyVarCount = 0;
static constexpr unsigned kFirstResultIndex = 0;
static constexpr unsigned kLastIndexOffset = 1;

Value getSourceMemRef(Value memrefVal, bool *hasSubView, memref::SubViewOp *firstSubView) {
  if (hasSubView != nullptr) {
    *hasSubView = false;
  }
  if (firstSubView != nullptr) {
    *firstSubView = memref::SubViewOp();
  }
  Value current = memrefVal;
  while (true) {
    if (auto subview = current.getDefiningOp<memref::SubViewOp>()) {
      if (hasSubView != nullptr) {
        *hasSubView = true;
      }
      if ((firstSubView != nullptr) && !*firstSubView) {
        *firstSubView = subview;
      }
      current = subview.getSource();
    } else if (auto reshape = current.getDefiningOp<memref::ReshapeOp>()) {
      current = reshape.getSource();
    } else if (auto expand = current.getDefiningOp<memref::ExpandShapeOp>()) {
      current = expand.getSrc();
    } else if (auto collapse = current.getDefiningOp<memref::CollapseShapeOp>()) {
      current = collapse.getSrc();
    } else if (auto cast = current.getDefiningOp<memref::ReinterpretCastOp>()) {
      current = cast.getSource();
    } else if (auto memorySpaceCastOp = current.getDefiningOp<memref::MemorySpaceCastOp>()) {
      current = memorySpaceCastOp.getSource();
    } else {
      break;
    }
  }
  return current;
}

/// Returns true if `v` is allocated locally to `enclosingOp` -- i.e., it is
/// allocated by an operation nested within `enclosingOp`.
static bool isLocallyDefined(Value v, Operation *enclosingOp) {
  Operation *defOp = v.getDefiningOp();
  if (defOp == nullptr) {
    return false;
  }

  if (hasSingleEffect<MemoryEffects::Allocate>(defOp, v) && enclosingOp->isProperAncestor(defOp)) {
    return true;
  }

  // Aliasing ops.
  auto viewOp = dyn_cast<ViewLikeOpInterface>(defOp);
  return viewOp && isLocallyDefined(viewOp.getViewSource(), enclosingOp);
}

/// Computes the iteration domain for 'op' and populates 'indexSet', which
/// encapsulates the constraints involving loops surrounding 'op' and
/// potentially involving any Function symbols. The dimensional variables in
/// 'indexSet' correspond to the loops surrounding 'op' from outermost to
/// innermost.
static LogicalResult getOpIndexSet(Operation *op, FlatAffineValueConstraints *indexSet) {
  SmallVector<Operation *, kSmallVectorSizeFour> ops;
  getEnclosingAffineOps(*op, &ops);
  return getIndexSet(ops, indexSet);
}

bool isLoopMemoryParallelAKG(AffineForOp forOp) {
  // Any memref-typed iteration arguments are treated as serializing.
  if (llvm::any_of(forOp.getResultTypes(), [](Type type) { return isa<BaseMemRefType>(type); })) {
    return false;
  }

  // Collect all load and store ops in loop nest rooted at 'forOp'.
  SmallVector<Operation *, kSmallVectorSizeEight> loadAndStoreOps;
  auto walkResult = forOp.walk([&loadAndStoreOps, &forOp](Operation *op) -> WalkResult {
    if (auto readOp = dyn_cast<AffineReadOpInterface>(op)) {
      // Memrefs that are allocated inside `forOp` need not be considered.
      if (!isLocallyDefined(readOp.getMemRef(), forOp)) {
        loadAndStoreOps.push_back(op);
      }
    } else if (auto writeOp = dyn_cast<AffineWriteOpInterface>(op)) {
      // Filter out stores the same way as above.
      if (!isLocallyDefined(writeOp.getMemRef(), forOp)) {
        loadAndStoreOps.push_back(op);
      }
    } else if (auto transferReadOp = dyn_cast<vector::TransferReadOp>(op)) {
      if (!isLocallyDefined(transferReadOp.getSource(), forOp)) {
        loadAndStoreOps.push_back(op);
      }
    } else if (auto transferWriteOp = dyn_cast<vector::TransferWriteOp>(op)) {
      if (!isLocallyDefined(transferWriteOp.getSource(), forOp)) {
        loadAndStoreOps.push_back(op);
      }
    } else if (!isa<AffineForOp, AffineYieldOp, AffineIfOp>(op) && !hasSingleEffect<MemoryEffects::Allocate>(op) &&
               !isMemoryEffectFree(op)) {
      // Alloc-like ops inside `forOp` are fine (they don't impact parallelism)
      // as long as they don't escape the loop (which has been checked above).
      return WalkResult::interrupt();
    }

    return WalkResult::advance();
  });
  // Stop early if the loop has unknown ops with side effects.
  if (walkResult.wasInterrupted()) {
    return false;
  }

  // Dep check depth would be number of enclosing loops + 1.
  unsigned depth = getNestingDepth(forOp) + kDepDepthIncrement;

  // Check dependences between all pairs of ops in 'loadAndStoreOps'.
  for (auto *srcOp : loadAndStoreOps) {
    affine::AKGMemRefAccess srcAccess(srcOp);
    for (auto *dstOp : loadAndStoreOps) {
      affine::AKGMemRefAccess dstAccess(dstOp);
      DependenceResult result = checkMemrefAccessDependenceAKG(srcAccess, dstAccess, depth);
      if (result.value != DependenceResult::NoDependence) {
        return false;
      }
    }
  }
  return true;
}

/// Returns true if `forOp' is a parallel loop. If `parallelReductions` is
/// provided, populates it with descriptors of the parallelizable reductions and
/// treats them as not preventing parallelization.
bool isLoopParallelAKG(AffineForOp forOp, SmallVectorImpl<LoopReduction> *parallelReductions) {
  unsigned numIterArgs = forOp.getNumIterOperands();
  // Loop is not parallel if it has SSA loop-carried dependences and reduction
  // detection is not requested.
  if (numIterArgs > kEmptyVarCount && (parallelReductions == nullptr)) {
    return false;
  }

  // Find supported reductions of requested.
  if (parallelReductions != nullptr) {
    getSupportedReductions(forOp, *parallelReductions);
    // Return later to allow for identifying all parallel reductions even if the
    // loop is not parallel.
    if (parallelReductions->size() != numIterArgs) {
      return false;
    }
  }

  // Check memory dependences.
  return isLoopMemoryParallelAKG(forOp);
}

// Returns the number of outer loop common to 'src/dstDomain'.
// Loops common to 'src/dst' domains are added to 'commonLoops' if non-null.
static unsigned getNumCommonLoops(const FlatAffineValueConstraints &srcDomain,
                                  const FlatAffineValueConstraints &dstDomain,
                                  SmallVectorImpl<AffineForOp> *commonLoops = nullptr) {
  // Find the number of common loops shared by src and dst accesses.
  unsigned minNumLoops = std::min(srcDomain.getNumDimVars(), dstDomain.getNumDimVars());
  unsigned numCommonLoops = 0;
  for (unsigned i = 0; i < minNumLoops; ++i) {
    if ((!isAffineForInductionVar(srcDomain.getValue(i)) && !isAffineParallelInductionVar(srcDomain.getValue(i))) ||
        (!isAffineForInductionVar(dstDomain.getValue(i)) && !isAffineParallelInductionVar(dstDomain.getValue(i))) ||
        srcDomain.getValue(i) != dstDomain.getValue(i)) {
      break;
    }
    if (commonLoops != nullptr) {
      commonLoops->push_back(getForInductionVarOwner(srcDomain.getValue(i)));
    }
    ++numCommonLoops;
  }
  if (commonLoops != nullptr) {
    assert(commonLoops->size() == numCommonLoops);
  }
  return numCommonLoops;
}

/// Returns the closest surrounding block common to `opA` and `opB`. `opA` and
/// `opB` should be in the same affine scope. Returns nullptr if such a block
/// does not exist (when the two ops are in different blocks of an op starting
/// an `AffineScope`).
static Block *getCommonBlockInAffineScope(Operation *opA, Operation *opB) {
  // Get the chain of ancestor blocks for the given `MemRefAccess` instance. The
  // chain extends up to and includnig an op that starts an affine scope.
  auto getChainOfAncestorBlocks = [](Operation *op, SmallVectorImpl<Block *> &ancestorBlocks) {
    Block *currBlock = op->getBlock();
    // Loop terminates when the currBlock is nullptr or its parent operation
    // holds an affine scope.
    while (currBlock && !currBlock->getParentOp()->hasTrait<OpTrait::AffineScope>()) {
      ancestorBlocks.push_back(currBlock);
      currBlock = currBlock->getParentOp()->getBlock();
    }
    assert(currBlock && "parent op starting an affine scope is always expected");
    ancestorBlocks.push_back(currBlock);
  };

  // Find the closest common block.
  SmallVector<Block *, kSmallVectorSizeFour> srcAncestorBlocks;
  SmallVector<Block *, kSmallVectorSizeFour> dstAncestorBlocks;
  getChainOfAncestorBlocks(opA, srcAncestorBlocks);
  getChainOfAncestorBlocks(opB, dstAncestorBlocks);

  Block *commonBlock = nullptr;
  // Use size_t indices to avoid mixing signed and unsigned types in arithmetic
  // on SmallVector::size() (which returns size_t).
  for (size_t i = srcAncestorBlocks.size() - kLastIndexOffset, j = dstAncestorBlocks.size() - kLastIndexOffset;
       i < srcAncestorBlocks.size() && j < dstAncestorBlocks.size() && srcAncestorBlocks[i] == dstAncestorBlocks[j];
       i--, j--) {
    commonBlock = srcAncestorBlocks[i];
  }

  return commonBlock;
}

/// Returns true if the ancestor operation of 'srcAccess' appears before the
/// ancestor operation of 'dstAccess' in their common ancestral block. The
/// operations for `srcAccess` and `dstAccess` are expected to be in the same
/// affine scope and have a common surrounding block within it.
static bool srcAppearsBeforeDstInAncestralBlock(const AKGMemRefAccess &srcAccess, const AKGMemRefAccess &dstAccess) {
  // Get Block common to 'srcAccess.opInst' and 'dstAccess.opInst'.
  Block *commonBlock = getCommonBlockInAffineScope(srcAccess.opInst, dstAccess.opInst);
  assert(commonBlock && "ops expected to have a common surrounding block in affine scope");

  // Check the dominance relationship between the respective ancestors of the
  // src and dst in the Block of the innermost among the common loops.
  Operation *srcOp = commonBlock->findAncestorOpInBlock(*srcAccess.opInst);
  assert(srcOp && "src access op must lie in common block");
  Operation *dstOp = commonBlock->findAncestorOpInBlock(*dstAccess.opInst);
  assert(dstOp && "dest access op must lie in common block");

  // Determine whether dstOp comes after srcOp.
  return srcOp->isBeforeInBlock(dstOp);
}

// Adds ordering constraints to 'dependenceDomain' based on number of loops
// common to 'src/dstDomain' and requested 'loopDepth'.
// Note that 'loopDepth' cannot exceed the number of common loops plus one.
// EX: Given a loop nest of depth 2 with IVs 'i' and 'j':
// *) If 'loopDepth == 1' then one constraint is added: i' >= i + 1
// *) If 'loopDepth == 2' then two constraints are added: i == i' and j' > j + 1
// *) If 'loopDepth == 3' then two constraints are added: i == i' and j == j'
static void addOrderingConstraints(const FlatAffineValueConstraints &srcDomain,
                                   const FlatAffineValueConstraints &dstDomain, unsigned loopDepth,
                                   IntegerRelation *dependenceDomain) {
  unsigned numCols = dependenceDomain->getNumCols();
  SmallVector<int64_t, kSmallVectorSizeFour> eq(numCols);
  unsigned numSrcDims = srcDomain.getNumDimVars();
  unsigned numCommonLoops = getNumCommonLoops(srcDomain, dstDomain);
  unsigned numCommonLoopConstraints = std::min(numCommonLoops, loopDepth);
  for (unsigned i = 0; i < numCommonLoopConstraints; ++i) {
    std::fill(eq.begin(), eq.end(), kConstraintCoeffZero);
    eq[i] = kConstraintCoeffNegOne;
    eq[i + numSrcDims] = kConstraintCoeffOne;
    if (i == loopDepth - kDepDepthIncrement) {
      eq[numCols - kConstantColOffset] = kConstraintCoeffNegOne;
      dependenceDomain->addInequality(eq);
    } else {
      dependenceDomain->addEquality(eq);
    }
  }
}

// Computes distance and direction vectors in 'dependences', by adding
// variables to 'dependenceDomain' which represent the difference of the IVs,
// eliminating all other variables, and reading off distance vectors from
// equality constraints (if possible), and direction vectors from inequalities.
static void computeDirectionVector(const FlatAffineValueConstraints &srcDomain,
                                   const FlatAffineValueConstraints &dstDomain, unsigned loopDepth,
                                   IntegerPolyhedron *dependenceDomain,
                                   SmallVector<DependenceComponent, kSmallVectorSizeTwo> *dependenceComponents) {
  // Find the number of common loops shared by src and dst accesses.
  SmallVector<AffineForOp, kSmallVectorSizeFour> commonLoops;
  unsigned numCommonLoops = getNumCommonLoops(srcDomain, dstDomain, &commonLoops);
  if (numCommonLoops == kEmptyVarCount) {
    return;
  }
  // Compute direction vectors for requested loop depth.
  unsigned numIdsToEliminate = dependenceDomain->getNumVars();
  // Add new variables to 'dependenceDomain' to represent the direction
  // constraints for each shared loop.
  // pos: insertion start position (kStartPos).
  // num: number of variables to insert (numCommonLoops).
  dependenceDomain->insertVar(VarKind::SetDim, kStartPos, numCommonLoops);

  // Add equality constraints for each common loop, setting newly introduced
  // variable at column 'j' to the 'dst' IV minus the 'src IV.
  SmallVector<int64_t, kSmallVectorSizeFour> eq;
  eq.resize(dependenceDomain->getNumCols());
  unsigned numSrcDims = srcDomain.getNumDimVars();
  // Constraint variables format:
  // [num-common-loops][num-src-dim-ids][num-dst-dim-ids][num-symbols][constant]
  for (unsigned j = 0; j < numCommonLoops; ++j) {
    std::fill(eq.begin(), eq.end(), kConstraintCoeffZero);
    eq[j] = kConstraintCoeffOne;
    eq[j + numCommonLoops] = kConstraintCoeffOne;
    eq[j + numCommonLoops + numSrcDims] = kConstraintCoeffNegOne;
    dependenceDomain->addEquality(eq);
  }

  // Eliminate all variables other than the direction variables just added.
  dependenceDomain->projectOut(numCommonLoops, numIdsToEliminate);

  // Scan each common loop variable column and set direction vectors based
  // on eliminated constraint system.
  dependenceComponents->resize(numCommonLoops);
  for (unsigned j = 0; j < numCommonLoops; ++j) {
    (*dependenceComponents)[j].op = commonLoops[j].getOperation();
    auto lbConst = dependenceDomain->getConstantBound64(BoundType::LB, j);
    (*dependenceComponents)[j].lb = lbConst.value_or(std::numeric_limits<int64_t>::min());
    auto ubConst = dependenceDomain->getConstantBound64(BoundType::UB, j);
    (*dependenceComponents)[j].ub = ubConst.value_or(std::numeric_limits<int64_t>::max());
  }
}

LogicalResult AKGMemRefAccess::getAccessRelation(IntegerRelation &rel) const {
  // Create set corresponding to domain of access.
  FlatAffineValueConstraints domain;
  if (failed(getOpIndexSet(opInst, &domain))) {
    return failure();
  }

  // Get access relation from access map.
  AffineValueMap accessValueMap;
  getAccessMap(&accessValueMap);
  if (failed(getRelationFromMap(accessValueMap, rel))) {
    return failure();
  }

  // Merge and align domain ids of `rel` with ids of `domain`. Since the domain
  // of the access map is a subset of the domain of access, the domain ids of
  // `rel` are guaranteed to be a subset of ids of `domain`.
  unsigned inserts = 0;
  for (unsigned i = 0, e = domain.getNumDimVars(); i < e; ++i) {
    const Identifier domainIdi = Identifier(domain.getValue(i));
    const Identifier *findBegin = rel.getIds(VarKind::SetDim).begin() + i;
    const Identifier *findEnd = rel.getIds(VarKind::SetDim).end();
    const Identifier *itr = std::find(findBegin, findEnd, domainIdi);
    if (itr != findEnd) {
      rel.swapVar(i, i + std::distance(findBegin, itr));
    } else {
      ++inserts;
      rel.insertVar(VarKind::SetDim, i);
      rel.setId(VarKind::SetDim, i, domainIdi);
    }
  }

  // Append domain constraints to `rel`.
  IntegerRelation domainRel = domain;
  if (rel.getSpace().isUsingIds() && !domainRel.getSpace().isUsingIds()) {
    domainRel.resetIds();
  }
  domainRel.appendVar(VarKind::Range, accessValueMap.getNumResults());
  domainRel.mergeAndAlignSymbols(rel);
  domainRel.mergeLocalVars(rel);
  rel.append(domainRel);

  rel.convertVarKind(VarKind::SetDim, kStartPos, accessValueMap.getNumDims() + inserts, VarKind::Domain);

  return success();
}

// Populates 'accessMap' with composition of AffineApplyOps reachable from
// indices of MemRefAccess.
void AKGMemRefAccess::getAccessMap(AffineValueMap *accessMap) const {
  // Get affine map from AffineLoad/Store.
  AffineMap map;
  if (auto loadOp = dyn_cast<AffineReadOpInterface>(opInst)) {
    map = loadOp.getAffineMap();
  } else if (auto storeOp = dyn_cast<AffineWriteOpInterface>(opInst)) {
    map = storeOp.getAffineMap();
  } else if (auto readOp = dyn_cast<vector::TransferReadOp>(opInst)) {
    map = readOp.getPermutationMap();
  } else if (auto writeOp = dyn_cast<vector::TransferWriteOp>(opInst)) {
    map = writeOp.getPermutationMap();
  }

  // update map
  // (d0) -> (0) ==> (d0) -> (d0)
  // (d0, d1) -> (d1) ==> (d0, d1) -> (d0, d1)
  if (isa<vector::TransferReadOp, vector::TransferWriteOp>(opInst)) {
    auto resultDims = map.getNumResults();
    for (size_t i = 0; i < resultDims; ++i) {
      map = map.dropResult(i);
    }
    auto dims = map.getNumDims();
    for (size_t i = 0; i < dims; ++i) {
      auto insertDimExpr = getAffineDimExpr(i, opInst->getContext());
      map = map.insertResult(insertDimExpr, i);
    }
  }

  SmallVector<Value, kSmallVectorSizeEight> operands(indices.begin(), indices.end());
  fullyComposeAffineMapAndOperands(&map, &operands);
  map = simplifyAffineMap(map);
  canonicalizeMapAndOperands(&map, &operands);
  accessMap->reset(map, operands);
}

// Builds a flat affine constraint system to check if there exists a dependence
// between memref accesses 'srcAccess' and 'dstAccess'.
// Returns 'NoDependence' if the accesses can be definitively shown not to
// access the same element.
// Returns 'HasDependence' if the accesses do access the same element.
// Returns 'Failure' if an error or unsupported case was encountered.
// If a dependence exists, returns in 'dependenceComponents' a direction
// vector for the dependence, with a component for each loop IV in loops
// common to both accesses (see Dependence in AffineAnalysis.h for details).
// The memref access dependence check is comprised of the following steps:
// *) Build access relation for each access. An access relation maps elements
//    of an iteration domain to the element(s) of an array domain accessed by
//    that iteration of the associated statement through some array reference.
// *) Compute the dependence relation by composing access relation of
//    `srcAccess` with the inverse of access relation of `dstAccess`.
//    Doing this builds a relation between iteration domain of `srcAccess`
//    to the iteration domain of `dstAccess` which access the same memory
//    location.
// *) Add ordering constraints for `srcAccess` to be accessed before
//    `dstAccess`.
// This method builds a constraint system with the following column format:
//  [src-dim-variables, dst-dim-variables, symbols, constant]
// For example, given the following MLIR code with "source" and "destination"
// accesses to the same memref label, and symbols %M, %N, %K:
//   affine.for %i0 = 0 to 100 {
//     affine.for %i1 = 0 to 50 {
//       %a0 = affine.apply
//         (d0, d1) -> (d0 * 2 - d1 * 4 + s1, d1 * 3 - s0) (%i0, %i1)[%M, %N]
//       // Source memref access.
//       store %v0, %m[%a0#0, %a0#1] : memref<4x4xf32>
//     }
//   }
//   affine.for %i2 = 0 to 100 {
//     affine.for %i3 = 0 to 50 {
//       %a1 = affine.apply
//         (d0, d1) -> (d0 * 7 + d1 * 9 - s1, d1 * 11 + s0) (%i2, %i3)[%K, %M]
//       // Destination memref access.
//       %v1 = load %m[%a1#0, %a1#1] : memref<4x4xf32>
//     }
//   }
// The access relation for `srcAccess` would be the following:
//   [src_dim0, src_dim1, mem_dim0, mem_dim1,  %N,   %M,  const]
//       2        -4       -1         0         1     0     0     = 0
//       0         3        0        -1         0    -1     0     = 0
//       1         0        0         0         0     0     0    >= 0
//      -1         0        0         0         0     0     100  >= 0
//       0         1        0         0         0     0     0    >= 0
//       0        -1        0         0         0     0     50   >= 0
//  The access relation for `dstAccess` would be the following:
//   [dst_dim0, dst_dim1, mem_dim0, mem_dim1,  %M,   %K,  const]
//       7         9       -1         0        -1     0     0     = 0
//       0         11       0        -1         0    -1     0     = 0
//       1         0        0         0         0     0     0    >= 0
//      -1         0        0         0         0     0     100  >= 0
//       0         1        0         0         0     0     0    >= 0
//       0        -1        0         0         0     0     50   >= 0
//  The equalities in the above relations correspond to the access maps while
//  the inequalities corresspond to the iteration domain constraints.
// The dependence relation formed//   [src_dim0, src_dim1, dst_dim0, dst_dim1,  %M,   %N,   %K,  const]
//      2         -4        -7        -9        1     1     0     0    = 0
//      0          3         0        -11      -1     0     1     0    = 0
//       1         0         0         0        0     0     0     0    >= 0
//      -1         0         0         0        0     0     0     100  >= 0
//       0         1         0         0        0     0     0     0    >= 0
//       0        -1         0         0        0     0     0     50   >= 0
//       0         0         1         0        0     0     0     0    >= 0
//       0         0        -1         0        0     0     0     100  >= 0
//       0         0         0         1        0     0     0     0    >= 0
//       0         0         0        -1        0     0     0     50   >= 0
DependenceResult checkMemrefAccessDependenceAKG(
  const AKGMemRefAccess &srcAccess, const AKGMemRefAccess &dstAccess, unsigned loopDepth,
  FlatAffineValueConstraints *dependenceConstraints,
  SmallVector<DependenceComponent, kSmallVectorSizeTwo> *dependenceComponents, bool allowRAR, bool checkSrcBeforeDst) {
  LLVM_DEBUG(llvm::dbgs() << "Checking for dependence at depth: " << Twine(loopDepth) << " between:\n";);
  LLVM_DEBUG(srcAccess.opInst->dump());
  LLVM_DEBUG(dstAccess.opInst->dump());

  // Return 'NoDependence' if these accesses do not access the same memref.
  if (srcAccess.memref != dstAccess.memref) {
    return DependenceResult::NoDependence;
  }

  // Return 'NoDependence' if one of these accesses is not an
  // AffineWriteOpInterface.
  if (!allowRAR && !isa<AffineWriteOpInterface, vector::TransferWriteOp>(srcAccess.opInst) &&
      !isa<AffineWriteOpInterface, vector::TransferWriteOp>(dstAccess.opInst)) {
    return DependenceResult::NoDependence;
  }

  // We can't analyze further if the ops lie in different affine scopes or have
  // no common block in an affine scope.
  if (getAffineScope(srcAccess.opInst) != getAffineScope(dstAccess.opInst)) {
    return DependenceResult::Failure;
  }
  if (getCommonBlockInAffineScope(srcAccess.opInst, dstAccess.opInst) == nullptr) {
    return DependenceResult::Failure;
  }

  // Create access relation from each MemRefAccess.
  PresburgerSpace space = PresburgerSpace::getRelationSpace();
  IntegerRelation srcRel(space);
  IntegerRelation dstRel(space);
  if (failed(srcAccess.getAccessRelation(srcRel))) {
    return DependenceResult::Failure;
  }
  if (failed(dstAccess.getAccessRelation(dstRel))) {
    return DependenceResult::Failure;
  }

  FlatAffineValueConstraints srcDomain = srcRel.getDomainSet();
  FlatAffineValueConstraints dstDomain = dstRel.getDomainSet();

  // Return 'NoDependence' if loopDepth > numCommonLoops and if the ancestor
  // operation of 'srcAccess' does not properly dominate the ancestor
  // operation of 'dstAccess' in the same common operation block.
  // Note: this check is skipped if 'allowRAR' is true, because RAR deps
  // can exist irrespective of lexicographic ordering b/w src and dst.
  unsigned numCommonLoops = getNumCommonLoops(srcDomain, dstDomain);
  assert(loopDepth <= numCommonLoops + kDepDepthIncrement);
  if (checkSrcBeforeDst && !allowRAR && loopDepth > numCommonLoops &&
      !srcAppearsBeforeDstInAncestralBlock(srcAccess, dstAccess)) {
    return DependenceResult::NoDependence;
  }

  // Compute the dependence relation by composing `srcRel` with the inverse of
  // `dstRel`. Doing this builds a relation between iteration domain of
  // `srcAccess` to the iteration domain of `dstAccess` which access the same
  // memory locations.
  dstRel.inverse();
  // For 0-d spaces, there will be no IDs. Enable if that's the case.
  // This ensures Value identifiers survive through mergeAndCompose.
  if (!dstRel.getSpace().isUsingIds()) {
    dstRel.resetIds();
  }
  if (!srcRel.getSpace().isUsingIds()) {
    srcRel.resetIds();
  }
  dstRel.mergeAndCompose(srcRel);
  dstRel.convertVarKind(VarKind::Domain, kStartPos, dstRel.getNumDomainVars(), VarKind::Range, kStartPos);
  IntegerPolyhedron dependenceDomain(dstRel);

  // Add 'src' happens before 'dst' ordering constraints.
  if (checkSrcBeforeDst) {
    addOrderingConstraints(srcDomain, dstDomain, loopDepth, &dependenceDomain);
  }

  // Return 'NoDependence' if the solution space is empty: no dependence.
  if (dependenceDomain.isEmpty()) {
    return DependenceResult::NoDependence;
  }

  // Compute dependence direction vector and return true.
  if (dependenceComponents != nullptr) {
    computeDirectionVector(srcDomain, dstDomain, loopDepth, &dependenceDomain, dependenceComponents);
  }

  LLVM_DEBUG(llvm::dbgs() << "Dependence polyhedron:\n");
  LLVM_DEBUG(dependenceDomain.dump());

  FlatAffineValueConstraints result(dependenceDomain);
  if (dependenceConstraints != nullptr) {
    *dependenceConstraints = result;
  }
  return DependenceResult::HasDependence;
}

// Constructs  MemRefAccess populating it with the memref, its indices and
// opinst from 'loadOrStoreOpInst'.
AKGMemRefAccess::AKGMemRefAccess(Operation *loadOrStoreOpInst) {
  opInst = loadOrStoreOpInst;
  if (auto readOp = dyn_cast<vector::TransferReadOp>(loadOrStoreOpInst)) {
    Value raw = readOp.getSource();
    memref = getSourceMemRef(raw);
    llvm::append_range(indices, readOp.getIndices());
  } else if (auto writeOp = dyn_cast<vector::TransferWriteOp>(loadOrStoreOpInst)) {
    Value raw = writeOp.getSource();
    memref = getSourceMemRef(raw);
    llvm::append_range(indices, writeOp.getIndices());
  } else if (auto loadOp = dyn_cast<AffineReadOpInterface>(loadOrStoreOpInst)) {
    Value raw = loadOp.getMemRef();
    memref = getSourceMemRef(raw);
    llvm::append_range(indices, loadOp.getMapOperands());
  } else {
    assert(isa<AffineWriteOpInterface>(loadOrStoreOpInst) && "Affine read/write op or Vector read/write op expected");
    auto storeOp = cast<AffineWriteOpInterface>(loadOrStoreOpInst);
    Value raw = storeOp.getMemRef();
    memref = getSourceMemRef(raw);
    llvm::append_range(indices, storeOp.getMapOperands());
  }
}

// Adds loop IV bounds to 'cst' for loop IVs not found in 'ivs'.
static LogicalResult addMissingLoopIVBounds(SmallPtrSet<Value, kSmallVectorSizeEight> &ivs,
                                            FlatAffineValueConstraints *cst) {
  for (unsigned i = 0, e = cst->getNumDimVars(); i < e; ++i) {
    auto value = cst->getValue(i);
    if (!ivs.contains(value)) {
      assert(isAffineForInductionVar(value));
      auto loop = getForInductionVarOwner(value);
      if (failed(cst->addAffineForOpDomain(loop))) {
        return failure();
      }
    }
  }
  return success();
}

static LogicalResult mergeSliceStateIntoUnion(ComputationSliceState &tmpSliceState,
                                              FlatAffineValueConstraints &sliceUnionCst) {
  if (sliceUnionCst.getNumDimAndSymbolVars() == kEmptyVarCount) {
    // Initialize 'sliceUnionCst' with the bounds computed in previous step.
    if (failed(tmpSliceState.getAsConstraints(&sliceUnionCst))) {
      LLVM_DEBUG(llvm::dbgs() << "Unable to compute slice bound constraints\n");
      return failure();
    }
    assert(sliceUnionCst.getNumDimAndSymbolVars() > kEmptyVarCount);
    return success();
  }

  // Compute constraints for 'tmpSliceState' in 'tmpSliceCst'.
  FlatAffineValueConstraints tmpSliceCst;
  if (failed(tmpSliceState.getAsConstraints(&tmpSliceCst))) {
    LLVM_DEBUG(llvm::dbgs() << "Unable to compute slice bound constraints\n");
    return failure();
  }

  // Align coordinate spaces of 'sliceUnionCst' and 'tmpSliceCst' if needed.
  if (!sliceUnionCst.areVarsAlignedWithOther(tmpSliceCst)) {
    // Pre-constraint var alignment: record loop IVs used in each constraint
    // system.
    SmallPtrSet<Value, kSmallVectorSizeEight> sliceUnionIVs;
    for (unsigned k = 0, l = sliceUnionCst.getNumDimVars(); k < l; ++k) {
      sliceUnionIVs.insert(sliceUnionCst.getValue(k));
    }
    SmallPtrSet<Value, kSmallVectorSizeEight> tmpSliceIVs;
    for (unsigned k = 0, l = tmpSliceCst.getNumDimVars(); k < l; ++k) {
      tmpSliceIVs.insert(tmpSliceCst.getValue(k));
    }

    // offset: start position for var alignment (kStartPos).
    sliceUnionCst.mergeAndAlignVarsWithOther(kStartPos, &tmpSliceCst);

    // Post-constraint var alignment: add loop IV bounds missing after
    // var alignment to constraint systems. This can occur if one constraint
    // system uses an loop IV that is not used by the other. The call
    // to unionBoundingBox below expects constraints for each Loop IV, even
    // if they are the unsliced full loop bounds added here.
    if (failed(addMissingLoopIVBounds(sliceUnionIVs, &sliceUnionCst))) {
      return failure();
    }
    if (failed(addMissingLoopIVBounds(tmpSliceIVs, &tmpSliceCst))) {
      return failure();
    }
  }
  // Compute union bounding box of 'sliceUnionCst' and 'tmpSliceCst'.
  if (sliceUnionCst.getNumLocalVars() > kEmptyVarCount || tmpSliceCst.getNumLocalVars() > kEmptyVarCount ||
      failed(sliceUnionCst.unionBoundingBox(tmpSliceCst))) {
    LLVM_DEBUG(llvm::dbgs() << "Unable to compute union bounding box of slice bounds\n");
    return failure();
  }
  return success();
}

struct SliceUnionContext {
  unsigned loopDepth;
  unsigned numCommonLoops;
  bool isBackwardSlice;
  FlatAffineValueConstraints &cst;
  std::vector<std::pair<Operation *, Operation *>> &dependentOpPairs;
};

static LogicalResult processOpPairForSliceUnion(const AKGMemRefAccess &srcAccess, Operation *i, Operation *j,
                                                SliceUnionContext &ctx) {
  AKGMemRefAccess dstAccess(j);
  if (srcAccess.memref != dstAccess.memref) {
    return success();
  }

  unsigned naturalDepth = ctx.isBackwardSlice ? getNestingDepth(j) : getNestingDepth(i);
  unsigned effLoopDepth = std::min(ctx.loopDepth, naturalDepth);

  bool readReadAccesses = isa<AffineReadOpInterface>(srcAccess.opInst) && isa<AffineReadOpInterface>(dstAccess.opInst);
  FlatAffineValueConstraints dependenceConstraints;
  DependenceResult result =
    checkMemrefAccessDependenceAKG(srcAccess, dstAccess, ctx.numCommonLoops + kDepDepthIncrement,
                                   &dependenceConstraints, nullptr, readReadAccesses, false);
  if (result.value == DependenceResult::Failure) {
    LLVM_DEBUG(llvm::dbgs() << "Dependence check failed\n");
    return failure();
  }
  if (result.value == DependenceResult::NoDependence) {
    return success();
  }

  ctx.dependentOpPairs.emplace_back(i, j);

  ComputationSliceState tmpSliceState;
  mlir::affine::getComputationSliceState(i, j, &dependenceConstraints, effLoopDepth, ctx.isBackwardSlice,
                                         &tmpSliceState);

  return mergeSliceStateIntoUnion(tmpSliceState, ctx.cst);
}

// Public per the declaration in akg/Dialect/Affine/Analysis/AffineAnalysis.h.
bool loopBoundsMatch(AffineForOp a, AffineForOp b) {
  if (a.getStep() != b.getStep()) {
    return false;
  }
  if (a.hasConstantLowerBound() && b.hasConstantLowerBound()) {
    if (a.getConstantLowerBound() != b.getConstantLowerBound()) {
      return false;
    }
  } else if (a.getLowerBoundMap() != b.getLowerBoundMap()) {
    return false;
  }
  if (a.hasConstantUpperBound() && b.hasConstantUpperBound()) {
    if (a.getConstantUpperBound() != b.getConstantUpperBound()) {
      return false;
    }
  } else if (a.getUpperBoundMap() != b.getUpperBoundMap()) {
    return false;
  }
  return true;
}

// True if the slice's lb/ub at level i are constant single-result maps that exactly cover the
// loop's natural constant iteration range — i.e. the level is unconstrained by data dependence
// and is eligible for structural single-point alignment.
static bool sliceLevelIsFullLoopRange(const ComputationSliceState &slice, unsigned i, AffineForOp loop) {
  AffineMap lbMap = slice.lbs[i];
  AffineMap ubMap = slice.ubs[i];
  if (!lbMap || !ubMap || lbMap.getNumResults() != kSingleMapResult || ubMap.getNumResults() != kSingleMapResult) {
    return false;
  }
  if (!loop.hasConstantLowerBound() || !loop.hasConstantUpperBound()) {
    return false;
  }
  auto lbConst = dyn_cast<AffineConstantExpr>(lbMap.getResult(kFirstResultIndex));
  auto ubConst = dyn_cast<AffineConstantExpr>(ubMap.getResult(kFirstResultIndex));
  if (!lbConst || !ubConst) {
    return false;
  }
  return lbConst.getValue() == loop.getConstantLowerBound() && ubConst.getValue() == loop.getConstantUpperBound();
}

// Locate v in the dim portion of ops; insert at the dim/symbol boundary if absent. Updates
// numDims when an insert occurs. Returns v's dim index.
static unsigned findOrInsertDimOperand(SmallVector<Value, kSmallVectorSizeFour> &ops, unsigned &numDims, Value v) {
  for (unsigned k = 0; k < numDims && k < ops.size(); ++k) {
    if (ops[k] == v) {
      return k;
    }
  }
  size_t insertPos = std::min<size_t>(numDims, ops.size());
  ops.insert(ops.begin() + insertPos, v);
  unsigned idx = numDims;
  ++numDims;
  return idx;
}

static bool sliceLevelAlreadyAtFullRange(const ComputationSliceState &slice, unsigned k, int64_t loopLb,
                                         int64_t loopUb) {
  AffineMap lbMap = slice.lbs[k];
  AffineMap ubMap = slice.ubs[k];
  if (!lbMap || !ubMap || lbMap.getNumResults() != kSingleMapResult || ubMap.getNumResults() != kSingleMapResult) {
    return false;
  }
  auto lbC = dyn_cast<AffineConstantExpr>(lbMap.getResult(kFirstResultIndex));
  auto ubC = dyn_cast<AffineConstantExpr>(ubMap.getResult(kFirstResultIndex));
  return lbC && ubC && lbC.getValue() == loopLb && ubC.getValue() == loopUb;
}

// Reset slice level k's bounds back to the producer loop's full constant [lb, ub) domain
// and drop all bound operands. Caller must have verified that `loop` has constant lb/ub.
// Shared by the expand* helpers that recover over-tightened slice levels.
static void resetSliceLevelToFullDomain(ComputationSliceState &slice, unsigned k, AffineForOp loop) {
  MLIRContext *ctx = loop->getContext();
  int64_t lb = loop.getConstantLowerBound();
  int64_t ub = loop.getConstantUpperBound();
  slice.lbs[k] = AffineMap::get(/*dimCount=*/0, /*symbolCount=*/0, getAffineConstantExpr(lb, ctx));
  slice.ubs[k] = AffineMap::get(/*dimCount=*/0, /*symbolCount=*/0, getAffineConstantExpr(ub, ctx));
  slice.lbOperands[k].clear();
  slice.ubOperands[k].clear();
}

// Match `dim mod c` at the top of an affine expression. Returns dim position
// and modulus on success.
static bool matchDimModConst(AffineExpr e, unsigned &dimPos, int64_t &modulus) {
  auto bin = dyn_cast<AffineBinaryOpExpr>(e);
  if (!bin || bin.getKind() != AffineExprKind::Mod) return false;
  auto dim = dyn_cast<AffineDimExpr>(bin.getLHS());
  auto rhs = dyn_cast<AffineConstantExpr>(bin.getRHS());
  if (!dim || !rhs || rhs.getValue() <= 1) return false;
  dimPos = dim.getPosition();
  modulus = rhs.getValue();
  return true;
}

// A slice bound of the form `lb = d mod c, ub = d mod c + 1` looks like a
// single-iteration slice, but across the partner loop's full range the union
// of `d mod c` covers [0, c). If the producer's domain is exactly [0, c) and
// the partner loop sweeps ≥ c with unit step, the slice is over-tightened and
// fuseLoops drops the producer for-loop. Reset such a level to the producer's
// full domain; extra writes go to unread cells and are idempotent.
static bool partnerLoopCoversModRange(ComputationSliceState &slice, unsigned k, AffineMap lbMap, unsigned dimPos,
                                      int64_t modulus) {
  if (dimPos >= lbMap.getNumDims() || dimPos >= slice.lbOperands[k].size()) return false;
  Value partnerIV = slice.lbOperands[k][dimPos];
  AffineForOp partnerLoop = getForInductionVarOwner(partnerIV);
  if (!partnerLoop || !partnerLoop.hasConstantLowerBound() || !partnerLoop.hasConstantUpperBound()) return false;
  if (partnerLoop.getStepAsInt() != 1) return false;
  int64_t partnerLen = partnerLoop.getConstantUpperBound() - partnerLoop.getConstantLowerBound();
  return partnerLen >= modulus;
}

static AffineForOp getLoopToExpandSliceLevel(ComputationSliceState &slice, unsigned k) {
  AffineMap lbMap = slice.lbs[k];
  AffineMap ubMap = slice.ubs[k];
  if (!lbMap || !ubMap || lbMap.getNumResults() != 1 || ubMap.getNumResults() != 1) return AffineForOp();

  AffineForOp loop = getForInductionVarOwner(slice.ivs[k]);
  if (!loop || !loop.hasConstantLowerBound() || !loop.hasConstantUpperBound()) return AffineForOp();
  if (loop.getStepAsInt() != 1) return AffineForOp();

  AffineExpr lbExpr = lbMap.getResult(0);
  AffineExpr diff = ubMap.getResult(0) - lbExpr;
  auto diffC = dyn_cast<AffineConstantExpr>(diff);
  if (!diffC || diffC.getValue() != 1) return AffineForOp();

  unsigned dimPos = 0;
  int64_t modulus = 0;
  if (!matchDimModConst(lbExpr, dimPos, modulus)) return AffineForOp();

  int64_t pLb = loop.getConstantLowerBound();
  int64_t pUb = loop.getConstantUpperBound();
  if (pLb != 0 || pUb != modulus) return AffineForOp();

  if (!partnerLoopCoversModRange(slice, k, lbMap, dimPos, modulus)) return AffineForOp();

  return loop;
}

static void expandSliceBoundsForModCoverage(ComputationSliceState &slice, unsigned numSliceLoopIVs) {
  for (unsigned k = 0; k < numSliceLoopIVs; ++k) {
    AffineForOp loop = getLoopToExpandSliceLevel(slice, k);
    if (!loop) continue;
    resetSliceLevelToFullDomain(slice, k, loop);
  }
}

// Slice levels whose lb/ub bind a partner IV deeper than the requested fusion depth
// would produce invalid fused IR: the slice gets inserted at
// surroundingLoops[loopDepth-1].body, but the deeper IV is not yet in scope there,
// so the cloned producer body references an undeclared SSA value. Reset such levels
// to the producer's full constant domain so they survive as inner for-loops in the
// fused nest instead of being inlined against an out-of-scope IV.
//
// Example: src writes alloc[*,*,arg4_src] for arg4_src ∈ [0,128); dst reads
// alloc[*,*,arg4_dst*2] for arg4_dst ∈ [0,32). The producer-consumer dependence
// pins arg4_src = arg4_dst*2, but at fusion depth 2 arg4_dst is past the insert
// point — without this expansion, fuseLoops would inline the src body referencing
// an undeclared arg4_dst. After expansion, src.arg4 covers its original [0,128)
// range as an independent inner for-loop in the fused nest. Extra writes (vs. the
// d*2 pattern) land on cells dst does not read and are idempotent — same per-outer
// execution count as the original src.
static void expandSliceBoundsForOutOfScopeIV(ComputationSliceState &slice, unsigned numSliceLoopIVs, unsigned loopDepth,
                                             ArrayRef<AffineForOp> surroundingLoops) {
  SmallPtrSet<Value, 4> inScopeIVs;
  for (unsigned i = 0; i < loopDepth && i < surroundingLoops.size(); ++i) {
    AffineForOp surroundingLoop = surroundingLoops[i];
    inScopeIVs.insert(surroundingLoop.getInductionVar());
  }

  auto bindsOutOfScopeIV = [&](AffineMap m, ArrayRef<Value> operands) -> bool {
    if (!m) return false;
    unsigned numDims = m.getNumDims();
    for (unsigned d = 0; d < numDims && d < operands.size(); ++d) {
      if (!m.isFunctionOfDim(d)) continue;
      Value v = operands[d];
      if (!getForInductionVarOwner(v)) continue;
      if (!inScopeIVs.contains(v)) return true;
    }
    return false;
  };

  for (unsigned k = 0; k < numSliceLoopIVs; ++k) {
    AffineForOp loop = getForInductionVarOwner(slice.ivs[k]);
    if (!loop || !loop.hasConstantLowerBound() || !loop.hasConstantUpperBound()) {
      continue;
    }

    if (!bindsOutOfScopeIV(slice.lbs[k], slice.lbOperands[k]) &&
        !bindsOutOfScopeIV(slice.ubs[k], slice.ubOperands[k])) {
      continue;
    }
    int64_t loopLb = loop.getConstantLowerBound();
    int64_t loopUb = loop.getConstantUpperBound();
    if (sliceLevelAlreadyAtFullRange(slice, k, loopLb, loopUb)) {
      continue;
    }
    resetSliceLevelToFullDomain(slice, k, loop);
  }
}

// Force outer slice levels into a single-point against the partner-side IV when both sides
// have matching structural bounds. Without this, dependence-based slicing leaves outer
// non-coupled levels at full range, causing fuseLoops to replicate the cloned body across
// that dim. Bound rewrites: lbs[i] -> d_i, ubs[i] -> d_i + step. surroundingLoops are the
// receiving-side nest; the ivs-side loop is reached via getForInductionVarOwner.
static void alignSliceWithPartnerLoops(ComputationSliceState &slice, unsigned loopDepth, unsigned numSliceLoopIVs,
                                       ArrayRef<AffineForOp> surroundingLoops) {
  for (unsigned i = 0; i < loopDepth && i < numSliceLoopIVs && i < surroundingLoops.size(); ++i) {
    AffineForOp recvLoop = surroundingLoops[i];
    AffineForOp ivsLoop = getForInductionVarOwner(slice.ivs[i]);
    if (!ivsLoop) {
      continue;
    }
    if (!loopBoundsMatch(ivsLoop, recvLoop)) {
      continue;
    }
    if (!sliceLevelIsFullLoopRange(slice, i, ivsLoop)) {
      continue;
    }

    AffineMap lbMap = slice.lbs[i];
    AffineMap ubMap = slice.ubs[i];
    Value partnerIV = recvLoop.getInductionVar();
    unsigned lbNumDims = lbMap.getNumDims();
    unsigned lbNumSyms = lbMap.getNumSymbols();
    unsigned ubNumDims = ubMap.getNumDims();
    unsigned ubNumSyms = ubMap.getNumSymbols();
    unsigned lbDimIdx = findOrInsertDimOperand(slice.lbOperands[i], lbNumDims, partnerIV);
    unsigned ubDimIdx = findOrInsertDimOperand(slice.ubOperands[i], ubNumDims, partnerIV);
    int64_t step = ivsLoop.getStepAsInt();
    MLIRContext *ctx = partnerIV.getContext();
    slice.lbs[i] = AffineMap::get(lbNumDims, lbNumSyms, getAffineDimExpr(lbDimIdx, ctx));
    slice.ubs[i] = AffineMap::get(ubNumDims, ubNumSyms, getAffineDimExpr(ubDimIdx, ctx) + step);
  }
}

static void collectForbiddenWriteSinks(ArrayRef<Operation *> opsA, ArrayRef<Operation *> opsB,
                                       DenseSet<Value> &forbiddenWriteSinks) {
  for (Operation *op : opsA) {
    if (auto w = dyn_cast<AffineWriteOpInterface>(op)) {
      forbiddenWriteSinks.insert(getSourceMemRef(w.getMemRef()));
    }
  }
  for (Operation *op : opsB) {
    if (auto r = dyn_cast<AffineReadOpInterface>(op)) {
      forbiddenWriteSinks.insert(getSourceMemRef(r.getMemRef()));
    }
  }
}

static bool candidateWritesForbidden(AffineForOp forOp, const DenseSet<Value> &forbiddenWriteSinks) {
  bool hit = false;
  forOp.getOperation()->walk([&hit, &forbiddenWriteSinks](Operation *nested) {
    auto w = dyn_cast<AffineWriteOpInterface>(nested);
    if (!w) {
      return WalkResult::advance();
    }
    if (forbiddenWriteSinks.count(getSourceMemRef(w.getMemRef()))) {
      hit = true;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return hit;
}

static AffineForOp findMatchingSiblingLoop(Block::iterator searchStart, Block *searchBlock,
                                           ArrayRef<AffineForOp> partnerLoops, unsigned d,
                                           const DenseSet<Value> &forbiddenWriteSinks) {
  for (auto it = searchStart; it != searchBlock->end(); ++it) {
    if (it->hasTrait<OpTrait::IsTerminator>()) {
      break;
    }
    auto forOp = dyn_cast<AffineForOp>(*it);
    if (!forOp) {
      continue;
    }
    if (!loopBoundsMatch(forOp, partnerLoops[d])) {
      continue;
    }
    if (candidateWritesForbidden(forOp, forbiddenWriteSinks)) {
      continue;
    }
    return forOp;
  }
  return {};
}

// Find a chain of opsA-side sibling for-loops whose bounds successively match
// partnerLoops[startDepth..loopDepth-1]. Walks the body of opsA's common parent
// after the last opsA op, descending into each matched sibling's body to look for
// the next level. Skips candidates whose body writes into a memref that opsA
// writes (mediator state) or opsB reads (consumer-visible state) — those would
// corrupt fused semantics.
// Returns the chain on success, empty vector on failure. Shared by both
// slice-IV extension (backward) and receiver extension (forward).
static SmallVector<AffineForOp, kSmallVectorSizeFour> findOpsASiblingChain(ArrayRef<Operation *> opsA,
                                                                           ArrayRef<Operation *> opsB,
                                                                           ArrayRef<AffineForOp> partnerLoops,
                                                                           unsigned startDepth, unsigned loopDepth) {
  SmallVector<AffineForOp, kSmallVectorSizeFour> extLoops;
  if (startDepth >= loopDepth) {
    return extLoops;
  }
  if (loopDepth > partnerLoops.size()) {
    return extLoops;
  }
  if (opsA.empty()) {
    return extLoops;
  }

  Operation *commonParent = opsA.front()->getParentOp();
  for (Operation *op : opsA.drop_front()) {
    if (op->getParentOp() != commonParent) {
      return extLoops;
    }
  }
  auto parentLoop = dyn_cast_or_null<AffineForOp>(commonParent);
  if (!parentLoop) {
    return extLoops;
  }

  Operation *afterOp = opsA.front();
  for (Operation *op : opsA.drop_front()) {
    if (afterOp->isBeforeInBlock(op)) {
      afterOp = op;
    }
  }

  DenseSet<Value> forbiddenWriteSinks;
  collectForbiddenWriteSinks(opsA, opsB, forbiddenWriteSinks);

  Block *searchBlock = parentLoop.getBody();
  Block::iterator searchStart = std::next(Block::iterator(afterOp));
  for (unsigned d = startDepth; d < loopDepth; ++d) {
    AffineForOp matched = findMatchingSiblingLoop(searchStart, searchBlock, partnerLoops, d, forbiddenWriteSinks);
    if (!matched) {
      return extLoops;
    }
    extLoops.push_back(matched);
    searchBlock = matched.getBody();
    searchStart = searchBlock->begin();
  }
  return extLoops;
}

// Backward-mode lift: when slice IVs (from opsA side) are shallower than the
// requested fusion depth, append IVs from matched opsA siblings with single-point
// bounds coupled to partnerLoops[d] (the receiver side, deep). Pre-spine ops
// replicate at the outer level — same execution count they had in src — instead
// of being smeared across the receiver's inner range.
struct OpsPair {
  ArrayRef<Operation *> opsA;
  ArrayRef<Operation *> opsB;
};

static bool extendSliceWithSrcSiblingLoops(const OpsPair &ops, ComputationSliceState &slice, unsigned currentNumIVs,
                                           unsigned loopDepth, ArrayRef<AffineForOp> partnerLoops) {
  if (currentNumIVs >= loopDepth) {
    return false;
  }
  if (ops.opsA.empty()) {
    return false;
  }

  Operation *commonParent = ops.opsA.front()->getParentOp();
  auto parentLoop = dyn_cast_or_null<AffineForOp>(commonParent);
  if (!parentLoop) {
    return false;
  }
  if (currentNumIVs > kEmptyVarCount) {
    AffineForOp lastIVLoop = getForInductionVarOwner(slice.ivs[currentNumIVs - kLastIndexOffset]);
    if (lastIVLoop != parentLoop) {
      return false;
    }
  }

  auto extLoops = findOpsASiblingChain(ops.opsA, ops.opsB, partnerLoops, currentNumIVs, loopDepth);
  if (extLoops.empty()) {
    return false;
  }

  MLIRContext *ctx = ops.opsA.front()->getContext();
  AffineExpr d0 = getAffineDimExpr(kFirstResultIndex, ctx);
  for (unsigned d = currentNumIVs; d < loopDepth; ++d) {
    AffineForOp srcLoop = extLoops[d - currentNumIVs];
    AffineForOp partnerLoop = partnerLoops[d];
    int64_t step = srcLoop.getStepAsInt();

    slice.ivs.push_back(srcLoop.getInductionVar());
    slice.lbs.push_back(AffineMap::get(kSingleDimCount, kZeroSymbolCount, d0));
    slice.ubs.push_back(AffineMap::get(kSingleDimCount, kZeroSymbolCount, d0 + step));
    SmallVector<Value, kSmallVectorSizeFour> operands{partnerLoop.getInductionVar()};
    slice.lbOperands.push_back(operands);
    slice.ubOperands.push_back(operands);
  }
  return true;
}

// Forward-mode lift: when the receiver (loops surrounding opsA) is shallower than
// the requested fusion depth, extend it with matched opsA-side siblings. In forward
// mode the slice IVs already come from opsB at full depth, so what's missing is
// the receiver chain — without these matched siblings, target-block selection
// would index past the end of the receiver nest. partnerLoops are the deep opsB
// loops the siblings match against.
// Subsequent alignSliceWithPartnerLoops couples slice.ivs[d] (opsB IV) with the
// appended sibling's IV at single-point bounds — yielding the same merge-point
// shape as the backward-mode extension produces, just from the other direction.
static bool extendReceiverWithSiblingForLoops(const OpsPair &ops, SmallVectorImpl<AffineForOp> &receiverLoops,
                                              ArrayRef<AffineForOp> partnerLoops, unsigned currentDepth,
                                              unsigned loopDepth) {
  if (currentDepth >= loopDepth) {
    return false;
  }
  if (ops.opsA.empty()) {
    return false;
  }

  Operation *commonParent = ops.opsA.front()->getParentOp();
  auto parentLoop = dyn_cast_or_null<AffineForOp>(commonParent);
  if (!parentLoop) {
    return false;
  }
  if (currentDepth > 0 && receiverLoops[currentDepth - 1] != parentLoop) {
    return false;
  }

  auto extLoops = findOpsASiblingChain(ops.opsA, ops.opsB, partnerLoops, currentDepth, loopDepth);
  if (extLoops.empty()) {
    return false;
  }

  std::copy(extLoops.begin(), extLoops.end(), std::back_inserter(receiverLoops));
  return true;
}

// Add to candidates any op in targetBlock whose memref accesses conflict with the cloned
// for-op's reads/writes (RAW where dst reads cloned-writes; WAR/WAW where dst writes a
// memref cloned reads or writes). dependentOpPairs only carries the primary fusion mediator,
// so non-mediator memref conflicts also constrain the safe insertion zone.
static void addMemrefConflictCandidates(ArrayRef<Operation *> clonedOps, Block *targetBlock,
                                        ArrayRef<AffineForOp> surroundingLoops, DenseSet<Operation *> &candidates) {
  if (clonedOps.empty()) {
    return;
  }
  Block *parentBlock = surroundingLoops[0]->getBlock();
  Operation *clonedRoot = parentBlock->findAncestorOpInBlock(*clonedOps[0]);
  if (clonedRoot == nullptr) {
    return;
  }

  DenseSet<Value> clonedWrites;
  DenseSet<Value> clonedReads;
  clonedRoot->walk([&clonedWrites, &clonedReads](Operation *nested) {
    if (auto w = dyn_cast<AffineWriteOpInterface>(nested)) {
      clonedWrites.insert(getSourceMemRef(w.getMemRef()));
    }
    if (auto r = dyn_cast<AffineReadOpInterface>(nested)) {
      clonedReads.insert(getSourceMemRef(r.getMemRef()));
    }
  });
  auto opConflicts = [&clonedWrites, &clonedReads](Operation &op) {
    bool hit = false;
    op.walk([&hit, &clonedWrites, &clonedReads](Operation *nested) {
      if (auto r = dyn_cast<AffineReadOpInterface>(nested)) {
        if (clonedWrites.count(getSourceMemRef(r.getMemRef()))) {
          hit = true;
          return WalkResult::interrupt();
        }
      } else if (auto w = dyn_cast<AffineWriteOpInterface>(nested)) {
        Value mem = getSourceMemRef(w.getMemRef());
        if (clonedWrites.count(mem) || clonedReads.count(mem)) {
          hit = true;
          return WalkResult::interrupt();
        }
      }
      return WalkResult::advance();
    });
    return hit;
  };
  for (Operation &op : *targetBlock) {
    if (opConflicts(op)) {
      candidates.insert(&op);
    }
  }
}

// Expand candidates along SSA forward (uses) and backward (defs) edges, mapping users/defs
// back to their top-level ancestor in targetBlock. Keeps tightly coupled computations
// (e.g. co-used loads feeding a single arith op) contiguous around the insertion point.
static void expandCandidatesViaSSA(Block *targetBlock, DenseSet<Operation *> &candidates) {
  SmallVector<Operation *, kSmallVectorSizeEight> worklist(candidates.begin(), candidates.end());
  auto visit = [&targetBlock, &candidates, &worklist](Operation *neighbor) {
    if (!neighbor) {
      return;
    }
    Operation *top = targetBlock->findAncestorOpInBlock(*neighbor);
    if (top && candidates.insert(top).second) {
      worklist.push_back(top);
    }
  };
  while (!worklist.empty()) {
    Operation *op = worklist.pop_back_val();
    op->walk([&visit](Operation *nested) {
      for (Value res : nested->getResults()) {
        for (Operation *user : res.getUsers()) {
          visit(user);
        }
      }
      for (Value operand : nested->getOperands()) {
        visit(operand.getDefiningOp());
      }
    });
  }
}

struct InsertPointContext {
  Block *targetBlock;
  ArrayRef<AffineForOp> surroundingLoops;
  bool isBackwardSlice;
  Block::iterator fallbackPoint;
};

// Returns the last op in targetBlock that stores to a mediator memref written by either
// side of any dependence pair, or nullptr when no pair writes a memref stored in the block.
static Operation *findLastMediatorStore(const std::vector<std::pair<Operation *, Operation *>> &dependentOpPairs,
                                        Block *targetBlock) {
  Operation *lastMediatorStore = nullptr;
  for (const auto &dep : dependentOpPairs) {
    Value mediator;
    if (auto write = dyn_cast<AffineWriteOpInterface>(dep.first))
      mediator = getSourceMemRef(write.getMemRef());
    else if (auto write = dyn_cast<AffineWriteOpInterface>(dep.second))
      mediator = getSourceMemRef(write.getMemRef());
    if (!mediator)
      continue;
    for (Operation &op : *targetBlock) {
      bool writesMediator = false;
      op.walk([&](Operation *nested) {
        if (auto write = dyn_cast<AffineWriteOpInterface>(nested))
          writesMediator |= getSourceMemRef(write.getMemRef()) == mediator;
      });
      if (writesMediator && (lastMediatorStore == nullptr || lastMediatorStore->isBeforeInBlock(&op)))
        lastMediatorStore = &op;
    }
  }
  return lastMediatorStore;
}

// Anchor the complete cloned block after the last mediator write. Unrelated
// SSA/conflict candidates must not move it past the producer's final store.
static Block::iterator chooseInsertPoint(const OpsPair &ops,
                                         const std::vector<std::pair<Operation *, Operation *>> &dependentOpPairs,
                                         const InsertPointContext &ctx) {
  DenseSet<Operation *> candidates;
  auto addCandidate = [&ctx, &candidates](Operation *op) {
    if (!op) {
      return;
    }
    if (Operation *top = ctx.targetBlock->findAncestorOpInBlock(*op)) {
      candidates.insert(top);
    }
  };
  for (const auto &dep : dependentOpPairs) {
    addCandidate(ctx.isBackwardSlice ? dep.second : dep.first);
  }
  addMemrefConflictCandidates(ctx.isBackwardSlice ? ops.opsA : ops.opsB, ctx.targetBlock, ctx.surroundingLoops,
                              candidates);
  expandCandidatesViaSSA(ctx.targetBlock, candidates);

  if (Operation *lastMediatorStore = findLastMediatorStore(dependentOpPairs, ctx.targetBlock))
    return std::next(lastMediatorStore->getIterator());

  Operation *anchor = nullptr;
  for (Operation *cand : candidates) {
    if (anchor == nullptr) {
      anchor = cand;
      continue;
    }
    bool replace = ctx.isBackwardSlice ? cand->isBeforeInBlock(anchor) : anchor->isBeforeInBlock(cand);
    if (replace) {
      anchor = cand;
    }
  }
  return (anchor != nullptr) ? (ctx.isBackwardSlice ? anchor->getIterator() : std::next(anchor->getIterator()))
                             : ctx.fallbackPoint;
}

SliceComputationResult computeSliceUnionAKG(ArrayRef<Operation *> opsA, ArrayRef<Operation *> opsB, unsigned loopDepth,
                                            unsigned numCommonLoops, bool isBackwardSlice,
                                            ComputationSliceState *sliceUnion) {
  // Standard dependence-based approach.
  FlatAffineValueConstraints sliceUnionCst;
  assert(sliceUnionCst.getNumDimAndSymbolVars() == kEmptyVarCount);
  std::vector<std::pair<Operation *, Operation *>> dependentOpPairs;
  SliceUnionContext sliceCtx{loopDepth, numCommonLoops, isBackwardSlice, sliceUnionCst, dependentOpPairs};
  for (auto *i : opsA) {
    AKGMemRefAccess srcAccess(i);
    const bool hasFailure = std::any_of(opsB.begin(), opsB.end(), [&srcAccess, i, &sliceCtx](Operation *j) {
      return failed(processOpPairForSliceUnion(srcAccess, i, j, sliceCtx));
    });
    if (hasFailure) {
      return SliceComputationResult::GenericFailure;
    }
  }

  // Empty union.
  if (sliceUnionCst.getNumDimAndSymbolVars() == kEmptyVarCount) {
    return SliceComputationResult::GenericFailure;
  }

  // surroundingLoops = receiver nest where the cloned slice will be inserted.
  //   backward: dep.second (opsB side); forward: dep.first (opsA side).
  // partnerLoops = the opposite (always opsB, i.e. consumer-side) nest used as the
  //   deep reference for sibling-based depth lifts. In backward this matches the
  //   receiver; in forward (shallow opsA) it provides the deep loops the receiver
  //   needs to grow toward.
  SmallVector<Operation *, kSmallVectorSizeFour> ops;
  ops.reserve(dependentOpPairs.size());
  std::transform(dependentOpPairs.begin(), dependentOpPairs.end(), std::back_inserter(ops),
                 [isBackwardSlice](const auto &dep) { return isBackwardSlice ? dep.second : dep.first; });

  SmallVector<Operation *, kSmallVectorSizeFour> partnerOps;
  partnerOps.reserve(dependentOpPairs.size());
  std::transform(dependentOpPairs.begin(), dependentOpPairs.end(), std::back_inserter(partnerOps),
                 [](const auto &dep) { return dep.second; });

  SmallVector<AffineForOp, kSmallVectorSizeFour> surroundingLoops;
  unsigned innermostCommonLoopDepth = getInnermostCommonLoopDepth(ops, &surroundingLoops);
  SmallVector<AffineForOp, kSmallVectorSizeFour> partnerLoops;
  unsigned partnerCommonLoopDepth = getInnermostCommonLoopDepth(partnerOps, &partnerLoops);
  if (loopDepth > innermostCommonLoopDepth) {
    // Receiver is shallower than the requested fusion depth. Backward mode handles
    // this via slice-IV extension further down (slice IVs grow from opsA's parent
    // body; the receiver was already deep enough by virtue of being opsB). Forward
    // mode is the inverse: slice IVs are already deep (opsB-sized), but the
    // receiver needs matched opsA-side siblings to host the deeper levels.
    OpsPair opsPair{opsA, opsB};
    bool extended =
      !isBackwardSlice && loopDepth <= partnerCommonLoopDepth &&
      extendReceiverWithSiblingForLoops(opsPair, surroundingLoops, partnerLoops, innermostCommonLoopDepth, loopDepth);
    if (!extended) {
      LLVM_DEBUG(llvm::dbgs() << "Exceeds max loop depth\n");
      return SliceComputationResult::GenericFailure;
    }
  }

  // Store 'numSliceLoopIVs' before converting dst loop IVs to dims.
  unsigned numSliceLoopIVs = sliceUnionCst.getNumDimVars();

  // Convert any dst loop IVs which are symbol variables to dim variables.
  sliceUnionCst.convertLoopIVSymbolsToDims();
  sliceUnion->clearBounds();
  sliceUnion->lbs.resize(numSliceLoopIVs, AffineMap());
  sliceUnion->ubs.resize(numSliceLoopIVs, AffineMap());

  // Get slice bounds from slice union constraints 'sliceUnionCst'.
  // offset: start position of slice loop IVs (kStartPos).
  sliceUnionCst.getSliceBounds(kStartPos, numSliceLoopIVs, opsA[0]->getContext(), &sliceUnion->lbs, &sliceUnion->ubs);

  // Add slice bound operands of union.
  SmallVector<Value, kSmallVectorSizeFour> sliceBoundOperands;
  sliceUnionCst.getValues(numSliceLoopIVs, sliceUnionCst.getNumDimAndSymbolVars(), &sliceBoundOperands);

  // Copy src loop IVs from 'sliceUnionCst' to 'sliceUnion'.
  sliceUnion->ivs.clear();
  sliceUnionCst.getValues(0, numSliceLoopIVs, &sliceUnion->ivs);

  // Give each bound its own copy of 'sliceBoundOperands' for subsequent
  // canonicalization.
  sliceUnion->lbOperands.resize(numSliceLoopIVs, sliceBoundOperands);
  sliceUnion->ubOperands.resize(numSliceLoopIVs, sliceBoundOperands);

  // Recover producer levels whose 1-iter parametric bound (d mod c) hides a
  // partner-side range that actually covers [0, c) — keeps the inner for alive
  // for downstream interchange/sinking instead of letting fuseLoops drop it.
  expandSliceBoundsForModCoverage(*sliceUnion, numSliceLoopIVs);

  // Drop bounds that reference a partner IV deeper than loopDepth — those IVs
  // are not in scope at the insert point and would yield use-before-def in the
  // cloned producer body. Runs before alignSliceWithPartnerLoops so outer levels
  // that get reset here can be re-tightened to in-scope partner IVs by align.
  expandSliceBoundsForOutOfScopeIV(*sliceUnion, numSliceLoopIVs, loopDepth, surroundingLoops);

  // Outer-level structural alignment runs before insertPoint selection.
  alignSliceWithPartnerLoops(*sliceUnion, loopDepth, numSliceLoopIVs, surroundingLoops);

  // When the src access lives shallower than the requested fusion depth, try to extend
  // the slice with src sibling for-loops that align with dst's deeper levels. This is
  // what unblocks ProducerConsumer fusion where the producer write is at depth K but the
  // consumer body sits at depth K+N: the matched src sibling becomes the merge point and
  // pre-spine ops (the write and its siblings) replicate at the outer dst level — same
  // execution count they had in src — instead of being smeared across dst's inner range.
  // Match against partnerLoops (always opsB-side, deep). In backward partnerLoops ==
  // surroundingLoops; in forward (shallow opsA) the function exits via the IV-continuity
  // check anyway — the depth lift in that direction is handled above by
  // extendReceiverWithSiblingForLoops.
  OpsPair opsPair{opsA, opsB};
  if (numSliceLoopIVs < loopDepth &&
      extendSliceWithSrcSiblingLoops(opsPair, *sliceUnion, numSliceLoopIVs, loopDepth, partnerLoops)) {
    numSliceLoopIVs = loopDepth;
  }

  // Choose insertPoint based on whether the cloned dst body keeps inner fors.
  // - All slice levels are 1-iter: cloned body is sequential ops only, anchor
  //   the insert point on the dependent op so the new consumer/producer stays
  //   close to the existing one (helps memref scalar promotion).
  // - Otherwise the cloned body carries leftover inner fors; fall back to
  //   start/end of the surrounding body so the new fors don't get stranded
  //   parallel to siblings in the middle of flat producer/consumer chains.
  Block *targetBlock = surroundingLoops[loopDepth - kDepDepthIncrement].getBody();
  auto fallbackPoint = isBackwardSlice ? targetBlock->begin() : std::prev(targetBlock->end());
  InsertPointContext ipCtx{targetBlock, surroundingLoops, isBackwardSlice, fallbackPoint};
  sliceUnion->insertPoint = chooseInsertPoint(opsPair, dependentOpPairs, ipCtx);

  // Check if the slice computed is valid. Return success only if it is verified
  // that the slice is valid, otherwise return appropriate failure status.
  std::optional<bool> isSliceValid = sliceUnion->isSliceValid();
  if (!isSliceValid) {
    LLVM_DEBUG(llvm::dbgs() << "Cannot determine if the slice is valid\n");
    return SliceComputationResult::GenericFailure;
  }
  if (!*isSliceValid) {
    return SliceComputationResult::IncorrectSliceFailure;
  }

  return SliceComputationResult::Success;
}

unsigned AKGMemRefAccess::getRank() const { return cast<MemRefType>(memref.getType()).getRank(); }

bool AKGMemRefAccess::isStore() const { return isa<AffineWriteOpInterface>(opInst); }

/// Equal if both affine accesses are provably equivalent (at compile
/// time) when considering the memref, the affine maps and their respective
/// operands. The equality of access functions + operands is checked by
/// subtracting fully composed value maps, and then simplifying the difference
/// using the expression flattener.
/// This does not account for aliasing of memrefs.
bool AKGMemRefAccess::operator==(const AKGMemRefAccess &rhs) const {
  if (memref != rhs.memref) {
    return false;
  }

  AffineValueMap diff;
  AffineValueMap thisMap;
  AffineValueMap rhsMap;
  getAccessMap(&thisMap);
  rhs.getAccessMap(&rhsMap);
  AffineValueMap::difference(thisMap, rhsMap, &diff);
  return llvm::all_of(diff.getAffineMap().getResults(), [](AffineExpr e) { return e == kZeroAffineExpr; });
}

}  // namespace affine
}  // namespace mlir
