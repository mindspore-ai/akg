/**
 * Copyright 2026 Huawei Technologies Co., Ltd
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

#include "akg/Dialect/Pypto/IR/PyptoOps.h"
#include "akg/Dialect/Pypto/Passes.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/BuiltinOps.h"

namespace mlir {
#define GEN_PASS_DEF_PYPTOSINKTILE
#include "akg/Dialect/Pypto/Passes.h.inc"

namespace {

struct PyptoSinkTilePass : impl::PyptoSinkTileBase<PyptoSinkTilePass> {
  void runOnOperation() override {
    for (pypto::SpmdOp spmd : llvm::to_vector(getOperation().getOps<pypto::SpmdOp>())) {
      sinkTileOpsIntoSpmd(spmd);
    }
  }

  /// The pypto DSL lowers `with pl.spmd(N):` into a standalone InCore function
  /// that rejects tile-typed captures (`InCore parameters must be TensorType`),
  /// so a tile computation defined before the region but used only inside it
  /// must be created inside. A single op is not enough: a whole chain (e.g. a
  /// scalar `load -> cast -> cmp -> select` mask) has to move together, since
  /// its intermediate tile values cross the boundary just like its result.
  ///
  /// The computation has three steps:
  /// 1. Collect the candidates: ops before the spmd (only they can be used
  ///    inside its region), that have a user and may sink (`isSinkableTileOp`).
  /// 2. Decide which candidates sink (`computeSinkingSet`): an op sinks when
  ///    all its users live inside the region or sink themselves. A user
  ///    outside would lose dominance over a value created inside the region.
  /// 3. Move the sinking ops, in original order, before the earliest user
  ///    inside the region (`moveSinkingSetIntoSpmd`).
  ///
  /// Non-tile operands (tensors, scalars) stay outside and are captured by the
  /// InCore function as regular parameters.
  static void sinkTileOpsIntoSpmd(pypto::SpmdOp spmd) {
    Block *parent = spmd->getBlock();
    Block &entry = spmd.getBody().front();
    // Block order is topological, so producers always precede their consumers.
    SmallVector<Operation *> candidates;
    for (Operation &op : *parent) {
      if (&op == spmd.getOperation()) {
        break;
      }
      if (!op.use_empty() && isSinkableTileOp(&op)) {
        candidates.push_back(&op);
      }
    }
    llvm::SmallPtrSet<Operation *, 16> sinking = computeSinkingSet(candidates, entry);
    if (!sinking.empty()) {
      moveSinkingSetIntoSpmd(candidates, sinking, entry);
    }
  }

  /// Pure tile computations that may cross into a spmd body when they only feed
  /// it. `pypto.load` reads a tensor/memref that stays outside and crosses as a
  /// regular InCore parameter; every other op is arithmetic on tiles. A
  /// `pypto.constant` crosses as a runtime Var instead, losing the compile-time
  /// constant property `pypto.select` scalar branches require, so it sinks with
  /// any result type, as does `pypto.tile_full` (the conversion may emit it
  /// with the original vector type). Ops carrying regions are left alone:
  /// moving a whole sub-computation is a different transformation than sinking
  /// a value chain.
  static bool isSinkableTileOp(Operation *op) {
    if (isa<pypto::ConstantOp, pypto::TileFullOp>(op)) return true;
    if (op->getNumRegions() != 0 || op->hasTrait<OpTrait::IsTerminator>()) {
      return false;
    }
    return llvm::any_of(op->getResults(), [](Value result) { return isa<pypto::TileType>(result.getType()); });
  }

  static bool hasOnlyInsideUsers(Operation *op, const llvm::SmallPtrSet<Operation *, 16> &sinking, Block &entry) {
    for (Operation *user : op->getUsers()) {
      if (!sinking.count(user) && !entry.findAncestorOpInBlock(*user)) {
        return false;
      }
    }
    return true;
  }

  /// Reverse block order visits consumers before producers, so when an op is
  /// checked every user of it that is a candidate has already been accepted or
  /// rejected; one scan therefore settles the whole set. An op whose user was
  /// rejected is rejected in turn, which keeps a chain together whenever its
  /// last link cannot move.
  static llvm::SmallPtrSet<Operation *, 16> computeSinkingSet(ArrayRef<Operation *> candidates, Block &entry) {
    llvm::SmallPtrSet<Operation *, 16> sinking;
    for (Operation *op : llvm::reverse(candidates)) {
      if (hasOnlyInsideUsers(op, sinking, entry)) {
        sinking.insert(op);
      }
    }
    return sinking;
  }

  /// Moving in block order preserves the chain: every op lands right before
  /// the insertion point, i.e. after the ones moved before it. Users may live
  /// in sibling nested regions (e.g. two `pypto.range` loops in the spmd
  /// body), so each user is mapped to its top-level ancestor op in the entry
  /// block, and the earliest ancestor is located by a linear scan of that
  /// (tiny) block. This avoids `isBeforeInBlock`, whose `orderIndex` update
  /// path dereferences null prev/next nodes on single-op blocks holding
  /// freshly created ops.
  static void moveSinkingSetIntoSpmd(ArrayRef<Operation *> candidates,
                                     const llvm::SmallPtrSet<Operation *, 16> &sinking, Block &entry) {
    llvm::SmallPtrSet<Operation *, 8> ancestors;
    for (Operation *op : sinking) {
      for (Operation *user : op->getUsers()) {
        if (!sinking.count(user)) {
          ancestors.insert(entry.findAncestorOpInBlock(*user));
        }
      }
    }
    for (Operation &entryOp : entry) {
      if (!ancestors.count(&entryOp)) {
        continue;
      }
      for (Operation *op : candidates) {
        if (sinking.count(op)) {
          op->moveBefore(&entryOp);
        }
      }
      break;
    }
  }
};

}  // namespace

std::unique_ptr<Pass> createPyptoSinkTilePass() { return std::make_unique<PyptoSinkTilePass>(); }

}  // namespace mlir
