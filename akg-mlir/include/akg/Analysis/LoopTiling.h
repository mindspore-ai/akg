/**
 * Copyright 2023-2026 Huawei Technologies Co., Ltd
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

#ifndef AKG_ANALYSIS_LOOPTILING_H_
#define AKG_ANALYSIS_LOOPTILING_H_

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LogicalResult.h"
#include "akg/Utils/Constants.h"

using llvm::DenseMap;
using llvm::SmallVector;

namespace mlir {
namespace autotiling {

inline constexpr llvm::StringLiteral kParallelAxisAttr = "parallel__axis";
inline constexpr llvm::StringLiteral kSingleAxisStaticLoopAttr = "akg.single_axis_static_loop";
inline constexpr size_t kMaxPtoVectorRank = 2;

constexpr unsigned kInvalidTilingSelectorIndex = std::numeric_limits<unsigned>::max();

std::string formatTilingKeySuffix(int64_t key);

bool canEnableSingleAxisStaticLoop(func::FuncOp kernel);
bool useSingleAxisStaticLoop(Operation *op);
bool getStaticTripCount(scf::ForOp loop, int64_t &tripCount);

// Collect unit-tiled IVs fixed within a task. Return the root when the dispatch loop is pipelined.
scf::ForOp collectStaticParallelDispatch(func::FuncOp func, ArrayRef<scf::ForOp> band, ArrayRef<unsigned> outerTiles,
                                         llvm::SmallVectorImpl<scf::ForOp> &loops);

struct TilingMetadata {
  std::vector<SmallVector<unsigned, kSmallVectorSizeSix>> bandTileSizes;
  std::vector<SmallVector<int, kSmallVectorSizeSix>> bandConstraintMaxs;
  int64_t tilingKey = 0;
  unsigned selectorInputIndex = kInvalidTilingSelectorIndex;
  unsigned selectorDimIndex = kInvalidTilingSelectorIndex;
  int64_t selectorLimit = 0;
  int64_t selectorTrueKey = 0;
  int64_t selectorFalseKey = 0;
  std::vector<SmallVector<char, kSmallVectorSizeSix>> bandMultiVecAxisMasks;
  std::vector<SmallVector<int64_t, kSmallVectorSizeSix>> bandAxisAlignUnits;
  SmallVector<unsigned, kSmallVectorSizeSix> selectorOuterTileIndices;
  SmallVector<int64_t, kSmallVectorSizeSix> selectorAlignUnits;
  int64_t maxVectorTile = 0;
  int64_t selectorMinTile = 0;

  bool empty() const { return bandTileSizes.empty() && bandConstraintMaxs.empty() && bandMultiVecAxisMasks.empty(); }
  bool hasRuntimeSelector() const {
    return selectorLimit > 0 && selectorInputIndex != kInvalidTilingSelectorIndex &&
           selectorDimIndex != kInvalidTilingSelectorIndex;
  }
  void clear() {
    tilingKey = 0;
    selectorInputIndex = kInvalidTilingSelectorIndex;
    selectorDimIndex = kInvalidTilingSelectorIndex;
    selectorLimit = 0;
    selectorTrueKey = 0;
    selectorFalseKey = 0;
    maxVectorTile = 0;
    selectorMinTile = 0;
    bandTileSizes.clear();
    bandConstraintMaxs.clear();
    bandMultiVecAxisMasks.clear();
    bandAxisAlignUnits.clear();
    selectorOuterTileIndices.clear();
    selectorAlignUnits.clear();
  }
};
using TilingMetadataMap = DenseMap<int64_t, TilingMetadata>;

// Create tiling functions for a kernel
// originalKernel: the input IR function
// builder: OpBuilder for creating operations
// out: output map to store created tiling functions (key: tiling key, value: FuncOp)
// isStaticShape: if true, create empty tiling function (equivalent to bands.empty())
LogicalResult createTilingFunctions(func::FuncOp originalKernel, OpBuilder &builder,
                                    DenseMap<int64_t, func::FuncOp> &out, bool isStaticShape = false);
LogicalResult createTilingFunctions(func::FuncOp originalKernel, OpBuilder &builder,
                                    DenseMap<int64_t, func::FuncOp> &out, bool isStaticShape, TilingMetadata *metadata,
                                    bool enablePto = false);
LogicalResult createTilingFunctions(func::FuncOp originalKernel, OpBuilder &builder,
                                    DenseMap<int64_t, func::FuncOp> &out, bool isStaticShape,
                                    TilingMetadataMap *metadataByKey, bool enablePto = false);
LogicalResult materializeDynamicSelectorOuterTiles(func::FuncOp originalKernel, func::FuncOp hostTilingFunc,
                                                   const TilingMetadata &metadata, OpBuilder &builder,
                                                   llvm::SmallVectorImpl<Value> &outerTiles);

// Apply tiling to a kernel using tile sizes from a memref
// originalKernel: the input IR function to be tiled (tileSizesMemref is the last argument)
// builder: OpBuilder for creating operations
// isStaticShape: if true, calculate tile sizes using auto-tiling and create tileSizeValues directly
LogicalResult applyTilingFromTilingFunc(func::FuncOp originalKernel, OpBuilder &builder, bool isStaticShape = false);
LogicalResult applyTilingFromTilingFunc(func::FuncOp originalKernel, OpBuilder &builder, bool isStaticShape,
                                        const TilingMetadata *metadata, bool enablePto = false);

}  // namespace autotiling
}  // namespace mlir

#endif  // AKG_ANALYSIS_LOOPTILING_H_
