add_subdirectory(IR)

add_mlir_dialect_library(AKGPyptoPasses
  Transforms/PyptoAlignShape.cpp
  Transforms/PyptoSinkTile.cpp
  Transforms/PyptoNormalizeTileRank.cpp

  DEPENDS
  AKGPyptoPassIncGen

  DISABLE_INSTALL
  LINK_LIBS PUBLIC
  AKGPyptoDialect
  MLIRArithDialect
  MLIRFuncDialect
  MLIRIR
  MLIRPass
  MLIRSupport
)
