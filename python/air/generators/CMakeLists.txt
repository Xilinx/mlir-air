# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

declare_mlir_python_sources(AirGeneratorsPythonSources)

declare_mlir_python_sources(AirGeneratorsPythonSources.Core
  ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}"
  ADD_TO_PARENT AirGeneratorsPythonSources
  SOURCES_GLOB
    fa/*.py
    *.py
)

add_mlir_python_modules(AirGeneratorsPythonModules
  ROOT_PREFIX "${AIR_PYTHON_PACKAGES_DIR}/air/generators"
  INSTALL_PREFIX "${AIR_PYTHON_INSTALL_DIR}/air/generators"
  DECLARED_SOURCES AirGeneratorsPythonSources
  )
