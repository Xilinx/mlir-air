# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Must be added from programming_examples/CMakeLists.txt: the lit site
# configuration below reads the XRT, Vitis and lit settings made there.

configure_lit_site_cfg(
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.site.cfg.py.in
  ${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg.py
  MAIN_CONFIG
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.cfg.py
  )

add_lit_testsuite(check-programming-guide-peano
  "Running the AIR programming guide designs (Peano backend)"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS ${TEST_DEPENDS}
  ARGS ${AIR_TEST_LIT_ARGS} --filter "peano"
)
set_target_properties(check-programming-guide-peano PROPERTIES FOLDER "Tests")

add_lit_testsuite(check-programming-guide
  "Running the AIR programming guide designs"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS ${TEST_DEPENDS}
  ARGS ${AIR_TEST_LIT_ARGS}
)
set_target_properties(check-programming-guide PROPERTIES FOLDER "Tests")
add_dependencies(check-all check-programming-guide)
