add_executable(chdr-experiment-e20 run_experiment.cpp)
target_link_libraries(chdr-experiment-e20 PRIVATE chdr-application)

if(BUILD_TESTING)
  add_executable(test-e20-reference test_analytic_reference.cpp)
  target_link_libraries(test-e20-reference PRIVATE chdr-application)
  add_test(NAME chdr.experiments.e20.reference COMMAND test-e20-reference)
  set_tests_properties(chdr.experiments.e20.reference PROPERTIES LABELS record)
endif()
