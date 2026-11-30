add_executable(chdr-experiment-e21 run_experiment.cpp)
target_link_libraries(chdr-experiment-e21 PRIVATE chdr-application)

if(BUILD_TESTING)
  add_executable(test-e21-comparison test_comparison.cpp)
  target_link_libraries(test-e21-comparison PRIVATE chdr-application)
  add_test(NAME chdr.experiments.e21.comparison COMMAND test-e21-comparison)
  set_tests_properties(chdr.experiments.e21.comparison PROPERTIES LABELS "chdr;experiment;unit"
                                                                  ENVIRONMENT "OMP_NUM_THREADS=1")
endif()
