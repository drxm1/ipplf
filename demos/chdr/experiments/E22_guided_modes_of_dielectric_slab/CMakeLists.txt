add_executable(chdr-experiment-e22 run_experiment.cpp)
target_link_libraries(chdr-experiment-e22 PRIVATE chdr-application)

if(BUILD_TESTING)
  add_executable(test-e22-reference test_analytic_reference.cpp)
  target_link_libraries(test-e22-reference PRIVATE chdr-application)
  add_test(NAME chdr.experiments.e22.reference COMMAND test-e22-reference)
  set_tests_properties(
    chdr.experiments.e22.reference PROPERTIES LABELS "chdr;experiment;record" ENVIRONMENT
                                              "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
endif()
