add_executable(chdr-experiment-e23 run_experiment.cpp)
target_link_libraries(chdr-experiment-e23 PRIVATE chdr-application)

if(BUILD_TESTING)
  add_executable(test-e23-reference test_analytic_reference.cpp)
  target_link_libraries(test-e23-reference PRIVATE chdr-application)
  add_test(NAME chdr.experiments.e23.reference COMMAND test-e23-reference)
  set_tests_properties(
    chdr.experiments.e23.reference PROPERTIES LABELS "chdr;experiment;record" ENVIRONMENT
                                              "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
endif()
