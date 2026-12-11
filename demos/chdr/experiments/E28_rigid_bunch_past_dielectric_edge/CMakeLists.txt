add_executable(chdr-experiment-e28 run_experiment.cpp)
target_link_libraries(chdr-experiment-e28 PRIVATE chdr-application chdr-diagnostics
                                                  nlohmann_json::nlohmann_json)

if(BUILD_TESTING)
  add_executable(test-e28-checks test_checks.cpp)
  target_link_libraries(test-e28-checks PRIVATE chdr-application chdr-diagnostics
                                                nlohmann_json::nlohmann_json)
  target_compile_definitions(test-e28-checks
                             PRIVATE E28_INPUT_DIRECTORY="${CMAKE_CURRENT_SOURCE_DIR}/inputs")
  add_test(NAME chdr.experiments.e28.checks COMMAND test-e28-checks)
  set_tests_properties(
    chdr.experiments.e28.checks PROPERTIES LABELS "chdr;experiment;unit" ENVIRONMENT
                                           "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
  if(MPIEXEC_EXECUTABLE)
    add_test(NAME chdr.experiments.e28.checks.mpi2
             COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" 2 ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:test-e28-checks> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(
      chdr.experiments.e28.checks.mpi2
      PROPERTIES LABELS "chdr;experiment;unit;mpi" PROCESSORS 2 ENVIRONMENT
                 "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
  endif()
endif()
